import Foundation
import XCTest
@testable import TurboSparkApp

// MARK: Fakes

/// A voice that yields fixed chunks per sentence, or throws.
final class FakeSentenceSynth: VoiceCallSentenceSynth, @unchecked Sendable {
    private let lock = NSLock()
    private var _requested: [String] = []
    var requested: [String] { lock.withLock { _requested } }
    let chunks: Int
    let fails: Bool
    init(chunks: Int = 2, fails: Bool = false) { self.chunks = chunks; self.fails = fails }
    func stream(_ sentence: String) -> AsyncThrowingStream<VoiceCallAudioChunk, Error> {
        lock.withLock { _requested.append(sentence) }
        let chunks = self.chunks, fails = self.fails
        return AsyncThrowingStream { continuation in
            if fails { continuation.finish(throwing: URLError(.cannotDecodeContentData)); return }
            for _ in 0..<chunks { continuation.yield(VoiceCallAudioChunk(samples: [0.1, 0.2], sampleRate: 24_000)) }
            continuation.finish()
        }
    }
}

/// Playback that completes only when the test says so.
@MainActor
final class FakeCallOutput: VoiceCallAudioOutput {
    var scheduled: [@MainActor () -> Void] = []
    var stops = 0
    func schedule(_ samples: [Float], sampleRate: Double, played: @escaping @MainActor () -> Void) {
        scheduled.append(played)
    }
    func stopPlayback() { stops += 1 }
    func playAll() { let all = scheduled; scheduled.removeAll(); all.forEach { $0() } }
}

final class FakeProbability: VoiceCallSpeechProbability, @unchecked Sendable {
    private let lock = NSLock()
    private var values: [Float]
    var fails = false
    init(_ values: [Float]) { self.values = values }
    func probability(_ chunk: [Float]) async throws -> Float {
        if fails { throw URLError(.badServerResponse) }
        return lock.withLock { values.isEmpty ? 0 : values.removeFirst() }
    }
}

@MainActor
final class VoiceCallSpeechGapsTests: XCTestCase {
    private func settle() async { for _ in 0..<50 { await Task.yield() } }

    private func eventually(_ condition: @MainActor () -> Bool) async -> Bool {
        for _ in 0..<300 {
            if condition() { return true }
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
        return condition()
    }

    // MARK: Playback speaker

    func testSpeakerPlaysSentencesInOrderAndGoesIdleOnlyAfterPlayback() async {
        let synth = FakeSentenceSynth(chunks: 2)
        let output = FakeCallOutput()
        let speaker = VoiceCallPlaybackSpeaker(synth: synth, output: output)
        var idles = 0
        speaker.onIdle = { idles += 1 }
        speaker.speak("One.")
        speaker.speak("Two.")
        XCTAssertTrue(speaker.isSpeaking)
        let scheduled = await eventually { output.scheduled.count == 4 }
        XCTAssertTrue(scheduled)
        XCTAssertEqual(synth.requested, ["One.", "Two."])
        XCTAssertEqual(idles, 0, "synthesized is not played")
        output.playAll()
        XCTAssertEqual(idles, 1)
        XCTAssertFalse(speaker.isSpeaking)
    }

    func testStopCutsPlaybackDropsTheQueueAndNeverReportsIdle() async {
        let output = FakeCallOutput()
        let speaker = VoiceCallPlaybackSpeaker(synth: FakeSentenceSynth(chunks: 3), output: output)
        var idles = 0
        speaker.onIdle = { idles += 1 }
        speaker.speak("One.")
        speaker.speak("Two.")
        _ = await eventually { !output.scheduled.isEmpty }
        speaker.stop()
        XCTAssertEqual(output.stops, 1)
        XCTAssertFalse(speaker.isSpeaking)
        // Completions of the cut reply arrive late; they are not the queue draining.
        output.playAll()
        await settle()
        XCTAssertEqual(idles, 0)
    }

    func testAFailingVoiceFallsBackAndRereadsTheSentence() async {
        let failing = FakeSentenceSynth(fails: true)
        let system = FakeSentenceSynth(chunks: 1)
        let output = FakeCallOutput()
        let speaker = VoiceCallPlaybackSpeaker(synth: failing, output: output, fallback: system)
        var notes: [String] = []
        speaker.onNotice = { notes.append($0) }
        speaker.speak("Hello.")
        let played = await eventually { output.scheduled.count == 1 }
        XCTAssertTrue(played)
        XCTAssertEqual(system.requested, ["Hello."])
        XCTAssertEqual(notes.count, 1)
        XCTAssertTrue(speaker.synth === system)
    }

    func testPrepareResolvesTheVoiceAndEndCallReleasesIt() async {
        let model = FakeSentenceSynth()
        let system = FakeSentenceSynth()
        var released = 0
        let speaker = VoiceCallPlaybackSpeaker(
            synth: system, output: FakeCallOutput(), fallback: system,
            prepare: { (model, "note") }, release: { released += 1 })
        let note = await speaker.prepareForCall()
        XCTAssertEqual(note, "note")
        XCTAssertTrue(speaker.synth === model)
        speaker.endCall()
        XCTAssertEqual(released, 1)
        XCTAssertTrue(speaker.synth === system, "the next call starts from the system voice")
    }

    // MARK: Echo cancellation and barge-in

    func testEchoCancellationLowersTheBargeInBar() async {
        // 0.045 RMS is between 1.5x and 3x the 0.02 onset level.
        let plain = CallHarness()
        await plain.reachSpeaking()
        plain.talk(1.0, amplitude: 0.045)
        XCTAssertEqual(plain.speaker.stops, 0, "without echo cancellation it is bleed")

        let cancelled = CallHarness()
        cancelled.audio.echoCancelled = true
        await cancelled.reachSpeaking()
        cancelled.talk(1.0, amplitude: 0.045)
        XCTAssertEqual(cancelled.speaker.stops, 1, "with echo cancellation it is the user")
    }

    // MARK: Endpointer

    func testEndpointerWaitsLongerMidThoughtAndShorterAfterASentence() {
        typealias E = VoiceCallEndpointer
        XCTAssertEqual(E.requiredSilence(committed: "Book it for Friday.", openWord: ""), E.sentenceEndSeconds)
        XCTAssertEqual(E.requiredSilence(committed: "Is it open?", openWord: ""), E.sentenceEndSeconds)
        XCTAssertEqual(E.requiredSilence(committed: "I went there and", openWord: ""), E.continuingSeconds)
        XCTAssertEqual(E.requiredSilence(committed: "Well,", openWord: ""), E.continuingSeconds)
        XCTAssertEqual(E.requiredSilence(committed: "I went there", openWord: ""), E.defaultSeconds)
        XCTAssertEqual(E.requiredSilence(committed: "Done.", openWord: "ye"), E.defaultSeconds, "an open word is lagging text")
        XCTAssertEqual(E.requiredSilence(committed: "", openWord: ""), E.defaultSeconds)
        XCTAssertEqual(E.defaultSeconds, VoiceCallTuning.silenceWindowSeconds, "no text never ends a turn later than v1")
    }

    func testAContinuationWordHoldsTheTurnOpenThroughAShortPause() async {
        let h = CallHarness()
        await h.startCall()
        let recognizer = h.live
        h.talk(1)
        recognizer?.emit?(.partial(committed: "I want to go and", openWord: ""))
        h.silence(1.0)
        await h.settle()
        XCTAssertEqual(recognizer?.finishCount, 0, "1.0 s is inside the 1.5 s wait")
        XCTAssertTrue(h.live === recognizer, "still the open utterance")
        // The user carries on: same utterance, same recognizer.
        h.talk(0.5)
        recognizer?.emit?(.partial(committed: "I want to go and see it.", openWord: ""))
        let made = h.transcribers.count
        h.silence(1.0)
        await h.settle()
        XCTAssertEqual(recognizer?.finishCount, 1, "the whole utterance went to one recognizer")
        XCTAssertEqual(h.transcribers.count, made + 1, "the next utterance gets a fresh one")
    }

    func testWithoutTextTheTurnEndsAtTheV1Window() async {
        let h = CallHarness()
        await h.startCall()
        let recognizer = h.live
        h.talk(1)
        h.silence(0.6)
        await h.settle()
        XCTAssertEqual(recognizer?.finishCount, 0, "0.6 s is inside the 0.7 s window")
        h.silence(0.2)
        await h.settle()
        XCTAssertEqual(recognizer?.finishCount, 1)
    }

    // MARK: Silero detector

    func testSileroHysteresisAndTheRaisedOnsetWhileSpeaking() {
        let detector = VoiceCallSileroDetector(source: FakeProbability([]), silenceSeconds: 0.5)
        XCTAssertEqual(detector.edges([0.2, 0.6], onsetScale: 1), [.speechStarted])
        // 0.4 is above the 0.35 release: still speech.
        XCTAssertEqual(detector.edges([0.4, 0.1], onsetScale: 1), [])
        // Two quiet 256 ms blocks pass 0.5 s.
        XCTAssertEqual(detector.edges([0.1], onsetScale: 1), [.speechEnded])
        XCTAssertEqual(detector.edges([0.7], onsetScale: 1.5), [], "0.7 is below the 0.75 onset while speaking")
        XCTAssertEqual(detector.edges([0.8], onsetScale: 1.5), [.speechStarted])
    }

    func testSileroFeedsWholeBlocksAndReportsEdgesFromTheModel() async {
        var detector: VoiceCallSpeechDetecting = VoiceCallSileroDetector(source: FakeProbability([0.9, 0.9, 0.0, 0.0]))
        var events: [VoiceCallSpeechEvent] = []
        for _ in 0..<12 {
            events += detector.process([Float](repeating: 0, count: 1_600), onsetScale: 1)
            try? await Task.sleep(nanoseconds: 5_000_000)
        }
        for _ in 0..<20 where events.count < 2 {
            try? await Task.sleep(nanoseconds: 5_000_000)
            events += detector.process([], onsetScale: 1)
        }
        XCTAssertEqual(events, [.speechStarted, .speechEnded])
    }

    func testABrokenSileroModelFallsBackToTheEnergyDetector() async {
        let source = FakeProbability([])
        source.fails = true
        let detector = VoiceCallSileroDetector(source: source)
        _ = detector.process([Float](repeating: 0, count: 4_096), onsetScale: 1)
        let fellBack = await eventually { detector.usesFallback }
        XCTAssertTrue(fellBack)
        let loud = (0..<16_000).map { $0 % 2 == 0 ? Float(0.2) : -0.2 }
        XCTAssertEqual(detector.process(loud, onsetScale: 1), [.speechStarted])
    }

    // MARK: Settings and voice choice

    func testVoiceSettingsDefaultsAndTolerantDecoding() throws {
        let fresh = try JSONDecoder().decode(MacAppSettings.self, from: Data("{}".utf8)).voiceCallVoice
        XCTAssertEqual(fresh, VoiceCallVoiceSettings())
        XCTAssertTrue(fresh.echoCancellation)
        XCTAssertEqual(fresh.engine, .system)
        XCTAssertFalse(fresh.persona)
        let odd = try JSONDecoder().decode(VoiceCallVoiceSettings.self, from: Data(
            #"{"engine": "laser", "breezeSpeaker": 42, "persona": "yes", "echoCancellation": false}"#.utf8))
        XCTAssertEqual(odd.engine, .system)
        XCTAssertEqual(odd.breezeSpeaker, 1)
        XCTAssertFalse(odd.persona)
        XCTAssertFalse(odd.echoCancellation)
        var settings = MacAppSettings()
        settings.voiceCallVoice.engine = .breeze
        settings.voiceCallVoice.persona = true
        let back = try JSONDecoder().decode(MacAppSettings.self, from: JSONEncoder().encode(settings))
        XCTAssertEqual(back.voiceCallVoice.engine, .breeze)
        XCTAssertTrue(back.voiceCallVoice.persona)
    }

    func testVoiceChoiceFitAndPresetVoice() {
        let gb: UInt64 = 1 << 30
        XCTAssertTrue(VoiceCallVoiceChoice.fits(voiceBytes: 2 * gb, chatBytes: 20 * gb, physicalMemory: 36 * gb))
        XCTAssertFalse(VoiceCallVoiceChoice.fits(voiceBytes: 4 * gb, chatBytes: 24 * gb, physicalMemory: 36 * gb))
        XCTAssertFalse(VoiceCallVoiceChoice.fits(voiceBytes: 0, chatBytes: 0, physicalMemory: 36 * gb), "an empty folder is not a voice")
        XCTAssertEqual(VoiceCallVoiceChoice.qwenVoice(saved: "Ryan", available: ["Vivian", "Ryan"]), "Ryan")
        XCTAssertEqual(VoiceCallVoiceChoice.qwenVoice(saved: "Gone", available: ["Vivian", "Ryan"]), "Vivian")
        XCTAssertNil(VoiceCallVoiceChoice.qwenVoice(saved: "", available: []))
    }
}
