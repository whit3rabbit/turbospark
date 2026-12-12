import AVFoundation
import Foundation

/// A block of synthesized mono audio.
struct VoiceCallAudioChunk: Sendable, Equatable {
    var samples: [Float]
    var sampleRate: Double
}

/// One voice the call can read a sentence with. A model voice yields chunks
/// as it decodes, so playback starts before the sentence is finished.
protocol VoiceCallSentenceSynth: AnyObject, Sendable {
    /// Synthesizes one sentence. Cancelling the consuming task must stop the
    /// work behind the stream.
    func stream(_ sentence: String) -> AsyncThrowingStream<VoiceCallAudioChunk, Error>
}

/// Reads replies through the call's own audio output, sentence by sentence.
///
/// One sentence is synthesized at a time, in order, and its chunks are
/// scheduled as they arrive. `stop()` bumps a generation counter so late
/// chunks and late `played` callbacks from a cut reply are ignored, and it
/// never fires `onIdle` (a deliberate stop is not the queue draining).
@MainActor
final class VoiceCallPlaybackSpeaker: VoiceCallSpeaking {
    var onIdle: (@MainActor () -> Void)?
    /// A user-facing note when a voice failed and the speaker fell back.
    var onNotice: (@MainActor (String) -> Void)?

    private(set) var synth: VoiceCallSentenceSynth
    private let output: VoiceCallAudioOutput
    /// The voice a failing model voice falls back to, for the rest of the call.
    private let fallback: VoiceCallSentenceSynth?
    /// Resolves the call's voice when a call starts. nil keeps `synth`.
    private let prepare: (@MainActor () async -> (VoiceCallSentenceSynth, String?))?
    private let release: (@MainActor () -> Void)?

    private var queue: [String] = []
    private var worker: Task<Void, Never>?
    private var pendingChunks = 0
    private var generation = 0

    init(synth: VoiceCallSentenceSynth, output: VoiceCallAudioOutput,
         fallback: VoiceCallSentenceSynth? = nil,
         prepare: (@MainActor () async -> (VoiceCallSentenceSynth, String?))? = nil,
         release: (@MainActor () -> Void)? = nil) {
        self.synth = synth
        self.output = output
        self.fallback = fallback
        self.prepare = prepare
        self.release = release
    }

    var isSpeaking: Bool { worker != nil || !queue.isEmpty || pendingChunks > 0 }

    func speak(_ sentence: String) {
        queue.append(sentence)
        startNext()
    }

    func stop() {
        generation += 1
        queue.removeAll()
        worker?.cancel()
        worker = nil
        pendingChunks = 0
        output.stopPlayback()
    }

    func prepareForCall() async -> String? {
        guard let prepare else { return nil }
        let (resolved, note) = await prepare()
        synth = resolved
        return note
    }

    func endCall() {
        stop()
        release?()
        if let fallback { synth = fallback }
    }

    private func startNext() {
        guard worker == nil, !queue.isEmpty else { return }
        let mine = generation
        let sentence = queue.removeFirst()
        let voice = synth
        worker = Task { [weak self] in
            var failed = false
            do {
                for try await chunk in voice.stream(sentence) {
                    guard let self, self.generation == mine else { return }
                    self.play(chunk, generation: mine)
                }
            } catch is CancellationError {
                return
            } catch {
                failed = true
            }
            guard let self, self.generation == mine else { return }
            self.worker = nil
            if failed { self.voiceFailed(sentence, voice: voice) }
            self.startNext()
            self.checkIdle()
        }
    }

    /// A model voice threw: the rest of the call uses the fallback, starting
    /// with the sentence that failed. With no fallback the sentence is lost.
    private func voiceFailed(_ sentence: String, voice: VoiceCallSentenceSynth) {
        guard let fallback, voice !== fallback else { return }
        synth = fallback
        queue.insert(sentence, at: 0)
        onNotice?(AppStrings.localized("The call voice stopped working. Replies use the system voice."))
    }

    private func play(_ chunk: VoiceCallAudioChunk, generation mine: Int) {
        guard !chunk.samples.isEmpty else { return }
        pendingChunks += 1
        output.schedule(chunk.samples, sampleRate: chunk.sampleRate) { [weak self] in
            guard let self, self.generation == mine else { return }
            self.pendingChunks -= 1
            self.checkIdle()
        }
    }

    private func checkIdle() {
        guard worker == nil, queue.isEmpty, pendingChunks == 0 else { return }
        onIdle?()
    }
}

// MARK: System voice

/// The system voice rendered to buffers instead of the default output, so it
/// plays through the call's engine (and its echo cancellation) like a model
/// voice. On-device: a system voice makes no network request.
final class SystemSentenceSynth: VoiceCallSentenceSynth, @unchecked Sendable {
    func stream(_ sentence: String) -> AsyncThrowingStream<VoiceCallAudioChunk, Error> {
        AsyncThrowingStream { continuation in
            // One synthesizer per sentence: `write` keeps no queue we could
            // cancel per sentence, and a fresh one cannot leak a late buffer
            // of the previous sentence into this stream.
            nonisolated(unsafe) let synthesizer = AVSpeechSynthesizer()
            let utterance = AVSpeechUtterance(string: sentence)
            if let voice = AVSpeechSynthesisVoice(language: AVSpeechSynthesisVoice.currentLanguageCode()) {
                utterance.voice = voice
            }
            utterance.rate = AVSpeechUtteranceDefaultSpeechRate
            synthesizer.write(utterance) { buffer in
                guard let pcm = buffer as? AVAudioPCMBuffer else { return }
                // The synthesizer marks the end with an empty buffer.
                guard pcm.frameLength > 0 else { continuation.finish(); return }
                continuation.yield(VoiceCallAudioChunk(samples: Self.mono(pcm), sampleRate: pcm.format.sampleRate))
            }
            continuation.onTermination = { _ in
                synthesizer.stopSpeaking(at: .immediate)
            }
        }
    }

    /// Channel 0 as Float, from either of the formats the system voices write.
    static func mono(_ pcm: AVAudioPCMBuffer) -> [Float] {
        let frames = Int(pcm.frameLength)
        if let data = pcm.floatChannelData {
            return Array(UnsafeBufferPointer(start: data[0], count: frames))
        }
        if let data = pcm.int16ChannelData {
            return UnsafeBufferPointer(start: data[0], count: frames).map { Float($0) / Float(Int16.max) }
        }
        return []
    }
}
