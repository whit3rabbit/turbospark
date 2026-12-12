import AVFoundation
import Foundation
import TurboSpark

/// OC-08: the production recognizer and model status for the call. The
/// microphone and speaker are `VoiceCallAudioEngine` and
/// `VoiceCallPlaybackSpeaker`. Tests use fakes for all of them.

// MARK: Recognizer

/// One utterance's recognizer: the existing `AudioLiveTranscriber` over the
/// call's 16 kHz blocks. A fresh one per turn, closed by `finish()` before
/// any generation starts.
@MainActor
final class VoiceCallLiveTranscriber: VoiceCallTranscribing {
    private let feed = AudioLiveFeed(limitSeconds: 60)
    private let transcriber: AudioLiveTranscriber
    private var offset = 0.0

    /// - Parameter open: opens the streaming model. A throw is reported as
    ///   `.stopped`, which ends the call with the reason shown.
    init(open: @escaping @Sendable () throws -> AudioLiveStreaming,
         onEvent: @escaping @MainActor (VoiceCallTranscriberEvent) -> Void) {
        let committed = CommittedText()
        transcriber = AudioLiveTranscriber(feed: feed, open: open) { event in
            switch event {
            case .ready: Task { @MainActor in onEvent(.ready) }
            case .stopped(let reason): Task { @MainActor in onEvent(.stopped(reason)) }
            case .update(let update):
                let text = committed.append(update.appendedText)
                let open = update.openWord ?? ""
                Task { @MainActor in onEvent(.partial(committed: text, openWord: open)) }
            // A call opens no voice cleaner, so cleaning never stops here.
            case .preparing, .cleaningStopped: break
            }
        }
        transcriber.start()
    }

    func feed(_ samples: [Float]) {
        guard !samples.isEmpty else { return }
        feed.offer(samples, sampleRate: 16_000, channels: 1, offset: offset, source: "microphone")
        offset += Double(samples.count) / 16_000
    }

    func finish() async -> String {
        await transcriber.finishAndClose().text
    }

    func cancel() {
        transcriber.stopAndDrain()
    }

    /// The utterance's committed text, built from the recognizer's updates
    /// on whatever thread it reports from.
    private final class CommittedText: @unchecked Sendable {
        private let lock = NSLock()
        private var text = ""
        func append(_ piece: String) -> String { lock.withLock { text += piece; return text } }
    }
}

// MARK: Model status

/// Whether the call's recognizer can run, as a pure function of the facts so
/// the wording and the Download offer are testable.
enum VoiceCallSpeechModel {
    static func status(profileListed: Bool, canRun: Bool, unavailableReason: String?,
                       installed: Bool, english: Bool) -> VoiceCallSpeechModelStatus {
        guard profileListed else {
            return .unavailable(
                reason: AppStrings.localized("Streaming live text needs the live text model, which this catalog does not list."),
                canDownload: false)
        }
        guard canRun else {
            return .unavailable(
                reason: unavailableReason ?? AppStrings.localized("The live text model cannot run on this Mac."),
                canDownload: false)
        }
        // The streaming model writes fluent wrong English for other speech.
        guard english else {
            return .unavailable(reason: AppStrings.localized("Voice calls transcribe English only."), canDownload: false)
        }
        guard installed else {
            return .unavailable(
                reason: AppStrings.localized("Voice calls need the live text model. Download it to continue."),
                canDownload: true)
        }
        return .ready
    }
}
