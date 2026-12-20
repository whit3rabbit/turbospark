import AVFoundation
import Foundation

/// The call's microphone and speaker on ONE `AVAudioEngine`.
///
/// macOS voice processing cancels echo only for audio that leaves through
/// the same engine, so the reply must play here, not through a separate
/// synthesizer or player. `AudioCapture` (the Record page) is left alone:
/// its input-only engine and persistence path are not the call's.
///
/// It only CHECKS microphone access and throws; the prompt belongs to
/// `RecordingPermissions`. It writes no audio to disk.
@MainActor
final class VoiceCallAudioEngine: VoiceCallAudioSource, VoiceCallAudioOutput {
    private var engine: AVAudioEngine?
    private var player: AVAudioPlayerNode?
    private var configurationObserver: NSObjectProtocol?
    private let wantsEchoCancellation: @MainActor () -> Bool
    /// The device to open, resolved at each start; nil is the system default.
    private let microphoneID: @MainActor () -> UInt32?
    private(set) var echoCancelled = false
    /// Why echo cancellation is off although it was asked for, once per start.
    private(set) var echoCancellationNote: String?

    /// Playback runs at one rate; other rates are converted per chunk.
    static let playbackRate: Double = 24_000
    private let playbackFormat = AVAudioFormat(
        commonFormat: .pcmFormatFloat32, sampleRate: VoiceCallAudioEngine.playbackRate, channels: 1, interleaved: false)!

    init(echoCancellation: @escaping @MainActor () -> Bool,
         microphoneID: @escaping @MainActor () -> UInt32? = { nil }) {
        self.wantsEchoCancellation = echoCancellation
        self.microphoneID = microphoneID
    }

    func start(onSamples: @escaping @Sendable ([Float]) -> Void,
               onFailure: @escaping @Sendable (String) -> Void) async throws {
        await stop()
        guard AudioCapture.microphoneAccessAllowed() else { throw AudioCapture.CaptureError.permission }
        let engine = AVAudioEngine()
        let input = engine.inputNode
        let device = microphoneID()
        echoCancellationNote = nil
        var cancelling = false
        if wantsEchoCancellation() {
            // Voice processing follows the system default devices. Forcing
            // another input under it is not something this path has
            // verified, so a chosen microphone runs without it and says so.
            if device == nil {
                cancelling = (try? input.setVoiceProcessingEnabled(true)) != nil
            }
            if !cancelling {
                echoCancellationNote = AppStrings.localized(
                    "Echo cancellation is off for this microphone. Use headphones to avoid the reply interrupting itself.")
            }
        }
        if var device {
            guard let unit = input.audioUnit,
                  AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0,
                                       &device, UInt32(MemoryLayout<UInt32>.size)) == noErr
            else { throw AudioCapture.CaptureError.unavailable }
        }
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0, format.commonFormat == .pcmFormatFloat32 else {
            throw AudioCapture.CaptureError.invalidFormat
        }
        let tap = InputTap(onSamples: onSamples)
        // Voice processing can report several channels; the processed
        // signal is channel 0, so only that one is read.
        input.installTap(onBus: 0, bufferSize: 2_048, format: format) { buffer, _ in tap.receive(buffer) }

        let player = AVAudioPlayerNode()
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: playbackFormat)
        engine.prepare()
        do {
            try engine.start()
        } catch {
            input.removeTap(onBus: 0)
            throw AudioCapture.CaptureError.unavailable
        }
        player.play()
        configurationObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: .main
        ) { _ in
            onFailure(AppStrings.localized("The microphone stopped or changed, so the call ended."))
        }
        self.engine = engine
        self.player = player
        echoCancelled = cancelling
    }

    func stop() async {
        if let configurationObserver { NotificationCenter.default.removeObserver(configurationObserver) }
        configurationObserver = nil
        player?.stop()
        if let engine {
            engine.inputNode.removeTap(onBus: 0)
            engine.stop()
            if echoCancelled { try? engine.inputNode.setVoiceProcessingEnabled(false) }
        }
        engine = nil
        player = nil
        echoCancelled = false
    }

    // MARK: Output

    func schedule(_ samples: [Float], sampleRate: Double, played: @escaping @MainActor () -> Void) {
        guard let player, let engine, engine.isRunning,
              let buffer = Self.buffer(samples, sampleRate: sampleRate, to: playbackFormat)
        else {
            // Nothing can play (the microphone was released): report it as
            // played so the speaker's queue still drains.
            played()
            return
        }
        player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { _ in
            Task { @MainActor in played() }
        }
    }

    func stopPlayback() {
        guard let player else { return }
        // Stopping fires the completion of every buffer still queued; the
        // speaker ignores those by generation.
        player.stop()
        if engine?.isRunning == true { player.play() }
    }

    /// Mono samples at `sampleRate` as a buffer in `format` (mono Float32).
    static func buffer(_ samples: [Float], sampleRate: Double, to format: AVAudioFormat) -> AVAudioPCMBuffer? {
        guard !samples.isEmpty, sampleRate > 0,
              let source = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: 1, interleaved: false),
              let filled = AVAudioPCMBuffer(pcmFormat: source, frameCapacity: AVAudioFrameCount(samples.count))
        else { return nil }
        // `convert` calls its block synchronously, so the buffer never
        // leaves this thread.
        nonisolated(unsafe) let input = filled
        input.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { input.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count) }
        if sampleRate == format.sampleRate { return input }
        guard let converter = AVAudioConverter(from: source, to: format) else { return nil }
        let capacity = AVAudioFrameCount((Double(samples.count) * format.sampleRate / sampleRate).rounded(.up)) + 32
        guard let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else { return nil }
        var consumed = false
        var error: NSError?
        converter.convert(to: output, error: &error) { _, status in
            if consumed { status.pointee = .endOfStream; return nil }
            consumed = true
            status.pointee = .haveData
            return input
        }
        return error == nil && output.frameLength > 0 ? output : nil
    }

    /// Converts the input tap's buffers to 16 kHz mono. Tap callbacks are
    /// serial, so the converter's filter state needs no lock.
    private final class InputTap: @unchecked Sendable {
        private var converter = AudioLiveConverter()
        private let onSamples: @Sendable ([Float]) -> Void

        init(onSamples: @escaping @Sendable ([Float]) -> Void) { self.onSamples = onSamples }

        func receive(_ buffer: AVAudioPCMBuffer) {
            guard let data = buffer.floatChannelData, buffer.frameLength > 0 else { return }
            let channel0 = Array(UnsafeBufferPointer(start: data[0], count: Int(buffer.frameLength)))
            let block = converter.mono16k(channel0, sampleRate: buffer.format.sampleRate, channels: 1)
            if !block.isEmpty { onSamples(block) }
        }
    }
}
