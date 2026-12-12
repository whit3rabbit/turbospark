import FluidAudio
import Foundation

// The call's streaming Silero source. It lives here, behind the FluidAudio
// boundary (FluidAudioIsolationTests), and the detector that uses it stays
// in `Audio/VoiceCallSileroDetector.swift` with no FluidAudio import.

/// Silero VAD 6.2.1 through FluidAudio's streaming entry point, on the CPU,
/// from a verified install only (never `ModelHub`, never a download).
final class FluidAudioSileroProbability: VoiceCallSpeechProbability, @unchecked Sendable {
    /// 256 ms at 16 kHz, the block the streaming model takes.
    static let chunkSamples = VadManager.chunkSize
    private let manager: VadManager
    /// Touched only by the detector's serial consumer.
    private var state: VadStreamState

    init(installRoot: URL) throws {
        let model = try FluidAudioModelLoader.load(FluidAudioSignatures.SileroVad.model, in: installRoot, units: .cpuOnly)
        manager = VadManager(config: VadConfig(computeUnits: .cpuOnly), vadModel: model)
        state = VadStreamState.initial()
    }

    func probability(_ chunk: [Float]) async throws -> Float {
        let result = try await manager.processStreamingChunk(chunk, state: state)
        state = result.state
        return result.probability
    }
}
