import Foundation
import ZImage

/// Per-stage wall-clock accumulation over the pipeline progress events.
///
/// Buckets follow the pipeline's stage enum. "Encoding text" fires twice
/// (tokenizer plus text-encoder weight load during `loadModel`, then the real
/// prompt encode in `generateCore`); both land in `text_encode_s`. The three
/// weight-loading stages ("Loading model", "Loading transformer", "Loading
/// VAE") all land in `load_weights_s`.
struct StageBreakdown {
    private var currentStage: String?
    private var stageStartedAt = Date()
    private(set) var totals: [String: Double] = [:]

    static let bucketByStage = [
        "Loading model": "load_weights_s",
        "Loading transformer": "load_weights_s",
        "Loading VAE": "load_weights_s",
        "Encoding text": "text_encode_s",
        "Denoising": "denoise_s",
        "Decoding": "vae_decode_s",
        "Saving": "png_encode_s",
    ]

    mutating func observe(stage: String) {
        guard stage != currentStage else { return }
        if let previous = currentStage {
            let bucket = Self.bucketByStage[previous] ?? "other_s"
            totals[bucket, default: 0] += Date().timeIntervalSince(stageStartedAt)
        }
        currentStage = stage
        stageStartedAt = Date()
    }

    mutating func finish() {
        observe(stage: "\0done")
    }
}

/// Peak `phys_footprint` watermark, sampled on every progress event and at
/// completion. This is the resident-memory figure macOS reports for the
/// process and includes MLX wired buffers.
enum PeakMemory {
    static func currentFootprintBytes() -> UInt64? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPointer in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPointer, &count)
            }
        }
        guard result == KERN_SUCCESS else { return nil }
        return info.phys_footprint
    }

    /// The kernel-maintained lifetime peak of the physical footprint. A sampled
    /// value misses transients that rise and fall between samples (the VAE
    /// decode window allocates float32 activations and returns them to the OS
    /// before the next sample), so the frozen peak must come from here.
    static func lifetimePeakFootprintBytes() -> UInt64? {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPointer in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPointer, &count)
            }
        }
        guard result == KERN_SUCCESS, info.ledger_phys_footprint_peak > 0 else { return nil }
        return UInt64(info.ledger_phys_footprint_peak)
    }
}

/// What the progress callback accumulates. The callback is `@Sendable`, so a
/// lock guards the state it shares with `main`.
final class ProgressRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var breakdown = StageBreakdown()
    private var peakMemoryBytes: UInt64 = 0

    func observe(stage: String) {
        let footprint = PeakMemory.currentFootprintBytes()
        lock.withLock {
            breakdown.observe(stage: stage)
            peakMemoryBytes = max(peakMemoryBytes, footprint ?? 0)
        }
    }

    /// Closes the last stage and folds in the final and lifetime peaks.
    func finish() -> (totals: [String: Double], peakMemoryBytes: UInt64) {
        lock.withLock {
            breakdown.finish()
            let final = PeakMemory.currentFootprintBytes() ?? 0
            let lifetime = PeakMemory.lifetimePeakFootprintBytes() ?? 0
            peakMemoryBytes = max(peakMemoryBytes, final, lifetime)
            return (breakdown.totals, peakMemoryBytes)
        }
    }
}

@main
struct ZImageMLXBenchmark {
    static func main() async throws {
        var positional: [String] = []
        var steps = 9
        var guidance: Float = 0
        var prompt = "A tiny red cabin beside a frozen lake at blue hour, pine forest, stars, cinematic lighting, wide composition, no text."
        var seed: UInt64 = 42

        var iterator = CommandLine.arguments.makeIterator()
        _ = iterator.next()
        while let argument = iterator.next() {
            switch argument {
            case "--steps":
                guard let value = iterator.next(), let parsed = Int(value), parsed > 0 else {
                    fatalError("--steps requires a positive integer")
                }
                steps = parsed
            case "--guidance":
                guard let value = iterator.next(), let parsed = Float(value), parsed >= 0 else {
                    fatalError("--guidance requires a non-negative number")
                }
                guidance = parsed
            case "--prompt":
                guard let value = iterator.next(), !value.isEmpty else {
                    fatalError("--prompt requires non-empty text")
                }
                prompt = value
            case "--seed":
                guard let value = iterator.next(), let parsed = UInt64(value) else {
                    fatalError("--seed requires an unsigned integer")
                }
                seed = parsed
            default:
                positional.append(argument)
            }
        }

        guard positional.count == 1 || positional.count == 2 else {
            fatalError(
                "usage: ZImageMLXBenchmark <mlx-model-directory> [output.png] [--steps N] [--guidance F] [--prompt TEXT] [--seed N]")
        }

        let model = positional[0]
        let outputURL = positional.count == 2
            ? URL(fileURLWithPath: positional[1])
            : FileManager.default.temporaryDirectory.appendingPathComponent("zimage-mlx-benchmark.png")
        let pipeline = ZImagePipeline()
        let startedAt = Date()
        let recorder = ProgressRecorder()
        let request = ZImageGenerationRequest(
            prompt: prompt,
            width: 1024,
            height: 1024,
            steps: steps,
            guidanceScale: guidance,
            seed: seed,
            outputPath: outputURL,
            model: model,
            runtimeOptions: ZImageRuntimeOptions(residencyPolicy: .warm)
        )

        let png = try await pipeline.generateToMemory(request) { progress in
            let elapsed = Date().timeIntervalSince(startedAt)
            emit("PROGRESS elapsed_s=\(String(format: "%.2f", elapsed)) stage=\(progress.stage.rawValue) step=\(progress.stepIndex)/\(progress.totalSteps)")
            recorder.observe(stage: progress.stage.rawValue)
        }
        let (stageTotals, peakMemoryBytes) = recorder.finish()
        try png.write(to: outputURL)
        let elapsed = Date().timeIntervalSince(startedAt)
        emit(
            "RESULT elapsed_s=\(String(format: "%.2f", elapsed)) steps=\(steps) guidance=\(guidance) png_bytes=\(png.count) path=\(outputURL.path)"
        )
        let breakdownFields =
            stageTotals.sorted { $0.key < $1.key }
            .map { "\($0.key)=\(String(format: "%.2f", $0.value))" }
            + ["peak_phys_gb=\(String(format: "%.2f", Double(peakMemoryBytes) / 1_073_741_824.0))"]
        emit("BREAKDOWN " + breakdownFields.joined(separator: " "))
    }

    private static func emit(_ message: String) {
        FileHandle.standardOutput.write(Data((message + "\n").utf8))
    }
}
