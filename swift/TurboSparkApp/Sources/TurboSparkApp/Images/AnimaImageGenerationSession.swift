import Anima
import Foundation
import TurboSpark

/// Adapts the vendored Anima Turbo Swift + MLX pipeline to the app's image
/// stream. The retained source tree loads directly, and every module stays
/// resident between images: the whole 8-bit model is about 4 GB.
final class AnimaImageGenerationSession: ImageGenerationSession, @unchecked Sendable {
    private let pipeline = AnimaPipeline()
    private let modelSpec: String
    private let modelID: String
    private let revision: String
    private let quantization: String
    private let producer = ImageProducerSlot()

    init(model: ImageInstalledModel) throws {
        modelID = model.modelID
        revision = model.revision
        quantization = model.quantization
        guard let sourcePath = model.sourcePath,
              FileManager.default.fileExists(atPath: sourcePath) else {
            throw AnimaSessionError.missingRetainedSource(model.alias)
        }
        modelSpec = sourcePath
    }

    func cancel() {
        producer.cancel()
    }

    func waitUntilIdle() async {
        await producer.waitUntilIdle()
    }

    func unload() async {
        cancel()
        await producer.waitUntilIdle()
        pipeline.unloadModel()
    }

    // Backstop for any path that just drops the session: by deinit nothing
    // can be running on the pipeline, and `unloadModel` clears the MLX cache.
    deinit {
        pipeline.unloadModel()
    }

    func generate(
        _ options: ImageGenerateOptions
    ) -> AsyncThrowingStream<ImageGenerationEvent, Error> {
        AsyncThrowingStream { continuation in
            let pipeline = self.pipeline
            let modelSpec = self.modelSpec
            let modelID = self.modelID
            let revision = self.revision
            let quantization = self.quantization
            let token = UUID()
            let task = Task.detached(priority: .userInitiated) {
                do {
                    // Hold the native permit through producer completion, including
                    // cancellation drain, so served audio/text cannot overlap MLX.
                    var permit: NativeHeavyWorkPermit?
                    while permit == nil {
                        try Task.checkCancellation()
                        permit = try NativeHeavyWorkPermit.tryAcquire()
                        if permit == nil { try await Task.sleep(for: .milliseconds(50)) }
                    }
                    defer { permit?.release() }
                    // Without its kernels MLX exits the process instead of throwing.
                    try MLXKernelLibrary.requireForCurrentProcess()
                    let loras = try ImageLoRALibrary.standard(.anima).resolve(options.loras)
                    let request = AnimaGenerationRequest(
                        prompt: options.prompt,
                        width: Int(options.width),
                        height: Int(options.height),
                        steps: Int(options.steps),
                        seed: options.seed,
                        model: modelSpec,
                        loras: loras
                    )
                    let png = try await pipeline.generateToMemory(request) { progress in
                        continuation.yield(.stage(
                            name: Self.stageName(progress.stage),
                            completed: progress.stepIndex,
                            total: progress.totalSteps
                        ))
                    }
                    try Task.checkCancellation()
                    let steps = options.steps
                    let metadata = GeneratedImageMetadata(
                        prompt: options.prompt,
                        seed: options.seed,
                        width: options.width,
                        height: options.height,
                        batch: 1,
                        schedulerSteps: steps,
                        transformerForwards: steps,
                        guidanceScale: 1,
                        modelID: modelID,
                        modelRevision: revision,
                        componentRevisions: ["source": revision],
                        quantization: quantization,
                        scheduler: GeneratedImageSchedulerMetadata(
                            numTrainTimesteps: 1000,
                            shift: 3,
                            timesteps: [],
                            sigmas: [],
                            evaluationCount: steps,
                            guidancePolicy: "mlx-anima-turbo"
                        ),
                        noiseProvenance: "mlx-anima-seeded",
                        engineRevision: "Anima.swift"
                    )
                    continuation.yield(.finished(ImageGenerationResult(png: png, metadata: metadata)))
                    continuation.finish()
                } catch is CancellationError {
                    continuation.yield(.cancelled)
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
                self.producer.clear(token: token)
            }
            self.producer.store(task, token: token)
            continuation.onTermination = { [weak self] reason in
                if case .cancelled = reason { self?.cancel() }
            }
        }
    }

    private static func stageName(_ stage: AnimaGenerationProgress.Stage) -> String {
        switch stage {
        case .loadingModel: return "loading_model"
        case .loadingTextEncoder: return "loading_text_encoder"
        case .encodingText: return "text_encoder"
        case .loadingTransformer: return "loading_transformer"
        case .loadingVAE: return "loading_vae"
        case .denoising: return "transformer"
        case .decoding: return "vae_decoder"
        case .saving: return "png_encode"
        }
    }
}

enum AnimaSessionError: LocalizedError, Equatable {
    case missingRetainedSource(String)

    var errorDescription: String? {
        switch self {
        case .missingRetainedSource(let alias):
            return """
                The '\(alias)' install has no source weights and cannot run. \
                Delete and reinstall it from the model list.
                """
        }
    }
}
