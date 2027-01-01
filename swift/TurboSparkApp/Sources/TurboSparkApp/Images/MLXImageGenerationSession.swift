import Foundation
import TurboSpark
import ZImage

protocol ImageGenerationSession: AnyObject, Sendable {
    func cancel()
    func generate(_ options: ImageGenerateOptions) -> AsyncThrowingStream<ImageGenerationEvent, Error>
    /// Returns once the detached producer behind the last `generate` has
    /// actually stopped. Cancelling a stream finishes the CONSUMER at once,
    /// but the producer keeps running until its next cancellation point
    /// (model load, text encode and VAE decode have none), so the job permit
    /// must not be released before this returns.
    func waitUntilIdle() async
    /// Cancels, waits for the producer to stop, then releases the pipeline's
    /// weights AND the allocator cache behind them. Dropping the session
    /// alone deallocates the weight buffers into the MLX buffer cache, where
    /// they stay resident (10 to 20 GB at `.warm` residency) until some later
    /// cache clear, so the memory is not returned to the system.
    func unload() async
}

extension ImageGenerationSession {
    func waitUntilIdle() async {}
    func unload() async { cancel() }
}

/// The session's one running producer, with an identity check on clear.
/// A previous run's late `clear` must not null the NEXT run's task (that
/// would make it uncancellable), and `waitUntilIdle` must see the newest.
final class ImageProducerSlot: @unchecked Sendable {
    private let lock = NSLock()
    private var task: Task<Void, Never>?
    private var token: UUID?

    func store(_ task: Task<Void, Never>, token: UUID) {
        lock.withLock {
            self.task = task
            self.token = token
        }
    }

    /// Clears only if `token` still owns the slot.
    func clear(token: UUID) {
        lock.withLock {
            if self.token == token {
                task = nil
                self.token = nil
            }
        }
    }

    func cancel() {
        let current = lock.withLock { task }
        current?.cancel()
    }

    func waitUntilIdle() async {
        // A producer that finishes clears its own slot, so loop until the
        // slot is empty or holds a task that has already completed.
        while true {
            let current = lock.withLock { task }
            guard let current else { return }
            await current.value
            let same = lock.withLock {
                let match = task == current
                if match {
                    task = nil
                    token = nil
                }
                return match
            }
            if same { return }
        }
    }
}

/// Adapts the upstream Swift + MLX Z-Image pipeline to the app's image stream.
/// The retained source tree lets MLX load the original safetensors directly.
final class MLXImageGenerationSession: ImageGenerationSession, @unchecked Sendable {
    private let pipeline = ZImagePipeline()
    private let modelSpec: String
    private let sourcePath: String?
    private let modelID: String
    private let revision: String
    private let quantization: String
    private let producer = ImageProducerSlot()

    init(model: ImageInstalledModel) {
        modelID = model.modelID
        revision = model.revision
        quantization = model.quantization
        if let sourcePath = model.sourcePath,
           FileManager.default.fileExists(atPath: sourcePath) {
            self.sourcePath = sourcePath
            modelSpec = sourcePath
        } else {
            self.sourcePath = nil
            // Existing packed installs predate source retention. The upstream
            // resolver can fetch their exact catalog revision into the Hub cache.
            modelSpec = "\(model.modelID):\(model.revision)"
        }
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
            let fallbackModelSpec = self.modelSpec
            let modelID = self.modelID
            let revision = self.revision
            let quantization = self.quantization
            let sourcePath = self.sourcePath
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
                    let modelSpec = try sourcePath.map {
                        try ZImageSourceSnapshot.prepare(
                            sourcePath: $0,
                            modelID: modelID,
                            revision: revision
                        )
                    } ?? fallbackModelSpec
                    let loras = try ImageLoRALibrary.standard(.zImage).resolve(options.loras)
                    let request = ZImageGenerationRequest(
                        prompt: options.prompt,
                        width: Int(options.width),
                        height: Int(options.height),
                        steps: Int(options.steps),
                        guidanceScale: 0,
                        seed: options.seed,
                        model: modelSpec,
                        loras: loras,
                        runtimeOptions: ZImageRuntimeOptions(residencyPolicy: .warm)
                    )
                    let png = try await pipeline.generateToMemory(request) { progress in
                        let stage: String
                        switch progress.stage {
                        case .downloadingModel: stage = "downloading_model"
                        case .loadingModel: stage = "loading_model"
                        case .loadingTokenizer: stage = "loading_tokenizer"
                        case .loadingTextEncoder: stage = "loading_text_encoder"
                        case .loadingTransformer: stage = "loading_transformer"
                        case .loadingVAE: stage = "loading_vae"
                        case .encodingText, .loadingLoRA: stage = "text_encoder"
                        case .denoising: stage = "transformer"
                        case .decoding: stage = "vae_decoder"
                        case .saving: stage = "png_encode"
                        }
                        continuation.yield(.stage(
                            name: stage,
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
                        guidanceScale: 0,
                        modelID: modelID,
                        modelRevision: revision,
                        componentRevisions: ["source": revision],
                        quantization: quantization,
                        scheduler: GeneratedImageSchedulerMetadata(
                            numTrainTimesteps: 0,
                            shift: 0,
                            timesteps: [],
                            sigmas: [],
                            evaluationCount: steps,
                            guidancePolicy: "mlx-z-image-turbo"
                        ),
                        noiseProvenance: "mlx-z-image-seeded",
                        engineRevision: "Z-Image.swift"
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
}
