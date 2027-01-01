import Foundation
import ImageLoRAEngine
import Logging
import MLX
import MLXNN
import MLXRandom

public struct AnimaGenerationRequest: Sendable {
  public var prompt: String
  public var width: Int
  public var height: Int
  public var steps: Int
  public var seed: UInt64
  public var sampler: AnimaSampler
  public var model: String
  public var loras: [AnimaLoRA]

  public init(
    prompt: String,
    width: Int = AnimaModelMetadata.recommendedWidth,
    height: Int = AnimaModelMetadata.recommendedHeight,
    steps: Int = AnimaModelMetadata.recommendedInferenceSteps,
    seed: UInt64,
    sampler: AnimaSampler = .erSDE,
    model: String,
    loras: [AnimaLoRA] = []
  ) {
    self.prompt = prompt
    self.width = width
    self.height = height
    self.steps = steps
    self.seed = seed
    self.sampler = sampler
    self.model = model
    self.loras = loras
  }
}

public struct AnimaGenerationProgress: Sendable {
  /// Raw values match the other image pipelines so benchmark and app
  /// mappings stay family-neutral.
  public enum Stage: String, Sendable {
    case loadingModel = "Loading model"
    case loadingTextEncoder = "Loading text encoder"
    case loadingTransformer = "Loading transformer"
    case loadingVAE = "Loading VAE"
    case encodingText = "Encoding text"
    case denoising = "Denoising"
    case decoding = "Decoding"
    case saving = "Saving"
  }

  public let stage: Stage
  public let stepIndex: Int
  public let totalSteps: Int
}

/// Anima Turbo text-to-image. Every module stays resident between jobs: the
/// whole Q8 model is about 4 GB, so staging would only add reload time.
public final class AnimaPipeline: @unchecked Sendable {
  public typealias ProgressHandler = (AnimaGenerationProgress) -> Void
  typealias Step = @Sendable ([MLXArray]) -> [MLXArray]

  struct Model {
    let tokenizers: AnimaTokenizers
    let textEncoder: AnimaTextEncoder
    let adapter: AnimaTextAdapter
    let transformer: AnimaTransformer
    let vae: AnimaVAEDecoder
    let loras = LoRAStack(table: .anima)
    /// Compiled, so it keeps the modules it traced first.
    var step: Step
  }

  private let logger: Logger
  private(set) var model: Model?
  private var loadedPath: String?

  public init(logger: Logger = Logger(label: "anima.pipeline")) {
    self.logger = logger
  }

  public var isLoaded: Bool { model != nil }

  public func unloadModel() {
    model = nil
    loadedPath = nil
    Memory.clearCache()
  }

  @discardableResult
  func loadModel(_ path: String, progress: ProgressHandler? = nil) throws -> Model {
    if let model, loadedPath == path { return model }
    unloadModel()
    let root = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
    func report(_ stage: AnimaGenerationProgress.Stage) throws {
      try Task.checkCancellation()
      progress?(AnimaGenerationProgress(stage: stage, stepIndex: 0, totalSteps: 1))
    }
    func component(_ name: String) throws -> URL {
      let url = root.appending(path: name, directoryHint: .isDirectory)
      guard FileManager.default.fileExists(atPath: url.path) else {
        throw AnimaPipelineError.invalidModelPath("\(root.path) has no \(name)/")
      }
      return url
    }

    try report(.loadingModel)
    let directories = try ["text_encoder", "transformer", "vae"].map(component)
    for name in ["tokenizer", "tokenizer_2"] { _ = try component(name) }
    let tokenizers = try AnimaTokenizers(snapshot: root)

    try report(.loadingTextEncoder)
    let textEncoder = AnimaTextEncoder()
    try AnimaWeights.apply(
      AnimaWeights.load(directories[0], rename: AnimaWeights.textEncoderName),
      to: textEncoder, name: "text_encoder")

    try report(.loadingTransformer)
    var adapterWeights: [String: MLXArray] = [:]
    var blockWeights: [String: MLXArray] = [:]
    let prefix = AnimaWeights.adapterPrefix
    for (key, value) in try AnimaWeights.load(
      directories[1], rename: AnimaWeights.transformerName)
    {
      if key.hasPrefix(prefix) {
        adapterWeights[String(key.dropFirst(prefix.count))] = value
      } else {
        blockWeights[key] = value
      }
    }
    let adapter = AnimaTextAdapter()
    try AnimaWeights.apply(adapterWeights, to: adapter, name: "llm_adapter")
    let transformer = AnimaTransformer()
    try AnimaWeights.apply(blockWeights, to: transformer, name: "transformer")

    try report(.loadingVAE)
    let vae = AnimaVAEDecoder()
    try AnimaWeights.apply(
      AnimaWeights.load(directories[2], rename: AnimaWeights.vaeName)
        .mapValues(AnimaWeights.lastTemporalTap),
      to: vae, name: "vae")

    // Read the files now, so load time is not billed to the first image.
    eval(textEncoder, adapter, transformer, vae)
    let loaded = Model(
      tokenizers: tokenizers, textEncoder: textEncoder, adapter: adapter,
      transformer: transformer, vae: vae, step: Self.compiledStep(transformer))
    model = loaded
    loadedPath = path
    Memory.clearCache()
    logger.debug("Loaded Anima from \(root.path)")
    return loaded
  }

  static func compiledStep(_ transformer: AnimaTransformer) -> Step {
    compile { arrays in
      [
        transformer(
          latents: arrays[0], sigma: arrays[1], context: arrays[2], cos: arrays[3],
          sin: arrays[4]
        ).asType(.float32)
      ]
    }
  }

  /// Puts `loras` on the loaded model, in place of the ones it has.
  @discardableResult
  func applyLoRAs(_ loras: [AnimaLoRA]) throws -> Model {
    guard var current = model else { throw AnimaPipelineError.modelNotLoaded }
    if try current.loras.apply(
      loras, to: ["transformer": current.transformer, "adapter": current.adapter])
    {
      current.step = Self.compiledStep(current.transformer)
      model = current
    }
    return current
  }

  /// PNG data for one image.
  public func generateToMemory(
    _ request: AnimaGenerationRequest, progressHandler: ProgressHandler? = nil
  ) async throws -> Data {
    try Self.validate(request)
    let sigmas = try AnimaSchedule.sigmas(steps: request.steps)
    try loadModel(request.model, progress: progressHandler)
    let model = try applyLoRAs(request.loras)
    func report(_ stage: AnimaGenerationProgress.Stage, _ step: Int) {
      progressHandler?(
        AnimaGenerationProgress(stage: stage, stepIndex: step, totalSteps: request.steps))
    }

    try Task.checkCancellation()
    report(.encodingText, 0)
    let context = try Self.encode(request.prompt, model: model)
    eval(context)

    try Task.checkCancellation()
    report(.denoising, 0)
    let noise = Self.noise(seed: request.seed, width: request.width, height: request.height)
    let latents = try Self.denoise(
      noise, context: context, sigmas: sigmas, sampler: request.sampler, seed: request.seed,
      model: model
    ) {
      report(.denoising, $0)
    }
    Memory.clearCache()

    try Task.checkCancellation()
    report(.decoding, request.steps)
    let pixels = clip(model.vae.decode(latents).asType(.float32) * 0.5 + 0.5, min: 0, max: 1)
    eval(pixels)
    Memory.clearCache()

    try Task.checkCancellation()
    report(.saving, request.steps)
    return try AnimaImageIO.pngData(from: pixels, note: AnimaLoRA.note(for: request.loras))
  }

  static func validate(_ request: AnimaGenerationRequest) throws {
    try LoRAStack.validate(request.loras)
    let multiple = AnimaModelMetadata.dimensionMultiple
    guard request.width > 0, request.height > 0,
      request.width % multiple == 0, request.height % multiple == 0
    else {
      throw AnimaPipelineError.invalidDimensions(
        "\(request.width)x\(request.height): each side must be a multiple of \(multiple)")
    }
    let (pixels, overflow) = request.width.multipliedReportingOverflow(by: request.height)
    guard !overflow, pixels <= AnimaModelMetadata.maximumPixels else {
      throw AnimaPipelineError.invalidDimensions(
        "\(request.width)x\(request.height) is larger than 1536x1536")
    }
  }

  /// The text path runs once per prompt and in float32: in bfloat16 the
  /// first steps drift about twice as far. The context comes back in the
  /// transformer's own dtype.
  static func encode(_ prompt: String, model: Model) throws -> MLXArray {
    let tokens = try model.tokenizers.encode(
      prompt, maxTokens: AnimaModelMetadata.promptMaxTokens)
    return context(tokens, model: model)
  }

  static func context(_ tokens: AnimaPromptTokens, model: Model) -> MLXArray {
    let states = model.textEncoder(MLXArray(tokens.qwen, [1, tokens.qwen.count]))
    return model.adapter.context(
      source: states, t5Ids: MLXArray(tokens.t5, [1, tokens.t5.count]),
      weights: tokens.t5Weights.map { MLXArray($0) }
    ).asType(model.transformer.timeNorm.weight.dtype)
  }

  static func noise(seed: UInt64, width: Int, height: Int) -> MLXArray {
    let factor = AnimaModelMetadata.vaeScaleFactor
    return MLXRandom.normal(
      [1, AnimaModelMetadata.latentChannels, height / factor, width / factor],
      dtype: .float32, key: MLXRandom.key(seed))
  }

  /// Sampling runs in float32. `sigma` is both the noise level and the
  /// model's timestep.
  static func denoise(
    _ noise: MLXArray, context: MLXArray, sigmas: [Float], sampler: AnimaSampler, seed: UInt64,
    model: Model, onStep: (Int) -> Void = { _ in }
  ) throws -> MLXArray {
    let patch = AnimaModelMetadata.patchSize
    let rope = AnimaRoPETable(gridHeight: noise.dim(2) / patch, gridWidth: noise.dim(3) / patch)
    var solver = sampler == .erSDE ? AnimaERSDE(sigmas: sigmas, seed: seed) : nil
    let levels = solver?.sigmas ?? sigmas
    var latents = noise
    for index in 0..<(levels.count - 1) {
      try Task.checkCancellation()
      let velocity = model.step(
        [latents, MLXArray([levels[index]]), context, rope.cos, rope.sin])[0]
      if solver != nil {
        latents = solver!.advance(
          index, latents: latents, denoised: latents - levels[index] * velocity)
      } else {
        latents = latents + (levels[index + 1] - levels[index]) * velocity
      }
      eval(latents)
      onStep(index + 1)
    }
    return latents
  }
}
