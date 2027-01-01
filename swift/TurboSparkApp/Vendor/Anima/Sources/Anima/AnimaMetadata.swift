import Foundation

/// Family constants for the Anima Turbo MLX pipeline.
public enum AnimaModelMetadata {
  public static let recommendedWidth = 1024
  public static let recommendedHeight = 1024
  /// Turbo is distilled for 8 to 12 steps at guidance 1.
  public static let recommendedInferenceSteps = 8
  public static let latentChannels = 16
  public static let vaeScaleFactor = 8
  public static let patchSize = 2
  /// VAE factor 8 times patch size 2.
  public static let dimensionMultiple = 16
  /// The model card's supported area, 512x512 to 1536x1536.
  public static let minimumPixels = 512 * 512
  public static let maximumPixels = 1536 * 1536
  /// The transformer always attends to at least this many text tokens. The
  /// zero padding takes a share of every softmax, so it is conditioning.
  public static let contextLength = 512
  public static let promptMaxTokens = contextLength
}

/// Errors surfaced by the Anima pipeline.
public enum AnimaPipelineError: Error, Sendable, LocalizedError {
  case invalidDimensions(String)
  case invalidSteps(Int)
  case invalidPromptWeight(String)
  case invalidModelPath(String)
  case weightsMissing(String)
  case tokenizer(String)
  case imageEncoding(String)
  case modelNotLoaded

  public var errorDescription: String? {
    switch self {
    case .invalidDimensions(let reason):
      return "Invalid image dimensions: \(reason)"
    case .invalidSteps(let steps):
      return "Invalid step count \(steps): 1 to 1000 denoising steps are supported."
    case .invalidPromptWeight(let text):
      return "The prompt weight in (\(text)) is not a finite number."
    case .invalidModelPath(let path):
      return "Invalid Anima model path: \(path)"
    case .weightsMissing(let reason):
      return "Anima weights are incomplete: \(reason)"
    case .tokenizer(let reason):
      return "The Anima tokenizer could not be loaded: \(reason)"
    case .imageEncoding(let reason):
      return "The image could not be encoded: \(reason)"
    case .modelNotLoaded:
      return "The Anima model is not loaded."
    }
  }
}
