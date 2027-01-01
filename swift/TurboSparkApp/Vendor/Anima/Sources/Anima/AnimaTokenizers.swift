import Foundation
import Hub
import Tokenizers

/// Token ids for one prompt. The prompt goes in twice: Qwen3 ids for the
/// text encoder, and T5 ids for the adapter that turns the encoder states
/// into the transformer's context.
struct AnimaPromptTokens: Equatable {
  var qwen: [Int32]
  var t5: [Int32]
  /// One weight per T5 token, or nil when the prompt has no weights.
  var t5Weights: [Float]?
}

final class AnimaTokenizers {
  /// The reference reads an empty prompt as this one token (<|endoftext|>).
  static let qwenPadToken: Int32 = 151_643
  static let t5EndToken: Int32 = 1

  private let qwen: Tokenizer
  private let t5: Tokenizer

  init(snapshot: URL) throws {
    qwen = try Self.load(snapshot.appending(path: "tokenizer", directoryHint: .isDirectory))
    t5 = try Self.load(snapshot.appending(path: "tokenizer_2", directoryHint: .isDirectory))
  }

  func encode(_ prompt: String, maxTokens: Int) throws -> AnimaPromptTokens {
    let parts = try AnimaPromptPart.parse(prompt)
    let plain = AnimaPromptPart.isPlain(parts)
    var qwenIds: [Int32] = []
    var t5Ids: [Int32] = []
    var weights: [Float] = []
    // Weighted parts are tokenized on their own and joined, as ComfyUI does.
    for part in parts {
      qwenIds += qwen.encode(text: part.text, addSpecialTokens: false).map(Int32.init)
      let ids = t5.encode(text: part.text, addSpecialTokens: false).map(Int32.init)
      t5Ids += ids
      weights += [Float](repeating: part.weight, count: ids.count)
    }
    if qwenIds.isEmpty { qwenIds = [Self.qwenPadToken] }
    return AnimaPromptTokens(
      qwen: Array(qwenIds.prefix(maxTokens)),
      t5: Array(t5Ids.prefix(maxTokens - 1)) + [Self.t5EndToken],
      t5Weights: plain ? nil : Array(weights.prefix(maxTokens - 1)) + [1])
  }

  private static func load(_ directory: URL) throws -> Tokenizer {
    do {
      let config = try decode(directory.appending(path: "tokenizer_config.json"))
      let data = try decode(directory.appending(path: "tokenizer.json"))
      return try AutoTokenizer.from(tokenizerConfig: config, tokenizerData: data)
    } catch {
      throw AnimaPipelineError.tokenizer("\(directory.lastPathComponent): \(error)")
    }
  }

  private static func decode(_ url: URL) throws -> Config {
    try JSONDecoder().decode(Config.self, from: Data(contentsOf: url))
  }
}
