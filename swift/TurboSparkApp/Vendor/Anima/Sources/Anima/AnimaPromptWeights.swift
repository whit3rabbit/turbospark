import Foundation

/// ComfyUI prompt weighting as Anima's text path reads it: `(tag)` is weight
/// 1.1, `(tag:1.3)` is 1.3, nesting multiplies, `\(` and `\)` are literal.
///
/// This is not optional syntax sugar: tag prompts such as `miku \(vocaloid\)`
/// rely on the escapes, and an unparsed backslash reaches the tokenizer.
struct AnimaPromptPart: Equatable {
  var text: String
  var weight: Float

  private static let escapedClose = "\u{0}\u{1}"
  private static let escapedOpen = "\u{0}\u{2}"

  static func parse(_ prompt: String) throws -> [AnimaPromptPart] {
    let escaped = prompt
      .replacingOccurrences(of: "\\)", with: escapedClose)
      .replacingOccurrences(of: "\\(", with: escapedOpen)
    return try weights(escaped, current: 1).map {
      AnimaPromptPart(
        text: $0.text
          .replacingOccurrences(of: escapedClose, with: ")")
          .replacingOccurrences(of: escapedOpen, with: "("),
        weight: Float($0.weight))
    }
  }

  /// One unweighted part (or none) is tokenized whole.
  static func isPlain(_ parts: [AnimaPromptPart]) -> Bool {
    parts.count <= 1 && parts.allSatisfy { $0.weight == 1 }
  }

  private static func weights(
    _ text: String, current: Double
  ) throws -> [(text: String, weight: Double)] {
    var output: [(text: String, weight: Double)] = []
    for part in groups(text) {
      guard part.count >= 2, part.hasPrefix("("), part.hasSuffix(")") else {
        output.append((part, current))
        continue
      }
      var inner = String(part.dropFirst().dropLast())
      let original = inner
      var weight = current * 1.1
      // An explicit weight replaces the inherited one, as ComfyUI does.
      if let colon = inner.lastIndex(of: ":"), colon > inner.startIndex,
        let explicit = Double(
          inner[inner.index(after: colon)...].trimmingCharacters(in: .whitespaces))
      {
        weight = explicit
        inner = String(inner[..<colon])
      }
      guard weight.isFinite, abs(weight) <= Double(Float.greatestFiniteMagnitude) else {
        throw AnimaPipelineError.invalidPromptWeight(original)
      }
      output += try weights(inner, current: weight)
    }
    return output
  }

  /// Splits at top-level parentheses, keeping them on their group.
  private static func groups(_ text: String) -> [String] {
    var result: [String] = []
    var current = ""
    var depth = 0
    for character in text {
      if character == "(" {
        if depth == 0 {
          if !current.isEmpty { result.append(current) }
          current = "("
        } else {
          current.append(character)
        }
        depth += 1
      } else if character == ")" {
        depth -= 1
        current.append(character)
        if depth == 0 {
          result.append(current)
          current = ""
        }
      } else {
        current.append(character)
      }
    }
    if !current.isEmpty { result.append(current) }
    return result
  }
}
