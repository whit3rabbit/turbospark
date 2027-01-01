import Foundation
import MLX

/// One LoRA to draw with. Strength 0 is the same as leaving it out.
public struct LoRAInput: Sendable, Hashable {
  public static let strengthRange: ClosedRange<Float> = -4...4
  public static let maximumCount = 8

  public var url: URL
  public var strength: Float

  public init(url: URL, strength: Float = 1) {
    self.url = url
    self.strength = strength
  }

  /// Names the LoRAs behind an image, for its PNG. File names only: a full
  /// path would put the user's account name into a file they may share.
  public static func note(for loras: [LoRAInput]) -> String? {
    let used = loras.filter { $0.strength != 0 }
    guard !used.isEmpty else { return nil }
    return "LoRA: " + used
      .map { "\($0.url.deletingPathExtension().lastPathComponent) (\($0.strength))" }
      .joined(separator: ", ")
  }
}

public enum LoRAFileError: Error, Sendable, Equatable, LocalizedError {
  case unreadable(file: String, reason: String)
  /// Nothing in the file fits any of `models`.
  case wrongModel(file: String, models: [String], reason: String)
  /// Some of the file fits `model`, but not all of it.
  case misfit(file: String, model: String, reason: String)
  case unsupported(file: String, reason: String)
  case invalidStrength(Float)
  case tooMany(Int)

  public var errorDescription: String? {
    switch self {
    case .unreadable(let file, let reason):
      return "\(file) is not a usable LoRA file: \(reason)."
    case .wrongModel(let file, let models, let reason):
      let names = [models.dropLast().joined(separator: ", "), models.last ?? ""]
        .filter { !$0.isEmpty }.joined(separator: " or ")
      return "\(file) was made for another model, not \(names): \(reason)."
    case .misfit(let file, let model, let reason):
      return "\(file) was made for another model, not \(model): \(reason)."
    case .unsupported(let file, let reason):
      return "\(file) cannot be used: \(reason)."
    case .invalidStrength(let value):
      let range = LoRAInput.strengthRange
      return "LoRA strength \(value) is outside \(range.lowerBound) to \(range.upperBound)."
    case .tooMany(let count):
      return "\(count) LoRAs were given. At most \(LoRAInput.maximumCount) can be used at once."
    }
  }
}

/// What a LoRA file holds, read from its header alone. Needs no model, so a
/// file can be checked when it is imported.
public struct LoRASummary: Sendable, Equatable {
  public let layerCount: Int
  /// Smallest and largest rank in the file.
  public let ranks: ClosedRange<Int>
  /// The parts of the model it changes, as `LoRATable.Target.component`.
  public let components: Set<String>
  /// Free text that the training tool wrote. Show it, never act on it.
  public let metadata: [String: String]
}

/// Reads a LoRA from a safetensors file.
///
/// The file comes from a stranger, so nothing in it is trusted. The header is
/// checked here, in Swift, and the tensors are copied through the same open
/// file. MLX's own loader never sees the file, and a file replaced between
/// the check and the read cannot slip through.
public struct LoRAFile {
  static let maximumFileBytes = 2 << 30
  static let maximumHeaderBytes = 16 << 20
  static let maximumRank = 1024

  /// One changed layer: `up * (down * x) * scale`.
  public struct Layer {
    public let down: MLXArray
    public let up: MLXArray
    public let scale: Float

    public init(down: MLXArray, up: MLXArray, scale: Float) {
      self.down = down
      self.up = up
      self.scale = scale
    }
  }

  private struct Entry {
    let dtype: DType
    let shape: [Int]
    let range: Range<Int>
  }

  private struct Plan {
    /// More than one for a joined layer, in row order.
    let targets: [LoRATable.Target]
    let down: Entry
    let up: Entry
    let alpha: Entry?
    var rank: Int { down.shape[0] }
  }

  public let summary: LoRASummary
  private let name: String
  private let handle: FileHandle
  private let dataStart: Int
  private let plans: [Plan]
  /// `lora_alpha` from PEFT metadata, for files without alpha tensors.
  private let fileAlpha: Float?

  public init(url: URL, table: LoRATable) throws {
    let name = url.lastPathComponent
    self.name = name
    func unreadable(_ reason: String) -> LoRAFileError { .unreadable(file: name, reason: reason) }

    guard url.pathExtension.lowercased() == "safetensors" else {
      throw LoRAFileError.unsupported(file: name, reason: "only .safetensors files are accepted")
    }
    // Checked before opening: opening a pipe would wait for a writer.
    let resolved = url.resolvingSymlinksInPath()
    let values = try? resolved.resourceValues(forKeys: [.isRegularFileKey])
    guard values?.isRegularFile == true, let handle = try? FileHandle(forReadingFrom: resolved)
    else { throw unreadable("it cannot be opened") }
    self.handle = handle

    let size = Int(try handle.seekToEnd())
    guard size <= Self.maximumFileBytes else { throw unreadable("it is larger than 2 GiB") }
    try handle.seek(toOffset: 0)
    guard let prefix = try handle.read(upToCount: 8), prefix.count == 8 else {
      throw unreadable("it is too short")
    }
    let declared = prefix.reversed().reduce(UInt64(0)) { $0 << 8 | UInt64($1) }
    guard declared > 1, declared <= UInt64(Self.maximumHeaderBytes), Int(declared) <= size - 8
    else { throw unreadable("its header length is not valid") }
    let headerLength = Int(declared)
    guard let header = try handle.read(upToCount: headerLength), header.count == headerLength,
      let json = try? JSONSerialization.jsonObject(with: header) as? [String: Any]
    else { throw unreadable("its header is not valid") }
    dataStart = 8 + headerLength

    let metadata = json["__metadata__"] as? [String: String] ?? [:]
    var entries: [String: Entry] = [:]
    for (key, value) in json where key != "__metadata__" {
      guard let entry = Self.entry(value, dataBytes: size - dataStart) else {
        throw unreadable("the entry for \(Self.quoted(key)) is not valid")
      }
      entries[key] = entry
    }
    // Overlapping ranges are legal to read, but no real file has them.
    var end = 0
    for range in entries.values.map(\.range).sorted(by: { $0.lowerBound < $1.lowerBound }) {
      guard range.lowerBound >= end else { throw unreadable("its tensors overlap") }
      end = range.upperBound
    }

    fileAlpha = try Self.peftAlpha(metadata, file: name)
    plans = try Self.plan(entries, table: table, file: name)
    let ranks = plans.map(\.rank)
    summary = LoRASummary(
      layerCount: plans.count, ranks: ranks.min()!...ranks.max()!,
      components: Set(plans.flatMap { $0.targets.map(\.component) }), metadata: metadata)
  }

  private static func entry(_ value: Any, dataBytes: Int) -> Entry? {
    guard let fields = value as? [String: Any], let type = fields["dtype"] as? String,
      let dtype = [
        "F16": DType.float16, "BF16": .bfloat16, "F32": .float32,
      ][type],
      let shape = fields["shape"] as? [Int], shape.count <= 2, shape.allSatisfy({ $0 > 0 }),
      let offsets = fields["data_offsets"] as? [Int], offsets.count == 2,
      offsets[0] >= 0, offsets[0] <= offsets[1], offsets[1] <= dataBytes
    else { return nil }
    var bytes = dtype.size
    for side in shape {
      let (product, overflow) = bytes.multipliedReportingOverflow(by: side)
      guard !overflow else { return nil }
      bytes = product
    }
    guard bytes == offsets[1] - offsets[0] else { return nil }
    return Entry(dtype: dtype, shape: shape, range: offsets[0]..<offsets[1])
  }

  /// Pairs the tensors up and matches them with layers. Every tensor must
  /// have a home: a LoRA applied in part is neither the model nor the LoRA.
  private static func plan(
    _ entries: [String: Entry], table: LoRATable, file: String
  ) throws -> [Plan] {
    var layers: [String: [LoRATable.Part: Entry]] = [:]
    var unknown: [String] = []
    var textEncoder = 0
    for (key, entry) in entries {
      switch LoRATable.parse(key) {
      case .layer(let layer, let part):
        guard layers[layer, default: [:]].updateValue(entry, forKey: part) == nil else {
          throw LoRAFileError.unreadable(
            file: file, reason: "\(quoted(key)) is there twice under different names")
        }
      case .unsupported(let method):
        throw LoRAFileError.unsupported(
          file: file, reason: "it uses \(method), and only standard LoRA is supported")
      case .textEncoder: textEncoder += 1
      case .unknown: unknown.append(key)
      }
    }
    let homeless = layers.keys.filter { table.byName[$0] == nil }
    let matched = layers.count - homeless.count
    guard matched > 0 else {
      let sample = entries.keys.min().map { ", such as \(quoted($0))" } ?? ""
      throw LoRAFileError.wrongModel(
        file: file, models: [table.model], reason: "none of its \(entries.count) tensors fit\(sample)")
    }
    if textEncoder > 0 {
      throw LoRAFileError.unsupported(
        file: file, reason: "\(textEncoder) of its tensors change the text encoder")
    }
    guard homeless.isEmpty, unknown.isEmpty else {
      let names = (homeless + unknown).sorted()
      let sample = names.prefix(3).map(quoted).joined(separator: ", ")
      throw LoRAFileError.misfit(
        file: file, model: table.model,
        reason: "\(table.model) has no place for \(names.count) of its parts, such as \(sample)")
    }

    // A joined layer and one of its own parts would both change the same
    // weights, and nothing in the file says which one is meant.
    var owners: [LoRATable.Target: String] = [:]
    return try layers.sorted { $0.key < $1.key }.map { layer, parts in
      let targets = table.byName[layer]!
      for target in targets {
        if let other = owners.updateValue(layer, forKey: target) {
          throw LoRAFileError.unsupported(
            file: file, reason: "\(quoted(other)) and \(quoted(layer)) change the same layer")
        }
      }
      guard let down = parts[.down], let up = parts[.up] else {
        throw LoRAFileError.unreadable(
          file: file, reason: "layer \(quoted(layer)) is incomplete")
      }
      guard down.shape.count == 2, up.shape.count == 2, down.shape[0] == up.shape[1],
        down.shape[0] <= maximumRank, parts[.alpha].map({ $0.shape.reduce(1, *) == 1 }) ?? true
      else {
        throw LoRAFileError.unreadable(
          file: file, reason: "layer \(quoted(layer)) has the shapes \(down.shape) and \(up.shape)")
      }
      let inputs = targets[0].inputs
      let outputs = targets.reduce(0) { $0 + $1.outputs }
      guard down.shape[1] == inputs, up.shape[0] == outputs else {
        throw LoRAFileError.misfit(
          file: file, model: table.model,
          reason: "layer \(quoted(layer)) is \(up.shape[0]) x \(down.shape[1]), not "
            + "\(outputs) x \(inputs)")
      }
      return Plan(targets: targets, down: down, up: up, alpha: parts[.alpha])
    }
  }

  /// PEFT and diffusers store one alpha for the file as JSON metadata.
  private static func peftAlpha(_ metadata: [String: String], file: String) throws -> Float? {
    guard let text = metadata["lora_adapter_metadata"] else { return nil }
    guard let config = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any]
    else { throw LoRAFileError.unreadable(file: file, reason: "its adapter settings are not valid") }
    var alphas: Set<Float> = []
    for (key, value) in config {
      switch key.split(separator: ".").last {
      case "lora_alpha":
        guard let alpha = value as? Double else { break }
        alphas.insert(Float(alpha))
      case "use_rslora" where value as? Bool == true,
        "alpha_pattern" where (value as? [String: Any])?.isEmpty == false:
        throw LoRAFileError.unsupported(file: file, reason: "it scales its layers by \(key)")
      default: break
      }
    }
    guard alphas.count <= 1 else {
      throw LoRAFileError.unsupported(file: file, reason: "it has more than one alpha")
    }
    return alphas.first
  }

  /// Key text from the file, kept short and on one line for messages.
  private static func quoted(_ key: String) -> String {
    let clean = key.unicodeScalars.prefix(80).map { $0.isASCII && $0.value >= 32 ? $0 : "?" }
    return "\"" + String(String.UnicodeScalarView(clean)) + "\""
  }

  /// The tensors. Alpha follows the usual rule: the change is scaled by
  /// alpha / rank, and a file without alpha means alpha = rank.
  public func load() throws -> [LoRATable.Target: Layer] {
    var layers: [LoRATable.Target: Layer] = [:]
    for plan in plans {
      try Task.checkCancellation()
      let down = try read(plan.down)
      let up = try read(plan.up)
      let alpha = try plan.alpha.map { try read($0).asType(.float32).item(Float.self) }
        ?? fileAlpha ?? Float(plan.rank)
      guard alpha.isFinite,
        logicalAnd(isFinite(down).all(), isFinite(up).all()).item(Bool.self)
      else {
        throw LoRAFileError.unreadable(file: name, reason: "it holds values that are not numbers")
      }
      var row = 0
      for target in plan.targets {
        let rows = plan.targets.count == 1 ? up : up[row..<(row + target.outputs)]
        layers[target] = Layer(down: down, up: rows, scale: alpha / Float(plan.rank))
        row += target.outputs
      }
    }
    return layers
  }

  private func read(_ entry: Entry) throws -> MLXArray {
    try handle.seek(toOffset: UInt64(dataStart + entry.range.lowerBound))
    guard let data = try handle.read(upToCount: entry.range.count), data.count == entry.range.count
    else { throw LoRAFileError.unreadable(file: name, reason: "it ends too early") }
    return MLXArray(data, entry.shape, dtype: entry.dtype)
  }
}

extension LoRASummary {
  /// Checks a file without loading its tensors.
  public static func read(_ url: URL, table: LoRATable) throws -> LoRASummary {
    try LoRAFile(url: url, table: table).summary
  }
}

extension LoRATable {
  /// The place in `tables` of the model a file was made for. No two of our
  /// models share their layer names and sizes, so the first fit is the only one.
  public static func index(for url: URL, in tables: [LoRATable]) throws -> Int {
    var reason = ""
    var closest: Error?
    for (index, table) in tables.enumerated() {
      do {
        _ = try LoRAFile(url: url, table: table)
        return index
      } catch LoRAFileError.wrongModel(_, _, let why) {
        reason = why
      } catch {
        closest = closest ?? error
      }
    }
    // A file that fits one model in part is best explained by that model.
    throw closest ?? LoRAFileError.wrongModel(
      file: url.lastPathComponent, models: tables.map(\.model), reason: reason)
  }
}
