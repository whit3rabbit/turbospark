import Foundation
import MLX
import MLXNN

/// A layer with LoRAs beside it. The base layer stays as it is, so taking the
/// LoRAs away restores the exact model. Merging them into 8-bit weights would
/// round away part of the change and could not be undone.
public final class LoRASideLinear: Linear {
  public let base: Linear
  // The underscore keeps these out of `parameters()`. Z-Image takes the dtype
  // it runs in from the first parameter it finds, and a LoRA's may differ.
  private let _down: MLXArray
  private let _up: MLXArray
  private let _scales: MLXArray

  /// Several LoRAs on one layer run as one of their summed rank.
  public init(base: Linear, layers: [(LoRAFile.Layer, strength: Float)]) {
    self.base = base
    _down = concatenated(layers.map { $0.0.down }, axis: 0).T
    _up = concatenated(layers.map { $0.0.up }, axis: 1).T
    _scales = concatenated(
      layers.map { layer, strength in
        MLXArray.full([layer.down.dim(0)], values: MLXArray(layer.scale * strength))
      })
    super.init(weight: base.weight, bias: base.bias)
  }

  public override func callAsFunction(_ x: MLXArray) -> MLXArray {
    let out = base(x)
    let hidden = matmul(x, _down.asType(x.dtype)) * _scales.asType(x.dtype)
    return out + matmul(hidden, _up.asType(x.dtype)).asType(out.dtype)
  }

  var tensors: [MLXArray] { [_down, _up, _scales] }
}

extension Linear {
  /// The layer itself, for code that asks what kind it is.
  public var withoutLoRAs: Linear { (self as? LoRASideLinear)?.base ?? self }
}

/// The LoRAs on one loaded model. Make a new one when the model is loaded
/// again: this one remembers the layers it replaced.
public final class LoRAStack {
  private struct FileID: Hashable {
    let path: String
    let size: Int
    let modified: Date
  }

  private let table: LoRATable
  public private(set) var active: [LoRAInput] = []
  private var activeIDs: [FileID] = []
  private var files: [FileID: [LoRATable.Target: LoRAFile.Layer]] = [:]
  private var replaced: [LoRATable.Target: Linear] = [:]

  public init(table: LoRATable) { self.table = table }

  public static func validate(_ loras: [LoRAInput]) throws {
    guard loras.count <= LoRAInput.maximumCount else { throw LoRAFileError.tooMany(loras.count) }
    for lora in loras where !LoRAInput.strengthRange.contains(lora.strength) {
      throw LoRAFileError.invalidStrength(lora.strength)
    }
  }

  /// Also reads each header, for a pipeline that has slow work to do before
  /// it can call `apply`.
  public static func validate(_ loras: [LoRAInput], table: LoRATable) throws {
    try validate(loras)
    for lora in loras where lora.strength != 0 {
      _ = try LoRAFile(url: lora.url, table: table)
    }
  }

  /// Makes `loras` the ones in use. Returns true if the modules changed: a
  /// compiled step has then traced the old ones and must be compiled again.
  /// Every file is read before the first layer changes, so a bad file leaves
  /// the model as it was.
  @discardableResult
  public func apply(_ loras: [LoRAInput], to components: [String: Module]) throws -> Bool {
    try Self.validate(loras)
    let wanted = loras.filter { $0.strength != 0 }
    let ids = try wanted.map { try Self.identify($0.url) }
    guard wanted != active || ids != activeIDs else { return false }

    var loaded: [FileID: [LoRATable.Target: LoRAFile.Layer]] = [:]
    for (lora, id) in zip(wanted, ids) where loaded[id] == nil {
      loaded[id] = try files[id] ?? LoRAFile(url: lora.url, table: table).load()
    }
    var changes: [LoRATable.Target: [(LoRAFile.Layer, strength: Float)]] = [:]
    for (lora, id) in zip(wanted, ids) {
      for (target, layer) in loaded[id]! {
        changes[target, default: []].append((layer, lora.strength))
      }
    }

    let modules = components.mapValues {
      Dictionary($0.namedModules(), uniquingKeysWith: { first, _ in first })
    }
    var swaps: [(LoRATable.Target, Linear)] = []
    var bases: [LoRATable.Target: Linear] = [:]
    var tensors: [MLXArray] = []
    for (target, layers) in changes {
      guard let base = replaced[target] ?? modules[target.component]?[target.path] as? Linear else {
        throw LoRAFileError.misfit(
          file: wanted[0].url.lastPathComponent, model: table.model,
          reason: "the installed model has no layer \(target.path)")
      }
      let layer = LoRASideLinear(base: base, layers: layers)
      bases[target] = base
      tensors += layer.tensors
      swaps.append((target, layer))
    }
    for (target, base) in replaced where changes[target] == nil { swaps.append((target, base)) }
    for (target, layer) in swaps {
      Self.replace(target.path, in: modules[target.component]!, with: layer)
    }
    eval(tensors)
    replaced = bases
    files = loaded
    active = wanted
    activeIDs = ids
    return true
  }

  /// Puts `layer` at `path`. `ModuleChildren.unflattened` cannot build this
  /// update: it takes a numbered name such as `adaLN_modulation.1` for a list,
  /// and MLX drops the members of a list or group that an update leaves out.
  private static func replace(_ path: String, in modules: [String: Module], with layer: Linear) {
    var head = path.split(separator: ".").map(String.init)
    var tail: [String] = []
    while let last = head.popLast() {
      tail.insert(last, at: 0)
      guard let parent = modules[head.joined(separator: ".")] else { continue }
      var children = parent.children()
      if tail.count == 1 {
        children = ModuleChildren(values: [tail[0]: .value(layer)])
      } else if tail.count == 2, case .array(var items)? = children[tail[0]],
        let index = Int(tail[1])
      {
        items[index] = .value(layer)
        children = ModuleChildren(values: [tail[0]: .array(items)])
      } else if tail.count == 2, case .dictionary(var items)? = children[tail[0]] {
        items[tail[1]] = .value(layer)
        children = ModuleChildren(values: [tail[0]: .dictionary(items)])
      } else {
        break
      }
      parent.update(modules: children)
      return
    }
    preconditionFailure("no layer at \(path)")
  }

  /// A file that was replaced under the same name is read again.
  private static func identify(_ url: URL) throws -> FileID {
    let resolved = url.resolvingSymlinksInPath()
    guard
      let values = try? resolved.resourceValues(forKeys: [
        .fileSizeKey, .contentModificationDateKey,
      ]), let size = values.fileSize, let modified = values.contentModificationDate
    else {
      throw LoRAFileError.unreadable(file: url.lastPathComponent, reason: "it cannot be opened")
    }
    return FileID(path: resolved.path, size: size, modified: modified)
  }
}
