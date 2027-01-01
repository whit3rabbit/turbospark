import Foundation
import MLX
import MLXNN

/// A layer with LoRAs beside it. The base layer stays as it is, so taking the
/// LoRAs away restores the exact model. Merging them into 8-bit weights would
/// round away part of the change and could not be undone.
final class AnimaLoRALinear: Linear {
  let base: Linear
  private let down: MLXArray
  private let up: MLXArray
  private let scales: MLXArray

  /// Several LoRAs on one layer run as one of their summed rank.
  init(base: Linear, layers: [(AnimaLoRAFile.Layer, strength: Float)]) {
    self.base = base
    down = concatenated(layers.map { $0.0.down }, axis: 0).T
    up = concatenated(layers.map { $0.0.up }, axis: 1).T
    scales = concatenated(
      layers.map { layer, strength in
        MLXArray.full([layer.down.dim(0)], values: MLXArray(layer.scale * strength))
      })
    super.init(weight: base.weight, bias: base.bias)
  }

  override func callAsFunction(_ x: MLXArray) -> MLXArray {
    let out = base(x)
    let hidden = matmul(x, down.asType(x.dtype)) * scales.asType(x.dtype)
    return out + matmul(hidden, up.asType(x.dtype)).asType(out.dtype)
  }

  var tensors: [MLXArray] { [down, up, scales] }
}

/// The LoRAs on a loaded model.
final class AnimaLoRAStack {
  private struct FileID: Hashable {
    let path: String
    let size: Int
    let modified: Date
  }

  private(set) var active: [AnimaLoRA] = []
  private var activeIDs: [FileID] = []
  private var files: [FileID: [AnimaLoRATargets.Target: AnimaLoRAFile.Layer]] = [:]
  private var replaced: [AnimaLoRATargets.Target: Linear] = [:]

  static func validate(_ loras: [AnimaLoRA]) throws {
    guard loras.count <= AnimaLoRA.maximumCount else { throw AnimaLoRAError.tooMany(loras.count) }
    for lora in loras where !AnimaLoRA.strengthRange.contains(lora.strength) {
      throw AnimaLoRAError.invalidStrength(lora.strength)
    }
  }

  /// Makes `loras` the ones in use. Returns true if the modules changed: the
  /// compiled step has then traced the old ones and must be compiled again.
  /// Every file is read before the first layer changes, so a bad file leaves
  /// the model as it was.
  func apply(
    _ loras: [AnimaLoRA], transformer: AnimaTransformer, adapter: AnimaTextAdapter
  ) throws -> Bool {
    try Self.validate(loras)
    let wanted = loras.filter { $0.strength != 0 }
    let ids = try wanted.map { try Self.identify($0.url) }
    guard wanted != active || ids != activeIDs else { return false }

    var loaded: [FileID: [AnimaLoRATargets.Target: AnimaLoRAFile.Layer]] = [:]
    for (lora, id) in zip(wanted, ids) where loaded[id] == nil {
      loaded[id] = try files[id] ?? AnimaLoRAFile(url: lora.url).load()
    }
    var changes: [AnimaLoRATargets.Target: [(AnimaLoRAFile.Layer, strength: Float)]] = [:]
    for (lora, id) in zip(wanted, ids) {
      for (target, layer) in loaded[id]! {
        changes[target, default: []].append((layer, lora.strength))
      }
    }

    let modules: [AnimaLoRATargets.Component: Module] = [
      .transformer: transformer, .adapter: adapter,
    ]
    let originals = replaced
    var updates: [AnimaLoRATargets.Component: [(String, Module)]] = [:]
    for (target, base) in originals { updates[target.component, default: []].append((target.path, base)) }
    replaced = [:]
    for (component, list) in updates {
      modules[component]!.update(modules: ModuleChildren.unflattened(list))
    }

    updates = [:]
    var tensors: [MLXArray] = []
    for (component, module) in modules {
      let wantedPaths = changes.filter { $0.key.component == component }
      guard !wantedPaths.isEmpty else { continue }
      let linears = Dictionary(
        uniqueKeysWithValues: module.leafModules().flattened().compactMap { path, leaf in
          (leaf as? Linear).map { (path, $0) }
        })
      for (target, layers) in wantedPaths {
        let base = linears[target.path]!
        let layer = AnimaLoRALinear(base: base, layers: layers)
        replaced[target] = base
        tensors += layer.tensors
        updates[component, default: []].append((target.path, layer))
      }
    }
    for (component, list) in updates {
      modules[component]!.update(modules: ModuleChildren.unflattened(list))
    }
    eval(tensors)
    files = loaded
    active = wanted
    activeIDs = ids
    return true
  }

  /// A file that was replaced under the same name is read again.
  private static func identify(_ url: URL) throws -> FileID {
    let resolved = url.resolvingSymlinksInPath()
    guard
      let values = try? resolved.resourceValues(forKeys: [
        .fileSizeKey, .contentModificationDateKey,
      ]), let size = values.fileSize, let modified = values.contentModificationDate
    else {
      throw AnimaLoRAError.unreadable(file: url.lastPathComponent, reason: "it cannot be opened")
    }
    return FileID(path: resolved.path, size: size, modified: modified)
  }
}
