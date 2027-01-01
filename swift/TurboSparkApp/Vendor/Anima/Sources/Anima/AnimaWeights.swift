import Foundation
import MLX
import MLXNN

/// Loads an mflux Anima snapshot. Names are mapped onto the module trees and
/// both directions are strict: a module parameter without a tensor would run
/// on random values and return noise, and a tensor nothing consumed means the
/// checkpoint is not the one this port was checked against.
enum AnimaWeights {
  static let quantizationGroupSize = 64
  static let adapterPrefix = "llm_adapter."
  private static let supportedBits: Set<Int> = [2, 3, 4, 5, 6, 8]

  // MARK: - Names

  /// The checkpoint indexes `Sequential` children by number. The module trees
  /// name them, because MLX reads numeric path parts as array positions.
  static func transformerName(_ name: String) -> String {
    let renames = [
      ("x_embedder.proj.1.", "x_embedder."),
      ("t_embedder.1.", "t_embedder."),
    ]
    for (from, to) in renames where name.hasPrefix(from) {
      return to + name.dropFirst(from.count)
    }
    if name.hasPrefix(adapterPrefix) {
      return name.replacingOccurrences(of: ".mlp.0.", with: ".mlp.fc1.")
        .replacingOccurrences(of: ".mlp.2.", with: ".mlp.fc2.")
    }
    guard name.contains("adaln_modulation") else { return name }
    return name.replacingOccurrences(of: ".1.weight", with: ".down.weight")
      .replacingOccurrences(of: ".2.weight", with: ".up.weight")
  }

  static func textEncoderName(_ name: String) -> String? {
    name == "rotary_emb.inv_freq" ? nil : name
  }

  /// nil for the encoder half and for the temporal upsampling convolutions,
  /// which one frame never runs.
  static func vaeName(_ name: String) -> String? {
    if name.hasPrefix("encoder.") || name.hasPrefix("quant_conv.") { return nil }
    if name.contains(".time_conv.") { return nil }
    var result = name.replacingOccurrences(of: ".conv3d.", with: ".")
    if result.hasPrefix("decoder.") { result.removeFirst("decoder.".count) }
    if result.hasPrefix("up_block") {
      result = "up_blocks." + result.dropFirst("up_block".count)
    }
    return result.replacingOccurrences(of: ".upsamplers.0.resample_conv.", with: ".upsampler.")
  }

  /// `[out, time, h, w, in]` to the `[out, h, w, in]` tap that sees the one
  /// real frame behind the causal zero padding.
  static func lastTemporalTap(_ kernel: MLXArray) -> MLXArray {
    kernel.ndim == 5 ? kernel[0..., kernel.dim(1) - 1] : kernel
  }

  // MARK: - Loading

  static func load(
    _ directory: URL, rename: (String) -> String?
  ) throws -> [String: MLXArray] {
    let files: [URL]
    do {
      files = try FileManager.default
        .contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        .filter { $0.pathExtension == "safetensors" }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
    } catch {
      throw AnimaPipelineError.weightsMissing("\(directory.lastPathComponent)/ is not readable")
    }
    guard !files.isEmpty else {
      throw AnimaPipelineError.weightsMissing("no safetensors in \(directory.lastPathComponent)/")
    }
    var weights: [String: MLXArray] = [:]
    for file in files {
      for (name, tensor) in try MLX.loadArrays(url: file) {
        if let renamed = rename(name) { weights[renamed] = tensor }
      }
    }
    return weights
  }

  /// Bit width of one affine layer from its shapes: the packed weight is
  /// `in * bits / 32` wide and the scales `in / groupSize`.
  static func inferBits(packedWidth: Int, scalesWidth: Int) -> Int? {
    guard packedWidth > 0, scalesWidth > 0 else { return nil }
    let (bits, remainder) = (32 * packedWidth)
      .quotientAndRemainder(dividingBy: quantizationGroupSize * scalesWidth)
    return remainder == 0 && supportedBits.contains(bits) ? bits : nil
  }

  static func apply(_ weights: [String: MLXArray], to model: Module, name: String) throws {
    var unreadable: [String] = []
    quantize(model: model) { path, _ in
      guard let scales = weights["\(path).scales"] else { return nil }
      guard let packed = weights["\(path).weight"],
        let bits = inferBits(packedWidth: packed.dim(-1), scalesWidth: scales.dim(-1))
      else {
        unreadable.append(path)
        return nil
      }
      return (quantizationGroupSize, bits, .affine)
    }
    guard unreadable.isEmpty else {
      throw AnimaPipelineError.weightsMissing(
        "\(name): unreadable affine layout: \(summary(unreadable))")
    }
    let expected = Set(model.parameters().flattened().map(\.0))
    let missing = expected.subtracting(weights.keys)
    guard missing.isEmpty else {
      throw AnimaPipelineError.weightsMissing("\(name): no tensor for \(summary(missing))")
    }
    let unused = Set(weights.keys).subtracting(expected)
    guard unused.isEmpty else {
      throw AnimaPipelineError.weightsMissing("\(name): unexpected tensors \(summary(unused))")
    }
    do {
      try model.update(
        parameters: ModuleParameters.unflattened(weights.map { ($0.key, $0.value) }),
        verify: [.shapeMismatch])
    } catch {
      throw AnimaPipelineError.weightsMissing("\(name): \(error)")
    }
  }

  private static func summary(_ names: some Collection<String>) -> String {
    let sorted = names.sorted()
    let more = sorted.count > 4 ? " and \(sorted.count - 4) more" : ""
    return sorted.prefix(4).joined(separator: ", ") + more
  }
}
