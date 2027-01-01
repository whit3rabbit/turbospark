import Foundation

/// The layers a LoRA can change, and how the tools that train LoRAs name them.
///
/// The table is written out, not read from a loaded model, so a file can be
/// checked when it is imported. `AnimaLoRATests` compares it with the modules.
enum AnimaLoRATargets {
  enum Component: Sendable { case transformer, adapter }

  struct Target: Hashable, Sendable {
    let component: Component
    /// Module path inside its component.
    let path: String
    let inputs: Int
    let outputs: Int
  }

  /// Keyed by the checkpoint's layer name with every dot turned into an
  /// underscore. That is how sd-scripts writes names, and it is unambiguous
  /// here, so dotted and flat names share one table.
  static let byName: [String: Target] = {
    var table: [String: Target] = [:]
    func add(
      _ component: Component, _ name: String, _ path: String, _ inputs: Int, _ outputs: Int
    ) {
      let prefix = component == .adapter ? AnimaWeights.adapterPrefix : ""
      let previous = table.updateValue(
        Target(component: component, path: path, inputs: inputs, outputs: outputs),
        forKey: flat(prefix + name))
      precondition(previous == nil, "two layers share the name \(name)")
    }
    func modulation(_ name: String, chunks: Int) {
      add(.transformer, "\(name).1", "\(name).down", 2048, 256)
      add(.transformer, "\(name).2", "\(name).up", 256, chunks * 2048)
    }

    add(.transformer, "x_embedder.proj.1", "x_embedder", 68, 2048)
    add(.transformer, "t_embedder.1.linear_1", "t_embedder.linear_1", 2048, 2048)
    add(.transformer, "t_embedder.1.linear_2", "t_embedder.linear_2", 2048, 6144)
    modulation("final_layer.adaln_modulation", chunks: 2)
    add(.transformer, "final_layer.linear", "final_layer.linear", 2048, 64)
    for index in 0..<28 {
      let block = "blocks.\(index)"
      for (attention, context) in [("self_attn", 2048), ("cross_attn", 1024)] {
        for (layer, inputs) in [
          ("q_proj", 2048), ("k_proj", context), ("v_proj", context), ("output_proj", 2048),
        ] {
          let name = "\(block).\(attention).\(layer)"
          add(.transformer, name, name, inputs, 2048)
        }
      }
      add(.transformer, "\(block).mlp.layer1", "\(block).mlp.layer1", 2048, 8192)
      add(.transformer, "\(block).mlp.layer2", "\(block).mlp.layer2", 8192, 2048)
      for part in ["self_attn", "cross_attn", "mlp"] {
        modulation("\(block).adaln_modulation_\(part)", chunks: 3)
      }
    }
    for index in 0..<6 {
      let block = "blocks.\(index)"
      for attention in ["self_attn", "cross_attn"] {
        for layer in ["q_proj", "k_proj", "v_proj", "o_proj"] {
          let name = "\(block).\(attention).\(layer)"
          add(.adapter, name, name, 1024, 1024)
        }
      }
      add(.adapter, "\(block).mlp.0", "\(block).mlp.fc1", 1024, 4096)
      add(.adapter, "\(block).mlp.2", "\(block).mlp.fc2", 4096, 1024)
    }
    add(.adapter, "out_proj", "out_proj", 1024, 1024)
    return table
  }()

  enum Part: Hashable, Sendable { case down, up, alpha }

  /// What one tensor name in a LoRA file means.
  enum Key: Equatable, Sendable {
    /// `name` is the flat layer name, whether or not Anima has that layer.
    case layer(name: String, part: Part)
    /// A method this package does not implement.
    case unsupported(method: String)
    case textEncoder
    case unknown
  }

  private static let suffixes: [(String, Part)] = [
    (".lora_A.weight", .down), (".lora_B.weight", .up),
    (".lora_A.default.weight", .down), (".lora_B.default.weight", .up),
    (".lora_down.weight", .down), (".lora_up.weight", .up),
    (".lora.down.weight", .down), (".lora.up.weight", .up),
    (".alpha", .alpha),
  ]
  private static let unsupportedMethods = [
    (".lokr_", "LoKr"), (".hada_", "LoHa"), (".oft_", "OFT"), (".dora_scale", "DoRA"),
    (".lora_magnitude_vector", "DoRA"), (".lora_mid.", "LoCon"),
  ]
  private static let prefixes = [
    "base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.", "net.",
    "lora_unet_", "lycoris_",
  ]

  static func parse(_ key: String) -> Key {
    for (marker, method) in unsupportedMethods where key.contains(marker) {
      return .unsupported(method: method)
    }
    if ["lora_te", "text_encoder", "text_encoders."].contains(where: key.hasPrefix) {
      return .textEncoder
    }
    guard let (suffix, part) = suffixes.first(where: { key.hasSuffix($0.0) }) else {
      return .unknown
    }
    var name = key.dropLast(suffix.count)
    while let prefix = prefixes.first(where: name.hasPrefix) { name = name.dropFirst(prefix.count) }
    return name.isEmpty ? .unknown : .layer(name: flat(String(name)), part: part)
  }

  static func flat(_ name: String) -> String { name.replacingOccurrences(of: ".", with: "_") }
}
