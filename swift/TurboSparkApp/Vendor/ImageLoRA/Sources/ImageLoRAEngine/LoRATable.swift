import Foundation

/// The layers of one model that a LoRA can change, and how the tools that
/// train LoRAs name them.
///
/// Each model package writes its table out instead of reading it from a
/// loaded model, so a file can be checked when it is imported. Their tests
/// compare the tables with the modules.
public struct LoRATable: Sendable {
  public struct Target: Hashable, Sendable {
    /// Which of the model's modules holds the layer.
    public let component: String
    /// Module path inside its component.
    public let path: String
    public let inputs: Int
    public let outputs: Int

    public init(component: String = "transformer", path: String, inputs: Int, outputs: Int) {
      self.component = component
      self.path = path
      self.inputs = inputs
      self.outputs = outputs
    }
  }

  /// The model's name in messages.
  public let model: String

  /// Keyed by the file's layer name with every dot turned into an underscore.
  /// That is how sd-scripts writes names, so dotted and flat names share one
  /// table.
  ///
  /// A name with several targets is a joined layer: its output rows are
  /// theirs, in this order.
  public private(set) var byName: [String: [Target]] = [:]

  public init(model: String) { self.model = model }

  public mutating func add(_ names: [String], _ targets: [Target]) {
    for name in names {
      let previous = byName.updateValue(targets, forKey: Self.flat(name))
      precondition(previous == nil, "two layers share the name \(name)")
    }
  }

  public enum Part: Hashable, Sendable { case down, up, alpha }

  /// What one tensor name in a LoRA file means.
  public enum Key: Equatable, Sendable {
    /// `name` is the flat layer name, whether or not any model has that layer.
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

  public static func parse(_ key: String) -> Key {
    for (marker, method) in unsupportedMethods where key.contains(marker) {
      return .unsupported(method: method)
    }
    if key.hasSuffix(".diff") || key.hasSuffix(".diff_b") {
      return .unsupported(method: "weight patches")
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

  public static func flat(_ name: String) -> String {
    name.replacingOccurrences(of: ".", with: "_")
  }
}
