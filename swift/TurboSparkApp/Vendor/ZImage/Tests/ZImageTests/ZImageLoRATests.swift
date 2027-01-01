import ImageLoRAEngine
import MLX
import MLXNN
import XCTest

@testable import ZImage

final class ZImageLoRATests: XCTestCase {
  override func setUp() { Device.setDefault(device: Device(.cpu)) }

  /// The written-out table is the model: every linear layer, with its size.
  func testTheTableIsTheLinearLayersOfTheModel() throws {
    var real: Set<LoRATable.Target> = []
    for (path, leaf) in try model().leafModules().flattened() {
      guard let linear = leaf as? Linear else { continue }
      real.insert(
        .init(path: path, inputs: linear.weight.dim(1), outputs: linear.weight.dim(0)))
    }
    let table = Set(LoRATable.zImage.byName.values.joined())
    XCTAssertEqual(table.subtracting(real), [])
    XCTAssertEqual(real.subtracting(table), [])
  }

  /// One file that changes every layer, on and off again.
  func testEveryLayerCanBeSwapped() throws {
    var tensors: [String: MLXArray] = [:]
    var seen: Set<LoRATable.Target> = []
    for (name, targets) in LoRATable.zImage.byName where targets.count == 1 {
      guard seen.insert(targets[0]).inserted else { continue }
      tensors["lora_unet_\(name).lora_down.weight"] = MLXArray.zeros([1, targets[0].inputs])
      tensors["lora_unet_\(name).lora_up.weight"] = MLXArray.zeros([targets[0].outputs, 1])
    }
    let file = FileManager.default.temporaryDirectory.appending(path: "\(UUID()).safetensors")
    defer { try? FileManager.default.removeItem(at: file) }
    try MLX.save(arrays: tensors, url: file)

    let model = try model()
    let before = Dictionary(uniqueKeysWithValues: model.leafModules().flattened())
    let stack = LoRAStack(table: .zImage)
    try stack.apply([LoRAInput(url: file)], to: ["transformer": model])
    let changed = model.namedModules().filter { $0.1 is LoRASideLinear }
    XCTAssertEqual(Set(changed.map(\.0)), Set(seen.map(\.path)))
    try stack.apply([], to: ["transformer": model])
    let after = Dictionary(uniqueKeysWithValues: model.leafModules().flattened())
    XCTAssertEqual(Set(after.keys), Set(before.keys))
    for (path, module) in before { XCTAssertTrue(after[path] === module, path) }
  }

  /// Names as they appear in published files, with the layers they change.
  func testPublishedNames() {
    func paths(_ key: String) -> [String]? {
      guard case .layer(let name, _) = LoRATable.parse(key) else { return nil }
      return LoRATable.zImage.byName[name]?.map(\.path)
    }
    let q = "layers.29.attention.to_q"
    XCTAssertEqual(paths("diffusion_model.\(q).lora_A.weight"), [q])
    XCTAssertEqual(paths("lora_unet_layers_29_attention_to_q.lora_down.weight"), [q])
    XCTAssertEqual(
      paths("diffusion_model.layers.3.attention.qkv.lora_up.weight"),
      ["to_q", "to_k", "to_v"].map { "layers.3.attention.\($0)" })
    XCTAssertEqual(
      paths("lora_unet_layers_3_attention_out.alpha"), ["layers.3.attention.to_out.0"])
    XCTAssertNil(paths("diffusion_model.layers.30.attention.to_q.lora_A.weight"))
  }

  /// The embedder reads the dtype to compute in from its first layer.
  func testTheTimestepDtypeSurvivesALoRA() throws {
    let embedder = ZImageTimestepEmbedder(outSize: 64, midSize: 64)
    let base = QuantizedLinear(
      weight: MLXArray.ones([64, 256], dtype: .bfloat16), bias: nil, groupSize: 64, bits: 8)
    let zeros = LoRAFile.Layer(down: MLXArray.zeros([1, 256]), up: MLXArray.zeros([64, 1]), scale: 1)
    let side = LoRASideLinear(base: base, layers: [(zeros, strength: 1)])
    embedder.update(
      modules: ModuleChildren(values: [
        "mlp": .array([.value(side), .value(embedder.mlp.1), .value(embedder.mlp.2)])
      ]))
    XCTAssertTrue(embedder.mlp.0 === side)
    let cast = embedder.castFrequencyEmbeddingToMLPInputDTypeIfNeeded(MLXArray.ones([1, 256]))
    XCTAssertEqual(cast.dtype, .bfloat16)
  }

  private func model() throws -> ZImageTransformer2DModel {
    let config = """
      {"in_channels":16,"dim":3840,"n_layers":30,"n_refiner_layers":2,"n_heads":30,\
      "n_kv_heads":30,"norm_eps":1e-5,"qk_norm":true,"cap_feat_dim":2560,"rope_theta":256,\
      "t_scale":1000,"axes_dims":[32,48,48],"axes_lens":[1536,512,512]}
      """
    return ZImageTransformer2DModel(
      configuration: try JSONDecoder().decode(ZImageTransformerConfig.self, from: Data(config.utf8)))
  }
}
