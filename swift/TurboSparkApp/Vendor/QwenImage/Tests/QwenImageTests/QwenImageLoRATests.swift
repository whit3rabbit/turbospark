import ImageLoRAEngine
import MLX
import MLXNN
import XCTest

@testable import QwenImage

final class QwenImageLoRATests: XCTestCase {
  override func setUp() { Device.setDefault(device: Device(.cpu)) }

  /// The written-out table is the model: every linear layer, with its size.
  func testTheTableIsTheLinearLayersOfTheModel() throws {
    var real: Set<LoRATable.Target> = []
    for (path, leaf) in try model().leafModules().flattened() {
      guard let linear = leaf as? Linear else { continue }
      real.insert(
        .init(path: path, inputs: linear.weight.dim(1), outputs: linear.weight.dim(0)))
    }
    let table = Set(LoRATable.qwenImage21.byName.values.joined())
    XCTAssertEqual(table.subtracting(real), [])
    XCTAssertEqual(real.subtracting(table), [])
  }

  /// One file that changes every layer, on and off again.
  func testEveryLayerCanBeSwapped() throws {
    var tensors: [String: MLXArray] = [:]
    var seen: Set<LoRATable.Target> = []
    for (name, targets) in LoRATable.qwenImage21.byName where targets.count == 1 {
      guard seen.insert(targets[0]).inserted else { continue }
      tensors["lora_unet_\(name).lora_down.weight"] = MLXArray.zeros([1, targets[0].inputs])
      tensors["lora_unet_\(name).lora_up.weight"] = MLXArray.zeros([targets[0].outputs, 1])
    }
    let file = FileManager.default.temporaryDirectory.appending(path: "\(UUID()).safetensors")
    defer { try? FileManager.default.removeItem(at: file) }
    try MLX.save(arrays: tensors, url: file)

    let model = try model()
    let before = Dictionary(uniqueKeysWithValues: model.leafModules().flattened())
    let stack = LoRAStack(table: .qwenImage21)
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
      return LoRATable.qwenImage21.byName[name]?.map(\.path)
    }
    let q = "transformer_blocks.31.attn.to_q"
    XCTAssertEqual(paths("\(q).lora_A.default.weight"), [q])
    XCTAssertEqual(paths("transformer.\(q).lora.down.weight"), [q])
    XCTAssertEqual(
      paths("diffusion_model.transformer_blocks.0.img_mlp.gate_up.lora_B.weight"),
      ["gate_layer", "proj"].map { "transformer_blocks.0.img_mlp.\($0)" })
    XCTAssertEqual(
      paths("transformer_blocks.0.attn.to_out.0.alpha"),
      ["transformer_blocks.0.attn.to_out.layers.0"])
    // The 60-block Qwen-Image 1 has other layers as well.
    XCTAssertNil(paths("transformer_blocks.32.attn.to_q.lora_A.weight"))
  }

  private func model() throws -> QwenImage21Transformer2DModel {
    QwenImage21Transformer2DModel(configuration: .init())
  }
}
