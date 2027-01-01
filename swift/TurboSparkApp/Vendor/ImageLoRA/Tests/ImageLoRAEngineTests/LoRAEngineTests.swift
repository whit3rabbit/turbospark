import ImageLoRAEngine
import MLX
import MLXNN
import XCTest

/// The engine on a small model with every layout the real models use. File
/// parsing and hostile files are tested in `AnimaLoRATests`.
final class LoRAEngineTests: XCTestCase {
  private final class Numbered: Module {
    @ModuleInfo(key: "1") var linear = Linear(4, 4)
  }

  private final class Toy: Module {
    @ModuleInfo var q = Linear(4, 4)
    @ModuleInfo var k = Linear(4, 4)
    @ModuleInfo var v = Linear(4, 6)
    @ModuleInfo var pair: (Linear, GELU, Linear) = (Linear(4, 4), GELU(), Linear(4, 4))
    @ModuleInfo var named = ["2-1": Linear(4, 4), "4-1": Linear(4, 4)]
    @ModuleInfo var numbered = Numbered()
    @ModuleInfo var dense = Linear(64, 4)
  }

  private static let table: LoRATable = {
    var table = LoRATable(model: "Toy")
    let sizes = [
      ("q", 4, 4), ("k", 4, 4), ("v", 4, 6), ("pair.0", 4, 4), ("pair.2", 4, 4),
      ("named.2-1", 4, 4), ("named.4-1", 4, 4), ("numbered.1", 4, 4), ("dense", 64, 4),
    ]
    for (path, inputs, outputs) in sizes {
      table.add([path], [.init(path: path, inputs: inputs, outputs: outputs)])
    }
    table.add(["qkv"], ["q", "k", "v"].flatMap { table.byName[$0]! })
    return table
  }()

  private var folder: URL!

  override func setUpWithError() throws {
    Device.setDefault(device: Device(.cpu))
    MLXRandom.seed(3)
    folder = FileManager.default.temporaryDirectory.appending(path: "lora-engine-\(UUID())")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
  }

  override func tearDown() { try? FileManager.default.removeItem(at: folder) }

  private func factors(_ layer: String, _ inputs: Int, _ outputs: Int) -> [String: MLXArray] {
    [
      "\(layer).lora_A.weight": MLXRandom.normal([2, inputs]),
      "\(layer).lora_B.weight": MLXRandom.normal([outputs, 2]),
    ]
  }

  private func write(_ tensors: [String: MLXArray], as name: String = "x") throws -> URL {
    let url = folder.appending(path: "\(name).safetensors")
    try MLX.save(arrays: tensors, url: url)
    return url
  }

  func testEveryLayoutIsSwappedAndPutBack() throws {
    let model = Toy()
    let before = Dictionary(uniqueKeysWithValues: model.leafModules().flattened())
    let stack = LoRAStack(table: Self.table)
    // One layer at a time, so a dropped neighbor cannot hide.
    for (name, targets) in Self.table.byName where targets.count == 1 {
      let target = targets[0]
      let file = try write(factors(target.path, target.inputs, target.outputs), as: name)
      XCTAssertTrue(try stack.apply([LoRAInput(url: file)], to: ["transformer": model]))
      var modules = Dictionary(uniqueKeysWithValues: model.namedModules())
      XCTAssertTrue(modules[target.path] is LoRASideLinear, target.path)
      for (path, module) in before where path != target.path {
        XCTAssertTrue(modules[path] === module, "\(target.path) changed \(path)")
      }
      XCTAssertTrue(try stack.apply([], to: ["transformer": model]))
      modules = Dictionary(uniqueKeysWithValues: model.namedModules())
      XCTAssertTrue(modules[target.path] === before[target.path], target.path)
    }
  }

  /// A joined layer must do what its full matrix would: q, k and v are its
  /// rows in that order, each scaled by alpha / rank.
  func testAJoinedLayerIsSplitByRows() throws {
    let model = Toy()
    let x = MLXRandom.normal([3, 4])
    let plain = [model.q, model.k, model.v].map { $0(x) }
    var tensors = factors("diffusion_model.qkv", 4, 14)
    tensors["diffusion_model.qkv.alpha"] = MLXArray(Float(1))
    let (down, up) = (
      tensors["diffusion_model.qkv.lora_A.weight"]!, tensors["diffusion_model.qkv.lora_B.weight"]!)
    let file = try write(tensors)
    try LoRAStack(table: Self.table).apply(
      [LoRAInput(url: file, strength: 0.5)], to: ["transformer": model])
    let joined = matmul(x, matmul(up, down).T) * Float(0.25)
    let expected = [joined[0..., 0..<4], joined[0..., 4..<8], joined[0..., 8..<14]]
    for (index, layer) in [model.q, model.k, model.v].enumerated() {
      let change = layer(x) - plain[index]
      XCTAssertLessThan(abs(change - expected[index]).max().item(Float.self), 1e-5, "\(index)")
    }
  }

  func testAJoinedLayerAndItsPartAreRefused() throws {
    let file = try write(factors("qkv", 4, 14).merging(factors("k", 4, 4)) { $1 })
    XCTAssertThrowsError(try LoRASummary.read(file, table: Self.table)) {
      XCTAssertTrue($0.localizedDescription.contains("change the same layer"), "\($0)")
    }
  }

  func testAFileFindsItsModel() throws {
    var other = LoRATable(model: "Other")
    other.add(["a.b"], [.init(path: "a.b", inputs: 4, outputs: 4)])
    let tables = [other, Self.table]
    func message(_ tensors: [String: MLXArray]) throws -> String {
      let file = try write(tensors)
      do { return "table \(try LoRATable.index(for: file, in: tables))" } catch {
        return error.localizedDescription
      }
    }
    XCTAssertEqual(try message(factors("numbered.1", 4, 4)), "table 1")
    XCTAssertEqual(try message(factors("a.b", 4, 4)), "table 0")
    let stranger = try message(factors("unet.1", 4, 4))
    XCTAssertTrue(stranger.contains("not Other or Toy: none of its 2 tensors fit"), stranger)
    // The model it nearly fits explains more than "none fit".
    let near = try message(factors("q", 4, 4).merging(factors("new", 4, 4)) { $1 })
    XCTAssertTrue(near.contains("Toy has no place for 1"), near)
    let size = try message(factors("q", 4, 8))
    XCTAssertTrue(size.contains("8 x 4, not 4 x 4"), size)
    let lokr = try message(["q.lokr_w1": MLXArray.ones([2, 2])])
    XCTAssertTrue(lokr.contains("LoKr"), lokr)
    let patch = try message(factors("q", 4, 4).merging(["k.diff_b": MLXArray.ones([4])]) { $1 })
    XCTAssertTrue(patch.contains("weight patches"), patch)
  }

  /// Z-Image runs in the dtype of the first parameter it finds.
  func testALoRAAddsNoParameters() throws {
    let model = Toy()
    let base = QuantizedLinear(model.dense, groupSize: 64, bits: 8)
    model.update(modules: ModuleChildren.unflattened([("dense", base)]))
    let file = try write(factors("dense", 64, 4).mapValues { $0.asType(.float16) })
    try LoRAStack(table: Self.table).apply([LoRAInput(url: file)], to: ["transformer": model])
    XCTAssertTrue(model.dense is LoRASideLinear)
    XCTAssertTrue(model.dense.withoutLoRAs === base)
    XCTAssertFalse(model.parameters().flattened().contains { $0.1.dtype == .float16 })
  }

  func testAModelWithoutTheLayerIsLeftAlone() throws {
    final class Small: Module { @ModuleInfo var q = Linear(4, 4) }
    let model = Small()
    let q = model.q
    let file = try write(factors("q", 4, 4).merging(factors("k", 4, 4)) { $1 })
    XCTAssertThrowsError(
      try LoRAStack(table: Self.table).apply([LoRAInput(url: file)], to: ["transformer": model]))
    XCTAssertTrue(model.q === q)
  }
}
