import ImageLoRAEngine
import MLX
import XCTest

@testable import Anima

/// Real LoRAs on the real model, against mflux. `ANIMA_TEST_LORAS` names a
/// folder with one folder per LoRA: the file itself and a `reference` file
/// made as docs/ANIMA.md describes. Needs the two variables of
/// `AnimaParityTests` as well. Skipped otherwise.
final class AnimaLoRAParityTests: XCTestCase {
  func testRealLoRAsMatchTheReferenceAndLeaveNoTrace() throws {
    let env = ProcessInfo.processInfo.environment
    guard let path = env["ANIMA_TEST_MODEL"], let shared = env["ANIMA_TEST_REFERENCE"],
      let folder = env["ANIMA_TEST_LORAS"]
    else { throw XCTSkip("set ANIMA_TEST_MODEL, ANIMA_TEST_REFERENCE and ANIMA_TEST_LORAS") }
    Device.setDefault(device: Device(.gpu))
    let reference = try MLX.loadArrays(url: URL(fileURLWithPath: shared))
    let context = try XCTUnwrap(reference["tags.context"]).asType(.float32)
    let noise = try XCTUnwrap(reference["small.noise"])
    let rope = AnimaRoPETable(gridHeight: 32, gridWidth: 40)
    let pipeline = AnimaPipeline()
    try pipeline.loadModel(path)

    func velocity(_ loras: [AnimaLoRA]) throws -> MLXArray {
      let model = try pipeline.applyLoRAs(loras)
      let out = model.step([noise, MLXArray([Float(0.75)]), context, rope.cos, rope.sin])[0]
      eval(out)
      return out
    }
    func norm(_ x: MLXArray) -> Float { x.square().sum().sqrt().item(Float.self) }

    let plain = try velocity([])
    var checked = 0
    var all: [AnimaLoRA] = []
    for directory in try FileManager.default.contentsOfDirectory(
      at: URL(fileURLWithPath: folder), includingPropertiesForKeys: nil
    ).sorted(by: { $0.path < $1.path }) where directory.hasDirectoryPath {
      let files = try FileManager.default.contentsOfDirectory(
        at: directory, includingPropertiesForKeys: nil
      ).filter { $0.pathExtension == "safetensors" }
      guard let stored = files.first(where: { $0.lastPathComponent.hasPrefix("reference") }),
        let file = files.first(where: { $0 != stored })
      else { continue }
      let expected = try MLX.loadArrays(url: stored)
      let strength = try XCTUnwrap(expected["strength"]).item(Float.self)
      let summary = try LoRASummary.read(file, table: .anima)
      let target = try XCTUnwrap(expected["velocity_f32"])
      let lora = AnimaLoRA(url: file, strength: strength)
      let drawn = try velocity([lora])
      // Measured against the change the LoRA makes, not the whole velocity,
      // which a LoRA that does nothing would also match closely.
      let error = norm(drawn - target) / norm(target - plain)
      print(
        "LORA \(directory.lastPathComponent) layers=\(summary.layerCount) ranks=\(summary.ranks)"
          + " strength=\(strength) effect=\(norm(target - plain) / norm(plain)) error=\(error)")
      XCTAssertLessThan(error, 1e-3, file.lastPathComponent)
      XCTAssertTrue(
        arrayEqual(try velocity([AnimaLoRA(url: file, strength: 0)]), plain).item(Bool.self))
      all.append(lora)
      checked += 1
    }
    XCTAssertGreaterThan(checked, 0)
    XCTAssertGreaterThan(norm(try velocity(all) - plain), 0)
    XCTAssertTrue(arrayEqual(try velocity([]), plain).item(Bool.self))
    pipeline.unloadModel()
  }
}
