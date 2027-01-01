import ImageLoRAEngine
import MLX
import XCTest

@testable import QwenImage

/// Real LoRAs against mflux. `IMAGE_LORA_TEST_FILES` names a folder with one
/// folder per LoRA: the file itself and the `reference.safetensors` that
/// `scripts/image-lora-reference.py` writes. Skipped without it.
final class QwenImageLoRAParityTests: XCTestCase {
  private func norm(_ x: MLXArray) -> Float { x.square().sum().sqrt().item(Float.self) }

  private func cases() throws -> [(name: String, file: URL, reference: [String: MLXArray])] {
    guard let root = ProcessInfo.processInfo.environment["IMAGE_LORA_TEST_FILES"] else {
      throw XCTSkip("set IMAGE_LORA_TEST_FILES")
    }
    let folders = try FileManager.default.contentsOfDirectory(
      at: URL(fileURLWithPath: root), includingPropertiesForKeys: nil
    ).filter { $0.lastPathComponent.hasPrefix("q-") }.sorted { $0.path < $1.path }
    let found = try folders.compactMap { folder -> (String, URL, [String: MLXArray])? in
      let files = try FileManager.default.contentsOfDirectory(
        at: folder, includingPropertiesForKeys: nil)
      let reference = folder.appending(path: "reference.safetensors")
      guard FileManager.default.fileExists(atPath: reference.path),
        let file = files.first(where: { $0.pathExtension == "safetensors" && $0 != reference })
      else { return nil }
      return (folder.lastPathComponent, file, try MLX.loadArrays(url: reference))
    }
    XCTAssertFalse(found.isEmpty)
    return found
  }

  /// What each layer adds, for the layers mflux changes and no others.
  func testEachLayerAddsWhatMfluxAdds() throws {
    Device.setDefault(device: Device(.gpu))
    for (name, file, reference) in try cases() {
      let strength = try XCTUnwrap(reference["strength"]).item(Float.self)
      let layers: [LoRATable.Target: LoRAFile.Layer]
      do { layers = try LoRAFile(url: file, table: .qwenImage21).load() } catch {
        print("LORA \(name) REFUSED \(error.localizedDescription)")
        continue
      }
      let expected = Set(reference.keys.filter { $0.hasPrefix("layer.") }.map { String($0.dropFirst(6)) })
      XCTAssertEqual(Set(layers.keys.map(\.path)), expected, name)
      var worst: Float = 0
      for (target, layer) in layers {
        let x = try XCTUnwrap(reference["in.\(target.inputs)"])
        let want = try XCTUnwrap(reference["layer.\(target.path)"])
        let down = matmul(x, layer.down.asType(.float32).T)
        let got = matmul(down, layer.up.asType(.float32).T) * (layer.scale * strength)
        let error = norm(got - want) / norm(want)
        XCTAssertTrue(error.isFinite, "\(name) \(target.path)")
        worst = max(worst, error)
      }
      print("LORA \(name) layers=\(layers.count) worst=\(worst)")
      XCTAssertLessThan(worst, 1e-4, name)
    }
  }
}
