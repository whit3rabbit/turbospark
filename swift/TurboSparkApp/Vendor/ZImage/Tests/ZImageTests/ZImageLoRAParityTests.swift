import ImageLoRAEngine
import MLX
import XCTest

@testable import ZImage

/// Real LoRAs against mflux. `IMAGE_LORA_TEST_FILES` names a folder with one
/// folder per LoRA: the file itself and the `reference.safetensors` that
/// `scripts/image-lora-reference.py` writes. Skipped without it.
final class ZImageLoRAParityTests: XCTestCase {
  private func norm(_ x: MLXArray) -> Float { x.square().sum().sqrt().item(Float.self) }

  private func cases() throws -> [(name: String, file: URL, reference: [String: MLXArray])] {
    guard let root = ProcessInfo.processInfo.environment["IMAGE_LORA_TEST_FILES"] else {
      throw XCTSkip("set IMAGE_LORA_TEST_FILES")
    }
    let folders = try FileManager.default.contentsOfDirectory(
      at: URL(fileURLWithPath: root), includingPropertiesForKeys: nil
    ).filter { $0.lastPathComponent.hasPrefix("z-") }.sorted { $0.path < $1.path }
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
      do { layers = try LoRAFile(url: file, table: .zImage).load() } catch {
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

  /// The whole transformer, on the 4-bit model in `IMAGE_LORA_TEST_ZIMAGE`.
  func testTheVelocityMatchesMflux() async throws {
    guard let path = ProcessInfo.processInfo.environment["IMAGE_LORA_TEST_ZIMAGE"] else {
      throw XCTSkip("set IMAGE_LORA_TEST_ZIMAGE")
    }
    Device.setDefault(device: Device(.gpu))
    let pipeline = ZImagePipeline()
    try await pipeline.loadModel(modelSpec: path)
    // In 32-bit, as the reference: rounding in the base layers would otherwise
    // be most of the difference.
    try pipeline.loadedTransformer(with: []).apply {
      $0.dtype.isFloatingPoint ? $0.asType(.float32) : $0
    }
    for (name, file, reference) in try cases() {
      let latents = try XCTUnwrap(reference["latents"]).transposed(1, 0, 2, 3)
      let prompt = try XCTUnwrap(reference["cap"]).expandedDimensions(axis: 0)
      let timestep = try XCTUnwrap(reference["timestep"])
      func velocity(_ loras: [LoRAInput]) throws -> MLXArray {
        let transformer = try pipeline.loadedTransformer(with: loras)
        // mflux gives the opposite sign and a frame axis.
        let out = -transformer.forward(
          latents: latents, timestep: timestep,
          promptEmbeds: prompt)
        XCTAssertEqual(out.dtype, .float32)
        let flat = out.reshaped(reference["plain"]!.shape)
        eval(flat)
        return flat
      }
      let strength = try XCTUnwrap(reference["strength"]).item(Float.self)
      let plain = try velocity([])
      let wanted = reference["velocity"]! - reference["plain"]!
      let base = norm(plain - reference["plain"]!) / norm(plain)
      do {
        let change = try velocity([LoRAInput(url: file, strength: strength)]) - plain
        let error = norm(change - wanted) / norm(wanted)
        print("LORA \(name) base=\(base) effect=\(norm(wanted) / norm(plain)) error=\(error)")
        // What is left is the base difference over the effect.
        XCTAssertLessThan(error, 2 * base / (norm(wanted) / norm(plain)), name)
      } catch { print("LORA \(name) REFUSED \(error.localizedDescription)") }
      XCTAssertTrue(arrayEqual(try velocity([]), plain).item(Bool.self))
    }
  }
}
