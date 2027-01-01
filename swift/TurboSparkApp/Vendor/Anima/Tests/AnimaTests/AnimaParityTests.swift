import MLX
import XCTest

@testable import Anima

/// Stage-by-stage parity with mflux on the real weights. Set
/// `ANIMA_TEST_MODEL` to a q8 snapshot and `ANIMA_TEST_REFERENCE` to the
/// safetensors file described in docs/ANIMA_PHASE0.md. Skipped otherwise.
final class AnimaParityTests: XCTestCase {
  private static let prompts = [
    "tags":
      "masterpiece, best quality, score_7, safe, 1girl, solo, silver hair, witch hat, night forest, lantern",
    "weighted":
      "masterpiece, (red scarf:1.3), ((blue eyes)), hatsune miku \\(vocaloid\\), smile",
    "natural":
      "An oil painting of a caf\u{e9} in Kyoto \u{2014} rain, neon \u{201c}open\u{201d} sign, a cat's tail.\nWide shot, 35mm.",
    "empty": "",
  ]

  private func environment() throws -> (String, [String: MLXArray]) {
    let env = ProcessInfo.processInfo.environment
    guard let model = env["ANIMA_TEST_MODEL"], let reference = env["ANIMA_TEST_REFERENCE"] else {
      throw XCTSkip("set ANIMA_TEST_MODEL and ANIMA_TEST_REFERENCE to run the parity gate")
    }
    return (model, try MLX.loadArrays(url: URL(fileURLWithPath: reference)))
  }

  private func relativeL2(_ value: MLXArray, _ reference: MLXArray) -> Float {
    XCTAssertEqual(value.shape, reference.shape)
    let (a, b) = (value.asType(.float32), reference.asType(.float32))
    return (((a - b).square().sum().sqrt()) / b.square().sum().sqrt()).item(Float.self)
  }

  /// The transformer in float32, where rounding cannot hide a wrong formula.
  func testTransformerMatchesTheReference() throws {
    let (path, reference) = try environment()
    let precise = URL(
      fileURLWithPath: ProcessInfo.processInfo.environment["ANIMA_TEST_REFERENCE"]!
    ).deletingLastPathComponent().appending(path: "reference_f32_v2.safetensors")
    let expected = try MLX.loadArrays(url: precise)
    Device.setDefault(device: Device(.gpu))
    let pipeline = AnimaPipeline()
    let model = try pipeline.loadModel(path)
    let context = try XCTUnwrap(reference["tags.context"]).asType(.float32)
    for (name, width, height) in [("small", 640, 512), ("full", 1024, 1024)] {
      let rope = AnimaRoPETable(gridHeight: height / 16, gridWidth: width / 16)
      let velocity = model.step([
        try XCTUnwrap(reference["\(name).noise"]), MLXArray([Float(0.75)]), context, rope.cos,
        rope.sin,
      ])[0]
      let precise = try XCTUnwrap(expected["\(name).velocity_f32"])
      let error = relativeL2(velocity, precise)
      let stored = relativeL2(try XCTUnwrap(reference["\(name).velocity"]), precise)
      print("PARITY \(name) velocity_f32=\(error) reference_bf16_drift=\(stored)")
      XCTAssertLessThan(error, 1e-4, name)

      // bfloat16 rounding moves the velocity by a few percent on both
      // sides. This port may not drift further than the reference does.
      let shipped = model.step([
        try XCTUnwrap(reference["\(name).noise"]), MLXArray([Float(0.75)]),
        try XCTUnwrap(reference["tags.context"]), rope.cos, rope.sin,
      ])[0]
      let drift = relativeL2(shipped, precise)
      print("PARITY \(name) port_bf16_drift=\(drift)")
      XCTAssertLessThan(drift, 1.5 * stored, name)
    }

    // The whole sampler, where one wrong sigma or sign would compound.
    for sampler in AnimaSampler.allCases {
      let latents = try AnimaPipeline.denoise(
        try XCTUnwrap(reference["small.noise"]), context: context,
        sigmas: AnimaSchedule.sigmas(steps: 8), sampler: sampler, seed: 42, model: model)
      let rollout = relativeL2(
        latents, try XCTUnwrap(expected["small.\(sampler.rawValue).latent_f32"]))
      print("PARITY small \(sampler.rawValue) rollout_f32=\(rollout)")
      XCTAssertLessThan(rollout, 1e-3)
    }
    pipeline.unloadModel()
  }

  func testTextNoiseAndDecodeMatchTheReference() throws {
    let (path, reference) = try environment()
    func tensor(_ key: String) throws -> MLXArray { try XCTUnwrap(reference[key], key) }
    Device.setDefault(device: Device(.gpu))
    let pipeline = AnimaPipeline()
    let model = try pipeline.loadModel(path)

    for (name, prompt) in Self.prompts {
      let tokens = try model.tokenizers.encode(prompt, maxTokens: 512)
      XCTAssertEqual(tokens.qwen, try tensor("\(name).qwen_ids").asArray(Int32.self), name)
      XCTAssertEqual(tokens.t5, try tensor("\(name).t5_ids").asArray(Int32.self), name)
      XCTAssertEqual(
        tokens.t5Weights, reference["\(name).t5_weights"]?.asArray(Float.self), name)
      let hidden = model.textEncoder(MLXArray(tokens.qwen, [1, tokens.qwen.count]))
      let hiddenError = relativeL2(hidden, try tensor("\(name).hidden"))
      let contextError = relativeL2(
        AnimaPipeline.context(tokens, model: model), try tensor("\(name).context"))
      print("PARITY \(name) hidden=\(hiddenError) context=\(contextError)")
      XCTAssertLessThan(hiddenError, 1e-3, name)
      XCTAssertLessThan(contextError, 1e-3, name)
    }

    let sigmas = try AnimaSchedule.sigmas(steps: 8)
    for (value, expected) in zip(sigmas, try tensor("sigmas.8").asArray(Float.self)) {
      XCTAssertEqual(value, expected, accuracy: 1e-6)
    }
    for (name, width, height) in [("small", 640, 512), ("full", 1024, 1024)] {
      let noise = try tensor("\(name).noise")
      let noiseError = relativeL2(
        AnimaPipeline.noise(seed: 42, width: width, height: height), noise)
      print("PARITY \(name) noise=\(noiseError)")
      XCTAssertLessThan(noiseError, 1e-5, name)
    }

    let pixels = clip(try tensor("small.pixels"), min: -1, max: 1)
    for (dtype, floor) in [(DType.float32, Float(80)), (.bfloat16, 40)] {
      let decoded = clip(
        model.vae.decode(try tensor("small.euler.latent").asType(.bfloat16), dtype: dtype)
          .asType(.float32), min: -1, max: 1)
      let psnr = (10 * log10(4 / (decoded - pixels).square().mean())).item(Float.self)
      print("PARITY decode \(dtype) psnr=\(psnr)")
      XCTAssertGreaterThan(psnr, floor)
    }
    pipeline.unloadModel()
  }
}
