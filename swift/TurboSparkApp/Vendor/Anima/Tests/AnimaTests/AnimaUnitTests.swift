import MLX
import XCTest

@testable import Anima

/// Checks that need no checkpoint. MLX runs on the CPU here: a SwiftPM test
/// binary has no Metal kernels, and MLX exits the process without them.
final class AnimaUnitTests: XCTestCase {
  override func setUp() { Device.setDefault(device: Device(.cpu)) }

  /// Values from mflux AnimaScheduler.compute_sigmas(8).
  func testScheduleMatchesTheReference() throws {
    let sigmas = try AnimaSchedule.sigmas(steps: 8)
    XCTAssertEqual(sigmas.count, 9)
    let expected = [1.0, 21.0 / 22, 0.9, 15.0 / 18, 0.75, 9.0 / 14, 0.5, 3.0 / 10, 0]
    for (value, reference) in zip(sigmas, expected) {
      XCTAssertEqual(Double(value), reference, accuracy: 1e-6)
    }
  }

  func testScheduleTruncatesFractionalStrides() throws {
    // 1000 / 12 = 83.33: the second point is index 1000 - 83 = 917.
    XCTAssertEqual(try AnimaSchedule.sigmas(steps: 12)[1], 3 * 0.917 / (1 + 2 * 0.917), accuracy: 1e-6)
    XCTAssertThrowsError(try AnimaSchedule.sigmas(steps: 0))
    XCTAssertThrowsError(try AnimaSchedule.sigmas(steps: 1001))
  }

  /// mflux's er_sde on a toy model (velocity = sin(x) / 2 + 0.3 sigma),
  /// seed 42. Eight steps cover all three solver orders and the step noise.
  func testERSDEMatchesTheReference() throws {
    let golden: [Int: [Float]] = [
      2: [-0.020524159, -0.135064214, -0.894393563, 0.087912947],
      8: [-0.143179044, 0.525507569, -0.596227705, 0.478569657],
    ]
    for (steps, expected) in golden {
      var solver = AnimaERSDE(sigmas: try AnimaSchedule.sigmas(steps: steps), seed: 42)
      var x = MLXArray([1, -0.5, 0.25, 2] as [Float], [1, 4])
      for index in 0..<steps {
        let sigma = solver.sigmas[index]
        let velocity = sin(x) * Float(0.5) + sigma * Float(0.3)
        x = solver.advance(index, latents: x, denoised: x - sigma * velocity)
      }
      for (value, reference) in zip(x.asArray(Float.self), expected) {
        XCTAssertEqual(value, reference, accuracy: 2e-5, "\(steps) steps")
      }
    }
  }

  func testRoPERotatesOnlyTheSpatialBands() {
    let table = AnimaRoPETable(gridHeight: 3, gridWidth: 4)
    XCTAssertEqual(table.cos.shape, [12, 64])
    // Token 6 is row 1, column 2.
    let sin = table.sin[6].asArray(Float.self)
    XCTAssertTrue(sin[0..<22].allSatisfy { $0 == 0 })
    XCTAssertEqual(sin[22], Foundation.sin(1), accuracy: 1e-6)
    XCTAssertEqual(sin[43], Foundation.sin(2), accuracy: 1e-6)
    let base = 10_000 * pow(4.0, 42.0 / 40.0)
    XCTAssertEqual(Double(sin[44]), Foundation.sin(2 / pow(base, 2.0 / 42)), accuracy: 1e-6)
  }

  /// Input patches are (channel, y, x) and output patches (y, x, channel),
  /// so the two are deliberately not inverses of each other.
  func testPatchOrders() {
    let latents = MLXArray((0..<(16 * 4 * 6)).map { Float($0) }, [1, 16, 4, 6])
    let patches = AnimaTransformer.patchify(latents)
    XCTAssertEqual(patches.shape, [1, 6, 68])
    let first = patches[0, 1].asArray(Float.self)
    XCTAssertEqual(Array(first[0..<5]), [2, 3, 8, 9, 26])
    XCTAssertEqual(Array(first[64..<68]), [0, 0, 0, 0])

    let output = MLXArray((0..<(6 * 64)).map { Float($0) }, [1, 6, 64])
    let image = AnimaTransformer.unpatchify(output, height: 4, width: 6)
    XCTAssertEqual(image.shape, [1, 16, 4, 6])
    // Token 1 covers columns 2 and 3; channel 1, y 0, x 1 is feature 17.
    XCTAssertEqual(image[0, 1, 0, 3].item(Float.self), 64 + 17)
    XCTAssertEqual(image[0, 1, 1, 2].item(Float.self), 64 + 33)
  }

  /// The decoder keeps one temporal tap. It must equal the causal 3D
  /// convolution of a single frame, and no other tap may.
  func testLastTemporalTapEqualsCausalConv3D() {
    MLXRandom.seed(3)
    let kernel = MLXRandom.normal([5, 3, 3, 3, 4])
    let frame = MLXRandom.normal([1, 6, 7, 4])
    let clip = padded(
      frame.expandedDimensions(axis: 1), widths: [0, [2, 0], [1, 1], [1, 1], 0])
    let full = conv3d(clip, kernel).squeezed(axis: 1)
    let flat = conv2d(frame, AnimaWeights.lastTemporalTap(kernel), padding: 1)
    XCTAssertEqual(full.shape, flat.shape)
    XCTAssertLessThan(abs(full - flat).max().item(Float.self), 1e-5)
    let wrong = conv2d(frame, kernel[0..., 0], padding: 1)
    XCTAssertGreaterThan(abs(full - wrong).max().item(Float.self), 0.1)
  }

  func testNamesMapOntoTheModuleTrees() {
    let transformer = [
      "x_embedder.proj.1.weight": "x_embedder.weight",
      "t_embedder.1.linear_2.weight": "t_embedder.linear_2.weight",
      "t_embedding_norm.weight": "t_embedding_norm.weight",
      "blocks.1.adaln_modulation_self_attn.1.weight":
        "blocks.1.adaln_modulation_self_attn.down.weight",
      "blocks.2.adaln_modulation_mlp.2.weight": "blocks.2.adaln_modulation_mlp.up.weight",
      "blocks.2.mlp.layer1.scales": "blocks.2.mlp.layer1.scales",
      "final_layer.adaln_modulation.1.weight": "final_layer.adaln_modulation.down.weight",
      "llm_adapter.blocks.2.mlp.2.bias": "llm_adapter.blocks.2.mlp.fc2.bias",
      "llm_adapter.blocks.1.self_attn.q_proj.weight":
        "llm_adapter.blocks.1.self_attn.q_proj.weight",
    ]
    for (from, to) in transformer { XCTAssertEqual(AnimaWeights.transformerName(from), to) }
    XCTAssertEqual(
      AnimaWeights.vaeName("decoder.up_block1.resnets.0.skip_conv.conv3d.weight"),
      "up_blocks.1.resnets.0.skip_conv.weight")
    XCTAssertEqual(
      AnimaWeights.vaeName("decoder.up_block0.upsamplers.0.resample_conv.bias"),
      "up_blocks.0.upsampler.bias")
    XCTAssertNil(AnimaWeights.vaeName("decoder.up_block0.upsamplers.0.time_conv.conv3d.bias"))
    XCTAssertNil(AnimaWeights.vaeName("encoder.conv_in.conv3d.weight"))
    XCTAssertNil(AnimaWeights.vaeName("quant_conv.conv3d.weight"))
    XCTAssertEqual(AnimaWeights.vaeName("post_quant_conv.conv3d.weight"), "post_quant_conv.weight")
  }

  func testBitWidthComesFromTheShapes() {
    XCTAssertEqual(AnimaWeights.inferBits(packedWidth: 512, scalesWidth: 32), 8)
    XCTAssertEqual(AnimaWeights.inferBits(packedWidth: 256, scalesWidth: 32), 4)
    XCTAssertNil(AnimaWeights.inferBits(packedWidth: 500, scalesWidth: 32))
    XCTAssertNil(AnimaWeights.inferBits(packedWidth: 0, scalesWidth: 32))
  }

  /// A gap would leave random values in the model and return a noise image.
  func testMissingAndUnexpectedTensorsAreErrors() throws {
    let mlp = AnimaFeedForward(dim: 8)
    var weights = [
      "layer1.weight": MLXArray.ones([32, 8]), "layer2.weight": MLXArray.ones([8, 32]),
    ]
    try AnimaWeights.apply(weights, to: mlp, name: "mlp")
    XCTAssertEqual(mlp.layer1.weight.sum().item(Float.self), 256)

    func message(_ tensors: [String: MLXArray]) -> String {
      do {
        try AnimaWeights.apply(tensors, to: AnimaFeedForward(dim: 8), name: "mlp")
        return "no error"
      } catch { return error.localizedDescription }
    }
    weights["extra.weight"] = MLXArray.ones([1])
    XCTAssertTrue(message(weights).contains("unexpected tensors extra.weight"))
    weights["extra.weight"] = nil
    weights["layer2.weight"] = nil
    XCTAssertTrue(message(weights).contains("no tensor for layer2.weight"))
    weights["layer2.weight"] = MLXArray.ones([8, 16])
    XCTAssertNotEqual(message(weights), "no error")
  }

  func testPromptWeights() throws {
    func parse(_ text: String) throws -> [AnimaPromptPart] { try AnimaPromptPart.parse(text) }
    XCTAssertEqual(try parse("a cat, b"), [AnimaPromptPart(text: "a cat, b", weight: 1)])
    XCTAssertEqual(try parse(""), [])
    XCTAssertEqual(
      try parse("miku \\(vocaloid\\)"), [AnimaPromptPart(text: "miku (vocaloid)", weight: 1)])
    XCTAssertEqual(
      try parse("a, (b:1.3), c"),
      [
        AnimaPromptPart(text: "a, ", weight: 1), AnimaPromptPart(text: "b", weight: 1.3),
        AnimaPromptPart(text: ", c", weight: 1),
      ])
    XCTAssertEqual(try parse("((x))")[0].weight, 1.21, accuracy: 1e-6)
    XCTAssertEqual(try parse("(ratio 16:9 shot)")[0].text, "ratio 16:9 shot")
    XCTAssertFalse(AnimaPromptPart.isPlain(try parse("(x)")))
    XCTAssertTrue(AnimaPromptPart.isPlain(try parse("")))
    XCTAssertThrowsError(try parse("(x:inf)"))
    XCTAssertThrowsError(try parse("(x:1e39)"))
    // Unbalanced input must not trap.
    XCTAssertEqual(try parse("a) b (c").map(\.text).joined(), "a) b (c")
  }

  func testRequestValidation() throws {
    func check(_ width: Int, _ height: Int) throws {
      try AnimaPipeline.validate(
        AnimaGenerationRequest(prompt: "x", width: width, height: height, seed: 1, model: ""))
    }
    XCTAssertNoThrow(try check(1024, 1024))
    XCTAssertNoThrow(try check(1536, 1536))
    XCTAssertThrowsError(try check(1032, 1024))
    XCTAssertThrowsError(try check(0, 1024))
    XCTAssertThrowsError(try check(2048, 2048))
    XCTAssertThrowsError(try check(Int.max / 16 * 16, 1024))
  }
}
