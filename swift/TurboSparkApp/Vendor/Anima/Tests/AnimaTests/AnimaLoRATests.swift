import MLX
import MLXNN
import XCTest

@testable import Anima

/// LoRA checks that need no checkpoint. MLX runs on the CPU, as in
/// `AnimaUnitTests`.
final class AnimaLoRATests: XCTestCase {
  private var folder: URL!

  override func setUpWithError() throws {
    Device.setDefault(device: Device(.cpu))
    folder = FileManager.default.temporaryDirectory.appending(path: "anima-lora-\(UUID())")
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
  }

  override func tearDown() { try? FileManager.default.removeItem(at: folder) }

  // MARK: - Names

  /// The written-out table is the model: every linear layer, with its size.
  func testTargetsAreTheLinearLayersOfTheModel() {
    let modules: [(AnimaLoRATargets.Component, Module)] = [
      (.transformer, AnimaTransformer()), (.adapter, AnimaTextAdapter()),
    ]
    var real: Set<AnimaLoRATargets.Target> = []
    for (component, module) in modules {
      for (path, leaf) in module.leafModules().flattened() {
        guard let linear = leaf as? Linear else { continue }
        real.insert(
          .init(
            component: component, path: path, inputs: linear.weight.dim(1),
            outputs: linear.weight.dim(0)))
      }
    }
    let table = Set(AnimaLoRATargets.byName.values)
    XCTAssertEqual(table.subtracting(real), [])
    XCTAssertEqual(real.subtracting(table), [])
    XCTAssertEqual(table.count, AnimaLoRATargets.byName.count)
  }

  /// Checkpoint names and the table must lead to the same layer.
  func testNamesAgreeWithTheCheckpointMapping() {
    for name in [
      "x_embedder.proj.1", "t_embedder.1.linear_2", "final_layer.adaln_modulation.2",
      "blocks.27.adaln_modulation_cross_attn.1", "blocks.3.adaln_modulation_self_attn.2",
      "blocks.3.self_attn.output_proj", "llm_adapter.blocks.5.mlp.2", "llm_adapter.out_proj",
    ] {
      let target = AnimaLoRATargets.byName[AnimaLoRATargets.flat(name)]
      var mapped = AnimaWeights.transformerName("\(name).weight")
      if mapped.hasPrefix(AnimaWeights.adapterPrefix) {
        mapped.removeFirst(AnimaWeights.adapterPrefix.count)
        XCTAssertEqual(target?.component, .adapter)
      }
      XCTAssertEqual(target.map { "\($0.path).weight" }, mapped)
    }
  }

  func testKeySchemes() {
    let layer = "blocks_0_cross_attn_q_proj"
    for (key, part) in [
      ("diffusion_model.blocks.0.cross_attn.q_proj.lora_A.weight", AnimaLoRATargets.Part.down),
      ("diffusion_model.blocks.0.cross_attn.q_proj.lora_B.weight", .up),
      ("lora_unet_blocks_0_cross_attn_q_proj.lora_down.weight", .down),
      ("lora_unet_blocks_0_cross_attn_q_proj.lora_up.weight", .up),
      ("lora_unet_blocks_0_cross_attn_q_proj.alpha", .alpha),
      ("base_model.model.blocks.0.cross_attn.q_proj.lora_B.default.weight", .up),
      ("transformer.blocks.0.cross_attn.q_proj.lora.down.weight", .down),
      ("net.blocks.0.cross_attn.q_proj.alpha", .alpha),
    ] {
      XCTAssertEqual(AnimaLoRATargets.parse(key), .layer(name: layer, part: part), key)
    }
    XCTAssertEqual(
      AnimaLoRATargets.parse("lycoris_blocks_0_mlp_layer1.lokr_w1"), .unsupported(method: "LoKr"))
    XCTAssertEqual(
      AnimaLoRATargets.parse("lora_unet_blocks_0_mlp_layer1.hada_w1_a"),
      .unsupported(method: "LoHa"))
    XCTAssertEqual(
      AnimaLoRATargets.parse("lora_unet_blocks_0_mlp_layer1.dora_scale"),
      .unsupported(method: "DoRA"))
    XCTAssertEqual(
      AnimaLoRATargets.parse("lora_te_layers_0_mlp_up_proj.lora_up.weight"), .textEncoder)
    XCTAssertEqual(AnimaLoRATargets.parse("blocks.0.mlp.layer1.weight"), .unknown)
  }

  // MARK: - Files

  private static let query = "diffusion_model.blocks.0.cross_attn.q_proj"

  private func write(
    _ tensors: [String: MLXArray], metadata: [String: String] = [:], as name: String = "x"
  ) throws -> URL {
    let url = folder.appending(path: "\(name).safetensors")
    try MLX.save(arrays: tensors, metadata: metadata, url: url)
    return url
  }

  private func pair(
    _ layer: String = query, rank: Int = 2, inputs: Int = 2048, outputs: Int = 2048,
    value: Float = 0.01
  ) -> [String: MLXArray] {
    [
      "\(layer).lora_A.weight": MLXArray.full([rank, inputs], values: MLXArray(value)),
      "\(layer).lora_B.weight": MLXArray.full([outputs, rank], values: MLXArray(value)),
    ]
  }

  private func failure(_ url: URL) -> String {
    do {
      _ = try AnimaLoRAFile(url: url).load()
      return "no error"
    } catch { return error.localizedDescription }
  }

  func testScaleComesFromAlpha() throws {
    func scale(_ url: URL) throws -> Float? { try AnimaLoRAFile(url: url).load().first?.value.scale }
    XCTAssertEqual(try scale(write(pair(rank: 4))), 1)
    var tensors = pair(rank: 4)
    tensors["\(Self.query).alpha"] = MLXArray(Float(2))
    XCTAssertEqual(try scale(write(tensors)), 0.5)
    let peft = ["lora_adapter_metadata": #"{"transformer.lora_alpha": 1, "transformer.r": 4}"#]
    XCTAssertEqual(try scale(write(pair(rank: 4), metadata: peft)), 0.25)
    let rslora = ["lora_adapter_metadata": #"{"lora_alpha": 1, "use_rslora": true}"#]
    XCTAssertTrue(failure(try write(pair(), metadata: rslora)).contains("use_rslora"))
  }

  func testSummaryReadsTheHeader() throws {
    let tensors = pair(rank: 2).merging(pair("llm_adapter.out_proj", rank: 3, inputs: 1024, outputs: 1024)) { $1 }
    let summary = try AnimaLoRASummary.read(write(tensors, metadata: ["title": "t"]))
    XCTAssertEqual(summary.layerCount, 2)
    XCTAssertEqual(summary.ranks, 2...3)
    XCTAssertTrue(summary.changesTextAdapter)
    XCTAssertEqual(summary.metadata["title"], "t")
  }

  func testLoRAsForOtherModelsAreRefused() throws {
    let other = try write(pair("diffusion_model.layers.0.attention.to_q"))
    XCTAssertTrue(failure(other).contains("made for another model"), failure(other))
    let size = try write(pair(inputs: 1536))
    XCTAssertTrue(failure(size).contains("2048 x 1536, not 2048 x 2048"), failure(size))
    // One layer too many is enough: nothing may be dropped in silence.
    let extra = try write(pair().merging(pair("diffusion_model.blocks.28.mlp.layer1")) { $1 })
    XCTAssertTrue(failure(extra).contains("blocks_28_mlp_layer1"), failure(extra))
    let stray = try write(pair().merging(["note": MLXArray.ones([2])]) { $1 })
    XCTAssertTrue(failure(stray).contains("\"note\""), failure(stray))
    let encoder = try write(pair().merging(pair("lora_te_layers_0_mlp_up_proj")) { $1 })
    XCTAssertTrue(failure(encoder).contains("text encoder"), failure(encoder))
  }

  func testBrokenPairsAreRefused() throws {
    var tensors = pair()
    tensors["\(Self.query).lora_B.weight"] = nil
    XCTAssertTrue(failure(try write(tensors)).contains("incomplete"))
    tensors["\(Self.query).lora_B.weight"] = MLXArray.ones([2048, 3])
    XCTAssertTrue(failure(try write(tensors)).contains("shapes"))
    tensors = pair()
    tensors["lora_unet_blocks_0_cross_attn_q_proj.lora_down.weight"] = MLXArray.ones([2, 2048])
    XCTAssertTrue(failure(try write(tensors)).contains("twice"))
    XCTAssertTrue(failure(try write(pair(value: .nan))).contains("not numbers"))
    tensors = pair()
    tensors["\(Self.query).alpha"] = MLXArray(Float.infinity)
    XCTAssertTrue(failure(try write(tensors)).contains("not numbers"))
  }

  /// Headers no well-behaved writer makes. None may trap or reach MLX.
  func testHostileHeadersAreRefused() throws {
    func file(_ header: String, length: UInt64? = nil, data: Int = 0, ext: String = "safetensors")
      throws -> URL
    {
      let body = Data(header.utf8)
      let count = length ?? UInt64(body.count)
      let url = folder.appending(path: "\(UUID()).\(ext)")
      try (Data((0..<8).map { UInt8(truncatingIfNeeded: count >> (8 * $0)) }) + body
        + Data(count: data)).write(to: url)
      return url
    }
    func entry(_ body: String) -> String { #"{"\#(Self.query).lora_A.weight":{\#(body)}}"# }
    let cases: [(String, URL)] = [
      ("short", try file("", length: 0)),
      ("huge length", try file("{}", length: .max)),
      ("length past the end", try file("{}", length: 3)),
      ("not JSON", try file("nope")),
      ("array", try file("[1]")),
      ("no tensors", try file("{}")),
      ("bad dtype", try file(entry(#""dtype":"I8","shape":[1,1],"data_offsets":[0,1]"#), data: 1)),
      ("past the data", try file(entry(#""dtype":"F32","shape":[1,1],"data_offsets":[0,4]"#))),
      ("backwards", try file(entry(#""dtype":"F32","shape":[1,1],"data_offsets":[4,0]"#), data: 4)),
      ("negative", try file(entry(#""dtype":"F32","shape":[1,1],"data_offsets":[-4,0]"#), data: 4)),
      ("size", try file(entry(#""dtype":"F32","shape":[1,2],"data_offsets":[0,4]"#), data: 4)),
      ("overflow", try file(entry(
        #""dtype":"F32","shape":[4611686018427387904,4],"data_offsets":[0,0]"#))),
      ("zero side", try file(entry(#""dtype":"F32","shape":[0,2048],"data_offsets":[0,0]"#))),
    ]
    for (label, url) in cases {
      XCTAssertThrowsError(try AnimaLoRAFile(url: url), label) {
        XCTAssertTrue($0 is AnimaLoRAError, "\(label): \($0)")
      }
    }
    let overlap = """
      {"\(Self.query).lora_A.weight":{"dtype":"F16","shape":[1,2048],"data_offsets":[0,4096]},\
      "\(Self.query).lora_B.weight":{"dtype":"F16","shape":[2048,1],"data_offsets":[2048,6144]}}
      """
    XCTAssertTrue(failure(try file(overlap, data: 6144)).contains("overlap"))
    XCTAssertTrue(failure(try file("{}", ext: "ckpt")).contains("only .safetensors"))
    XCTAssertTrue(failure(folder.appending(path: "gone.safetensors")).contains("cannot be opened"))
    let directory = folder.appending(path: "dir.safetensors")
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    XCTAssertTrue(failure(directory).contains("cannot be opened"))
  }

  // MARK: - Applying

  /// A one-block model at the real width, and the same compiled step the
  /// pipeline uses.
  private struct Rig {
    let transformer = AnimaTransformer(blockCount: 1)
    let adapter = AnimaTextAdapter(vocabSize: 8, blockCount: 1)
    let stack = AnimaLoRAStack()
    let inputs: [MLXArray]
    var step: AnimaPipeline.Step

    init() {
      MLXRandom.seed(5)
      let rope = AnimaRoPETable(gridHeight: 2, gridWidth: 2)
      inputs = [
        MLXRandom.normal([1, 16, 4, 4]), MLXArray([Float(0.5)]), MLXRandom.normal([1, 3, 1024]),
        rope.cos, rope.sin,
      ]
      eval(transformer.parameters(), adapter.parameters(), inputs)
      step = AnimaPipeline.compiledStep(transformer)
    }

    mutating func draw(_ loras: [AnimaLoRA]) throws -> [Float] {
      if try stack.apply(loras, transformer: transformer, adapter: adapter) {
        step = AnimaPipeline.compiledStep(transformer)
      }
      return step(inputs)[0].asArray(Float.self)
    }
  }

  private func distance(_ a: [Float], _ b: [Float]) -> Float {
    zip(a, b).map { abs($0 - $1) }.max() ?? .infinity
  }

  func testLoRAsComeAndGoThroughTheCompiledStep() throws {
    let a = try write(pair(value: 0.02), as: "a")
    let b = try write(pair("lora_unet_blocks_0_mlp_layer2", inputs: 8192, value: 0.02)
      .reduce(into: [:]) {
        $0[$1.key.replacingOccurrences(of: "lora_A", with: "lora_down")
          .replacingOccurrences(of: "lora_B", with: "lora_up")] = $1.value
      }, as: "b")
    var rig = Rig()
    let plain = try rig.draw([])
    XCTAssertEqual(try rig.draw([AnimaLoRA(url: a, strength: 0)]), plain)

    let withA = try rig.draw([AnimaLoRA(url: a)])
    XCTAssertGreaterThan(distance(withA, plain), 1e-4)
    let weaker = try rig.draw([AnimaLoRA(url: a, strength: 0.5)])
    XCTAssertGreaterThan(distance(weaker, withA), 1e-5)
    XCTAssertGreaterThan(distance(weaker, plain), 1e-5)
    let both = try rig.draw([AnimaLoRA(url: a), AnimaLoRA(url: b)])
    XCTAssertGreaterThan(distance(both, withA), 1e-5)
    XCTAssertEqual(try rig.draw([AnimaLoRA(url: a)]), withA)
    XCTAssertEqual(try rig.draw([]), plain)
  }

  /// A bad file must not leave half of a change behind.
  func testAFailedChangeKeepsTheModel() throws {
    let good = AnimaLoRA(url: try write(pair(value: 0.02), as: "good"))
    let bad = AnimaLoRA(url: try write(pair(inputs: 1536), as: "bad"))
    var rig = Rig()
    let before = try rig.draw([good])
    XCTAssertThrowsError(try rig.draw([good, bad]))
    XCTAssertEqual(rig.stack.active, [good])
    XCTAssertEqual(try rig.draw([good]), before)
  }

  func testAReplacedFileIsReadAgain() throws {
    var rig = Rig()
    let url = try write(pair(value: 0.02))
    let first = try rig.draw([AnimaLoRA(url: url)])
    _ = try write(pair(rank: 3, value: 0.02))
    XCTAssertGreaterThan(distance(try rig.draw([AnimaLoRA(url: url)]), first), 1e-5)
  }

  /// Two LoRAs on one 8-bit layer, against the formula written out.
  func testLayerMathOnAQuantizedBase() {
    MLXRandom.seed(9)
    let base = QuantizedLinear(
      weight: MLXRandom.normal([128, 64]), bias: nil, groupSize: 64, bits: 8)
    func factors(_ rank: Int, _ scale: Float) -> AnimaLoRAFile.Layer {
      .init(down: MLXRandom.normal([rank, 64]), up: MLXRandom.normal([128, rank]), scale: scale)
    }
    let (a, b) = (factors(2, 0.5), factors(3, 1))
    let layer = AnimaLoRALinear(base: base, layers: [(a, strength: 0.8), (b, strength: -2)])
    let x = MLXRandom.normal([4, 64])
    let expected = base(x) + matmul(matmul(x, a.down.T), a.up.T) * Float(0.4)
      - matmul(matmul(x, b.down.T), b.up.T) * Float(2)
    XCTAssertLessThan(abs(layer(x) - expected).max().item(Float.self), 1e-3)
    XCTAssertEqual(layer(x.asType(.bfloat16)).dtype, base(x.asType(.bfloat16)).dtype)
  }

  func testStrengthAndCountLimits() {
    func check(_ loras: [AnimaLoRA]) throws {
      try AnimaPipeline.validate(AnimaGenerationRequest(prompt: "x", seed: 1, model: "", loras: loras))
    }
    let url = URL(fileURLWithPath: "/x.safetensors")
    XCTAssertNoThrow(try check([AnimaLoRA(url: url, strength: -4)]))
    for strength in [Float.nan, .infinity, 4.01] {
      XCTAssertThrowsError(try check([AnimaLoRA(url: url, strength: strength)]))
    }
    XCTAssertThrowsError(try check(Array(repeating: AnimaLoRA(url: url), count: 9)))
  }

  func testPNGNamesTheLoRAsAndNothingElse() throws {
    let pixels = MLXArray.ones([1, 3, 16, 16])
    func description(_ loras: [AnimaLoRA]) throws -> String? {
      let png = try AnimaImageIO.pngData(from: pixels, note: AnimaLoRA.note(for: loras))
      XCTAssertNil(png.range(of: Data("/Users/someone".utf8)))
      let source = try XCTUnwrap(CGImageSourceCreateWithData(png as CFData, nil))
      let all = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
      let text = all?[kCGImagePropertyPNGDictionary] as? [CFString: Any]
      return text?[kCGImagePropertyPNGDescription] as? String
    }
    let folder = URL(fileURLWithPath: "/Users/someone/loras")
    let flat = AnimaLoRA(url: folder.appendingPathComponent("16.5flat 1V.safetensors"), strength: 0.6)
    let other = AnimaLoRA(url: folder.appendingPathComponent("\u{753B}.safetensors"), strength: 1)
    let off = AnimaLoRA(url: folder.appendingPathComponent("off.safetensors"), strength: 0)
    XCTAssertEqual(try description([flat, off, other]), "LoRA: 16.5flat 1V (0.6), \u{753B} (1.0)")
    XCTAssertNil(try description([off]))
    // The plain file must stay byte for byte what it was before LoRAs.
    XCTAssertEqual(
      try AnimaImageIO.pngData(from: pixels, note: AnimaLoRA.note(for: [off])),
      try AnimaImageIO.pngData(from: pixels))
  }
}
