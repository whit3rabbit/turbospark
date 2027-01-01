import Foundation
import MLX
import MLXFast
import MLXNN

/// Rotary table for one latent size: `[tokens, headDim / 2]`, float32.
struct AnimaRoPETable {
  let cos: MLXArray
  let sin: MLXArray

  /// Cosmos-Predict2 3D rotary embedding. The head splits into time, height
  /// and width bands, and the spatial bands are stretched by an NTK factor
  /// of 4. An image has one frame, so the time band never rotates.
  init(gridHeight: Int, gridWidth: Int, headDim: Int = 128) {
    let spatialDim = headDim / 6 * 2
    let temporalPairs = (headDim - 2 * spatialDim) / 2
    let base = 10_000 * pow(4.0, Double(spatialDim) / Double(spatialDim - 2))
    let frequencies = stride(from: 0, to: spatialDim, by: 2).map {
      1 / pow(base, Double($0) / Double(spatialDim))
    }
    var angles: [Float] = []
    angles.reserveCapacity(gridHeight * gridWidth * headDim / 2)
    let still = [Float](repeating: 0, count: temporalPairs)
    for row in 0..<gridHeight {
      for column in 0..<gridWidth {
        angles += still
        angles += frequencies.map { Float(Double(row) * $0) }
        angles += frequencies.map { Float(Double(column) * $0) }
      }
    }
    let table = MLXArray(angles, [gridHeight * gridWidth, headDim / 2])
    cos = MLX.cos(table)
    sin = MLX.sin(table)
  }

  /// `x` is `[batch, tokens, heads, headDim]`. Pair k rotates elements k and
  /// k + headDim / 2, in float32 as the reference does.
  static func rotate(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
    let halves = x.asType(.float32).split(parts: 2, axis: -1)
    let c = cos.expandedDimensions(axis: 1)
    let s = sin.expandedDimensions(axis: 1)
    return concatenated(
      [halves[0] * c - halves[1] * s, halves[0] * s + halves[1] * c], axis: -1
    ).asType(x.dtype)
  }
}

/// The Cosmos-Predict2 2B transformer. The text adapter the checkpoint
/// stores beside it runs once per prompt and is a separate module here.
final class AnimaTransformer: Module {
  @ModuleInfo(key: "x_embedder") var patchEmbed: Linear
  @ModuleInfo(key: "t_embedder") var timeEmbed: AnimaTimeEmbedding
  @ModuleInfo(key: "t_embedding_norm") var timeNorm: RMSNorm
  @ModuleInfo(key: "blocks") var blocks: [AnimaBlock]
  @ModuleInfo(key: "final_layer") var finalLayer: AnimaFinalLayer

  private let dim: Int

  init(dim: Int = 2048, heads: Int = 16, blockCount: Int = 28, contextDim: Int = 1024) {
    self.dim = dim
    let patch = AnimaModelMetadata.patchSize * AnimaModelMetadata.patchSize
    let channels = AnimaModelMetadata.latentChannels
    self._patchEmbed.wrappedValue = Linear((channels + 1) * patch, dim, bias: false)
    self._timeEmbed.wrappedValue = AnimaTimeEmbedding(dim: dim)
    self._timeNorm.wrappedValue = RMSNorm(dimensions: dim, eps: 1e-6)
    self._blocks.wrappedValue = (0..<blockCount).map { _ in
      AnimaBlock(dim: dim, heads: heads, contextDim: contextDim)
    }
    self._finalLayer.wrappedValue = AnimaFinalLayer(dim: dim, outDim: channels * patch)
  }

  /// Flow velocity for `latents` `[1, 16, H, W]` at `sigma` `[1]`. The
  /// dtype of `context` sets the compute dtype.
  func callAsFunction(
    latents: MLXArray, sigma: MLXArray, context: MLXArray, cos: MLXArray, sin: MLXArray
  ) -> MLXArray {
    let dtype = context.dtype
    var x = patchEmbed(Self.patchify(latents.asType(dtype)))
    let sinusoid = Self.timestepSinusoid(sigma, dim: dim).asType(dtype)
    let shared = timeEmbed(sinusoid).expandedDimensions(axis: 1)
    let embedding = timeNorm(sinusoid).expandedDimensions(axis: 1)
    for block in blocks {
      x = block(x, embedding: embedding, shared: shared, context: context, cos: cos, sin: sin)
    }
    x = finalLayer(x, embedding: embedding, shared: shared)
    return Self.unpatchify(x, height: latents.dim(2), width: latents.dim(3))
  }

  /// 2x2 patches of the latent plus an all-zero padding-mask channel, each
  /// flattened as (channel, y, x).
  static func patchify(_ latents: MLXArray) -> MLXArray {
    let (batch, height, width) = (latents.dim(0), latents.dim(2), latents.dim(3))
    let p = AnimaModelMetadata.patchSize
    let mask = MLXArray.zeros([batch, 1, height, width], dtype: latents.dtype)
    return concatenated([latents, mask], axis: 1)
      .reshaped(batch, -1, height / p, p, width / p, p)
      .transposed(0, 2, 4, 1, 3, 5)
      .reshaped(batch, (height / p) * (width / p), -1)
  }

  /// Output features are ordered (y, x, channel), unlike the input patches.
  static func unpatchify(_ x: MLXArray, height: Int, width: Int) -> MLXArray {
    let p = AnimaModelMetadata.patchSize
    let channels = AnimaModelMetadata.latentChannels
    return x.reshaped(x.dim(0), height / p, width / p, p, p, channels)
      .transposed(0, 5, 1, 3, 2, 4)
      .reshaped(x.dim(0), channels, height, width)
  }

  static func timestepSinusoid(_ sigma: MLXArray, dim: Int) -> MLXArray {
    let half = dim / 2
    let steps = MLXArray((0..<half).map { Float($0) })
    let frequencies = MLX.exp(steps * (-Float(log(10_000.0))) / Float(half))
    let phase = sigma.asType(.float32).expandedDimensions(axis: 1) * frequencies
    return concatenated([MLX.cos(phase), MLX.sin(phase)], axis: -1)
  }
}

/// The MLP output is the AdaLN term every block adds to its own low-rank
/// projection.
final class AnimaTimeEmbedding: Module {
  @ModuleInfo(key: "linear_1") var linear1: Linear
  @ModuleInfo(key: "linear_2") var linear2: Linear

  init(dim: Int) {
    self._linear1.wrappedValue = Linear(dim, dim, bias: false)
    self._linear2.wrappedValue = Linear(dim, 3 * dim, bias: false)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray { linear2(silu(linear1(x))) }
}

final class AnimaModulation: Module {
  @ModuleInfo(key: "down") var down: Linear
  @ModuleInfo(key: "up") var up: Linear
  private let chunks: Int

  init(dim: Int, chunks: Int, rank: Int = 256) {
    self.chunks = chunks
    self._down.wrappedValue = Linear(dim, rank, bias: false)
    self._up.wrappedValue = Linear(rank, chunks * dim, bias: false)
  }

  /// Shift, scale and (for three chunks) gate.
  func callAsFunction(_ embedding: MLXArray, shared: MLXArray) -> [MLXArray] {
    let own = up(down(silu(embedding)))
    return (own + shared[.ellipsis, ..<own.dim(-1)]).split(parts: chunks, axis: -1)
  }

  static func modulate(_ x: MLXArray, shift: MLXArray, scale: MLXArray) -> MLXArray {
    MLXFast.layerNorm(x, eps: 1e-6) * (1 + scale) + shift
  }
}

final class AnimaBlock: Module {
  @ModuleInfo(key: "self_attn") var selfAttention: AnimaAttention
  @ModuleInfo(key: "cross_attn") var crossAttention: AnimaAttention
  @ModuleInfo(key: "mlp") var mlp: AnimaFeedForward
  @ModuleInfo(key: "adaln_modulation_self_attn") var selfModulation: AnimaModulation
  @ModuleInfo(key: "adaln_modulation_cross_attn") var crossModulation: AnimaModulation
  @ModuleInfo(key: "adaln_modulation_mlp") var mlpModulation: AnimaModulation

  init(dim: Int, heads: Int, contextDim: Int) {
    self._selfAttention.wrappedValue = AnimaAttention(dim: dim, contextDim: dim, heads: heads)
    self._crossAttention.wrappedValue = AnimaAttention(
      dim: dim, contextDim: contextDim, heads: heads)
    self._mlp.wrappedValue = AnimaFeedForward(dim: dim)
    self._selfModulation.wrappedValue = AnimaModulation(dim: dim, chunks: 3)
    self._crossModulation.wrappedValue = AnimaModulation(dim: dim, chunks: 3)
    self._mlpModulation.wrappedValue = AnimaModulation(dim: dim, chunks: 3)
  }

  func callAsFunction(
    _ input: MLXArray, embedding: MLXArray, shared: MLXArray, context: MLXArray,
    cos: MLXArray, sin: MLXArray
  ) -> MLXArray {
    var m = selfModulation(embedding, shared: shared)
    var h = AnimaModulation.modulate(input, shift: m[0], scale: m[1])
    var x = input + m[2] * selfAttention(h, context: h, rope: (cos, sin))

    m = crossModulation(embedding, shared: shared)
    h = AnimaModulation.modulate(x, shift: m[0], scale: m[1])
    x = x + m[2] * crossAttention(h, context: context, rope: nil)

    m = mlpModulation(embedding, shared: shared)
    h = AnimaModulation.modulate(x, shift: m[0], scale: m[1])
    return x + m[2] * mlp(h)
  }
}

final class AnimaAttention: Module {
  @ModuleInfo(key: "q_proj") var qProj: Linear
  @ModuleInfo(key: "k_proj") var kProj: Linear
  @ModuleInfo(key: "v_proj") var vProj: Linear
  @ModuleInfo(key: "output_proj") var outProj: Linear
  @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
  @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

  private let heads: Int
  private let headDim: Int

  init(dim: Int, contextDim: Int, heads: Int) {
    self.heads = heads
    self.headDim = dim / heads
    self._qProj.wrappedValue = Linear(dim, dim, bias: false)
    self._kProj.wrappedValue = Linear(contextDim, dim, bias: false)
    self._vProj.wrappedValue = Linear(contextDim, dim, bias: false)
    self._outProj.wrappedValue = Linear(dim, dim, bias: false)
    self._qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: 1e-6)
    self._kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: 1e-6)
  }

  func callAsFunction(
    _ x: MLXArray, context: MLXArray, rope: (cos: MLXArray, sin: MLXArray)?
  ) -> MLXArray {
    let (batch, length) = (x.dim(0), x.dim(1))
    func split(_ value: MLXArray) -> MLXArray { value.reshaped(batch, -1, heads, headDim) }
    var q = qNorm(split(qProj(x)))
    var k = kNorm(split(kProj(context)))
    let v = split(vProj(context))
    if let rope {
      q = AnimaRoPETable.rotate(q, cos: rope.cos, sin: rope.sin)
      k = AnimaRoPETable.rotate(k, cos: rope.cos, sin: rope.sin)
    }
    let out = MLXFast.scaledDotProductAttention(
      queries: q.transposed(0, 2, 1, 3), keys: k.transposed(0, 2, 1, 3),
      values: v.transposed(0, 2, 1, 3), scale: pow(Float(headDim), -0.5), mask: .none)
    return outProj(out.transposed(0, 2, 1, 3).reshaped(batch, length, -1))
  }
}

final class AnimaFeedForward: Module {
  @ModuleInfo(key: "layer1") var layer1: Linear
  @ModuleInfo(key: "layer2") var layer2: Linear

  init(dim: Int) {
    self._layer1.wrappedValue = Linear(dim, 4 * dim, bias: false)
    self._layer2.wrappedValue = Linear(4 * dim, dim, bias: false)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray { layer2(gelu(layer1(x))) }
}

final class AnimaFinalLayer: Module {
  @ModuleInfo(key: "adaln_modulation") var modulation: AnimaModulation
  @ModuleInfo(key: "linear") var linear: Linear

  init(dim: Int, outDim: Int) {
    self._modulation.wrappedValue = AnimaModulation(dim: dim, chunks: 2)
    self._linear.wrappedValue = Linear(dim, outDim, bias: false)
  }

  func callAsFunction(_ x: MLXArray, embedding: MLXArray, shared: MLXArray) -> MLXArray {
    let m = modulation(embedding, shared: shared)
    return linear(AnimaModulation.modulate(x, shift: m[0], scale: m[1]))
  }
}
