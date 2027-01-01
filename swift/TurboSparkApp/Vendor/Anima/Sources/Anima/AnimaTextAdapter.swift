import Foundation
import MLX
import MLXFast
import MLXNN

/// Turns the Qwen3 states into the transformer's text context: embeddings of
/// the prompt's T5 ids attend to the Qwen3 states through six blocks. It
/// runs in the dtype of the source states.
final class AnimaTextAdapter: Module {
  @ModuleInfo(key: "embed") var embed: Embedding
  @ModuleInfo(key: "blocks") var blocks: [AnimaAdapterBlock]
  @ModuleInfo(key: "out_proj") var outProj: Linear
  @ModuleInfo(key: "norm") var norm: RMSNorm

  init(vocabSize: Int = 32_128, dim: Int = 1024, blockCount: Int = 6) {
    self._embed.wrappedValue = Embedding(embeddingCount: vocabSize, dimensions: dim)
    self._blocks.wrappedValue = (0..<blockCount).map { _ in AnimaAdapterBlock(dim: dim) }
    self._outProj.wrappedValue = Linear(dim, dim)
    self._norm.wrappedValue = RMSNorm(dimensions: dim, eps: 1e-6)
  }

  /// Returns the padded context the transformer attends to.
  func context(source: MLXArray, t5Ids: MLXArray, weights: MLXArray?) -> MLXArray {
    var x = embed(t5Ids).asType(source.dtype)
    for block in blocks { x = block(x, source: source) }
    x = norm(outProj(x))
    if let weights { x = x * weights.asType(x.dtype).reshaped(1, -1, 1) }
    let missing = AnimaModelMetadata.contextLength - x.dim(1)
    if missing > 0 {
      x = padded(x, widths: [0, [0, missing], 0])
    }
    return x
  }
}

final class AnimaAdapterBlock: Module {
  @ModuleInfo(key: "norm_self_attn") var selfNorm: RMSNorm
  @ModuleInfo(key: "self_attn") var selfAttention: AnimaAdapterAttention
  @ModuleInfo(key: "norm_cross_attn") var crossNorm: RMSNorm
  @ModuleInfo(key: "cross_attn") var crossAttention: AnimaAdapterAttention
  @ModuleInfo(key: "norm_mlp") var mlpNorm: RMSNorm
  @ModuleInfo(key: "mlp") var mlp: AnimaAdapterMLP

  init(dim: Int) {
    self._selfNorm.wrappedValue = RMSNorm(dimensions: dim, eps: 1e-6)
    self._selfAttention.wrappedValue = AnimaAdapterAttention(dim: dim, heads: 16)
    self._crossNorm.wrappedValue = RMSNorm(dimensions: dim, eps: 1e-6)
    self._crossAttention.wrappedValue = AnimaAdapterAttention(dim: dim, heads: 16)
    self._mlpNorm.wrappedValue = RMSNorm(dimensions: dim, eps: 1e-6)
    self._mlp.wrappedValue = AnimaAdapterMLP(dim: dim)
  }

  func callAsFunction(_ input: MLXArray, source: MLXArray) -> MLXArray {
    let normed = selfNorm(input)
    var x = input + selfAttention(normed, context: normed)
    x = x + crossAttention(crossNorm(x), context: source)
    return x + mlp(mlpNorm(x))
  }
}

final class AnimaAdapterMLP: Module {
  @ModuleInfo(key: "fc1") var fc1: Linear
  @ModuleInfo(key: "fc2") var fc2: Linear

  init(dim: Int) {
    self._fc1.wrappedValue = Linear(dim, 4 * dim)
    self._fc2.wrappedValue = Linear(4 * dim, dim)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray { fc2(gelu(fc1(x))) }
}

/// Query and key both rotate over their own positions, also when the key
/// comes from another sequence.
final class AnimaAdapterAttention: Module {
  @ModuleInfo(key: "q_proj") var qProj: Linear
  @ModuleInfo(key: "k_proj") var kProj: Linear
  @ModuleInfo(key: "v_proj") var vProj: Linear
  @ModuleInfo(key: "o_proj") var oProj: Linear
  @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
  @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

  private let heads: Int
  private let headDim: Int

  init(dim: Int, heads: Int) {
    self.heads = heads
    self.headDim = dim / heads
    self._qProj.wrappedValue = Linear(dim, dim, bias: false)
    self._kProj.wrappedValue = Linear(dim, dim, bias: false)
    self._vProj.wrappedValue = Linear(dim, dim, bias: false)
    self._oProj.wrappedValue = Linear(dim, dim, bias: false)
    self._qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: 1e-6)
    self._kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: 1e-6)
  }

  func callAsFunction(_ x: MLXArray, context: MLXArray) -> MLXArray {
    let (batch, length) = (x.dim(0), x.dim(1))
    func split(_ value: MLXArray) -> MLXArray {
      value.reshaped(batch, -1, heads, headDim)
    }
    func rope(_ value: MLXArray) -> MLXArray {
      MLXFast.RoPE(
        value.transposed(0, 2, 1, 3), dimensions: headDim, traditional: false,
        base: 10_000, scale: 1, offset: 0)
    }
    let out = MLXFast.scaledDotProductAttention(
      queries: rope(qNorm(split(qProj(x)))),
      keys: rope(kNorm(split(kProj(context)))),
      values: split(vProj(context)).transposed(0, 2, 1, 3),
      scale: pow(Float(headDim), -0.5), mask: .none)
    return oProj(out.transposed(0, 2, 1, 3).reshaped(batch, length, -1))
  }
}
