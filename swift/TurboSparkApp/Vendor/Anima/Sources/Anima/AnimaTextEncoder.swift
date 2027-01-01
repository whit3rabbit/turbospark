import Foundation
import MLX
import MLXFast
import MLXNN

/// Qwen3-0.6B-Base, run with its final norm. The activations set the compute
/// dtype, so float32 embeddings run the bfloat16 weights in float32.
final class AnimaTextEncoder: Module {
  @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
  @ModuleInfo(key: "layers") var layers: [AnimaQwenLayer]
  @ModuleInfo(key: "norm") var norm: RMSNorm

  init(vocabSize: Int = 151_936, dim: Int = 1024, layerCount: Int = 28) {
    self._embedTokens.wrappedValue = Embedding(embeddingCount: vocabSize, dimensions: dim)
    self._layers.wrappedValue = (0..<layerCount).map { _ in AnimaQwenLayer(dim: dim) }
    self._norm.wrappedValue = RMSNorm(dimensions: dim, eps: 1e-6)
  }

  func callAsFunction(_ ids: MLXArray) -> MLXArray {
    var hidden = embedTokens(ids).asType(.float32)
    for layer in layers { hidden = layer(hidden) }
    return norm(hidden)
  }
}

final class AnimaQwenLayer: Module {
  @ModuleInfo(key: "self_attn") var attention: AnimaQwenAttention
  @ModuleInfo(key: "mlp") var mlp: AnimaQwenMLP
  @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
  @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm

  init(dim: Int) {
    self._attention.wrappedValue = AnimaQwenAttention(dim: dim, heads: 16, kvHeads: 8, headDim: 128)
    self._mlp.wrappedValue = AnimaQwenMLP(dim: dim, hidden: 3 * dim)
    self._inputNorm.wrappedValue = RMSNorm(dimensions: dim, eps: 1e-6)
    self._postNorm.wrappedValue = RMSNorm(dimensions: dim, eps: 1e-6)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let hidden = x + attention(inputNorm(x))
    return hidden + mlp(postNorm(hidden))
  }
}

final class AnimaQwenAttention: Module {
  @ModuleInfo(key: "q_proj") var qProj: Linear
  @ModuleInfo(key: "k_proj") var kProj: Linear
  @ModuleInfo(key: "v_proj") var vProj: Linear
  @ModuleInfo(key: "o_proj") var oProj: Linear
  @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
  @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

  private let heads: Int
  private let kvHeads: Int
  private let headDim: Int

  init(dim: Int, heads: Int, kvHeads: Int, headDim: Int) {
    self.heads = heads
    self.kvHeads = kvHeads
    self.headDim = headDim
    self._qProj.wrappedValue = Linear(dim, heads * headDim, bias: false)
    self._kProj.wrappedValue = Linear(dim, kvHeads * headDim, bias: false)
    self._vProj.wrappedValue = Linear(dim, kvHeads * headDim, bias: false)
    self._oProj.wrappedValue = Linear(heads * headDim, dim, bias: false)
    self._qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: 1e-6)
    self._kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: 1e-6)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let (batch, length) = (x.dim(0), x.dim(1))
    func rope(_ value: MLXArray) -> MLXArray {
      MLXFast.RoPE(
        value.transposed(0, 2, 1, 3), dimensions: headDim, traditional: false,
        base: 1_000_000, scale: 1, offset: 0)
    }
    let q = rope(qNorm(qProj(x).reshaped(batch, length, heads, headDim)))
    let k = rope(kNorm(kProj(x).reshaped(batch, length, kvHeads, headDim)))
    let v = vProj(x).reshaped(batch, length, kvHeads, headDim).transposed(0, 2, 1, 3)
    let out = MLXFast.scaledDotProductAttention(
      queries: q, keys: k, values: v, scale: pow(Float(headDim), -0.5), mask: .causal)
    return oProj(out.transposed(0, 2, 1, 3).reshaped(batch, length, -1))
  }
}

final class AnimaQwenMLP: Module {
  @ModuleInfo(key: "gate_proj") var gateProj: Linear
  @ModuleInfo(key: "down_proj") var downProj: Linear
  @ModuleInfo(key: "up_proj") var upProj: Linear

  init(dim: Int, hidden: Int) {
    self._gateProj.wrappedValue = Linear(dim, hidden, bias: false)
    self._downProj.wrappedValue = Linear(hidden, dim, bias: false)
    self._upProj.wrappedValue = Linear(dim, hidden, bias: false)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    downProj(silu(gateProj(x)) * upProj(x))
  }
}
