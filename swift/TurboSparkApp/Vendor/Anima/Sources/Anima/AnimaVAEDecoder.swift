import Foundation
import MLX
import MLXFast
import MLXNN

/// Single-frame decoder of the 16-channel Qwen-Image causal VAE.
///
/// The checkpoint stores 3D convolutions. With one frame, causal padding puts
/// two all-zero frames in front, so only the last temporal tap of a kernel
/// ever sees data. `AnimaWeights` keeps that tap and the decoder is a plain
/// 2D network: same result, a third of the convolution work. Tensors stay
/// `[batch, height, width, channels]` throughout.
final class AnimaVAEDecoder: Module {
  static let latentsMean: [Float] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
  ]
  static let latentsStd: [Float] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.916,
  ]

  @ModuleInfo(key: "post_quant_conv") var postQuantConv: Conv2d
  @ModuleInfo(key: "conv_in") var convIn: Conv2d
  @ModuleInfo(key: "mid_block") var midBlock: AnimaVAEMidBlock
  @ModuleInfo(key: "up_blocks") var upBlocks: [AnimaVAEUpBlock]
  @ModuleInfo(key: "norm_out") var normOut: AnimaVAENorm
  @ModuleInfo(key: "conv_out") var convOut: Conv2d

  override init() {
    self._postQuantConv.wrappedValue = Conv2d(inputChannels: 16, outputChannels: 16, kernelSize: 1)
    self._convIn.wrappedValue = Conv2d(
      inputChannels: 16, outputChannels: 384, kernelSize: 3, padding: 1)
    self._midBlock.wrappedValue = AnimaVAEMidBlock(dim: 384)
    self._upBlocks.wrappedValue = [
      AnimaVAEUpBlock(384, 384, upsample: true),
      AnimaVAEUpBlock(192, 384, upsample: true),
      AnimaVAEUpBlock(192, 192, upsample: true),
      AnimaVAEUpBlock(96, 96, upsample: false),
    ]
    self._normOut.wrappedValue = AnimaVAENorm(dim: 96)
    self._convOut.wrappedValue = Conv2d(
      inputChannels: 96, outputChannels: 3, kernelSize: 3, padding: 1)
  }

  /// Decodes `[1, 16, H, W]` latents to `[1, 3, 8H, 8W]` in `[-1, 1]`.
  /// Each block is evaluated on its own so its activations are released
  /// before the next, larger block allocates.
  func decode(_ latents: MLXArray, dtype: DType = .bfloat16) -> MLXArray {
    let scaled = latents.asType(.float32).transposed(0, 2, 3, 1)
      * MLXArray(Self.latentsStd) + MLXArray(Self.latentsMean)
    var x = midBlock(convIn(postQuantConv(scaled.asType(dtype))))
    eval(x)
    for block in upBlocks {
      x = block(x)
      eval(x)
      Memory.clearCache()
    }
    return convOut(silu(normOut(x))).transposed(0, 3, 1, 2)
  }
}

/// L2 normalization over channels times sqrt(channels), which is RMS norm.
final class AnimaVAENorm: Module {
  @ParameterInfo(key: "weight") var weight: MLXArray

  init(dim: Int) { self._weight.wrappedValue = MLXArray.ones([dim]) }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    MLXFast.rmsNorm(x, weight: weight, eps: 1e-12)
  }
}

final class AnimaVAEResBlock: Module {
  @ModuleInfo(key: "norm1") var norm1: AnimaVAENorm
  @ModuleInfo(key: "conv1") var conv1: Conv2d
  @ModuleInfo(key: "norm2") var norm2: AnimaVAENorm
  @ModuleInfo(key: "conv2") var conv2: Conv2d
  @ModuleInfo(key: "skip_conv") var skipConv: Conv2d?

  init(_ input: Int, _ output: Int) {
    self._norm1.wrappedValue = AnimaVAENorm(dim: input)
    self._conv1.wrappedValue = Conv2d(
      inputChannels: input, outputChannels: output, kernelSize: 3, padding: 1)
    self._norm2.wrappedValue = AnimaVAENorm(dim: output)
    self._conv2.wrappedValue = Conv2d(
      inputChannels: output, outputChannels: output, kernelSize: 3, padding: 1)
    self._skipConv.wrappedValue = input == output
      ? nil : Conv2d(inputChannels: input, outputChannels: output, kernelSize: 1)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let h = conv2(silu(norm2(conv1(silu(norm1(x))))))
    return h + (skipConv?(x) ?? x)
  }
}

final class AnimaVAEAttention: Module {
  @ModuleInfo(key: "norm") var norm: AnimaVAENorm
  @ModuleInfo(key: "to_qkv") var toQKV: Conv2d
  @ModuleInfo(key: "proj") var proj: Conv2d

  init(dim: Int) {
    self._norm.wrappedValue = AnimaVAENorm(dim: dim)
    self._toQKV.wrappedValue = Conv2d(inputChannels: dim, outputChannels: 3 * dim, kernelSize: 1)
    self._proj.wrappedValue = Conv2d(inputChannels: dim, outputChannels: dim, kernelSize: 1)
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    let channels = x.dim(3)
    let qkv = toQKV(norm(x)).reshaped(x.dim(0), 1, -1, 3 * channels).split(parts: 3, axis: -1)
    let out = MLXFast.scaledDotProductAttention(
      queries: qkv[0], keys: qkv[1], values: qkv[2], scale: pow(Float(channels), -0.5),
      mask: .none)
    return x + proj(out.reshaped(x.shape))
  }
}

final class AnimaVAEMidBlock: Module {
  @ModuleInfo(key: "resnets") var resnets: [AnimaVAEResBlock]
  @ModuleInfo(key: "attentions") var attentions: [AnimaVAEAttention]

  init(dim: Int) {
    self._resnets.wrappedValue = [AnimaVAEResBlock(dim, dim), AnimaVAEResBlock(dim, dim)]
    self._attentions.wrappedValue = [AnimaVAEAttention(dim: dim)]
  }

  func callAsFunction(_ x: MLXArray) -> MLXArray {
    resnets[1](attentions[0](resnets[0](x)))
  }
}

final class AnimaVAEUpBlock: Module {
  @ModuleInfo(key: "resnets") var resnets: [AnimaVAEResBlock]
  @ModuleInfo(key: "upsampler") var upsampler: Conv2d?

  init(_ input: Int, _ output: Int, upsample: Bool) {
    self._resnets.wrappedValue = [
      AnimaVAEResBlock(input, output), AnimaVAEResBlock(output, output),
      AnimaVAEResBlock(output, output),
    ]
    self._upsampler.wrappedValue = upsample
      ? Conv2d(inputChannels: output, outputChannels: output / 2, kernelSize: 3, padding: 1) : nil
  }

  func callAsFunction(_ input: MLXArray) -> MLXArray {
    var x = input
    for resnet in resnets { x = resnet(x) }
    guard let upsampler else { return x }
    return upsampler(repeated(repeated(x, count: 2, axis: 1), count: 2, axis: 2))
  }
}
