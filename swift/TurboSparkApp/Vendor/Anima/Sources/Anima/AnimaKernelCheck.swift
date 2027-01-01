import MLX

/// Runs one GPU kernel out of the Metal library, so a build whose library is
/// missing or does not load fails here and not in a user's first image.
///
/// Matrix times vector, because MLX keeps that kernel in the library. It
/// compiles matrix times matrix from source on GPUs it takes for M5-class,
/// which says nothing about the library and fails on GitHub's macOS 26 runners.
public enum AnimaKernelCheck {
  /// The GPU as Metal names it, which decides the kernels MLX picks.
  public static var gpu: String { GPU.deviceInfo().architecture }

  public static func passes() -> Bool {
    let product = matmul(MLXArray.ones([8, 8]), MLXArray.ones([8]))
    eval(product)
    return product.shape == [8] && product.asArray(Float.self).allSatisfy { $0 == 8 }
  }
}
