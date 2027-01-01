import MLX

/// Runs one GPU kernel, so a build whose Metal library is missing or does not
/// load fails here and not in a user's first image.
public enum AnimaKernelCheck {
  public static func passes() -> Bool {
    let product = matmul(MLXArray.ones([8, 8]), MLXArray.ones([8, 8]))
    eval(product)
    return product.asArray(Float.self).allSatisfy { $0 == 8 }
  }
}
