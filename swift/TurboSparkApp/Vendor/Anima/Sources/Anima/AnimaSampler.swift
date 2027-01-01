import Foundation
import MLX
import MLXRandom

/// ComfyUI's "simple" schedule on Anima's flow sampling: every
/// (1000 / steps)-th point of the shifted 1000-step training grid, counted
/// from the top, then 0. The model's timestep is the sigma itself.
enum AnimaSchedule {
  static let trainSteps = 1000
  static let shift: Float = 3

  static func shifted(_ t: Float) -> Float { shift * t / (1 + (shift - 1) * t) }

  static func sigmas(steps: Int) throws -> [Float] {
    guard (1...trainSteps).contains(steps) else { throw AnimaPipelineError.invalidSteps(steps) }
    let stride = Double(trainSteps) / Double(steps)
    return (0..<steps).map {
      shifted(Float(trainSteps - Int(Double($0) * stride)) / Float(trainSteps))
    } + [0]
  }
}

/// The two samplers the model card names. Both cost one forward per step.
public enum AnimaSampler: String, Sendable, CaseIterable {
  /// The card's default. Fewer fake signatures than Euler in our small
  /// comparison (docs/ANIMA_PHASE0.md).
  case erSDE = "er_sde"
  case euler
}

/// One ER-SDE step written as weights on the tensors it mixes:
/// `x' = x * latents + denoised * d0 + first * d1 + second * d2 + noise * n`.
struct AnimaERSDEStep {
  var latents = 0.0
  var denoised = 1.0
  var first = 0.0
  var second = 0.0
  var noise = 0.0
  /// Divisors that turn differences of predictions into derivatives.
  var firstSpan = 1.0
  var secondSpan = 1.0
}

/// ComfyUI's er_sde (ER-SDE-Solver-3, arXiv 2309.06169) for a flow model,
/// where lambda = sigma / (1 - sigma) and alpha = 1 - sigma. Lambda is
/// infinite at sigma 1, so the first sigma moves 1e-4 down the schedule.
struct AnimaERSDE {
  static let points = 200

  let sigmas: [Float]
  let steps: [AnimaERSDEStep]
  private var key: MLXArray
  private var previous: MLXArray?
  private var previousFirst: MLXArray?

  init(sigmas schedule: [Float], seed: UInt64) {
    var sigmas = schedule
    if sigmas[0] >= 1 { sigmas[0] = AnimaSchedule.shifted(Float(1.0 - 1e-4)) }
    self.sigmas = sigmas
    steps = Self.coefficients(sigmas.map(Double.init))
    key = MLXRandom.key(seed ^ 0xA41A)
  }

  static func coefficients(_ sigmas: [Double]) -> [AnimaERSDEStep] {
    func scale(_ x: Double) -> Double { x * (exp(pow(x, 0.3)) + 10) }
    let lambdas = sigmas.map { $0 / (1 - $0) }
    return (0..<(sigmas.count - 1)).map { i in
      var step = AnimaERSDEStep()
      // The last step returns the prediction itself.
      guard sigmas[i + 1] > 0 else { return step }
      let (from, to) = (lambdas[i], lambdas[i + 1])
      let alpha = 1 - sigmas[i + 1]
      let ratio = scale(to) / scale(from)
      step.latents = alpha / (1 - sigmas[i]) * ratio
      step.denoised = alpha * (1 - ratio)
      if i >= 1 {
        let delta = to - from
        let width = -delta / Double(points)
        let positions = (0..<points).map { to + Double($0) * width }
        step.first = alpha * (delta + positions.reduce(0) { $0 + 1 / scale($1) } * width * scale(to))
        step.firstSpan = from - lambdas[i - 1]
        if i >= 2 {
          let integral = positions.reduce(0) { $0 + ($1 - from) / scale($1) } * width
          step.second = alpha * (delta * delta / 2 + integral * scale(to))
          step.secondSpan = (from - lambdas[i - 2]) / 2
        }
      }
      step.noise = alpha * max(to * to - from * from * ratio * ratio, 0).squareRoot()
      return step
    }
  }

  mutating func advance(_ index: Int, latents: MLXArray, denoised: MLXArray) -> MLXArray {
    let step = steps[index]
    defer { previous = denoised }
    guard index + 1 < steps.count else { return denoised }
    var next = Float(step.latents) * latents + Float(step.denoised) * denoised
    if let previous {
      let first = (denoised - previous) / Float(step.firstSpan)
      next = next + Float(step.first) * first
      if let previousFirst {
        next = next + Float(step.second) * ((first - previousFirst) / Float(step.secondSpan))
      }
      previousFirst = first
    }
    // The step noise has its own key stream, apart from the starting noise.
    let (rest, draw) = MLXRandom.split(key: key)
    key = rest
    return next + Float(step.noise) * MLXRandom.normal(latents.shape, key: draw)
  }
}
