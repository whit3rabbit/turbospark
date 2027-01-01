import Anima
import Foundation

// `turbospark-image-mlx`: draws one image for `turbospark-image`, which cannot
// run MLX models itself. Not a user command. The caller checks the request and
// owns the output file; see crates/cli/src/image_mlx.rs for the other end.
//
// stdout carries `progress <stage> <completed> <total>` lines. Errors go to
// stderr with exit status 1.

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("error: \(message)\n".utf8))
    exit(1)
}

func report(_ progress: AnimaGenerationProgress) {
    let stage: String
    switch progress.stage {
    case .loadingModel, .loadingTextEncoder, .loadingTransformer, .loadingVAE: stage = "load"
    case .encodingText: stage = "text_encoder"
    case .denoising: stage = "transformer"
    case .decoding: stage = "vae_decoder"
    case .saving: stage = "png_encode"
    }
    print("progress \(stage) \(progress.stepIndex) \(progress.totalSteps)")
    fflush(stdout)
}

var arguments = Array(CommandLine.arguments.dropFirst())
if arguments == ["--self-test"] {
    FileHandle.standardError.write(Data("GPU: \(AnimaKernelCheck.gpu)\n".utf8))
    guard AnimaKernelCheck.passes() else { fail("MLX returned a wrong result") }
    print("ok")
    exit(0)
}

var values: [String: String] = [:]
var loras: [AnimaLoRA] = []
while let flag = arguments.first {
    guard arguments.count >= 2 else { fail("missing value for \(flag)") }
    if flag == "--lora" {
        // STRENGTH:PATH, so a colon in the path cannot be misread.
        let parts = arguments[1].split(separator: ":", maxSplits: 1).map(String.init)
        guard parts.count == 2, let strength = Float(parts[0]) else { fail("bad --lora value") }
        loras.append(AnimaLoRA(url: URL(fileURLWithPath: parts[1]), strength: strength))
    } else {
        values[flag] = arguments[1]
    }
    arguments.removeFirst(2)
}
func text(_ flag: String) -> String {
    guard let value = values.removeValue(forKey: flag) else { fail("\(flag) is required") }
    return value
}
func number<T: FixedWidthInteger>(_ flag: String) -> T {
    let value = text(flag)
    guard let parsed = T(value) else { fail("\(flag) is not a number: \(value)") }
    return parsed
}

let family = text("--family")
guard family == "anima-turbo" else { fail("unsupported image model family \(family)") }
let output = text("--output")
let request = AnimaGenerationRequest(
    prompt: text("--prompt"), width: number("--width"), height: number("--height"),
    steps: number("--steps"), seed: number("--seed"), model: text("--source"),
    loras: loras)
if let unknown = values.keys.sorted().first { fail("unknown option \(unknown)") }

do {
    let png = try await AnimaPipeline().generateToMemory(request, progressHandler: report)
    try png.write(to: URL(fileURLWithPath: output))
} catch {
    fail(error.localizedDescription)
}
