import Anima
import Foundation
import ImageLoRAEngine
import Logging
import QwenImage
import ZImage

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

/// The stage names are the words each pipeline's own enum uses.
func report(_ stage: String, _ completed: Int, _ total: Int) {
    let name: String
    switch stage {
    case "Encoding text": name = "text_encoder"
    case "Denoising": name = "transformer"
    case "Decoding": name = "vae_decoder"
    case "Saving": name = "png_encode"
    default: name = "load"
    }
    print("progress \(name) \(completed) \(total)")
    fflush(stdout)
}

var arguments = Array(CommandLine.arguments.dropFirst())
if arguments == ["--self-test"] {
    FileHandle.standardError.write(Data("GPU: \(AnimaKernelCheck.gpu)\n".utf8))
    guard AnimaKernelCheck.passes() else { fail("MLX returned a wrong result") }
    print("ok")
    exit(0)
}

// The pipelines log to stderr, which is for the one error a caller shows.
LoggingSystem.bootstrap { _ in SwiftLogNoOpLogHandler() }

var values: [String: String] = [:]
var loras: [LoRAInput] = []
while let flag = arguments.first {
    guard arguments.count >= 2 else { fail("missing value for \(flag)") }
    if flag == "--lora" {
        // STRENGTH:PATH, so a colon in the path cannot be misread.
        let parts = arguments[1].split(separator: ":", maxSplits: 1).map(String.init)
        guard parts.count == 2, let strength = Float(parts[0]) else { fail("bad --lora value") }
        loras.append(LoRAInput(url: URL(fileURLWithPath: parts[1]), strength: strength))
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
let output = text("--output")
let prompt = text("--prompt")
let source = text("--source")
let width: Int = number("--width")
let height: Int = number("--height")
let steps: Int = number("--steps")
let seed: UInt64 = number("--seed")
if let unknown = values.keys.sorted().first { fail("unknown option \(unknown)") }

func draw(loras: [LoRAInput]) async throws -> Data {
    switch family {
    case "anima-turbo":
        let request = AnimaGenerationRequest(
            prompt: prompt, width: width, height: height, steps: steps, seed: seed,
            model: source, loras: loras)
        return try await AnimaPipeline().generateToMemory(request) {
            report($0.stage.rawValue, $0.stepIndex, $0.totalSteps)
        }
    case "qwen-image-2.1-turbo":
        let request = QwenImageGenerationRequest(
            prompt: prompt, width: width, height: height, steps: steps, trueCfgScale: 1,
            seed: seed, model: source, loras: loras)
        // The app's settings: see QwenImageGenerationSession.
        let pipeline = QwenImage21Pipeline(residency: .staged, vaePrecision: .bfloat16)
        return try await pipeline.generateToMemory(request) {
            report($0.stage.rawValue, $0.stepIndex, $0.totalSteps)
        }
    case "z-image":
        let model = try ZImageSourceSnapshot.prepare(
            sourcePath: source, modelID: "z-image", revision: URL(fileURLWithPath: source).lastPathComponent)
        // One image, so each part can go once it has done its work.
        let request = ZImageGenerationRequest(
            prompt: prompt, width: width, height: height, steps: steps, guidanceScale: 0,
            seed: seed, model: model,
            loras: loras, runtimeOptions: ZImageRuntimeOptions(residencyPolicy: .oneShot))
        return try await ZImagePipeline().generateToMemory(request) {
            report($0.stage.rawValue, $0.stepIndex, $0.totalSteps)
        }
    default: fail("unsupported image model family \(family)")
    }
}

do {
    try await draw(loras: loras).write(to: URL(fileURLWithPath: output))
} catch {
    fail(error.localizedDescription)
}
