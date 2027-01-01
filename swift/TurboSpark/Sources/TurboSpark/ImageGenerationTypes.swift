import Foundation

/// An imported LoRA to draw with, by its library name.
public struct ImageLoRA: Codable, Sendable, Hashable {
    public var name: String
    public var strength: Float

    public init(name: String, strength: Float = 1) {
        self.name = name
        self.strength = strength
    }
}

/// One image-generation request. Width and height are pixel dimensions.
public struct ImageGenerateOptions: Codable, Sendable, Equatable {
    public var prompt: String
    public var seed: UInt64
    public var width: UInt32
    public var height: UInt32
    public var steps: UInt32
    /// Only Anima Turbo can use these. Every other session must refuse them.
    public var loras: [ImageLoRA]

    public init(
        prompt: String,
        seed: UInt64,
        width: UInt32 = 1024,
        height: UInt32 = 1024,
        steps: UInt32 = 9,
        loras: [ImageLoRA] = []
    ) {
        self.prompt = prompt
        self.seed = seed
        self.width = width
        self.height = height
        self.steps = steps
        self.loras = loras
    }

    /// Written by hand so options saved before LoRAs still decode.
    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        prompt = try container.decode(String.self, forKey: .prompt)
        seed = try container.decode(UInt64.self, forKey: .seed)
        width = try container.decode(UInt32.self, forKey: .width)
        height = try container.decode(UInt32.self, forKey: .height)
        steps = try container.decode(UInt32.self, forKey: .steps)
        loras = try container.decodeIfPresent([ImageLoRA].self, forKey: .loras) ?? []
    }

    /// The request for the in-process engine, which has no LoRA support and
    /// skips fields it does not know: it would draw a plain image without a
    /// word.
    func engineJSON() throws -> String {
        guard loras.isEmpty else {
            throw TurboSparkError(code: .generate, message: "this image model cannot use LoRAs")
        }
        guard let json = String(data: try JSONEncoder().encode(self), encoding: .utf8) else {
            throw TurboSparkError(code: .json, message: "image options were not UTF-8")
        }
        return json
    }
}

/// Metadata embedded in a completed PNG and returned beside it.
public struct GeneratedImageSchedulerMetadata: Decodable, Sendable, Equatable {
    public let numTrainTimesteps: Float
    public let shift: Float
    public let timesteps: [Float]
    public let sigmas: [Float]
    public let evaluationCount: UInt32
    public let guidancePolicy: String

    public init(
        numTrainTimesteps: Float,
        shift: Float,
        timesteps: [Float],
        sigmas: [Float],
        evaluationCount: UInt32,
        guidancePolicy: String
    ) {
        self.numTrainTimesteps = numTrainTimesteps
        self.shift = shift
        self.timesteps = timesteps
        self.sigmas = sigmas
        self.evaluationCount = evaluationCount
        self.guidancePolicy = guidancePolicy
    }
}

public struct GeneratedImageMetadata: Decodable, Sendable, Equatable {
    public let prompt: String
    public let seed: UInt64
    public let width: UInt32
    public let height: UInt32
    public let batch: UInt32
    public let schedulerSteps: UInt32
    public let transformerForwards: UInt32
    public let guidanceScale: Float
    public let modelID: String
    public let modelRevision: String
    public let componentRevisions: [String: String]
    public let quantization: String
    public let scheduler: GeneratedImageSchedulerMetadata
    public let noiseProvenance: String
    public let engineRevision: String

    public init(
        prompt: String,
        seed: UInt64,
        width: UInt32,
        height: UInt32,
        batch: UInt32,
        schedulerSteps: UInt32,
        transformerForwards: UInt32,
        guidanceScale: Float,
        modelID: String,
        modelRevision: String,
        componentRevisions: [String: String],
        quantization: String,
        scheduler: GeneratedImageSchedulerMetadata,
        noiseProvenance: String,
        engineRevision: String
    ) {
        self.prompt = prompt
        self.seed = seed
        self.width = width
        self.height = height
        self.batch = batch
        self.schedulerSteps = schedulerSteps
        self.transformerForwards = transformerForwards
        self.guidanceScale = guidanceScale
        self.modelID = modelID
        self.modelRevision = modelRevision
        self.componentRevisions = componentRevisions
        self.quantization = quantization
        self.scheduler = scheduler
        self.noiseProvenance = noiseProvenance
        self.engineRevision = engineRevision
    }
}

public struct ImageGenerationResult: Sendable, Equatable {
    public let png: Data
    public let metadata: GeneratedImageMetadata

    public init(png: Data, metadata: GeneratedImageMetadata) {
        self.png = png
        self.metadata = metadata
    }
}

public enum ImageGenerationEvent: Sendable, Equatable {
    case stage(name: String, completed: Int, total: Int)
    case finished(ImageGenerationResult)
    case cancelled
}
