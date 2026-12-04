import Foundation

/// Options for `TurboSparkSession.vectorize`.
///
/// The prompt is fixed inside the library (Unlimited-SVG's own `<image> SVG:`),
/// so only the budget and the sampler are here. The engine refuses any other
/// key by name.
public struct VectorizeOptions: Encodable, Sendable, Equatable {
    /// The output budget in tokens, at most 30,000 (the default), clamped to
    /// the room the image prompt leaves in the session's context.
    public var maxNewTokens: UInt32?
    /// 0 (nil) is greedy. The model card suggests 0 to 0.3 for diagrams and
    /// icons and 0.5 to 0.8 for photos.
    public var temperature: Double?
    public var seed: UInt64?

    public init(maxNewTokens: UInt32? = nil, temperature: Double? = nil, seed: UInt64? = nil) {
        self.maxNewTokens = maxNewTokens
        self.temperature = temperature
        self.seed = seed
    }
}

/// The one image `TurboSparkSession.vectorize` converts: a file path or PNG
/// or JPEG bytes. Transparency is dropped by the decoder, so flatten onto
/// white first.
public enum VectorizeImage: Sendable, Equatable {
    case path(String)
    case data(Data)
}

extension VectorizeImage: Encodable {
    private enum CodingKeys: String, CodingKey { case type, path, base64 }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode("image", forKey: .type)
        switch self {
        case .path(let path): try c.encode(path, forKey: .path)
        case .data(let data): try c.encode(data.base64EncodedString(), forKey: .base64)
        }
    }
}
