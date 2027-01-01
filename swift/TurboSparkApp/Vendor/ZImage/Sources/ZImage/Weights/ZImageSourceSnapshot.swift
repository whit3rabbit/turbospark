import Foundation

/// Gives an installed source tree the `quantization.json` the weight loader
/// reads. TurboSpark's own, not from upstream: the app and the command line
/// helper both need it.
public enum ZImageSourceSnapshot {
    private static let lock = NSLock()

    /// The path to load from: `sourcePath` itself, or a folder of links to it in
    /// the user's cache when the tree has no manifest of its own.
    public static func prepare(sourcePath: String, modelID: String, revision: String) throws -> String {
        let fm = FileManager.default
        let source = URL(fileURLWithPath: sourcePath).resolvingSymlinksInPath().standardizedFileURL
        let quantizeConfig = source.appendingPathComponent("quantize_config.json")
        let quantizationManifest = source.appendingPathComponent("quantization.json")

        if fm.fileExists(atPath: quantizationManifest.path) {
            return source.path
        }
        // Curated MLX exports may declare quantization in component configs
        // instead of a root manifest. Without a manifest the vendor loader
        // applies packed tensors to dense layers and crashes during denoising.
        let configs = [
            quantizeConfig,
            source.appendingPathComponent("transformer/config.json"),
            source.appendingPathComponent("text_encoder/config.json")
        ]
        var resolved: (bits: Int, groupSize: Int)?
        for config in configs where fm.fileExists(atPath: config.path) {
            let data = try Data(contentsOf: config)
            let document = try JSONSerialization.jsonObject(with: data) as? [String: Any]
            guard let quantization = document?["quantization"] as? [String: Any] else { continue }
            guard let bits = quantization["bits"] as? Int,
                  let groupSize = quantization["group_size"] as? Int,
                  (2...8).contains(bits), groupSize > 0 else {
                throw ZImageSourceSnapshotError.invalidQuantizationConfig(config.path)
            }
            if let resolved, (resolved.bits != bits || resolved.groupSize != groupSize) {
                throw ZImageSourceSnapshotError.invalidQuantizationConfig(config.path)
            }
            resolved = (bits, groupSize)
        }
        guard let resolved else { return source.path }

        for component in ["transformer", "text_encoder", "vae", "tokenizer"] {
            var isDirectory: ObjCBool = false
            let componentPath = source.appendingPathComponent(component, isDirectory: true).path
            guard fm.fileExists(atPath: componentPath, isDirectory: &isDirectory), isDirectory.boolValue else {
                throw ZImageSourceSnapshotError.missingComponent(component, source.path)
            }
        }

        lock.lock()
        defer { lock.unlock() }

        guard let cache = fm.urls(for: .cachesDirectory, in: .userDomainMask).first else {
            throw ZImageSourceSnapshotError.cacheUnavailable
        }
        let snapshot = cache
            .appendingPathComponent("TurboSpark", isDirectory: true)
            .appendingPathComponent("ImageMLX", isDirectory: true)
            .appendingPathComponent("\(safeComponent(modelID))-\(safeComponent(revision))", isDirectory: true)
        try fm.createDirectory(at: snapshot, withIntermediateDirectories: true)

        for component in ["transformer", "text_encoder", "vae", "tokenizer", "scheduler"] {
            let sourceComponent = source.appendingPathComponent(component, isDirectory: true)
            guard fm.fileExists(atPath: sourceComponent.path) else { continue }
            try stageDirectory(
                sourceComponent,
                to: snapshot.appendingPathComponent(component, isDirectory: true),
                fileManager: fm
            )
        }
        try link(
            source.appendingPathComponent("model_index.json").resolvingSymlinksInPath(),
            to: snapshot.appendingPathComponent("model_index.json"),
            fileManager: fm
        )

        let manifest: [String: Any] = [
            "model_id": modelID,
            "revision": revision,
            "group_size": resolved.groupSize,
            "bits": resolved.bits,
            "mode": "affine",
            "layers": []
        ]
        let manifestData = try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
        try manifestData.write(to: snapshot.appendingPathComponent("quantization.json"), options: .atomic)
        return snapshot.path
    }

    private static func safeComponent(_ value: String) -> String {
        let allowed = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")
        let result = value.unicodeScalars.map { allowed.contains($0) ? String($0) : "-" }.joined()
        return result.isEmpty ? "model" : result
    }

    private static func stageDirectory(_ source: URL, to destination: URL, fileManager: FileManager) throws {
        if let attributes = try? fileManager.attributesOfItem(atPath: destination.path) {
            if attributes[.type] as? FileAttributeType == .typeSymbolicLink {
                try fileManager.removeItem(at: destination)
            } else if attributes[.type] as? FileAttributeType != .typeDirectory {
                throw ZImageSourceSnapshotError.cachePathOccupied(destination.path)
            }
        }
        try fileManager.createDirectory(at: destination, withIntermediateDirectories: true)

        // The upstream weight loader enumerates these directories, so keep them real and link each file.
        for child in try fileManager.contentsOfDirectory(at: source, includingPropertiesForKeys: nil) {
            let resolvedChild = child.resolvingSymlinksInPath().standardizedFileURL
            var isDirectory: ObjCBool = false
            guard fileManager.fileExists(atPath: resolvedChild.path, isDirectory: &isDirectory) else {
                throw ZImageSourceSnapshotError.missingPath(child.path)
            }
            let destinationChild = destination.appendingPathComponent(child.lastPathComponent)
            if isDirectory.boolValue {
                try stageDirectory(resolvedChild, to: destinationChild, fileManager: fileManager)
            } else {
                try link(resolvedChild, to: destinationChild, fileManager: fileManager)
            }
        }
    }

    private static func link(_ source: URL, to destination: URL, fileManager: FileManager) throws {
        guard fileManager.fileExists(atPath: source.path) else {
            throw ZImageSourceSnapshotError.missingPath(source.path)
        }
        if let attributes = try? fileManager.attributesOfItem(atPath: destination.path) {
            let resolvedSource = source.resolvingSymlinksInPath().standardizedFileURL
            let resolvedDestination = destination.resolvingSymlinksInPath().standardizedFileURL
            if resolvedSource == resolvedDestination {
                return
            }
            guard attributes[.type] as? FileAttributeType == .typeSymbolicLink else {
                throw ZImageSourceSnapshotError.cachePathOccupied(destination.path)
            }
            try fileManager.removeItem(at: destination)
        }
        try fileManager.createSymbolicLink(at: destination, withDestinationURL: source)
    }
}

private enum ZImageSourceSnapshotError: LocalizedError {
    case cacheUnavailable
    case cachePathOccupied(String)
    case invalidQuantizationConfig(String)
    case missingComponent(String, String)
    case missingPath(String)

    var errorDescription: String? {
        switch self {
        case .cacheUnavailable:
            return "Could not locate the app cache for the MLX image model."
        case .cachePathOccupied(let path):
            return "The MLX model cache path is occupied by a non-symlink: \(path)"
        case .invalidQuantizationConfig(let path):
            return "Could not read the quantization settings from \(path)"
        case .missingComponent(let component, let path):
            return "The MLX model is missing its \(component) component: \(path)"
        case .missingPath(let path):
            return "The MLX model file or component is missing: \(path)"
        }
    }
}
