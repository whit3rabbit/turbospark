import Foundation

/// Draws on MLX with an installed Anima Turbo, Qwen-Image 2.1 Turbo or Z-Image
/// Turbo. LoRAs work only here: `TurboSparkImageSession` has none.
///
/// This library has no MLX engine, so each image runs in the
/// `turbospark-image-mlx` helper the macOS app ships. Every image loads the
/// model again, and all sessions in this process take turns, because one image
/// needs 10 GiB or more.
public final class TurboSparkMLXImageSession: Sendable {
    /// A LoRA file to draw with. The helper checks the file itself and refuses
    /// one it cannot use in full.
    public struct LoRAFile: Sendable, Equatable {
        public var url: URL
        /// -4 to 4.
        public var strength: Float

        public init(url: URL, strength: Float = 1) {
            self.url = url
            self.strength = strength
        }
    }

    public enum Event: Sendable, Equatable {
        /// `name` is `load`, `text_encoder`, `transformer`, `vae_decoder` or
        /// `png_encode`.
        case stage(name: String, completed: Int, total: Int)
        /// The PNG.
        case finished(Data)
    }

    private static let queue = DispatchQueue(
        label: "com.turbospark.mlx-image-session", qos: .userInitiated)
    /// What each family's sides must be multiples of.
    private static let sideMultiples: [String: UInt32] = [
        "anima-turbo": 16, "qwen-image-2.1-turbo": 32, "z-image": 16,
    ]
    private static let maximumLoRAs = 8
    private static let strengthRange: ClosedRange<Float> = -4...4

    private let helper: URL
    private let source: String
    private let family: String
    private let steps: UInt32

    /// `helper` replaces the search of `helperURL()`.
    public init(model: ImageInstalledModel, helper: URL? = nil) throws {
        guard Self.sideMultiples[model.family] != nil else {
            throw TurboSparkError(
                code: .invalidArgument, message: "\(model.alias) is not a model the MLX helper can draw")
        }
        var isFolder: ObjCBool = false
        guard let source = model.sourcePath,
              FileManager.default.fileExists(atPath: source, isDirectory: &isFolder), isFolder.boolValue
        else {
            throw TurboSparkError(
                code: .open, message: "\(model.alias) has no source weights; delete it and install it in the TurboSpark app")
        }
        guard let helper = helper ?? Self.helperURL() else {
            throw TurboSparkError(
                code: .open, message: "this model needs the TurboSpark app in /Applications")
        }
        self.helper = helper
        self.source = source
        family = model.family
        steps = model.schedulerSteps
    }

    /// The helper named by `TURBOSPARK_IMAGE_MLX_BIN`, or the one in this app's
    /// own `Contents/Helpers`, or the one in the installed TurboSpark app. The
    /// command line looks in the same places.
    public static func helperURL() -> URL? {
        if let path = ProcessInfo.processInfo.environment["TURBOSPARK_IMAGE_MLX_BIN"] {
            return URL(fileURLWithPath: path)
        }
        return [Bundle.main.bundleURL, URL(fileURLWithPath: "/Applications/TurboSpark.app")]
            .map { $0.appendingPathComponent("Contents/Helpers/turbospark-image-mlx") }
            .first { FileManager.default.isExecutableFile(atPath: $0.path) }
    }

    /// Draws one image. Sides are 512 to 1024 pixels, in multiples of 16
    /// (32 for Qwen-Image). Cancelling the task that reads the stream stops the helper.
    public func generate(
        prompt: String, seed: UInt64, width: UInt32 = 1024, height: UInt32 = 1024,
        loras: [LoRAFile] = []
    ) -> AsyncThrowingStream<Event, Error> {
        AsyncThrowingStream { continuation in
            let job = HelperJob()
            continuation.onTermination = { reason in
                if case .cancelled = reason { job.cancel() }
            }
            Self.queue.async { [self] in
                do {
                    try check(prompt: prompt, width: width, height: height, loras: loras)
                    var arguments = [
                        "--family", family, "--source", source, "--prompt", prompt,
                        "--width", "\(width)", "--height", "\(height)",
                        "--steps", "\(steps)", "--seed", "\(seed)",
                    ]
                    // Strength first: a path can hold a colon, a number cannot.
                    for lora in loras { arguments += ["--lora", "\(lora.strength):\(lora.url.path)"] }
                    let png = try job.run(helper, arguments: arguments) { continuation.yield($0) }
                    continuation.yield(.finished(png))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
        }
    }

    private func check(
        prompt: String, width: UInt32, height: UInt32, loras: [LoRAFile]
    ) throws {
        func refuse(_ message: String) -> TurboSparkError {
            TurboSparkError(code: .invalidArgument, message: message)
        }
        guard !prompt.allSatisfy(\.isWhitespace) else { throw refuse("the image prompt is empty") }
        // The command line's limits. The helper would accept larger images.
        let multiple = Self.sideMultiples[family] ?? 16
        guard [width, height].allSatisfy({ (512...1024).contains($0) && $0 % multiple == 0 }) else {
            throw refuse("image sides must be 512 to 1024 pixels, in multiples of \(multiple), got \(width)x\(height)")
        }
        guard loras.count <= Self.maximumLoRAs else {
            throw refuse("at most \(Self.maximumLoRAs) LoRAs can be used at once")
        }
        for lora in loras {
            guard Self.strengthRange.contains(lora.strength) else {
                throw refuse("LoRA strength must be between -4 and 4, got \(lora.strength)")
            }
            guard lora.url.isFileURL, FileManager.default.fileExists(atPath: lora.url.path) else {
                throw refuse("no LoRA file at \(lora.url.path)")
            }
        }
    }
}

/// One run of the helper, which can be cancelled before, during or after it.
private final class HelperJob: @unchecked Sendable {
    private let lock = NSLock()
    private var process: Process?
    private var cancelled = false

    func cancel() {
        lock.withLock {
            cancelled = true
            process?.terminate()
        }
    }

    func run(
        _ helper: URL, arguments: [String], onStage: (TurboSparkMLXImageSession.Event) -> Void
    ) throws -> Data {
        let files = FileManager.default
        let folder = files.temporaryDirectory.appendingPathComponent("turbospark-image-\(UUID().uuidString)")
        // Only this user may read the image and the log.
        try files.createDirectory(
            at: folder, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        defer { try? files.removeItem(at: folder) }
        let png = folder.appendingPathComponent("image.png")
        // A file and not a pipe: a full pipe nobody reads would stall the helper.
        let log = folder.appendingPathComponent("errors.txt")
        guard files.createFile(atPath: log.path, contents: nil) else {
            throw TurboSparkError(code: .generate, message: "no temporary folder to draw in")
        }

        let process = Process()
        process.executableURL = helper
        process.arguments = arguments + ["--output", png.path]
        process.standardInput = FileHandle.nullDevice
        let output = Pipe()
        process.standardOutput = output
        process.standardError = try FileHandle(forWritingTo: log)
        try lock.withLock {
            // `terminate` raises on a process that never started, so `cancel`
            // only ever sees one that did.
            guard !cancelled else { throw CancellationError() }
            try process.run()
            self.process = process
        }

        var pending = Data()
        // MLX prints its own fatal errors on stdout.
        var stray = ""
        while case let chunk = output.fileHandleForReading.availableData, !chunk.isEmpty {
            pending.append(chunk)
            while let end = pending.firstIndex(of: UInt8(ascii: "\n")) {
                let line = String(decoding: pending[..<end], as: UTF8.self)
                pending = Data(pending[(end + 1)...])
                if let stage = Self.stage(line) { onStage(stage) } else { stray = line }
            }
        }
        process.waitUntilExit()

        guard !lock.withLock({ cancelled }) else { throw CancellationError() }
        guard process.terminationStatus == 0 else {
            let errors = (try? String(contentsOf: log, encoding: .utf8)) ?? ""
            var last = errors.split(separator: "\n").last.map(String.init) ?? stray
            if last.hasPrefix("error: ") { last.removeFirst("error: ".count) }
            throw TurboSparkError(
                code: .generate,
                message: last.isEmpty ? "the MLX helper failed (\(process.terminationStatus))" : last)
        }
        return try Data(contentsOf: png)
    }

    private static func stage(_ line: String) -> TurboSparkMLXImageSession.Event? {
        let fields = line.split(separator: " ")
        guard fields.count == 4, fields[0] == "progress",
              let completed = Int(fields[2]), let total = Int(fields[3])
        else { return nil }
        return .stage(name: String(fields[1]), completed: completed, total: total)
    }
}
