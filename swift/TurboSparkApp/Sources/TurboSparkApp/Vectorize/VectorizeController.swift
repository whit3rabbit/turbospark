import AppKit
import SwiftUI
import Foundation
import TurboSpark

/// What the controller needs of a loaded Unlimited-SVG model. A seam so the
/// state machine is testable without a 2.7 GB install; `TurboSparkSession` is
/// the only production conformer.
protocol VectorizeEngine: AnyObject, Sendable {
    func vectorize(
        _ image: VectorizeImage, options: VectorizeOptions
    ) -> AsyncThrowingStream<GenerationEvent, Error>
    func cancel()
}

extension TurboSparkSession: VectorizeEngine {}

/// How the model samples. The model card's ranges: greedy for diagrams and
/// icons, warmer for photos, which otherwise flatten into few shapes.
enum VectorizePreset: String, CaseIterable, Codable, Sendable {
    case diagram, photo

    /// The English catalog key, rendered through `titleText`.
    var title: String {
        switch self {
        case .diagram: return "Diagram"
        case .photo: return "Photo"
        }
    }
    var titleText: Text { Text(LocalizedStringKey(title), bundle: .module) }
    var symbol: String {
        switch self {
        case .diagram: return "square.on.circle"
        case .photo: return "photo"
        }
    }
    /// Nil is greedy (the engine's default).
    var temperature: Double? {
        switch self {
        case .diagram: return nil
        case .photo: return 0.6
        }
    }
}

/// State for Image Generation's SVG mode: one image in, one SVG out, and a
/// gallery of earlier conversions.
///
/// **IT OWNS ITS OWN SESSION**, as Humanize does: the model is
/// `unlimited-svg` with its 2048 px tower attached by path, and its prompt is
/// built inside the engine (`ts_vectorize`), so the chat session cannot serve
/// it. The engine stays resident until `unload()`.
///
/// **THE OUTPUT IS UNTRUSTED MARKUP.** `previewImage` is rendered only from an
/// SVG the engine found nothing unsafe in, and only through `NSImage`
/// (CoreSVG, no script engine, no network).
@MainActor
final class VectorizeController: ObservableObject {
    static let modelAlias = "unlimited-svg"
    static let towerAlias = "unlimited-svg-vision-tower"
    /// The model's trained context; the image alone takes 1,060 tokens.
    static let contextTokens: UInt32 = 32768
    /// The view the tower runs. Larger inputs are scaled down to it here so
    /// the bytes sent are bounded; the engine pads to the same size.
    static let viewSide: CGFloat = 2048

    enum Phase: Equatable {
        case idle
        case loadingModel
        case running
    }

    @Published var preset: VectorizePreset = .diagram
    @Published private(set) var inputImage: NSImage?
    /// The input flattened onto white, as PNG: what the engine reads.
    @Published private(set) var inputPNG: Data?
    /// The raw output as it streams.
    @Published private(set) var output = ""
    @Published private(set) var svg: String?
    @Published private(set) var unsafeReasons: [String] = []
    @Published private(set) var previewImage: NSImage?
    @Published private(set) var stopReason: GenerationResult.StopReason?
    @Published private(set) var newTokens = 0
    @Published private(set) var seconds = 0.0
    @Published private(set) var phase: Phase = .idle
    @Published private(set) var prefillProgress: Double?
    @Published private(set) var errorMessage: String?
    @Published private(set) var engineLoaded = false
    @Published private(set) var items: [VectorizeItem] = []
    @Published var selectedItemID: UUID?

    /// The installed trunk's and tower's paths, or nil. Set by the owner so
    /// this type never imports `AppModel`.
    var trunkPath: () -> String? = { nil }
    var towerPath: () -> String? = { nil }
    /// "Connect T7 to load" when an install is on a drive that is away.
    var notConnectedStatement: () -> String? = { nil }
    /// Starts the catalog download of one alias.
    var installHandler: (String) -> Void = { _ in }
    /// Whether a model at a path is being moved to another library.
    var modelMoving: (String) -> Bool = { _ in false }
    /// The resource policy to open under (power profile, load guard).
    var baseOptions: () -> OpenOptions = { OpenOptions() }
    /// Opens the engine from the trunk and tower paths. Replaced in tests.
    lazy var openEngine: (String, String) async throws -> VectorizeEngine = { [weak self] trunk, tower in
        var options = self?.baseOptions() ?? OpenOptions()
        options.maxContext = .fixed(VectorizeController.contextTokens)
        options.visionSidecar = tower
        return try await TurboSparkSession(modelPath: trunk, options: options)
    }

    private let gallery: VectorizeGalleryStore
    private var engine: VectorizeEngine?
    private var enginePaths: (String, String)?
    private var task: Task<Void, Never>?

    init(gallery: VectorizeGalleryStore = VectorizeGalleryStore()) {
        self.gallery = gallery
        items = gallery.load()
    }

    var isInstalled: Bool { trunkPath() != nil && towerPath() != nil }
    var isBusy: Bool { phase != .idle }
    var hasInput: Bool { inputPNG != nil }
    var canRun: Bool { isInstalled && hasInput && !isBusy }
    /// The aliases still to download, trunk first.
    var missingAliases: [String] {
        var missing: [String] = []
        if trunkPath() == nil { missing.append(Self.modelAlias) }
        if towerPath() == nil { missing.append(Self.towerAlias) }
        return missing
    }
    /// The model stopped on the budget rather than closing its SVG.
    var wasTruncated: Bool { stopReason == .maxTokens }

    func usesModel(at path: String) -> Bool {
        guard let enginePaths else { return false }
        return enginePaths.0 == path || enginePaths.1 == path
    }

    func download() {
        for alias in missingAliases { installHandler(alias) }
    }

    // MARK: - Input

    /// Takes an image as the input, clearing the previous output.
    func setInput(_ image: NSImage) {
        guard !isBusy else { return }
        guard let png = Self.flattenedPNG(image) else {
            errorMessage = VectorizeError.unreadableImage.errorDescription
            return
        }
        inputImage = NSImage(data: png)
        inputPNG = png
        selectedItemID = nil
        clearOutput()
    }

    func setInput(contentsOf url: URL) {
        guard let image = NSImage(contentsOf: url) else {
            errorMessage = VectorizeError.unreadableImage.errorDescription
            return
        }
        setInput(image)
    }

    /// Reads an image from the general pasteboard. False when it holds none.
    @discardableResult
    func pasteInput() -> Bool {
        let board = NSPasteboard.general
        if let urls = board.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL],
           let url = urls.first, let image = NSImage(contentsOf: url) {
            setInput(image)
            return true
        }
        guard let image = NSImage(pasteboard: board) else { return false }
        setInput(image)
        return true
    }

    func clearOutput() {
        output = ""
        svg = nil
        unsafeReasons = []
        previewImage = nil
        stopReason = nil
        newTokens = 0
        seconds = 0
        errorMessage = nil
        prefillProgress = nil
    }

    /// The image drawn onto white at no more than the tower's view, as PNG.
    /// White, not transparent: the engine's decoder drops alpha, which turns
    /// a transparent logo's background black. Upstream composites on white.
    static func flattenedPNG(_ image: NSImage) -> Data? {
        guard let source = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else { return nil }
        let width = CGFloat(source.width), height = CGFloat(source.height)
        guard width >= 1, height >= 1 else { return nil }
        let scale = min(1, viewSide / max(width, height))
        let w = max(1, Int((width * scale).rounded())), h = max(1, Int((height * scale).rounded()))
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(
                data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: space,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else { return nil }
        context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: w, height: h))
        context.interpolationQuality = .high
        context.draw(source, in: CGRect(x: 0, y: 0, width: w, height: h))
        guard let flat = context.makeImage() else { return nil }
        return NSBitmapImageRep(cgImage: flat).representation(using: .png, properties: [:])
    }

    // MARK: - Running

    func load() {
        guard isInstalled, !isBusy, !engineLoaded else { return }
        phase = .loadingModel
        task = Task { [weak self] in
            guard let self else { return }
            defer { finishOperation() }
            errorMessage = nil
            do { _ = try await ensureEngine() }
            catch is CancellationError {}
            catch { errorMessage = error.localizedDescription }
        }
    }

    func run() {
        guard canRun, let png = inputPNG else { return }
        // Synchronous, before the task is scheduled, so a second click in the
        // gap cannot start a second conversion against the one engine.
        phase = engine == nil ? .loadingModel : .running
        let preset = preset
        task = Task { [weak self] in await self?.perform(png: png, preset: preset) }
    }

    /// Stops the conversion in flight. The partial code stays visible.
    func cancel() {
        task?.cancel()
        engine?.cancel()
    }

    /// Cancels any conversion and releases the model's memory.
    func unload() {
        cancel()
        engine = nil
        enginePaths = nil
        engineLoaded = false
    }

    private func finishOperation() {
        phase = .idle
        prefillProgress = nil
        task = nil
    }

    private func perform(png: Data, preset: VectorizePreset) async {
        clearOutput()
        defer { finishOperation() }
        do {
            let engine = try await ensureEngine()
            try Task.checkCancellation()
            phase = .running
            let options = VectorizeOptions(temperature: preset.temperature)
            var result: GenerationResult?
            for try await event in engine.vectorize(.data(png), options: options) {
                try Task.checkCancellation()
                switch event {
                case .prefill(let done, let total):
                    prefillProgress = total > 0 ? Double(done) / Double(total) : nil
                case .content(let delta):
                    prefillProgress = nil
                    output += delta
                case .finished(let finished):
                    result = finished
                default:
                    break
                }
            }
            if Task.isCancelled || result?.stopReason == .cancelled { throw CancellationError() }
            guard let result else { return }
            finish(with: result, png: png, preset: preset)
        } catch is CancellationError {
            stopReason = .cancelled
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    private func finish(with result: GenerationResult, png: Data, preset: VectorizePreset) {
        // The result's content is authoritative; the stream is its preview.
        output = result.content
        let rep = NSBitmapImageRep(data: png)
        let fitted = result.svg.map { Self.croppedToInput($0, width: rep?.pixelsWide ?? 0, height: rep?.pixelsHigh ?? 0) }
        svg = fitted
        unsafeReasons = result.unsafeSVGReasons
        stopReason = result.stopReason
        newTokens = result.newTokens
        seconds = result.prefillSeconds + result.decodeSeconds
        previewImage = Self.preview(svg: fitted, unsafeReasons: result.unsafeSVGReasons)
        if result.svg == nil { errorMessage = VectorizeError.incomplete.errorDescription }
        guard let item = gallery.add(
            input: png, svg: fitted, output: result.content, preset: preset,
            unsafeReasons: result.unsafeSVGReasons, tokens: result.newTokens, seconds: seconds)
        else { return }
        items.insert(item, at: 0)
        selectedItemID = item.id
    }

    /// Unlimited-SVG always draws on a square canvas: the engine pads the
    /// input to a centered square (PIL `ImageOps.pad`) and the model redraws
    /// the padding, sometimes with stray marks in it. Cropping the root box to
    /// the input's centered area gives the drawing the input's shape. Only a
    /// root box of the form `0 0 S S` is touched, and only numbers computed
    /// here are written, so the edit cannot add anything the engine's unsafe
    /// check looks for. Anything else is returned exactly as generated.
    static func croppedToInput(_ svg: String, width: Int, height: Int) -> String {
        guard width > 0, height > 0, width != height,
              let open = svg.range(of: "<svg"),
              let close = svg[open.upperBound...].firstIndex(of: ">")
        else { return svg }
        let tagRange = open.lowerBound..<svg.index(after: close)
        var tag = String(svg[tagRange])
        guard let box = rootAttribute("viewBox", in: tag) else { return svg }
        let parts = tag[box].split(whereSeparator: { $0 == " " || $0 == "," }).compactMap { Double($0) }
        guard parts.count == 4, parts[0] == 0, parts[1] == 0, parts[2] == parts[3], parts[2] > 0 else { return svg }
        let side = parts[2]
        let scale = side / Double(max(width, height))
        let w = Double(width) * scale, h = Double(height) * scale
        tag.replaceSubrange(box, with: [(side - w) / 2, (side - h) / 2, w, h].map(svgNumber).joined(separator: " "))
        // A width or height equal to the old side is the canvas size; anything
        // else is the model's own choice and stays.
        for (name, value) in [("width", w), ("height", h)] {
            if let range = rootAttribute(name, in: tag), Double(tag[range]) == side {
                tag.replaceSubrange(range, with: svgNumber(value))
            }
        }
        var fitted = svg
        fitted.replaceSubrange(tagRange, with: tag)
        return fitted
    }

    /// The value range of a double-quoted attribute in a start tag. The leading
    /// whitespace keeps `width` from matching `stroke-width`.
    private static func rootAttribute(_ name: String, in tag: String) -> Range<String.Index>? {
        guard let regex = try? NSRegularExpression(pattern: "\\s\(name)\\s*=\\s*\"([^\"]*)\""),
              let match = regex.firstMatch(in: tag, range: NSRange(tag.startIndex..., in: tag))
        else { return nil }
        return Range(match.range(at: 1), in: tag)
    }

    /// At most three decimals, no trailing zeros, always a `.` separator.
    private static func svgNumber(_ value: Double) -> String {
        var text = String(format: "%.3f", value)
        while text.hasSuffix("0") { text.removeLast() }
        if text.hasSuffix(".") { text.removeLast() }
        return text
    }

    /// Renders an SVG only when the engine found nothing unsafe in it.
    static func preview(svg: String?, unsafeReasons: [String]) -> NSImage? {
        guard let svg, unsafeReasons.isEmpty, let data = svg.data(using: .utf8) else { return nil }
        return NSImage(data: data)
    }

    private func ensureEngine() async throws -> VectorizeEngine {
        try Task.checkCancellation()
        guard let trunk = trunkPath(), let tower = towerPath() else { throw VectorizeError.notInstalled }
        guard !modelMoving(trunk), !modelMoving(tower) else { throw VectorizeError.modelMoving }
        if let engine, let enginePaths, enginePaths == (trunk, tower) { return engine }
        phase = .loadingModel
        let opened = try await openEngine(trunk, tower)
        // Native opening can finish after Stop or Unload. Never republish it.
        try Task.checkCancellation()
        guard trunkPath() == trunk, towerPath() == tower else { throw VectorizeError.notInstalled }
        engine = opened
        enginePaths = (trunk, tower)
        engineLoaded = true
        return opened
    }

    // MARK: - Gallery

    /// Shows a saved conversion in the two cards.
    func select(_ item: VectorizeItem) {
        guard !isBusy else { return }
        clearOutput()
        selectedItemID = item.id
        inputPNG = gallery.inputData(for: item)
        inputImage = inputPNG.flatMap(NSImage.init(data:))
        output = gallery.output(for: item) ?? ""
        svg = gallery.svg(for: item)
        unsafeReasons = item.unsafeReasons
        newTokens = item.tokens
        seconds = item.seconds
        previewImage = Self.preview(svg: svg, unsafeReasons: item.unsafeReasons)
    }

    func delete(_ item: VectorizeItem) {
        guard !isBusy else { return }
        gallery.remove(item)
        items.removeAll { $0.id == item.id }
        if selectedItemID == item.id { selectedItemID = nil }
    }

    func thumbnail(for item: VectorizeItem) -> NSImage? {
        Self.preview(svg: gallery.svg(for: item), unsafeReasons: item.unsafeReasons)
            ?? gallery.inputData(for: item).flatMap(NSImage.init(data:))
    }

    func fileURL(for item: VectorizeItem) -> URL? { gallery.svgURL(for: item) }
}

/// Shown in the section's feedback line, through `AppStrings` so the text
/// follows the in-app language picker.
enum VectorizeError: LocalizedError {
    case notInstalled
    case modelMoving
    case unreadableImage
    case incomplete

    var errorDescription: String? {
        switch self {
        case .notInstalled: return AppStrings.localized("The SVG model is not installed.")
        case .modelMoving: return ModelMoveText.modelBeingMoved()
        case .unreadableImage: return AppStrings.localized("The image could not be read.")
        case .incomplete: return AppStrings.localized("The output ended before the SVG was complete.")
        }
    }
}
