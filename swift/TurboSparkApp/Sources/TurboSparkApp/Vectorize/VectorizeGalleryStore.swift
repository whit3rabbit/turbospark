import Foundation

/// One saved conversion. Its files live in the gallery folder under
/// `<id>/`, so the index stays small and a corrupt index loses no drawings.
struct VectorizeItem: Codable, Identifiable, Equatable, Sendable {
    let id: UUID
    let createdAt: Date
    let preset: VectorizePreset
    /// False when the model stopped before closing its `<svg>`.
    let hasSVG: Bool
    /// The engine's findings; a non-empty list is never rendered.
    let unsafeReasons: [String]
    let tokens: Int
    let seconds: Double
}

/// The SVG mode's gallery: an index file plus, per item, the input PNG, the
/// extracted SVG and the raw output.
///
/// The index goes through `AppJSONStore`, which quarantines an unreadable
/// file instead of overwriting it with an empty gallery.
final class VectorizeGalleryStore {
    static let indexLabel: String.LocalizationValue = "SVG Gallery"

    let directory: URL
    private var indexURL: URL { directory.appendingPathComponent("index.json") }

    init(directory: URL? = nil) {
        self.directory = directory ?? AppStorageRoot.subdirectory("svg-gallery")
    }

    func load() -> [VectorizeItem] {
        let items = AppJSONStore.load(
            [VectorizeItem].self, from: indexURL, label: Self.indexLabel, decoder: Self.decoder) ?? []
        return items.sorted { $0.createdAt > $1.createdAt }
    }

    /// Writes the item's files, then the index. Nil when a file could not be
    /// written, so the gallery never lists an item with missing files.
    func add(
        input: Data, svg: String?, output: String, preset: VectorizePreset,
        unsafeReasons: [String], tokens: Int, seconds: Double
    ) -> VectorizeItem? {
        let item = VectorizeItem(
            id: UUID(), createdAt: Date(), preset: preset, hasSVG: svg != nil,
            unsafeReasons: unsafeReasons, tokens: tokens, seconds: seconds)
        let folder = folder(for: item)
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try input.write(to: folder.appendingPathComponent("input.png"), options: .atomic)
            try Data(output.utf8).write(to: folder.appendingPathComponent("output.txt"), options: .atomic)
            if let svg {
                try Data(svg.utf8).write(to: folder.appendingPathComponent("drawing.svg"), options: .atomic)
            }
        } catch {
            try? FileManager.default.removeItem(at: folder)
            return nil
        }
        var items = load()
        items.insert(item, at: 0)
        guard save(items) else {
            try? FileManager.default.removeItem(at: folder)
            return nil
        }
        return item
    }

    func remove(_ item: VectorizeItem) {
        var items = load()
        items.removeAll { $0.id == item.id }
        // Index first: a failed save leaves the files, never a dangling entry.
        guard save(items) else { return }
        try? FileManager.default.removeItem(at: folder(for: item))
    }

    func inputData(for item: VectorizeItem) -> Data? {
        try? Data(contentsOf: folder(for: item).appendingPathComponent("input.png"))
    }

    func output(for item: VectorizeItem) -> String? {
        (try? Data(contentsOf: folder(for: item).appendingPathComponent("output.txt")))
            .flatMap { String(data: $0, encoding: .utf8) }
    }

    func svg(for item: VectorizeItem) -> String? {
        svgURL(for: item).flatMap { try? Data(contentsOf: $0) }.flatMap { String(data: $0, encoding: .utf8) }
    }

    func svgURL(for item: VectorizeItem) -> URL? {
        guard item.hasSVG else { return nil }
        return folder(for: item).appendingPathComponent("drawing.svg")
    }

    private func folder(for item: VectorizeItem) -> URL {
        directory.appendingPathComponent(item.id.uuidString, isDirectory: true)
    }

    @discardableResult
    private func save(_ items: [VectorizeItem]) -> Bool {
        AppJSONStore.save(items, to: indexURL, label: Self.indexLabel, encoder: Self.encoder)
    }

    private static let encoder: JSONEncoder = {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        return encoder
    }()
    private static let decoder: JSONDecoder = {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return decoder
    }()
}
