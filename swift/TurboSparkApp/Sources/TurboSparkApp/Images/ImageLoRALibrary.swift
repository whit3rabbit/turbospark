import Anima
import Foundation
import TurboSpark

/// The Anima LoRAs the user has imported: one folder of `.safetensors` files,
/// plus `library.json` for what the user wrote about them.
///
/// The folder is the list, so a file deleted in Finder is simply gone. A LoRA
/// is named by its file name everywhere (menu, saved images, image API), and a
/// name only ever selects from that list. It is never joined onto a path, so
/// an API client cannot reach another file with it.
struct ImageLoRALibrary: Sendable {
    struct Notes: Codable, Equatable, Sendable {
        /// As typed, separated by commas.
        var triggers = ""
        var source = ""
    }

    struct Entry: Identifiable, Equatable, Sendable {
        let name: String
        let url: URL
        var notes: Notes
        var id: String { name }

        var triggerWords: [String] {
            notes.triggers.split(separator: ",")
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
        }

        /// Web links only: this opens with one click.
        var sourceURL: URL? {
            let text = notes.source.trimmingCharacters(in: .whitespacesAndNewlines)
            guard let url = URL(string: text), let scheme = url.scheme?.lowercased(),
                  scheme == "https" || scheme == "http", url.host != nil else { return nil }
            return url
        }
    }

    let folder: URL

    /// Beside the models, so every profile and `TURBOSPARK_HOME` see one list.
    static var standard: ImageLoRALibrary {
        ImageLoRALibrary(
            folder: URL(
                fileURLWithPath: ModelStorageManager.defaultTurboSparkStoreRoot, isDirectory: true
            ).appendingPathComponent("loras/anima-turbo", isDirectory: true))
    }

    private var notesURL: URL { folder.appendingPathComponent("library.json") }

    private func allNotes() -> [String: Notes] {
        AppJSONStore.load([String: Notes].self, from: notesURL, label: "LoRA") ?? [:]
    }

    func entries() -> [Entry] {
        let files = (try? FileManager.default.contentsOfDirectory(
            at: folder, includingPropertiesForKeys: nil, options: .skipsHiddenFiles)) ?? []
        let notes = allNotes()
        return files
            .filter { $0.pathExtension.lowercased() == "safetensors" }
            .map { url in
                let name = url.deletingPathExtension().lastPathComponent
                return Entry(name: name, url: url, notes: notes[name] ?? Notes())
            }
            .sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    /// Checks the file, then copies it in. Returns its name here.
    func add(_ file: URL) throws -> String {
        let files = FileManager.default
        // Resolved first, or a link would be copied instead of its file.
        let source = file.resolvingSymlinksInPath()
        _ = try AnimaLoRASummary.read(source)
        try files.createDirectory(at: folder, withIntermediateDirectories: true)
        // Copied under a hidden name, so a half-written file is never listed.
        let partial = folder.appendingPathComponent(".adding-\(UUID().uuidString).safetensors")
        defer { try? files.removeItem(at: partial) }
        try files.copyItem(at: source, to: partial)
        let base = Self.cleanName(file.deletingPathExtension().lastPathComponent)
        var name = base
        var copy = 2
        while files.fileExists(atPath: url(named: name).path) {
            name = "\(base) \(copy)"
            copy += 1
        }
        try files.moveItem(at: partial, to: url(named: name))
        return name
    }

    func setNotes(_ notes: Notes, for name: String) {
        var all = allNotes()
        guard all[name] ?? Notes() != notes else { return }
        all[name] = notes
        AppJSONStore.save(all, to: notesURL, label: "LoRA")
    }

    func delete(_ entry: Entry) throws {
        try FileManager.default.removeItem(at: entry.url)
        var all = allNotes()
        // A later LoRA with the same name must not inherit these.
        if all.removeValue(forKey: entry.name) != nil {
            AppJSONStore.save(all, to: notesURL, label: "LoRA")
        }
    }

    /// The engine's form of a request's LoRAs, or an error naming the first
    /// that is not here. Drawing without it would be a silently wrong image.
    func resolve(_ loras: [ImageLoRA]) throws -> [AnimaLoRA] {
        guard !loras.isEmpty else { return [] }
        let known = entries()
        return try loras.map { lora in
            guard let entry = known.first(where: { $0.name == lora.name }) else {
                throw ImageLoRAError.notImported(lora.name, available: known.map(\.name))
            }
            return AnimaLoRA(url: entry.url, strength: lora.strength)
        }
    }

    private func url(named name: String) -> URL {
        folder.appendingPathComponent(name).appendingPathExtension("safetensors")
    }

    /// The name goes into menus, saved chats, and API requests, which refuse
    /// slashes (Finder shows a colon as one) and names over 255 bytes.
    static func cleanName(_ name: String) -> String {
        let banned = CharacterSet.controlCharacters.union(CharacterSet(charactersIn: "/\\:"))
        let text = String(String.UnicodeScalarView(name.unicodeScalars.map {
            banned.contains($0) ? "-" : $0
        }))
        var clean = text.trimmingCharacters(in: CharacterSet(charactersIn: ". "))
        while clean.utf8.count > 200 { clean.removeLast() }
        return clean.isEmpty ? "LoRA" : clean
    }
}

enum ImageLoRAError: LocalizedError, Equatable {
    case notImported(String, available: [String])
    case modelTakesNone

    var errorDescription: String? {
        switch self {
        case .notImported(let name, let available):
            let list = available.isEmpty ? "none" : available.joined(separator: ", ")
            return "No imported LoRA is named '\(name)'. Imported: \(list)."
        case .modelTakesNone:
            return "This image model cannot use LoRAs. Only Anima Turbo can."
        }
    }

    /// For every model but Anima, which would otherwise draw a plain image
    /// and say nothing.
    static func refuseLoRAs(in options: ImageGenerateOptions) throws {
        guard options.loras.isEmpty else { throw modelTakesNone }
    }
}

/// The library as the views see it.
@MainActor
final class ImageLoRAShelf: ObservableObject {
    static let shared = ImageLoRAShelf()

    @Published private(set) var entries: [ImageLoRALibrary.Entry] = []
    @Published private(set) var adding = false
    @Published var failure: String?

    private let library: () -> ImageLoRALibrary

    init(library: @escaping () -> ImageLoRALibrary = { .standard }) {
        self.library = library
        reload()
    }

    func reload() { entries = library().entries() }

    /// Off the main thread: a file on another disk is a real copy.
    func add(_ file: URL) async {
        guard !adding else { return }
        adding = true
        failure = nil
        let library = library()
        let result = await Task.detached { Result { try library.add(file) } }.value
        if case .failure(let error) = result { failure = error.localizedDescription }
        adding = false
        reload()
    }

    func setNotes(_ notes: ImageLoRALibrary.Notes, for name: String) {
        library().setNotes(notes, for: name)
        reload()
    }

    /// False when the file is still there.
    func delete(_ entry: ImageLoRALibrary.Entry) -> Bool {
        defer { reload() }
        do {
            try library().delete(entry)
            return true
        } catch {
            failure = error.localizedDescription
            return false
        }
    }
}
