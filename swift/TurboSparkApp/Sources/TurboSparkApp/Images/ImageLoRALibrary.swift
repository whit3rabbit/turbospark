import Anima
import Foundation
import ImageLoRAEngine
import QwenImage
import TurboSpark
import ZImage

/// The image models that can use LoRAs. A LoRA fits one of them only.
enum ImageLoRAModel: String, CaseIterable, Sendable {
    /// Also the name of the model's folder, so never change one.
    case anima = "anima-turbo"
    case qwenImage = "qwen-image-2.1"
    case zImage = "z-image"

    init?(modelID: String) {
        switch ImageModelFamily.family(for: modelID) {
        case "anima-turbo": self = .anima
        // One architecture: the base model and Turbo take the same LoRAs.
        case "qwen-image-2.1", "qwen-image-2.1-turbo": self = .qwenImage
        case "z-image": self = .zImage
        default: return nil
        }
    }

    var table: LoRATable {
        switch self {
        case .anima: return .anima
        case .qwenImage: return .qwenImage21
        case .zImage: return .zImage
        }
    }

    /// A product name, the same in every language.
    var displayName: String { table.model }

    /// The model a LoRA file was made for, from the layers it changes.
    static func model(for file: URL) throws -> ImageLoRAModel {
        allCases[try LoRATable.index(for: file, in: allCases.map(\.table))]
    }
}

/// The LoRAs the user has imported for one model: one folder of `.safetensors` files,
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
        let model: ImageLoRAModel
        let name: String
        let url: URL
        var notes: Notes
        /// Two models can each have a LoRA with one name.
        var id: String { "\(model.rawValue)/\(name)" }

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

    let model: ImageLoRAModel
    let folder: URL

    /// Beside the models, so every profile and `TURBOSPARK_HOME` see one list.
    static func standard(_ model: ImageLoRAModel) -> ImageLoRALibrary {
        ImageLoRALibrary(
            model: model,
            folder: URL(
                fileURLWithPath: ModelStorageManager.defaultTurboSparkStoreRoot, isDirectory: true
            ).appendingPathComponent("loras/\(model.rawValue)", isDirectory: true))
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
                return Entry(model: model, name: name, url: url, notes: notes[name] ?? Notes())
            }
            .sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    /// Checks the file, then copies it in. Returns its name here.
    func add(_ file: URL) throws -> String {
        let files = FileManager.default
        // Resolved first, or a link would be copied instead of its file.
        let source = file.resolvingSymlinksInPath()
        _ = try LoRASummary.read(source, table: model.table)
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
    func resolve(_ loras: [ImageLoRA]) throws -> [LoRAInput] {
        guard !loras.isEmpty else { return [] }
        let known = entries()
        return try loras.map { lora in
            guard let entry = known.first(where: { $0.name == lora.name }) else {
                throw ImageLoRAError.notImported(lora.name, available: known.map(\.name))
            }
            return LoRAInput(url: entry.url, strength: lora.strength)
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

    var errorDescription: String? {
        switch self {
        case .notImported(let name, let available):
            let list = available.isEmpty ? "none" : available.joined(separator: ", ")
            return "No imported LoRA is named '\(name)'. Imported: \(list)."
        }
    }
}

/// Every model's library, as the views see them.
@MainActor
final class ImageLoRAShelf: ObservableObject {
    static let shared = ImageLoRAShelf()

    @Published private(set) var entries: [ImageLoRALibrary.Entry] = []
    @Published private(set) var adding = false
    @Published var failure: String?

    private let library: @Sendable (ImageLoRAModel) -> ImageLoRALibrary

    init(library: @escaping @Sendable (ImageLoRAModel) -> ImageLoRALibrary = { .standard($0) }) {
        self.library = library
        reload()
    }

    func reload() { entries = ImageLoRAModel.allCases.flatMap { library($0).entries() } }

    func entries(for model: ImageLoRAModel?) -> [ImageLoRALibrary.Entry] {
        entries.filter { $0.model == model }
    }

    /// Files it under the model it was made for, whichever one is selected.
    /// Off the main thread: a file on another disk is a real copy.
    func add(_ file: URL) async {
        guard !adding else { return }
        adding = true
        failure = nil
        let library = library
        let result = await Task.detached {
            Result { try library(ImageLoRAModel.model(for: file.resolvingSymlinksInPath())).add(file) }
        }.value
        if case .failure(let error) = result { failure = error.localizedDescription }
        adding = false
        reload()
    }

    func setNotes(_ notes: ImageLoRALibrary.Notes, for entry: ImageLoRALibrary.Entry) {
        library(entry.model).setNotes(notes, for: entry.name)
        reload()
    }

    /// False when the file is still there.
    func delete(_ entry: ImageLoRALibrary.Entry) -> Bool {
        defer { reload() }
        do {
            try library(entry.model).delete(entry)
            return true
        } catch {
            failure = error.localizedDescription
            return false
        }
    }
}
