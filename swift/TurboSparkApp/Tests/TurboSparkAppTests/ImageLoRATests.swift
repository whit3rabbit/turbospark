import Anima
import Foundation
import TurboSpark
import XCTest

@testable import TurboSparkApp

@MainActor
final class ImageLoRATests: XCTestCase {
    private var root: URL!
    private var library: ImageLoRALibrary!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("image-lora-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        library = ImageLoRALibrary(folder: root.appendingPathComponent("library"))
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: root)
    }

    /// The smallest file the engine accepts: one rank-1 layer.
    private func loraFile(
        _ name: String, layer: String = "diffusion_model.blocks.0.cross_attn.k_proj"
    ) throws -> URL {
        let header = """
            {"\(layer).lora_A.weight":{"dtype":"BF16","shape":[1,1024],"data_offsets":[0,2048]},\
            "\(layer).lora_B.weight":{"dtype":"BF16","shape":[2048,1],"data_offsets":[2048,6144]}}
            """
        var data = withUnsafeBytes(of: UInt64(header.utf8.count).littleEndian) { Data($0) }
        data.append(Data(header.utf8))
        data.append(Data(count: 6144))
        let url = root.appendingPathComponent(name)
        try data.write(to: url)
        return url
    }

    // MARK: - Library

    func testAddingCopiesTheFileAndKeepsNamesApart() throws {
        XCTAssertEqual(library.entries(), [])
        let file = try loraFile("16.5flat 1V.safetensors")
        XCTAssertEqual(try library.add(file), "16.5flat 1V")
        XCTAssertEqual(try library.add(file), "16.5flat 1V 2")
        try FileManager.default.removeItem(at: file)

        let entries = library.entries()
        XCTAssertEqual(entries.map(\.name), ["16.5flat 1V", "16.5flat 1V 2"])
        XCTAssertNoThrow(try AnimaLoRASummary.read(entries[0].url))
        // Nothing half-copied stays behind.
        let files = try FileManager.default.contentsOfDirectory(atPath: library.folder.path)
        XCTAssertEqual(files.count, 2)
    }

    func testARefusedFileIsNotCopied() throws {
        let other = try loraFile("sdxl.safetensors", layer: "lora_unet_input_blocks_4_1_proj_in")
        XCTAssertThrowsError(try library.add(other)) {
            guard case AnimaLoRAError.wrongModel = $0 else { return XCTFail("\($0)") }
        }
        let pickle = root.appendingPathComponent("old.pt")
        try Data("x".utf8).write(to: pickle)
        XCTAssertThrowsError(try library.add(pickle))
        XCTAssertEqual(library.entries(), [])
    }

    func testALinkIsAddedAsTheFileItPointsTo() throws {
        let file = try loraFile("real.safetensors")
        let link = root.appendingPathComponent("link.safetensors")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: file)
        XCTAssertEqual(try library.add(link), "link")
        try FileManager.default.removeItem(at: file)
        XCTAssertNoThrow(try AnimaLoRASummary.read(XCTUnwrap(library.entries().first).url))
    }

    func testNamesAreSafeForMenusAndTheAPI() {
        XCTAssertEqual(ImageLoRALibrary.cleanName("a:b/c\\d\ne"), "a-b-c-d-e")
        XCTAssertEqual(ImageLoRALibrary.cleanName(".hidden "), "hidden")
        XCTAssertEqual(ImageLoRALibrary.cleanName("..."), "LoRA")
        let long = ImageLoRALibrary.cleanName(String(repeating: "\u{753B}", count: 300))
        XCTAssertLessThanOrEqual(long.utf8.count, 200)
        XCTAssertFalse(long.isEmpty)
    }

    func testNotesStayWithTheirLoRAAndGoWithIt() throws {
        let file = try loraFile("style.safetensors")
        let name = try library.add(file)
        library.setNotes(
            .init(triggers: " anime coloring, ,masterpiece ", source: "https://example.com/1"), for: name)
        let entry = try XCTUnwrap(library.entries().first)
        XCTAssertEqual(entry.triggerWords, ["anime coloring", "masterpiece"])
        XCTAssertEqual(entry.sourceURL?.absoluteString, "https://example.com/1")

        try library.delete(entry)
        XCTAssertEqual(library.entries(), [])
        XCTAssertEqual(try library.add(file), name)
        XCTAssertEqual(library.entries().first?.notes, ImageLoRALibrary.Notes())
    }

    func testOnlyWebLinksOpen() {
        func link(_ source: String) -> URL? {
            ImageLoRALibrary.Entry(
                name: "x", url: root, notes: .init(triggers: "", source: source)).sourceURL
        }
        XCTAssertNotNil(link(" http://example.com "))
        for bad in ["", "example", "file:///etc/passwd", "javascript:alert(1)", "https://"] {
            XCTAssertNil(link(bad), bad)
        }
    }

    func testRequestsResolveByListedNameOnly() throws {
        let outside = try loraFile("outside.safetensors")
        let name = try library.add(loraFile("style.safetensors"))
        let file = try XCTUnwrap(library.entries().first).url
        XCTAssertEqual(
            try library.resolve([ImageLoRA(name: name, strength: 0.6)]),
            [AnimaLoRA(url: file, strength: 0.6)])
        for bad in ["missing", "../outside", outside.path, "style.safetensors", ""] {
            XCTAssertThrowsError(try library.resolve([ImageLoRA(name: bad)]), bad) {
                XCTAssertEqual($0 as? ImageLoRAError, .notImported(bad, available: ["style"]))
            }
        }
    }

    func testTheShelfReportsAFailureAndThenRecovers() async throws {
        let library = try XCTUnwrap(library)
        let shelf = ImageLoRAShelf(library: { library })
        await shelf.add(root.appendingPathComponent("missing.safetensors"))
        XCTAssertNotNil(shelf.failure)
        await shelf.add(try loraFile("style.safetensors"))
        XCTAssertNil(shelf.failure)
        XCTAssertEqual(shelf.entries.map(\.name), ["style"])
        XCTAssertFalse(shelf.adding)
        XCTAssertTrue(shelf.delete(try XCTUnwrap(shelf.entries.first)))
        XCTAssertEqual(shelf.entries, [])
    }

    // MARK: - Requests

    private let loras = [ImageLoRA(name: "flat", strength: 0.6), ImageLoRA(name: "boost")]

    private func install(_ modelID: String) -> ImageInstalledModel {
        ImageInstalledModel(
            alias: modelID, modelID: modelID, revision: "r",
            path: "/models/\(modelID).gturbo", width: 1024, height: 1024, schedulerSteps: 8)
    }

    func testOnlyAnimaGetsTheChosenLoRAs() {
        let model = AppModel()
        let anima = install("mflux-community/anima-turbo-mflux-q8")
        let zImage = install("andrevp/Z-Image-Turbo-MLX-4bit")
        model.imageModels = [anima, zImage]
        model.imageLoRAs = loras
        model.selectImageModel(anima)
        XCTAssertEqual(model.imageGenerateOptions(prompt: "x", seed: 1).loras, loras)
        // Kept for when the user comes back, but never sent.
        model.selectImageModel(zImage)
        XCTAssertEqual(model.imageGenerateOptions(prompt: "x", seed: 1).loras, [])
        XCTAssertEqual(model.imageLoRAs, loras)
    }

    func testEveryImageOfARunAndEveryRerunKeepsTheLoRAs() throws {
        let options = ImageGenerateOptions(prompt: "x", seed: 1, loras: loras)
        XCTAssertEqual(
            ImageGenerationSequence.requests(options: options, count: 2).map(\.loras), [loras, loras])
        let saved = try JSONDecoder().decode(
            AppImageRequest.self, from: JSONEncoder().encode(AppImageRequest(options: options)))
        XCTAssertEqual(saved.options, options)
        XCTAssertEqual(ImageVariation.options(from: saved, random: { 9 }).loras, loras)
    }

    func testAnImageSavedBeforeLoRAsStillLoads() throws {
        let old = #"{"prompt":"x","seed":1,"width":512,"height":512,"steps":8}"#
        let request = try JSONDecoder().decode(AppImageRequest.self, from: Data(old.utf8))
        XCTAssertEqual(request.options.loras, [])
    }

    func testImagesWithDifferentLoRAsAreNotOneRun() {
        func image(_ seed: UInt64, _ loras: [ImageLoRA]) -> AppArtifact {
            let when = Date(timeIntervalSince1970: 1_000 + Double(seed))
            return AppArtifact(
                chatID: UUID(uuidString: "00000000-0000-0000-0000-000000000001")!,
                path: "/tmp/\(seed).png", title: "Generated image", origin: .imageGeneration,
                createdAt: when, updatedAt: when,
                imageRequest: AppImageRequest(
                    options: ImageGenerateOptions(prompt: "x", seed: seed, loras: loras)))
        }
        XCTAssertNotNil(ImageResultRun.latest(in: [image(2, loras), image(1, loras)]))
        XCTAssertNil(ImageResultRun.latest(in: [image(2, loras), image(1, [])]))
    }

    /// Drawing a plain image instead would look like a LoRA that does nothing.
    func testOtherModelsRefuseLoRAs() async throws {
        let options = ImageGenerateOptions(prompt: "x", seed: 1, width: 512, height: 512, loras: loras)
        var qwen = install("ali-vilab/Qwen-Image-2.1-Turbo")
        qwen = ImageInstalledModel(
            alias: qwen.alias, modelID: qwen.modelID, revision: qwen.revision, path: qwen.path,
            width: 1024, height: 1024, schedulerSteps: 8, sourcePath: root.path)
        let sessions: [any ImageGenerationSession] = [
            MLXImageGenerationSession(model: install("andrevp/Z-Image-Turbo-MLX-4bit")),
            try QwenImageGenerationSession(model: qwen),
        ]
        for session in sessions {
            do {
                for try await _ in session.generate(options) {}
                XCTFail("\(type(of: session)) drew without the LoRAs")
            } catch {
                XCTAssertEqual(error as? ImageLoRAError, .modelTakesNone)
            }
            await session.unload()
        }
    }

    // MARK: - Choosing

    func testChoosingStopsAtTheEngineLimitAndNeverRepeats() {
        let model = AppModel()
        for index in 0..<20 { model.setImageLoRA("l\(index % 10)", on: true) }
        XCTAssertEqual(model.imageLoRAs.map(\.name), (0..<8).map { "l\($0)" })
        XCTAssertEqual(model.imageLoRAs.first?.strength, 1)
        model.setImageLoRA("l3", on: false)
        XCTAssertEqual(model.imageLoRAs.count, 7)
        XCTAssertFalse(model.imageLoRAs.contains { $0.name == "l3" })
    }

    func testATriggerWordIsAddedOnceAndBeforeTheStyle() {
        func insert(_ prompt: String, style: String? = nil) -> String {
            AppModel.insertingTrigger("anime coloring", into: prompt, style: style)
        }
        XCTAssertEqual(insert(""), "anime coloring")
        XCTAssertEqual(insert("a cat"), "a cat, anime coloring")
        XCTAssertEqual(insert("a cat, "), "a cat, anime coloring")
        XCTAssertEqual(insert("a cat, Anime Coloring, rain"), "a cat, Anime Coloring, rain")
        // Part of a longer phrase is not the word.
        XCTAssertEqual(insert("no anime coloring here"), "no anime coloring here, anime coloring")
        // The style must stay last, or choosing another one leaves it behind.
        let styled = insert("a cat, oil paint, soft", style: "oil paint, soft")
        XCTAssertEqual(styled, "a cat, anime coloring, oil paint, soft")
        XCTAssertEqual(AppModel.removingAppliedStyleText("oil paint, soft", from: styled), "a cat, anime coloring")
        XCTAssertEqual(insert("my own text", style: "oil paint, soft"), "my own text, anime coloring")
    }
}
