import Foundation
import ImageLoRAEngine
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
        library = library(.anima)
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: root)
    }

    private func library(_ model: ImageLoRAModel) -> ImageLoRALibrary {
        ImageLoRALibrary(model: model, folder: root.appendingPathComponent("library/\(model.rawValue)"))
    }

    /// The smallest file the engine accepts: one rank-1 layer.
    private func loraFile(
        _ name: String, layer: String = "diffusion_model.blocks.0.cross_attn.k_proj",
        inputs: Int = 1024, outputs: Int = 2048
    ) throws -> URL {
        let middle = inputs * 2
        let end = middle + outputs * 2
        let header = """
            {"\(layer).lora_A.weight":{"dtype":"BF16","shape":[1,\(inputs)],"data_offsets":[0,\(middle)]},\
            "\(layer).lora_B.weight":{"dtype":"BF16","shape":[\(outputs),1],"data_offsets":[\(middle),\(end)]}}
            """
        var data = withUnsafeBytes(of: UInt64(header.utf8.count).littleEndian) { Data($0) }
        data.append(Data(header.utf8))
        data.append(Data(count: end))
        let url = root.appendingPathComponent(name)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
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
        XCTAssertNoThrow(try LoRASummary.read(entries[0].url, table: .anima))
        // Nothing half-copied stays behind.
        let files = try FileManager.default.contentsOfDirectory(atPath: library.folder.path)
        XCTAssertEqual(files.count, 2)
    }

    func testARefusedFileIsNotCopied() throws {
        let other = try loraFile("sdxl.safetensors", layer: "lora_unet_input_blocks_4_1_proj_in")
        XCTAssertThrowsError(try library.add(other)) {
            guard case LoRAFileError.wrongModel = $0 else { return XCTFail("\($0)") }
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
        XCTAssertNoThrow(try LoRASummary.read(XCTUnwrap(library.entries().first).url, table: .anima))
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
                model: .anima, name: "x", url: root, notes: .init(triggers: "", source: source)).sourceURL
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
            [LoRAInput(url: file, strength: 0.6)])
        for bad in ["missing", "../outside", outside.path, "style.safetensors", ""] {
            XCTAssertThrowsError(try library.resolve([ImageLoRA(name: bad)]), bad) {
                XCTAssertEqual($0 as? ImageLoRAError, .notImported(bad, available: ["style"]))
            }
        }
    }

    func testTheShelfReportsAFailureAndThenRecovers() async throws {
        let folder = try XCTUnwrap(root)
        let shelf = ImageLoRAShelf(library: {
            ImageLoRALibrary(model: $0, folder: folder.appendingPathComponent($0.rawValue))
        })
        await shelf.add(root.appendingPathComponent("missing.safetensors"))
        XCTAssertNotNil(shelf.failure)
        await shelf.add(try loraFile("style.safetensors"))
        XCTAssertNil(shelf.failure)
        XCTAssertEqual(shelf.entries.map(\.name), ["style"])
        XCTAssertFalse(shelf.adding)
        XCTAssertTrue(shelf.delete(try XCTUnwrap(shelf.entries.first)))
        XCTAssertEqual(shelf.entries, [])
    }

    func testAFileGoesToTheModelItWasMadeForAndNamesMayRepeat() async throws {
        let folder = try XCTUnwrap(root)
        let shelf = ImageLoRAShelf(library: {
            ImageLoRALibrary(model: $0, folder: folder.appendingPathComponent($0.rawValue))
        })
        let files: [(ImageLoRAModel, URL)] = [
            (.anima, try loraFile("style.safetensors")),
            (.qwenImage, try loraFile(
                "b/style.safetensors", layer: "transformer.transformer_blocks.3.attn.to_q",
                inputs: 4096, outputs: 4096)),
            (.zImage, try loraFile(
                "c/style.safetensors", layer: "diffusion_model.layers.3.attention.to_q",
                inputs: 3840, outputs: 3840)),
        ]
        for (model, file) in files {
            await shelf.add(file)
            XCTAssertNil(shelf.failure)
            XCTAssertEqual(shelf.entries(for: model).map(\.name), ["style"], "\(model)")
        }
        XCTAssertEqual(shelf.entries(for: nil), [])
        XCTAssertEqual(Set(shelf.entries.map(\.id)).count, 3)
        // Deleting or describing one leaves its namesakes alone.
        let middle = try XCTUnwrap(shelf.entries(for: .qwenImage).first)
        shelf.setNotes(.init(triggers: "ink"), for: middle)
        XCTAssertEqual(shelf.entries.filter { !$0.triggerWords.isEmpty }.map(\.model), [.qwenImage])
        XCTAssertTrue(shelf.delete(middle))
        XCTAssertEqual(shelf.entries.map(\.model), [.anima, .zImage])

        await shelf.add(try loraFile("sdxl.safetensors", layer: "lora_unet_input_blocks_4_1_proj_in"))
        let failure = try XCTUnwrap(shelf.failure)
        for model in ImageLoRAModel.allCases { XCTAssertTrue(failure.contains(model.displayName), failure) }
    }

    // MARK: - Requests

    private let loras = [ImageLoRA(name: "flat", strength: 0.6), ImageLoRA(name: "boost")]

    private func install(_ modelID: String) -> ImageInstalledModel {
        ImageInstalledModel(
            alias: modelID, modelID: modelID, revision: "r",
            path: "/models/\(modelID).gturbo", width: 1024, height: 1024, schedulerSteps: 8)
    }

    func testEachModelKeepsItsOwnChoice() {
        let model = AppModel()
        let installs = [
            install("mflux-community/anima-turbo-mflux-q8"), install("andrevp/Z-Image-Turbo-MLX-4bit"),
            install("Sawfwair/Qwen-Image-2.1-Turbo-MLX-Mixed-4bit"), install("baa-ai/Krea-2-Turbo-RAM-9GB-MLX"),
        ]
        model.imageModels = installs
        XCTAssertEqual(
            installs.map { ImageLoRAModel(modelID: $0.modelID) }, [.anima, .zImage, .qwenImage, nil])
        model.selectImageModel(installs[0])
        model.imageLoRAs = loras
        for other in installs.dropFirst() {
            model.selectImageModel(other)
            XCTAssertEqual(model.imageGenerateOptions(prompt: "x", seed: 1).loras, [], other.alias)
        }
        // Krea takes none, so there is nothing to choose for it.
        model.setImageLoRA("flat", on: true)
        XCTAssertEqual(model.imageLoRAs, [])
        model.selectImageModel(installs[1])
        model.setImageLoRA("pixel", on: true)
        XCTAssertEqual(model.imageGenerateOptions(prompt: "x", seed: 1).loras.map(\.name), ["pixel"])
        model.selectImageModel(installs[0])
        XCTAssertEqual(model.imageGenerateOptions(prompt: "x", seed: 1).loras, loras)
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

    // MARK: - Choosing

    func testChoosingStopsAtTheEngineLimitAndNeverRepeats() {
        let model = AppModel()
        let anima = install("mflux-community/anima-turbo-mflux-q8")
        model.imageModels = [anima]
        model.selectImageModel(anima)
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
