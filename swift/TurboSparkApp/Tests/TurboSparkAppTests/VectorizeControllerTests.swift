import AppKit
import TurboSpark
import XCTest
@testable import TurboSparkApp

/// The SVG mode's state machine and its two safety rules: untrusted markup is
/// never rendered, and the gallery never lists an item with missing files.
@MainActor
final class VectorizeControllerTests: XCTestCase {
    private var directory: URL!

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("vectorize-\(UUID().uuidString)", isDirectory: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: directory)
    }

    private static let circle =
        #"<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><circle cx="4" cy="4" r="3" fill="red"/></svg>"#

    private func solidImage(width: Int, height: Int, alpha: CGFloat) -> NSImage {
        let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: height, bitsPerSample: 8,
            samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
            bytesPerRow: 0, bitsPerPixel: 0)!
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
        NSColor(red: 0, green: 0, blue: 0, alpha: alpha).setFill()
        NSRect(x: 0, y: 0, width: width, height: height).fill()
        NSGraphicsContext.restoreGraphicsState()
        let image = NSImage(size: NSSize(width: width, height: height))
        image.addRepresentation(rep)
        return image
    }

    private func makeController(engine: FakeVectorizeEngine) -> VectorizeController {
        let controller = VectorizeController(gallery: VectorizeGalleryStore(directory: directory))
        controller.trunkPath = { "/models/unlimited-svg.gturbo" }
        controller.towerPath = { "/models/unlimited-svg-vision-tower.gturbo-vision" }
        controller.openEngine = { _, _ in engine }
        return controller
    }

    private func waitIdle(_ controller: VectorizeController) async {
        for _ in 0..<200 where controller.isBusy { try? await Task.sleep(for: .milliseconds(10)) }
        XCTAssertFalse(controller.isBusy)
    }

    func testPreviewRefusesAnSVGWithUnsafeReasons() {
        XCTAssertNotNil(VectorizeController.preview(svg: Self.circle, unsafeReasons: []))
        XCTAssertNil(VectorizeController.preview(svg: Self.circle, unsafeReasons: ["script element"]))
        XCTAssertNil(VectorizeController.preview(svg: nil, unsafeReasons: []))
    }

    func testTheSquareCanvasIsCroppedToTheInputsShape() {
        let square = #"<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024"><rect/></svg>"#
        XCTAssertEqual(
            VectorizeController.croppedToInput(square, width: 2048, height: 1024),
            #"<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="512" viewBox="0 256 1024 512"><rect/></svg>"#)
        XCTAssertEqual(
            VectorizeController.croppedToInput(square, width: 851, height: 1600),
            #"<svg xmlns="http://www.w3.org/2000/svg" width="544.64" height="1024" viewBox="239.68 0 544.64 1024"><rect/></svg>"#)
        // Square input, a non-square box, or no box: left exactly as generated.
        XCTAssertEqual(VectorizeController.croppedToInput(square, width: 300, height: 300), square)
        let wide = #"<svg viewBox="0 0 800 600"><rect/></svg>"#
        XCTAssertEqual(VectorizeController.croppedToInput(wide, width: 2048, height: 1024), wide)
        let bare = #"<svg width="1024" height="1024"><rect/></svg>"#
        XCTAssertEqual(VectorizeController.croppedToInput(bare, width: 2048, height: 1024), bare)
    }

    func testFlattenedPNGPaintsTransparencyWhiteAndCapsTheSide() throws {
        let png = try XCTUnwrap(VectorizeController.flattenedPNG(solidImage(width: 4096, height: 1024, alpha: 0)))
        let rep = try XCTUnwrap(NSBitmapImageRep(data: png))
        XCTAssertEqual(rep.pixelsWide, 2048)
        XCTAssertEqual(rep.pixelsHigh, 512)
        let color = try XCTUnwrap(rep.colorAt(x: 10, y: 10)?.usingColorSpace(.sRGB))
        XCTAssertEqual(color.redComponent, 1, accuracy: 0.01, "transparent must flatten to white, not black")
        XCTAssertEqual(color.alphaComponent, 1, accuracy: 0.01)
    }

    func testRunStoresAnItemAndRendersTheSVG() async throws {
        let engine = FakeVectorizeEngine(svg: Self.circle, unsafe: [])
        let controller = makeController(engine: engine)
        controller.setInput(solidImage(width: 16, height: 16, alpha: 1))
        controller.preset = .photo
        controller.run()
        await waitIdle(controller)

        XCTAssertEqual(engine.lastOptions?.temperature, 0.6)
        XCTAssertEqual(controller.svg, Self.circle)
        XCTAssertNotNil(controller.previewImage)
        XCTAssertEqual(controller.items.count, 1)
        XCTAssertEqual(controller.selectedItemID, controller.items.first?.id)

        // A fresh store reads the same gallery back from disk.
        let reopened = VectorizeController(gallery: VectorizeGalleryStore(directory: directory))
        let item = try XCTUnwrap(reopened.items.first)
        XCTAssertEqual(item.preset, .photo)
        XCTAssertEqual(try String(contentsOf: XCTUnwrap(reopened.fileURL(for: item)), encoding: .utf8), Self.circle)
    }

    func testAWideRunIsShownAndSavedAtTheInputsShape() async throws {
        let square = #"<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024"><rect width="1024" height="1024" fill="red"/></svg>"#
        let controller = makeController(engine: FakeVectorizeEngine(svg: square, unsafe: []))
        controller.setInput(solidImage(width: 64, height: 32, alpha: 1))
        controller.run()
        await waitIdle(controller)

        XCTAssertTrue(controller.svg?.contains(#"viewBox="0 256 1024 512""#) == true, controller.svg ?? "nil")
        XCTAssertEqual(controller.previewImage?.size, NSSize(width: 1024, height: 512))
        let item = try XCTUnwrap(controller.items.first)
        let saved = try String(contentsOf: XCTUnwrap(controller.fileURL(for: item)), encoding: .utf8)
        XCTAssertEqual(saved, controller.svg)
        XCTAssertEqual(controller.output, square, "the raw model output stays as generated")
    }

    func testUnsafeOutputIsKeptAsCodeButNeverPreviewed() async throws {
        let engine = FakeVectorizeEngine(svg: Self.circle, unsafe: ["script element"])
        let controller = makeController(engine: engine)
        controller.setInput(solidImage(width: 16, height: 16, alpha: 1))
        controller.run()
        await waitIdle(controller)

        XCTAssertNil(controller.previewImage)
        XCTAssertEqual(controller.unsafeReasons, ["script element"])
        let item = try XCTUnwrap(controller.items.first)
        controller.select(item)
        XCTAssertNil(controller.previewImage, "reopening from the gallery must not render it either")
        XCTAssertEqual(controller.svg, Self.circle)
    }

    func testDeleteRemovesTheItemAndItsFiles() async throws {
        let controller = makeController(engine: FakeVectorizeEngine(svg: Self.circle, unsafe: []))
        controller.setInput(solidImage(width: 16, height: 16, alpha: 1))
        controller.run()
        await waitIdle(controller)
        let item = try XCTUnwrap(controller.items.first)
        let file = try XCTUnwrap(controller.fileURL(for: item))
        XCTAssertTrue(FileManager.default.fileExists(atPath: file.path))

        controller.delete(item)
        XCTAssertTrue(controller.items.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: file.path))
        XCTAssertTrue(VectorizeGalleryStore(directory: directory).load().isEmpty)
    }

    func testRunNeedsBothParts() {
        let controller = makeController(engine: FakeVectorizeEngine(svg: Self.circle, unsafe: []))
        controller.towerPath = { nil }
        controller.setInput(solidImage(width: 16, height: 16, alpha: 1))
        XCTAssertFalse(controller.canRun)
        XCTAssertEqual(controller.missingAliases, [VectorizeController.towerAlias])
    }
}

private final class FakeVectorizeEngine: VectorizeEngine, @unchecked Sendable {
    let svg: String
    let unsafe: [String]
    private(set) var lastOptions: VectorizeOptions?

    init(svg: String, unsafe: [String]) {
        self.svg = svg
        self.unsafe = unsafe
    }

    func vectorize(_ image: VectorizeImage, options: VectorizeOptions) -> AsyncThrowingStream<GenerationEvent, Error> {
        lastOptions = options
        let body: [String: Any] = [
            "content": svg, "promptTokens": 1060, "newTokens": 12, "stopReason": "endOfTurn",
            "prefillSeconds": 0.1, "decodeSeconds": 0.2, "svg": svg, "unsafeReasons": unsafe,
        ]
        let svg = svg
        return AsyncThrowingStream { continuation in
            continuation.yield(.content(svg))
            do {
                let data = try JSONSerialization.data(withJSONObject: body)
                continuation.yield(.finished(try JSONDecoder().decode(GenerationResult.self, from: data)))
                continuation.finish()
            } catch {
                continuation.finish(throwing: error)
            }
        }
    }

    func cancel() {}
}
