import TurboSpark
import XCTest

@testable import TurboSparkApp

/// Anima from the catalog install to a PNG, a cancelled job and an unload,
/// on the real weights. Opt in with `TURBOSPARK_ANIMA_E2E=1` and a scratch
/// `TURBOSPARK_HOME`. The first run downloads 4 GB and needs 8 GB of disk.
/// `ServedImageMetalTests` covers the HTTP route on the same install.
@MainActor
final class AnimaEndToEndTests: XCTestCase {
    private static let alias = "anima-turbo-mlx-8bit"

    func testInstallGenerateCancelAndUnload() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["TURBOSPARK_ANIMA_E2E"] == "1", environment["TURBOSPARK_HOME"] != nil else {
            throw XCTSkip("set TURBOSPARK_ANIMA_E2E=1 and a scratch TURBOSPARK_HOME")
        }
        if try !TurboSparkCatalog.imageInstalled().contains(where: { $0.alias == Self.alias }) {
            for try await event in TurboSparkCatalog.installImage(Self.alias) {
                if case let .stage(stage) = event { print("ANIMA install: \(stage)") }
            }
        }
        let installed = try XCTUnwrap(
            TurboSparkCatalog.imageInstalled().first { $0.alias == Self.alias })
        XCTAssertEqual(installed.schedulerSteps, 8)
        XCTAssertEqual(installed.family, "anima-turbo")

        let session = try AppModel().sharedImageSession(for: installed)
        let options = ImageGenerateOptions(
            prompt: "masterpiece, best quality, score_7, safe, 1girl, red scarf, snow", seed: 7,
            width: 640, height: 512, steps: installed.schedulerSteps)
        let first = try await images(session.generate(options))
        let png = try XCTUnwrap(first.png)
        XCTAssertEqual(Array(png.prefix(4)), [137, 80, 78, 71])
        XCTAssertEqual(first.steps, 8)

        // Cancel inside denoising: no image, and the session still works.
        let cancelled = try await images(session.generate(options)) { step in
            if step == 2 { session.cancel() }
        }
        XCTAssertNil(cancelled.png)
        XCTAssertLessThan(cancelled.steps, 8)
        await session.waitUntilIdle()
        let again = try await images(session.generate(options))
        XCTAssertEqual(again.png, png, "the same seed must give the same file")
        await session.unload()
    }

    private func images(
        _ events: AsyncThrowingStream<ImageGenerationEvent, Error>, onStep: (Int) -> Void = { _ in }
    ) async throws -> (png: Data?, steps: Int) {
        var png: Data?
        var steps = 0
        for try await event in events {
            switch event {
            case let .stage(name, completed, _) where name == "transformer":
                steps = max(steps, completed)
                onStep(completed)
            case let .finished(result): png = result.png
            default: break
            }
        }
        return (png, steps)
    }
}
