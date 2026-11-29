import TurboSpark
import XCTest

@testable import TurboSparkApp

/// The Music page's ACE-Step runs against the real checkpoint on Metal.
/// Opt in with `TURBOSPARK_ACE_STEP15_APP_E2E=1` and a `TURBOSPARK_HOME` that
/// has `ace-step15-turbo` installed; it needs about 13 GB of free memory.
@MainActor
final class AudioAceStepEndToEndTests: XCTestCase {
    private func audioBytes(_ item: AudioLibraryItem, _ assets: ManagedAssetStore, _ folder: URL) throws -> Data {
        let url = folder.appendingPathComponent("\(item.id.uuidString).wav")
        try AudioMediaIO.render(item.clips, store: assets, to: url, sampleRate: 48_000)
        return try Data(contentsOf: url)
    }

    func testTheMusicPageGeneratesReplaysAndCancelsOnTheRealCheckpoint() async throws {
        guard ProcessInfo.processInfo.environment["TURBOSPARK_ACE_STEP15_APP_E2E"] == "1" else {
            throw XCTSkip("set TURBOSPARK_ACE_STEP15_APP_E2E=1 with ace-step15-turbo installed")
        }
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let vault = ProfileVaultStore(rootProvider: { root.appendingPathComponent("vault") }, profileIDProvider: { "ace-e2e" }, migrateLegacyData: false)
        _ = try vault.prepareForLaunch()
        let assets = ManagedAssetStore(vault: vault)
        let library = AudioLibraryStore(repository: ProfileRepository(store: vault))
        let controller = AudioWorkspaceController(library: library, assets: assets)
        defer { controller.shutdown() }
        while controller.isRefreshingModels { try await Task.sleep(for: .milliseconds(20)) }

        controller.selectPage(.music)
        XCTAssertEqual(controller.recipe.modelID, AudioWorkspaceController.aceStepMusicAlias)
        XCTAssertTrue(controller.modelInstalled, "install ace-step15-turbo into TURBOSPARK_HOME first")
        XCTAssertNil(controller.modelGate)

        // Every ACE-Step setting at once, with a seed of 0.
        controller.recipe.caption = "A gentle classical piano ballad with a warm voice"
        controller.recipe.lyrics = "[Verse]\nSoft light on the water\nQuiet morning sky"
        controller.recipe.durationSeconds = 12
        controller.recipe.aceSettings = AudioAceStepSettings(
            bpm: 90, keyScale: "C major", timeSignature: "3", vocalLanguage: "en", shift: 1, dcw: false)
        XCTAssertNil(controller.musicValidationMessage)
        XCTAssertTrue(controller.canRun)

        func generate() async throws -> AudioLibraryItem {
            let before = Set(try library.load().map(\.id))
            controller.run()
            await controller.jobTask?.value
            return try XCTUnwrap(library.load().first { !before.contains($0.id) }, controller.error ?? "no take")
        }

        let first = try await generate()
        XCTAssertNil(controller.error)
        XCTAssertEqual(first.status, .completed)
        XCTAssertEqual(first.modelFamily, "ace_step15")
        XCTAssertEqual(first.recipe.seed, 0)
        let seed = try XCTUnwrap(first.resolvedSeed)
        XCTAssertNotEqual(seed, 0)
        let clip = try XCTUnwrap(first.clips.first)
        XCTAssertEqual(clip.sampleRate, 48_000)
        XCTAssertEqual(clip.channels, 2)
        XCTAssertEqual(Double(clip.frameCount) / 48_000, 12, accuracy: 0.1)
        let firstAudio = try audioBytes(first, assets, root)

        // Seed 0 draws again: another song.
        let second = try await generate()
        XCTAssertNotEqual(second.resolvedSeed, seed)
        XCTAssertNotEqual(try audioBytes(second, assets, root), firstAudio)

        // Run Again repeats the first take exactly and leaves the editor at 0.
        let before = Set(try library.load().map(\.id))
        controller.runAgain(first)
        await controller.jobTask?.value
        XCTAssertNil(controller.error)
        let replay = try XCTUnwrap(library.load().first { !before.contains($0.id) })
        XCTAssertEqual(replay.resolvedSeed, seed)
        XCTAssertEqual(try audioBytes(replay, assets, root), firstAudio)
        XCTAssertEqual(controller.recipe.seed, 0)
        XCTAssertEqual(controller.page, .music)

        // A caption past the token limit still renders, and says what was cut.
        controller.recipe.aceSettings = AudioAceStepSettings()
        controller.recipe.instrumental = true
        controller.recipe.caption = Array(repeating: "lush orchestral strings and soft brass,", count: 80).joined(separator: " ")
        let cut = try await generate()
        XCTAssertEqual(cut.status, .completed)
        XCTAssertEqual(controller.error, AudioWorkspaceController.truncationNotice(captionCut: true, lyricsCut: false))
        XCTAssertEqual(cut.recipe.lyrics, "[Instrumental]")

        // Cancelling saves nothing and is not an error.
        controller.error = nil
        controller.recipe.caption = "Quiet piano"
        controller.recipe.durationSeconds = 60
        let count = try library.load().count
        controller.run()
        try await Task.sleep(for: .seconds(2))
        controller.cancel()
        await controller.jobTask?.value
        XCTAssertNil(controller.error)
        XCTAssertEqual(try library.load().count, count)
        XCTAssertFalse(controller.isBusy)
    }

    /// Restyle on the real checkpoint: a source imported from a file, two long
    /// restyles back to back, a new song straight after, and an exact replay
    /// after the source was deleted.
    func testRestyleOnTheRealCheckpoint() async throws {
        guard ProcessInfo.processInfo.environment["TURBOSPARK_ACE_STEP15_APP_E2E"] == "1" else {
            throw XCTSkip("set TURBOSPARK_ACE_STEP15_APP_E2E=1 with ace-step15-turbo installed")
        }
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let vault = ProfileVaultStore(rootProvider: { root.appendingPathComponent("vault") }, profileIDProvider: { "ace-restyle" }, migrateLegacyData: false)
        _ = try vault.prepareForLaunch()
        let assets = ManagedAssetStore(vault: vault)
        let library = AudioLibraryStore(repository: ProfileRepository(store: vault))
        let controller = AudioWorkspaceController(library: library, assets: assets)
        defer { controller.shutdown() }
        while controller.isRefreshingModels { try await Task.sleep(for: .milliseconds(20)) }
        controller.selectPage(.music)

        func generate(_ label: String) async throws -> AudioLibraryItem {
            XCTAssertTrue(controller.canRun, "\(label): \(controller.musicValidationMessage ?? "blocked")")
            let before = Set(try library.load().map(\.id))
            let started = Date()
            controller.run()
            await controller.jobTask?.value
            let take = try XCTUnwrap(library.load().first { !before.contains($0.id) }, "\(label): \(controller.error ?? "no take")")
            print("E2E \(label): \(String(format: "%.1f", Date().timeIntervalSince(started))) s")
            return take
        }

        // A 60 second song to restyle, written to a file and imported back.
        controller.recipe.caption = "A gentle classical piano ballad"
        controller.recipe.durationSeconds = 60
        let original = try await generate("create 60 s")
        let file = root.appendingPathComponent("source.wav")
        try AudioMediaIO.render(original.clips, store: assets, to: file, sampleRate: 44_100)
        XCTAssertTrue(controller.importAudio(from: file, asRestyleSource: true))
        await controller.importTask?.value
        for _ in 0..<500 where controller.recipe.restyle?.source == nil { try await Task.sleep(for: .milliseconds(20)) }
        let source = try XCTUnwrap(controller.recipe.restyle?.source)
        XCTAssertEqual(source.duration, 60, accuracy: 0.1)

        controller.recipe.restyling = true
        controller.recipe.caption = "Heavy metal with distorted guitars and double kick drums"
        controller.recipe.lyrics = ""
        controller.recipe.seed = 0
        let first = try await generate("restyle 60 s")
        XCTAssertNil(controller.error)
        XCTAssertEqual(first.status, .completed)
        XCTAssertEqual(first.sourceID, source.sourceID)
        XCTAssertEqual(Double(try XCTUnwrap(first.clips.first).frameCount) / 48_000, 60, accuracy: 0.1)
        XCTAssertNil(controller.session, "a restyle releases the model")
        let firstAudio = try audioBytes(first, assets, root)

        // A second one straight away, with other strengths.
        controller.recipe.restyleSettings.strength = 0.75
        controller.recipe.restyleSettings.noiseStrength = 0.3
        let second = try await generate("restyle 60 s again")
        XCTAssertNil(controller.error)
        XCTAssertNotEqual(try audioBytes(second, assets, root), firstAudio)

        // A new song straight after a restyle.
        controller.recipe.restyling = nil
        controller.recipe.durationSeconds = 60
        _ = try await generate("create after restyle")
        XCTAssertNil(controller.error)

        // The source item is deleted and collected; the take still replays.
        let imported = try XCTUnwrap(controller.items.first { $0.id == source.sourceID })
        controller.delete(imported)
        try library.collectUnusedAssets()
        let before = Set(try library.load().map(\.id))
        controller.runAgain(first)
        await controller.jobTask?.value
        XCTAssertNil(controller.error)
        let replay = try XCTUnwrap(library.load().first { !before.contains($0.id) }, controller.error ?? "no replay")
        XCTAssertEqual(replay.resolvedSeed, first.resolvedSeed)
        XCTAssertEqual(try audioBytes(replay, assets, root), firstAudio)
    }
}
