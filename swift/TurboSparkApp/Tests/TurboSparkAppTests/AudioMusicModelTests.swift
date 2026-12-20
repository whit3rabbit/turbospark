import TurboSpark
import XCTest

@testable import TurboSparkApp

@MainActor
final class AudioMusicModelTests: XCTestCase {
    // The MiniMax Turbo pin. ACE-Step, the page's default, has its own tests
    // in `AudioAceStepMusicTests`.
    private let turbo = AudioWorkspaceController.miniMaxMusicAlias
    private let ace = AudioWorkspaceController.aceStepMusicAlias
    private let standard = "minimax-music3-4bit"

    private func withController(
        installed: String = "[]", notConnected: String = "[]",
        _ body: (AudioWorkspaceController) async throws -> Void
    ) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let vault = ProfileVaultStore(rootProvider: { root }, profileIDProvider: { "music-model" }, migrateLegacyData: false)
        _ = try vault.prepareForLaunch()
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let report = try decoder.decode(AudioInstalledReport.self, from: Data("""
            {"installed":\(installed),"not_connected":\(notConnected),"needs_adoption":[],"incompatible":[],"other_audio":[]}
            """.utf8))
        let snapshot = AudioCatalogSnapshot(profiles: try AudioCatalog.profiles(), installed: report, capabilities: [])
        let controller = AudioWorkspaceController(
            library: AudioLibraryStore(repository: ProfileRepository(store: vault)), assets: ManagedAssetStore(vault: vault),
            catalogReader: { snapshot })
        defer { controller.shutdown() }
        let refreshed = await eventually { !controller.isRefreshingModels }
        XCTAssertTrue(refreshed)
        try await body(controller)
    }

    private func record(_ alias: String) -> String {
        """
        {"alias":"\(alias)","path":"/models/\(alias)","family":"minimax_music3","status":"runs","install_bytes":100}
        """
    }

    func testAPickedModelShowsBeforeItIsInstalledAndDownloadsThatPin() async throws {
        try await withController { controller in
            controller.selectPage(.music)
            controller.selectModel(turbo)
            controller.recipe.caption = "Quiet piano"
            let profile = try XCTUnwrap(controller.selectedProfile)
            XCTAssertEqual(profile.identity.alias, turbo)
            XCTAssertEqual(controller.availableProfiles.map(\.identity.alias), [ace, AudioWorkspaceController.flashMusicAlias, turbo])
            XCTAssertGreaterThan(profile.downloadBytes, 0)
            XCTAssertEqual(controller.modelState(profile, download: nil), .notInstalled)
            XCTAssertFalse(controller.canRun)

            var requested: AudioProfileIdentity?
            var library: String?
            controller.installHandler = { profile, _, destination in
                requested = profile.identity
                library = destination
                return true
            }
            controller.installSelectedModel(library: "external-library")
            XCTAssertEqual(requested, profile.identity)
            XCTAssertEqual(library, "external-library")
        }
    }

    func testMusicIgnoresInstalledStandardAndPreservesAdvancedChoice() async throws {
        try await withController(installed: "[\(record(standard))]") { controller in
            controller.preferences.selectedModels[AudioTask.music.rawValue] = standard
            controller.selectPage(.music)
            XCTAssertEqual(controller.recipe.modelID, ace)
            XCTAssertFalse(controller.modelInstalled)
            controller.selectModel(standard)
            XCTAssertEqual(controller.recipe.modelID, ace)
            controller.flushPreferences()
            XCTAssertEqual(controller.preferences.selectedModels[AudioTask.music.rawValue], standard)

            controller.selectPage(.advanced)
            XCTAssertEqual(controller.selectedProfile?.identity.alias, standard)
            XCTAssertTrue(controller.modelInstalled)
        }
    }

    func testInstallRefreshKeepsTheModelAndDeletionFallsBackToTheDefault() async throws {
        try await withController(installed: "[\(record(turbo))]") { controller in
            controller.selectPage(.music)
            controller.recipe.caption = "Quiet piano"
            let pin = try XCTUnwrap(controller.selectedProfile).identity
            controller.installedPaths.removeAll()
            XCTAssertFalse(controller.canRun)

            controller.refreshModels()
            let refreshed = await eventually { !controller.isRefreshingModels }
            XCTAssertTrue(refreshed)
            XCTAssertEqual(controller.selectedProfile?.identity, pin)
            XCTAssertTrue(controller.canRun)

            // The successful delete callback removes the install before forgetting its choice.
            controller.installedPaths[turbo] = nil
            controller.installedRecords.removeAll()
            controller.forgetChoices(of: turbo)
            controller.flushPreferences()
            XCTAssertEqual(controller.selectedProfile?.identity.alias, ace)
            XCTAssertEqual(controller.modelState(try XCTUnwrap(controller.selectedProfile), download: nil), .notInstalled)
            XCTAssertFalse(controller.canRun)
        }
    }

    func testDisconnectedTurboNamesItsLibraryAndRefusesAnotherDownload() async throws {
        let offline = """
        [{"record":\(record(turbo)),"library_name":"Music SSD"}]
        """
        try await withController(notConnected: offline) { controller in
            controller.selectPage(.music)
            controller.recipe.caption = "Quiet piano"
            let profile = try XCTUnwrap(controller.selectedProfile)
            XCTAssertEqual(profile.identity.alias, turbo)
            XCTAssertEqual(controller.installStatus(for: profile), .notConnected(libraryName: "Music SSD"))
            XCTAssertEqual(AudioOfflineInstalls.statement(for: controller.installStatus(for: profile), language: .english),
                           "Installed on Music SSD, which is not connected. Connect the drive to use it.")
            XCTAssertFalse(controller.canRun)
            var queued = false
            controller.installHandler = { _, _, _ in queued = true; return true }
            controller.installSelectedModel()
            XCTAssertFalse(queued)
        }
    }

    func testRestoringAPresetOfAnUnlistedModelUsesTheDefaultAndRetainsItsInputs() async throws {
        try await withController { controller in
            var recipe = AudioRecipe()
            recipe.task = AudioTask.music.rawValue
            recipe.modelID = standard
            recipe.caption = "Quiet piano"
            recipe.lyrics = "[instrumental]"
            recipe.durationSeconds = 12
            recipe.seed = 7
            controller.applyPreset(AudioPreset(name: "Older preset", recipe: recipe))
            XCTAssertEqual(controller.page, .music)
            XCTAssertEqual(controller.selectedProfile?.identity.alias, ace)
            recipe.modelID = ace
            XCTAssertEqual(controller.recipe, recipe)
            XCTAssertFalse(controller.canRun)
        }
    }

    func testRunAgainRoutesStandardToAdvancedAndRetainsCheckpointAndInputs() async throws {
        try await withController(installed: "[\(record(standard))]") { controller in
            let profile = try XCTUnwrap(controller.profiles.first { $0.identity.alias == standard })
            var take = AudioLibraryItem(title: "Older take", kind: .music)
            take.recipe.task = AudioTask.music.rawValue
            take.recipe.modelID = standard
            take.recipe.seed = 7
            take.recipe.durationSeconds = 12
            take.modelFamily = profile.family
            take.modelIdentity = try JSONEncoder().encode(profile.identity)
            // No caption, so this routing test does not start model inference.
            controller.selectPage(.music)
            controller.runAgain(take)
            XCTAssertEqual(controller.page, .advanced)
            XCTAssertEqual(controller.selectedProfile?.identity, profile.identity)
            XCTAssertEqual(controller.recipe, take.recipe)
            XCTAssertNil(controller.jobTask)
            XCTAssertNil(controller.error)
        }
    }

    func testRunAgainRefusesAnOlderPinInsteadOfSubstitutingTurbo() async throws {
        try await withController(installed: "[\(record(standard))]") { controller in
            let profile = try XCTUnwrap(controller.profiles.first { $0.identity.alias == standard })
            var take = AudioLibraryItem(title: "Older pin", kind: .music)
            take.recipe.task = AudioTask.music.rawValue
            take.recipe.modelID = standard
            take.recipe.caption = "Quiet piano"
            take.modelFamily = profile.family
            let pin = profile.identity
            take.modelIdentity = try JSONEncoder().encode(AudioProfileIdentity(
                task: pin.task, alias: pin.alias, repository: pin.repository,
                revision: "earlier-revision", assetFingerprint: pin.assetFingerprint))
            controller.selectPage(.music)
            controller.runAgain(take)
            XCTAssertEqual(controller.page, .advanced)
            XCTAssertEqual(controller.recipe.modelID, standard)
            XCTAssertNotNil(controller.error)
            XCTAssertNil(controller.jobTask)
        }
    }

    func testRunAgainGeneratesANewTakeWithTheStandardLocalCheckpoint() async throws {
        try await withController { controller in
            let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
                .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            let model = root.appendingPathComponent("crates/audio/testdata/minimax_music3/converted_plain")
            var take = AudioLibraryItem(title: "Earlier local take", kind: .music)
            take.recipe.task = AudioTask.music.rawValue
            take.recipe.modelID = standard
            take.recipe.caption = "piano"
            take.recipe.lyrics = "[instrumental]"
            take.recipe.durationSeconds = 0.12
            take.recipe.steps = 1
            take.recipe.seed = 7
            take.modelFamily = "minimax_music3"
            take.localModelBookmark = try model.bookmarkData(
                options: .withSecurityScope, includingResourceValuesForKeys: nil, relativeTo: nil)
            try controller.save(take)
            controller.selectPage(.music)
            controller.runAgain(take)
            await controller.jobTask?.value
            XCTAssertNil(controller.error)
            XCTAssertEqual(controller.page, .advanced)
            let repeated = try XCTUnwrap(controller.library.load().first { $0.id != take.id && $0.kind == .music })
            XCTAssertEqual(repeated.status, .completed)
            XCTAssertEqual(repeated.recipe.modelID, standard)
            XCTAssertEqual(repeated.localModelBookmark, take.localModelBookmark)
            XCTAssertEqual(repeated.sourceID, take.id)
            XCTAssertEqual(repeated.resolvedSeed, 7)
        }
    }

    // MARK: - Batch

    func testBatchInputsGiveEveryTakeItsOwnSeed() {
        var recipe = AudioRecipe()
        var drawn: UInt64 = 100
        let draw = { () -> UInt64 in drawn += 1; return drawn }
        XCTAssertEqual(AudioWorkspaceController.musicBatchInputs(recipe, count: 3, family: "ace_step15", freshSeed: draw)
            .map(\.seed), [0, 0, 0], "ACE-Step draws per run and saves the drawn seed")
        XCTAssertEqual(AudioWorkspaceController.musicBatchInputs(recipe, count: 3, family: "minimax_music3", freshSeed: draw)
            .map(\.seed), [101, 102, 103], "MiniMax takes 0 as a fixed seed")
        recipe.seed = 7
        XCTAssertEqual(AudioWorkspaceController.musicBatchInputs(recipe, count: 4, family: "ace_step15", freshSeed: draw)
            .map(\.seed), [7, 8, 9, 10])
        recipe.seed = .max
        XCTAssertEqual(AudioWorkspaceController.musicBatchInputs(recipe, count: 3, family: "minimax_music3", freshSeed: draw)
            .map(\.seed), [.max, 1, 2], "The wrap skips 0, which would draw")
        XCTAssertEqual(AudioWorkspaceController.musicBatchInputs(recipe, count: 0, family: "ace_step15").count, 1)
    }

    private func fixtureBatch(_ controller: AudioWorkspaceController, size: Int) throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let model = root.appendingPathComponent("crates/audio/testdata/minimax_music3/converted_plain")
        controller.selectPage(.music)
        controller.selectModel(turbo)
        controller.preferences.localModels[turbo] = try model.bookmarkData(
            options: .withSecurityScope, includingResourceValuesForKeys: nil, relativeTo: nil)
        controller.recipe.caption = "piano"
        controller.recipe.lyrics = "[instrumental]"
        controller.recipe.durationSeconds = 0.12
        controller.recipe.musicStepsOverride = 1
        controller.recipe.seed = 7
        controller.musicBatchSize = size
    }

    func testABatchRunsItsTakesOneAfterAnother() async throws {
        try await withController { controller in
            try fixtureBatch(controller, size: 3)
            XCTAssertTrue(controller.canRun, controller.error ?? "")
            controller.run()
            XCTAssertEqual(controller.musicBatchPosition?.index, 1)
            XCTAssertEqual(controller.musicBatchPosition?.total, 3)
            var waits = 0
            while controller.isBusy, waits < 50 {
                await controller.jobTask?.value
                await Task.yield()
                waits += 1
            }
            XCTAssertNil(controller.error)
            XCTAssertFalse(controller.isBusy)
            XCTAssertNil(controller.musicBatchPosition)
            XCTAssertEqual(controller.musicBatchTotal, 0)
            let takes = try controller.library.load().filter { $0.kind == .music && $0.status == .completed }
            XCTAssertEqual(Set(takes.compactMap(\.resolvedSeed)), [7, 8, 9])
            XCTAssertTrue(takes.allSatisfy { $0.clips.first?.peaks?.count == AudioMediaIO.storedPeakCount },
                          "A generated take saves its waveform overview")
            XCTAssertEqual(controller.recipe.seed, 7, "The editor keeps the seed it was given")
        }
    }

    func testCancelEndsTheWholeBatch() async throws {
        try await withController { controller in
            try fixtureBatch(controller, size: 3)
            controller.run()
            XCTAssertTrue(controller.isBusy)
            controller.cancel()
            XCTAssertTrue(controller.musicBatchQueue.isEmpty)
            var waits = 0
            while controller.isBusy, waits < 50 {
                await controller.jobTask?.value
                await Task.yield()
                waits += 1
            }
            XCTAssertFalse(controller.isBusy)
            let takes = try controller.library.load().filter { $0.kind == .music && $0.status == .completed }
            XCTAssertLessThanOrEqual(takes.count, 1, "No take starts after Cancel")
        }
    }

    func testRestyleAndSingleTakesDoNotBatch() async throws {
        try await withController { controller in
            controller.selectPage(.music)
            controller.musicBatchSize = 1
            XCTAssertFalse(controller.startMusicBatch())
            controller.musicBatchSize = 3
            controller.recipe.restyling = true
            controller.selectModel(ace)
            XCTAssertFalse(controller.canBatchMusic, "A restyle reloads the model per run")
            XCTAssertFalse(controller.startMusicBatch())
        }
    }
}
