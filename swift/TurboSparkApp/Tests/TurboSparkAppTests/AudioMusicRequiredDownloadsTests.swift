import TurboSpark
import XCTest

@testable import TurboSparkApp

/// Download and generate on the Music page: one press queues everything the
/// chosen settings need, then runs those settings once all of it is installed.
/// A part that does not arrive drops the song with a notice, and nothing else
/// ever runs in its place.
@MainActor
final class AudioMusicRequiredDownloadsTests: XCTestCase {
    private let ace = AudioWorkspaceController.aceStepMusicAlias
    private let miniMax = AudioWorkspaceController.miniMaxMusicAlias
    private let sft = AudioWorkspaceController.sftDiTAlias
    private let vae = AudioWorkspaceController.scragVAEAlias
    private let planner = AudioWorkspaceController.plannerAlias

    /// The catalog the controller reads, changed as fake downloads land.
    private final class Catalog: @unchecked Sendable {
        private let lock = NSLock()
        private var paths: [String: String] = [:]
        let profiles: [AudioProfile]

        init() throws { profiles = try AudioCatalog.profiles() }

        func install(_ alias: String, path: String? = nil) {
            lock.withLock { paths[alias] = path ?? "/nonexistent/\(alias)" }
        }

        func snapshot() throws -> AudioCatalogSnapshot {
            let families = Dictionary(uniqueKeysWithValues: profiles.map { ($0.identity.alias, $0.family) })
            let records = lock.withLock { paths }.map { alias, path in
                #"{"alias":"\#(alias)","path":"\#(path)","family":"\#(families[alias] ?? "")","status":"runs","install_bytes":100}"#
            }.joined(separator: ",")
            let decoder = JSONDecoder()
            decoder.keyDecodingStrategy = .convertFromSnakeCase
            let report = try decoder.decode(AudioInstalledReport.self, from: Data("""
                {"installed":[\(records)],"not_connected":[],"needs_adoption":[],"incompatible":[],"other_audio":[]}
                """.utf8))
            return AudioCatalogSnapshot(profiles: profiles, installed: report, capabilities: [])
        }
    }

    /// The owner's queue as the controller sees it.
    private final class Queue {
        var status: [String: ModelDownload.Status] = [:]
        var requested: [(alias: String, acknowledged: [String], library: String?)] = []
    }

    private func withController(
        installed: [String] = [], _ body: (AudioWorkspaceController, Catalog, Queue) async throws -> Void
    ) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let vault = ProfileVaultStore(rootProvider: { root }, profileIDProvider: { "music-parts" }, migrateLegacyData: false)
        _ = try vault.prepareForLaunch()
        let catalog = try Catalog()
        installed.forEach { catalog.install($0) }
        let controller = AudioWorkspaceController(
            library: AudioLibraryStore(repository: ProfileRepository(store: vault)), assets: ManagedAssetStore(vault: vault),
            catalogReader: { try catalog.snapshot() })
        defer { controller.shutdown() }
        let queue = Queue()
        controller.installHandler = { profile, acknowledged, library in
            queue.requested.append((profile.identity.alias, acknowledged, library))
            queue.status[profile.identity.alias] = .queued
            return true
        }
        controller.downloadStatus = { queue.status[$0.identity.alias] }
        try await refreshed(controller)
        controller.selectPage(.music)
        controller.recipe.caption = "Quiet piano"
        // Short, so this Mac's memory never decides a case.
        controller.recipe.durationSeconds = 10
        try await body(controller, catalog, queue)
    }

    private func refreshed(_ controller: AudioWorkspaceController) async throws {
        let done = await eventually { !controller.isRefreshingModels }
        XCTAssertTrue(done)
    }

    /// The queue's order on success: the row completes, then the catalog is read.
    private func finish(
        _ alias: String, _ controller: AudioWorkspaceController, _ catalog: Catalog, _ queue: Queue, path: String? = nil
    ) async throws {
        catalog.install(alias, path: path)
        queue.status[alias] = .completed
        controller.refreshModels()
        controller.advancePendingMusicRun()
        XCTAssertNil(controller.musicRunNotice, "a finished download is not a stopped one before the catalog is read")
        try await refreshed(controller)
    }

    private func press(_ controller: AudioWorkspaceController) throws {
        controller.downloadAndRunMusic(try XCTUnwrap(controller.musicDownloadParts), library: "drive")
    }

    private func waitForRun(_ controller: AudioWorkspaceController) async {
        var waits = 0
        while controller.isBusy, waits < 50 {
            await controller.jobTask?.value
            await Task.yield()
            waits += 1
        }
    }

    func testEveryChosenPartIsOfferedAndOnlyWhatIsMissing() async throws {
        try await withController { controller, _, _ in
            XCTAssertEqual(controller.recipe.modelID, ace)
            XCTAssertEqual(controller.musicDownloadParts?.map(\.identity.alias), [ace])
            controller.recipe.aceSettings.selectDiT(sft)
            controller.recipe.aceSettings.vae = vae
            controller.recipe.aceSettings.plan = true
            XCTAssertEqual(controller.musicDownloadParts?.map(\.identity.alias), [ace, sft, vae, planner])
            XCTAssertTrue(controller.canDownloadAndRunMusic)
            XCTAssertFalse(controller.canRun)
            // MiniMax takes none of ACE-Step's parts, even with them chosen.
            controller.selectMusicModel(miniMax)
            XCTAssertEqual(controller.musicDownloadParts?.map(\.identity.alias), [miniMax])
        }
        try await withController(installed: [ace, sft]) { controller, _, _ in
            XCTAssertNil(controller.musicDownloadParts, "nothing is missing")
            XCTAssertTrue(controller.canRun)
            controller.recipe.aceSettings.selectDiT(sft)
            controller.recipe.aceSettings.vae = vae
            XCTAssertEqual(controller.musicDownloadParts?.map(\.identity.alias), [vae])
            controller.recipe.aceSettings.vae = "not-in-the-catalog"
            XCTAssertNil(controller.musicDownloadParts, "a part nobody can download is not offered")
            XCTAssertFalse(controller.canRun)
        }
    }

    func testSettingsThatWouldNotRunDoNotStartADownload() async throws {
        try await withController(installed: [ace]) { controller, _, queue in
            controller.recipe.aceSettings.selectDiT(sft)
            let parts = try XCTUnwrap(controller.musicDownloadParts)
            controller.recipe.aceSettings.steps = 500
            XCTAssertFalse(controller.canDownloadAndRunMusic)
            controller.downloadAndRunMusic(parts, library: nil)
            controller.recipe.aceSettings.steps = nil
            controller.recipe.caption = "  "
            XCTAssertFalse(controller.canDownloadAndRunMusic)
            controller.downloadAndRunMusic(parts, library: nil)
            controller.recipe.caption = "Quiet piano"
            // The terms on screen were for another list of parts.
            controller.recipe.aceSettings.vae = vae
            controller.downloadAndRunMusic(parts, library: nil)
            XCTAssertNil(controller.pendingMusicRun)
            XCTAssertTrue(queue.requested.isEmpty)
        }
    }

    func testTheSongWaitsForEveryPartThenRunsTheSettingsOfThePress() async throws {
        try await withController { controller, catalog, queue in
            controller.recipe.aceSettings.vae = vae
            controller.musicBatchSize = 2
            try press(controller)
            XCTAssertEqual(queue.requested.map(\.alias), [ace, vae])
            XCTAssertEqual(queue.requested.map(\.library), ["drive", "drive"])
            XCTAssertNotNil(controller.pendingMusicRun)
            XCTAssertNil(controller.musicDownloadParts, "a second press has nothing to start")

            // Edits made while it downloads belong to the next take.
            controller.recipe.caption = "Loud drums"
            controller.recipe.aceSettings.vae = nil
            controller.musicBatchSize = 1

            queue.status[ace] = .running
            try await finish(ace, controller, catalog, queue)
            controller.advancePendingMusicRun()
            XCTAssertNotNil(controller.pendingMusicRun)
            XCTAssertFalse(controller.isBusy, "one part is still downloading")

            try await finish(vae, controller, catalog, queue)
            let started = await eventually { controller.isBusy }
            XCTAssertTrue(started, "the timer starts it")
            XCTAssertNil(controller.pendingMusicRun)
            XCTAssertEqual(controller.activeGeneration?.recipe.caption, "Quiet piano")
            XCTAssertEqual(controller.activeGeneration?.recipe.ace?.vae, vae)
            XCTAssertEqual(controller.musicBatchTotal, 2)
            XCTAssertEqual(controller.recipe.caption, "Loud drums")
            XCTAssertNil(controller.recipe.ace?.vae)
            XCTAssertEqual(controller.musicBatchSize, 1)
            controller.cancel()
            await waitForRun(controller)
        }
    }

    func testTheWaitingSongIsReallyGenerated() async throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let checkpoint = root.appendingPathComponent("crates/audio/testdata/minimax_music3/converted_plain").path
        try await withController { controller, catalog, queue in
            controller.selectMusicModel(miniMax)
            controller.recipe.durationSeconds = 0.12
            controller.recipe.musicStepsOverride = 1
            controller.recipe.seed = 7
            try press(controller)
            try await finish(miniMax, controller, catalog, queue, path: checkpoint)
            controller.advancePendingMusicRun()
            await waitForRun(controller)
            XCTAssertNil(controller.error)
            let takes = try controller.library.load().filter { $0.kind == .music && $0.status == .completed }
            XCTAssertEqual(takes.map(\.resolvedSeed), [7])
            XCTAssertEqual(takes.first?.recipe.caption, "Quiet piano")
        }
    }

    func testADownloadThatStopsDropsTheSongAndSaysSo() async throws {
        for status in [ModelDownload.Status.failed, .cancelled, .interrupted, nil] {
            try await withController(installed: [miniMax]) { controller, catalog, queue in
                controller.selectMusicModel(ace)
                controller.recipe.aceSettings.vae = vae
                try press(controller)
                queue.status[vae] = status
                controller.advancePendingMusicRun()
                XCTAssertNil(controller.pendingMusicRun, "\(String(describing: status))")
                XCTAssertEqual(controller.musicRunNotice, "A download stopped, so the song was not generated.")
                // The rest of the download landing later starts nothing, and
                // the installed MiniMax is not a substitute.
                catalog.install(ace); catalog.install(vae)
                controller.refreshModels()
                try await refreshed(controller)
                controller.tick()
                XCTAssertFalse(controller.isBusy)
                XCTAssertEqual(controller.recipe.modelID, ace)
            }
        }
    }

    func testACompletedDownloadThatIsNotUsableDropsTheSong() async throws {
        try await withController { controller, _, queue in
            try press(controller)
            queue.status[ace] = .completed
            controller.refreshModels()
            controller.advancePendingMusicRun()
            XCTAssertNotNil(controller.pendingMusicRun, "the catalog is still being read")
            try await refreshed(controller)
            controller.advancePendingMusicRun()
            XCTAssertNil(controller.pendingMusicRun)
            XCTAssertNotNil(controller.musicRunNotice)
        }
    }

    func testAnotherModelOrPageDropsTheSongButNotItsDownloads() async throws {
        let changes: [(AudioWorkspaceController) -> Void] = [
            { $0.selectMusicModel(AudioWorkspaceController.miniMaxMusicAlias) },
            { $0.selectPage(.voiceover) },
        ]
        for change in changes {
            try await withController { controller, _, queue in
                try press(controller)
                change(controller)
                XCTAssertNil(controller.pendingMusicRun)
                XCTAssertEqual(
                    controller.musicRunNotice,
                    "The song was not generated because you changed the model or left Music. Its downloads continue.")
                XCTAssertEqual(queue.status[ace], .queued)
            }
        }
    }

    /// An unsaved default would move to the first installed model on a refresh.
    func testAnotherModelLandingFirstDoesNotTakeThePlace() async throws {
        try await withController { controller, catalog, queue in
            try press(controller)
            try await finish(miniMax, controller, catalog, queue)
            controller.advancePendingMusicRun()
            XCTAssertEqual(controller.recipe.modelID, ace)
            XCTAssertNotNil(controller.pendingMusicRun)
        }
    }

    func testTheSongWaitsForABusySessionAndEndsWithTheProfile() async throws {
        try await withController { controller, catalog, queue in
            try press(controller)
            controller.isInstalling = true
            try await finish(ace, controller, catalog, queue)
            controller.advancePendingMusicRun()
            XCTAssertNotNil(controller.pendingMusicRun)
            XCTAssertFalse(controller.isBusy)
            controller.epoch = UUID()
            controller.isInstalling = false
            controller.advancePendingMusicRun()
            XCTAssertNil(controller.pendingMusicRun, "another profile never runs it")
            XCTAssertFalse(controller.isBusy)
        }
    }
}
