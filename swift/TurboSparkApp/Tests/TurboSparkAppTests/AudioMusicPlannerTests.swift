import TurboSpark
import XCTest

@testable import TurboSparkApp

/// ACE-Step's Plan with LM: the planner add-on is a setting on the ACE-Step
/// model, never a model of its own. A planned text2music run opens the
/// session with the planner's folder (or refuses when it is not installed)
/// and asks the runtime to plan; a restyle, a repaint and MiniMax never do,
/// since the runtime refuses a plan with a source song.
@MainActor
final class AudioMusicPlannerTests: XCTestCase {
    private let ace = AudioWorkspaceController.aceStepMusicAlias
    private let miniMax = AudioWorkspaceController.miniMaxMusicAlias
    private let planner = AudioWorkspaceController.plannerAlias
    private let family = AudioWorkspaceController.aceStepPlannerFamily

    private func withController(
        installed: [(alias: String, family: String)] = [],
        _ body: (AudioWorkspaceController) async throws -> Void
    ) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let vault = ProfileVaultStore(rootProvider: { root }, profileIDProvider: { "ace-planner" }, migrateLegacyData: false)
        _ = try vault.prepareForLaunch()
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let records = installed.map {
            #"{"alias":"\#($0.alias)","path":"/models/\#($0.alias)","family":"\#($0.family)","status":"runs","install_bytes":100}"#
        }.joined(separator: ",")
        let report = try decoder.decode(AudioInstalledReport.self, from: Data("""
            {"installed":[\(records)],"not_connected":[],"needs_adoption":[],"incompatible":[],"other_audio":[]}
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

    private func restyle(_ recipe: AudioRecipe) -> AudioRecipe {
        var recipe = recipe
        let clip = AudioLibraryClip(
            assetReference: "turbospark-asset://source", sampleRate: 48_000, channels: 2, frameCount: 480_000)
        recipe.restyling = true
        recipe.restyle = AudioRestyleSettings(source: AudioRestyleSource(sourceID: UUID(), title: "Song", clips: [clip]))
        return recipe
    }

    func testThePlannerIsListedButNeverAModelChoice() async throws {
        try await withController(installed: [(ace, "ace_step15"), (planner, family)]) { controller in
            let profile = try XCTUnwrap(controller.aceStepPlannerProfile)
            XCTAssertFalse(profile.capabilities.canRun)
            controller.selectPage(.music)
            XCTAssertEqual(controller.availableProfiles.map(\.identity.alias), [ace, AudioWorkspaceController.flashMusicAlias, miniMax])
            controller.selectPage(.advanced)
            controller.selectTask(AudioTask.music.rawValue)
            XCTAssertFalse(controller.availableProfiles.contains { $0.family == family })
            XCTAssertFalse(controller.pickerProfiles.contains { $0.family == family })
        }
    }

    func testAPlannedRunWithoutThePlannerIsBlocked() async throws {
        try await withController(installed: [(ace, "ace_step15")]) { controller in
            controller.selectPage(.music)
            controller.selectMusicModel(ace)
            let profile = try XCTUnwrap(controller.selectedProfile)
            XCTAssertNil(controller.musicPlannerValidationMessage)
            controller.recipe.aceSettings.plan = true
            let message = "Download the planner, or turn off Plan with LM."
            XCTAssertEqual(controller.musicPlannerValidationMessage, message)
            XCTAssertEqual(controller.musicValidationMessage, message)
            XCTAssertThrowsError(try controller.requiredAceStepPlannerPath(for: profile, recipe: controller.recipe))
            // A restyle never plans, so it does not need the planner.
            XCTAssertNil(try controller.requiredAceStepPlannerPath(for: profile, recipe: restyle(controller.recipe)))
        }
    }

    func testAnInstalledPlannerOpensOnlyAPlannedACEStepSession() async throws {
        try await withController(installed: [(ace, "ace_step15"), (planner, family)]) { controller in
            controller.selectPage(.music)
            controller.selectMusicModel(ace)
            let profile = try XCTUnwrap(controller.selectedProfile)
            // Off: the session never loads it.
            XCTAssertNil(controller.aceStepPlannerPath(for: profile))
            XCTAssertNil(try controller.requiredAceStepPlannerPath(for: profile, recipe: controller.recipe))
            controller.recipe.aceSettings.plan = true
            XCTAssertNil(controller.musicValidationMessage)
            XCTAssertEqual(controller.aceStepPlannerPath(for: profile), "/models/\(planner)")
            XCTAssertEqual(try controller.requiredAceStepPlannerPath(for: profile, recipe: controller.recipe), "/models/\(planner)")
            XCTAssertNil(controller.aceStepPlannerPath(for: profile, recipe: restyle(controller.recipe)))
            let miniMaxProfile = try XCTUnwrap(controller.profiles.first { $0.identity.alias == miniMax })
            XCTAssertNil(try controller.requiredAceStepPlannerPath(for: miniMaxProfile, recipe: controller.recipe))
        }
    }

    func testTheRequestPlansOnlyACEStepText2Music() {
        func request(_ recipe: AudioRecipe, family: String = MusicModelDescriptor.aceStepFamily) -> AudioRequest {
            AudioWorkspaceController.musicRequest(AudioRequest(task: .music), recipe: recipe, family: family) { 1 }
        }
        var recipe = AudioRecipe()
        XCTAssertNil(request(recipe).planWithLm)
        recipe.aceSettings.plan = true
        XCTAssertEqual(request(recipe).planWithLm, true)
        XCTAssertNil(request(restyle(recipe)).planWithLm, "the runtime refuses a plan with a source song")
        XCTAssertNil(request(recipe, family: "minimax_music3").planWithLm)
    }

    func testThePlanIsKeptOnTheRecipeAndOldRecipesDecode() throws {
        var recipe = AudioRecipe()
        recipe.aceSettings.plan = true
        let data = try JSONEncoder().encode(recipe.aceSettings)
        XCTAssertEqual(try JSONDecoder().decode(AudioAceStepSettings.self, from: data).plan, true)
        XCTAssertNil(try JSONDecoder().decode(AudioAceStepSettings.self, from: Data(#"{"bpm":120}"#.utf8)).plan)
        // Turning it off leaves no settings.
        recipe.aceSettings.plan = nil
        XCTAssertNil(recipe.ace)
    }

    func testPlanningShowsItsOwnPhaseBeforeTheSteps() {
        var progress = AudioGenerationProgress()
        progress.receive(AudioProgress(stage: "running", completed: 0, total: nil))
        progress.receive(AudioProgress(stage: "plan", completed: 30, total: 150))
        XCTAssertEqual(progress.phase, .planning)
        XCTAssertEqual(progress.fraction ?? 0, 0.2, accuracy: 1e-9)
        XCTAssertEqual(progress.title, AppStrings.localized("Planning the song"))
        XCTAssertNil(progress.counter, "a count of audio codes means nothing to read")
        progress.receive(AudioProgress(stage: "text", completed: 0, total: nil))
        progress.receive(AudioProgress(stage: "condition", completed: 0, total: nil))
        XCTAssertEqual(progress.phase, .planning)
        // The steps start their own count rather than keeping the plan's 150.
        progress.receive(AudioProgress(stage: "dit_step", completed: 2, total: 8))
        XCTAssertEqual(progress.phase, .composing)
        XCTAssertEqual(progress.counter, "\(AppStrings.localized("Steps")): 2 / 8")
        // A late plan event cannot move it back.
        progress.receive(AudioProgress(stage: "plan", completed: 150, total: 150))
        XCTAssertEqual(progress.phase, .composing)
        XCTAssertEqual(progress.total, 8)
    }
}
