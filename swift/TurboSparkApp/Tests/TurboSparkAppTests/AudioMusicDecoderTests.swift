import TurboSpark
import XCTest

@testable import TurboSparkApp

/// ACE-Step's decoder choice: the ScragVAE add-on is a setting on the
/// ACE-Step model, never a model of its own, and a run with it chosen opens
/// the session with its folder or refuses, never falling back silently.
@MainActor
final class AudioMusicDecoderTests: XCTestCase {
    private let ace = AudioWorkspaceController.aceStepMusicAlias
    private let miniMax = AudioWorkspaceController.miniMaxMusicAlias
    private let scrag = AudioWorkspaceController.scragVAEAlias

    private func withController(
        installed: [(alias: String, family: String)] = [],
        _ body: (AudioWorkspaceController) async throws -> Void
    ) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let vault = ProfileVaultStore(rootProvider: { root }, profileIDProvider: { "ace-decoder" }, migrateLegacyData: false)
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

    func testTheVAEAddOnIsListedButNeverAModelChoice() async throws {
        try await withController(installed: [(ace, "ace_step15"), (scrag, "ace_step15_vae")]) { controller in
            XCTAssertEqual(controller.scragVAEProfile?.family, AudioWorkspaceController.aceStepVAEFamily)
            XCTAssertEqual(controller.scragVAEProfile?.capabilities.canRun, false)
            controller.selectPage(.music)
            XCTAssertEqual(controller.availableProfiles.map(\.identity.alias), [ace, AudioWorkspaceController.flashMusicAlias, miniMax])
            controller.selectPage(.advanced)
            controller.selectTask(AudioTask.music.rawValue)
            XCTAssertFalse(controller.availableProfiles.contains { $0.identity.alias == scrag })
            XCTAssertFalse(controller.pickerProfiles.contains { $0.identity.alias == scrag })
        }
    }

    func testAChosenDecoderThatIsNotInstalledBlocksTheRun() async throws {
        try await withController(installed: [(ace, "ace_step15")]) { controller in
            controller.selectPage(.music)
            controller.selectMusicModel(ace)
            let profile = try XCTUnwrap(controller.selectedProfile)
            XCTAssertNil(controller.musicDecoderValidationMessage)
            XCTAssertNil(try controller.requiredAceStepVAEPath(for: profile, recipe: controller.recipe))

            controller.recipe.aceSettings.vae = scrag
            let message = "Download ScragVAE, or choose the Official decoder."
            XCTAssertEqual(controller.musicDecoderValidationMessage, message)
            XCTAssertEqual(controller.musicValidationMessage, message)
            XCTAssertNil(controller.aceStepVAEPath(for: profile))
            XCTAssertThrowsError(try controller.requiredAceStepVAEPath(for: profile, recipe: controller.recipe))
        }
    }

    func testAnInstalledDecoderOpensTheACEStepSessionOnly() async throws {
        try await withController(installed: [(ace, "ace_step15"), (miniMax, "minimax_music3"), (scrag, "ace_step15_vae")]) { controller in
            controller.selectPage(.music)
            controller.selectMusicModel(ace)
            controller.recipe.aceSettings.vae = scrag
            let aceProfile = try XCTUnwrap(controller.selectedProfile)
            XCTAssertNil(controller.musicDecoderValidationMessage)
            XCTAssertEqual(try controller.requiredAceStepVAEPath(for: aceProfile, recipe: controller.recipe), "/models/\(scrag)")
            // The run reads the recipe it was given, not the editor's.
            var official = controller.recipe
            official.aceSettings.vae = nil
            XCTAssertNil(try controller.requiredAceStepVAEPath(for: aceProfile, recipe: official))
            // MiniMax has no VAE to swap, whatever the recipe says.
            let miniMaxProfile = try XCTUnwrap(controller.profiles.first { $0.identity.alias == miniMax })
            XCTAssertNil(try controller.requiredAceStepVAEPath(for: miniMaxProfile, recipe: controller.recipe))
        }
    }

    func testTheDecoderIsKeptOnTheRecipeAndOldRecipesDecode() throws {
        var settings = AudioAceStepSettings()
        settings.vae = AudioWorkspaceController.scragVAEAlias
        let data = try JSONEncoder().encode(settings)
        XCTAssertEqual(try JSONDecoder().decode(AudioAceStepSettings.self, from: data).vae, settings.vae)
        let old = try JSONDecoder().decode(AudioAceStepSettings.self, from: Data(#"{"bpm":120}"#.utf8))
        XCTAssertNil(old.vae)
        // Back to the official decoder with nothing else set leaves no settings.
        var recipe = AudioRecipe()
        recipe.aceSettings.vae = AudioWorkspaceController.scragVAEAlias
        XCTAssertNotNil(recipe.ace)
        recipe.aceSettings.vae = nil
        XCTAssertNil(recipe.ace)
    }
}
