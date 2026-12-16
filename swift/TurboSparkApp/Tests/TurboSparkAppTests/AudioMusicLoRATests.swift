import TurboSpark
import XCTest

@testable import TurboSparkApp

/// ACE-Step LoRA: a folder the user picks, kept on the recipe with its
/// strength. A run opens the session with the folder (or refuses when it is
/// gone) and sends the strength only to a session holding the LoRA; MiniMax
/// never gets either, since the runtime refuses both there.
@MainActor
final class AudioMusicLoRATests: XCTestCase {
    private let ace = AudioWorkspaceController.aceStepMusicAlias
    private let miniMax = AudioWorkspaceController.miniMaxMusicAlias

    private func withController(_ body: (AudioWorkspaceController) async throws -> Void) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let vault = ProfileVaultStore(rootProvider: { root }, profileIDProvider: { "ace-lora" }, migrateLegacyData: false)
        _ = try vault.prepareForLaunch()
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let report = try decoder.decode(AudioInstalledReport.self, from: Data("""
            {"installed":[{"alias":"\(ace)","path":"/models/\(ace)","family":"ace_step15","status":"runs","install_bytes":100}],
             "not_connected":[],"needs_adoption":[],"incompatible":[],"other_audio":[]}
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

    /// A folder holding `files`, removed after the test.
    private func folder(_ files: [String]) throws -> URL {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("lora-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        for name in files { try Data("{}".utf8).write(to: dir.appendingPathComponent(name)) }
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    func testOnlyAFolderWithBothFilesIsALoRA() throws {
        XCTAssertTrue(AudioWorkspaceController.isLoRAFolder(try folder(AudioWorkspaceController.loraFiles).path))
        XCTAssertFalse(AudioWorkspaceController.isLoRAFolder(try folder(["adapter_config.json"]).path))
        XCTAssertFalse(AudioWorkspaceController.isLoRAFolder(try folder(["adapter_model.safetensors"]).path))
        // A directory named like the weights is not the weights.
        let odd = try folder(["adapter_config.json"])
        try FileManager.default.createDirectory(
            at: odd.appendingPathComponent("adapter_model.safetensors"), withIntermediateDirectories: false)
        XCTAssertFalse(AudioWorkspaceController.isLoRAFolder(odd.path))
    }

    func testAChosenLoRAOpensTheACEStepSessionAndAMissingOneBlocksTheRun() async throws {
        let lora = try folder(AudioWorkspaceController.loraFiles)
        try await withController { controller in
            controller.selectPage(.music)
            controller.selectMusicModel(ace)
            let profile = try XCTUnwrap(controller.selectedProfile)
            XCTAssertNil(controller.aceStepLoRAPath(for: profile))
            XCTAssertNil(try controller.requiredAceStepLoRAPath(for: profile, recipe: controller.recipe))
            controller.recipe.aceSettings.lora = lora.path
            XCTAssertNil(controller.musicValidationMessage)
            XCTAssertEqual(controller.aceStepLoRAPath(for: profile), lora.path)
            XCTAssertEqual(try controller.requiredAceStepLoRAPath(for: profile, recipe: controller.recipe), lora.path)
            let miniMaxProfile = try XCTUnwrap(controller.profiles.first { $0.identity.alias == miniMax })
            XCTAssertNil(try controller.requiredAceStepLoRAPath(for: miniMaxProfile, recipe: controller.recipe))

            // A strength the runtime would refuse stops the run here.
            controller.recipe.aceSettings.loraStrength = 1.5
            XCTAssertEqual(controller.musicValidationMessage, "LoRA strength must be between 0 and 1.")
            controller.recipe.aceSettings.loraStrength = 0.4
            XCTAssertNil(controller.musicValidationMessage)

            // The folder is gone: never a silent run without it.
            try FileManager.default.removeItem(at: lora)
            let message = "The LoRA folder is missing. Choose it again, or remove the LoRA."
            XCTAssertEqual(controller.musicLoRAValidationMessage, message)
            XCTAssertEqual(controller.musicValidationMessage, message)
            XCTAssertNil(controller.aceStepLoRAPath(for: profile))
            XCTAssertThrowsError(try controller.requiredAceStepLoRAPath(for: profile, recipe: controller.recipe))
            controller.recipe.aceSettings.removeLoRA()
            XCTAssertNil(controller.musicValidationMessage)
            XCTAssertNil(controller.recipe.ace, "removing the LoRA leaves no settings")
        }
    }

    func testTheStrengthGoesOnlyToALoRASessionOnACEStep() {
        func request(_ recipe: AudioRecipe, family: String = MusicModelDescriptor.aceStepFamily) -> AudioRequest {
            AudioWorkspaceController.musicRequest(AudioRequest(task: .music), recipe: recipe, family: family) { 1 }
        }
        var recipe = AudioRecipe()
        recipe.aceSettings.loraStrength = 0.3
        XCTAssertNil(request(recipe).loraStrength, "a session without a LoRA refuses a strength")
        recipe.aceSettings.lora = "/loras/style"
        XCTAssertEqual(request(recipe).loraStrength, 0.3)
        recipe.aceSettings.loraStrength = nil
        XCTAssertNil(request(recipe).loraStrength, "unset is the runtime's 1")
        XCTAssertEqual(recipe.aceSettings.effectiveLoRAStrength, 1)
        recipe.aceSettings.loraStrength = 0.3
        XCTAssertNil(request(recipe, family: "minimax_music3").loraStrength)
    }

    func testTheLoRAIsKeptOnTheRecipeAndOldRecipesDecode() throws {
        var settings = AudioAceStepSettings()
        settings.lora = "/loras/style"
        settings.loraStrength = 0.6
        let decoded = try JSONDecoder().decode(AudioAceStepSettings.self, from: JSONEncoder().encode(settings))
        XCTAssertEqual(decoded.lora, "/loras/style")
        XCTAssertEqual(decoded.loraStrength, 0.6)
        let old = try JSONDecoder().decode(AudioAceStepSettings.self, from: Data(#"{"bpm":120}"#.utf8))
        XCTAssertNil(old.lora)
        XCTAssertNil(old.loraStrength)
    }
}
