import TurboSpark
import XCTest

@testable import TurboSparkApp

/// ACE-Step's model variant: the SFT and Base DiT add-ons are a setting on
/// the ACE-Step model, never models of their own. A run with one chosen opens
/// the session with its folder or refuses, and sends the guided settings
/// (steps, guidance and its range) that turbo never gets.
@MainActor
final class AudioMusicDiTTests: XCTestCase {
    private let ace = AudioWorkspaceController.aceStepMusicAlias
    private let miniMax = AudioWorkspaceController.miniMaxMusicAlias
    private let sft = AudioWorkspaceController.sftDiTAlias
    private let base = AudioWorkspaceController.baseDiTAlias
    private let xlTurbo = AudioWorkspaceController.xlTurboDiTAlias
    private let xlSFT = AudioWorkspaceController.xlSFTDiTAlias
    private let dit = AudioWorkspaceController.aceStepDiTFamily

    private func withController(
        installed: [(alias: String, family: String)] = [],
        _ body: (AudioWorkspaceController) async throws -> Void
    ) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let vault = ProfileVaultStore(rootProvider: { root }, profileIDProvider: { "ace-dit" }, migrateLegacyData: false)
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

    func testTheDiTAddOnsAreListedButNeverModelChoices() async throws {
        try await withController(installed: [(ace, "ace_step15"), (sft, dit), (base, dit)]) { controller in
            XCTAssertEqual(controller.aceStepDiTProfiles.map(\.identity.alias), [sft, base, xlTurbo, xlSFT])
            XCTAssertTrue(controller.aceStepDiTProfiles.allSatisfy { !$0.capabilities.canRun })
            controller.selectPage(.music)
            XCTAssertEqual(controller.availableProfiles.map(\.identity.alias), [ace, AudioWorkspaceController.flashMusicAlias, miniMax])
            controller.selectPage(.advanced)
            controller.selectTask(AudioTask.music.rawValue)
            XCTAssertFalse(controller.availableProfiles.contains { $0.family == dit })
            XCTAssertFalse(controller.pickerProfiles.contains { $0.family == dit })
        }
    }

    func testAChosenVariantThatIsNotInstalledBlocksTheRun() async throws {
        try await withController(installed: [(ace, "ace_step15"), (sft, dit)]) { controller in
            controller.selectPage(.music)
            controller.selectMusicModel(ace)
            let profile = try XCTUnwrap(controller.selectedProfile)
            XCTAssertNil(controller.musicDiTValidationMessage)
            XCTAssertNil(try controller.requiredAceStepDiTPath(for: profile, recipe: controller.recipe))

            controller.recipe.aceSettings.selectDiT(base)
            let message = "Download this model variant, or choose Turbo."
            XCTAssertEqual(controller.musicDiTValidationMessage, message)
            XCTAssertEqual(controller.musicValidationMessage, message)
            XCTAssertThrowsError(try controller.requiredAceStepDiTPath(for: profile, recipe: controller.recipe))

            controller.recipe.aceSettings.selectDiT(sft)
            XCTAssertNil(controller.musicValidationMessage)
            XCTAssertEqual(try controller.requiredAceStepDiTPath(for: profile, recipe: controller.recipe), "/models/\(sft)")
            // MiniMax has no DiT to swap, whatever the recipe says.
            let miniMaxProfile = try XCTUnwrap(controller.profiles.first { $0.identity.alias == miniMax })
            XCTAssertNil(try controller.requiredAceStepDiTPath(for: miniMaxProfile, recipe: controller.recipe))
        }
    }

    func testOutOfRangeGuidedSettingsBlockTheRun() async throws {
        try await withController(installed: [(ace, "ace_step15"), (sft, dit)]) { controller in
            controller.selectPage(.music)
            controller.selectMusicModel(ace)
            controller.recipe.aceSettings.selectDiT(sft)
            controller.recipe.aceSettings.steps = 201
            XCTAssertEqual(controller.musicValidationMessage, "Steps must be between 1 and 200.")
            controller.recipe.aceSettings.steps = 200
            controller.recipe.aceSettings.guidance = 0.5
            XCTAssertEqual(controller.musicValidationMessage, "Guidance must be between 1 and 15.")
            controller.recipe.aceSettings.guidance = 15
            controller.recipe.aceSettings.guidanceStart = 0.8
            controller.recipe.aceSettings.guidanceEnd = 0.2
            let range = "The guidance range must lie between 0 and 1, with the start not after the end."
            XCTAssertEqual(controller.musicValidationMessage, range)
            controller.recipe.aceSettings.guidanceEnd = 1.2
            XCTAssertEqual(controller.musicValidationMessage, range)
            controller.recipe.aceSettings.guidanceEnd = 0.8
            XCTAssertNil(controller.musicValidationMessage)
        }
    }

    func testTheRequestCarriesGuidanceOnlyForSFTAndBase() {
        func request(_ settings: AudioAceStepSettings) -> AudioRequest {
            var recipe = AudioRecipe()
            recipe.aceSettings = settings
            var base = AudioRequest(task: .music)
            base.steps = 8
            return AudioWorkspaceController.musicRequest(base, recipe: recipe, family: MusicModelDescriptor.aceStepFamily) { 1 }
        }
        let turbo = request(AudioAceStepSettings())
        XCTAssertNil(turbo.steps)
        XCTAssertNil(turbo.guidanceScale)
        XCTAssertNil(turbo.guidanceIntervalStart)
        XCTAssertNil(turbo.guidanceIntervalEnd)

        // Each variant's own default, so SFT runs upstream's 50 steps.
        var sftSettings = AudioAceStepSettings()
        sftSettings.selectDiT(sft)
        XCTAssertEqual(request(sftSettings).steps, 50)
        XCTAssertNil(request(sftSettings).guidanceScale, "unset guidance is the runtime's default")
        XCTAssertNil(request(sftSettings).dcw, "unset DCW is the runtime's default, off for a guided DiT")
        var baseSettings = AudioAceStepSettings()
        baseSettings.selectDiT(base)
        XCTAssertEqual(request(baseSettings).steps, 32)

        baseSettings.steps = 12
        baseSettings.guidance = 4.5
        baseSettings.guidanceStart = 0.1
        baseSettings.guidanceEnd = 0.9
        let guided = request(baseSettings)
        XCTAssertEqual(guided.steps, 12)
        XCTAssertEqual(guided.guidanceScale, 4.5)
        XCTAssertEqual(guided.guidanceIntervalStart, 0.1)
        XCTAssertEqual(guided.guidanceIntervalEnd, 0.9)
    }

    func testSwitchingVariantsKeepsOnlySettingsTheNewOneTakes() {
        var settings = AudioAceStepSettings()
        XCTAssertEqual(settings.shiftChoices, [1, 2, 3])
        XCTAssertTrue(settings.effectiveDCW)
        XCTAssertEqual(settings.effectiveSteps, 8)
        settings.selectDiT(sft)
        XCTAssertEqual(settings.shiftChoices, [1, 2, 3, 4, 5])
        XCTAssertFalse(settings.effectiveDCW, "DCW follows the guided default when it was never set")
        settings.shift = 5
        settings.steps = 60
        settings.guidance = 3
        settings.guidanceStart = 0.2
        // Another guided variant starts at its own step count.
        settings.selectDiT(base)
        XCTAssertNil(settings.steps)
        XCTAssertEqual(settings.effectiveSteps, 32)
        XCTAssertEqual(settings.shift, 5)
        XCTAssertEqual(settings.guidance, 3)
        // Turbo takes no guided settings and no shift past 3.
        settings.dcw = true
        settings.selectDiT(nil)
        XCTAssertNil(settings.shift)
        XCTAssertNil(settings.guidance)
        XCTAssertNil(settings.guidanceStart)
        XCTAssertEqual(settings.dcw, true, "an explicit DCW choice is kept")
        XCTAssertEqual(settings, { var s = AudioAceStepSettings(); s.dcw = true; return s }())
    }

    /// XL turbo replaces the DiT but samples as turbo: no guided settings,
    /// none sent, turbo's shifts and DCW default. XL SFT is guided like SFT.
    func testXLTurboIsAReplacingDiTThatStaysTurbo() {
        var settings = AudioAceStepSettings()
        settings.selectDiT(sft)
        settings.shift = 5
        settings.guidance = 3
        settings.guidanceStart = 0.2
        settings.selectDiT(xlTurbo)
        XCTAssertEqual(settings.dit, xlTurbo)
        XCTAssertFalse(settings.isGuided)
        XCTAssertEqual(settings.effectiveSteps, 8)
        XCTAssertEqual(settings.shiftChoices, [1, 2, 3])
        XCTAssertTrue(settings.effectiveDCW, "turbo's DCW default")
        XCTAssertNil(settings.shift)
        XCTAssertNil(settings.guidance)
        XCTAssertNil(settings.guidanceStart)
        XCTAssertNil(settings.guidedSettingsProblem)

        var recipe = AudioRecipe()
        recipe.aceSettings = settings
        var turboRequest = AudioRequest(task: .music)
        turboRequest.steps = 8
        let request = AudioWorkspaceController.musicRequest(
            turboRequest, recipe: recipe, family: MusicModelDescriptor.aceStepFamily) { 1 }
        XCTAssertNil(request.steps)
        XCTAssertNil(request.guidanceScale)
        XCTAssertNil(request.guidanceIntervalStart)

        settings.selectDiT(xlSFT)
        XCTAssertTrue(settings.isGuided)
        XCTAssertEqual(settings.effectiveSteps, 50)
        XCTAssertFalse(settings.effectiveDCW)
        XCTAssertEqual(
            [sft, base, xlTurbo, xlSFT].map(AceStepVariantSettings.name),
            ["SFT", "Base", "XL Turbo", "XL SFT"])
    }

    /// An XL DiT loads about 5.2 GB more than the 2B one, so this Mac's
    /// longest take and source shrink by that much at 64 MiB and 8 MiB a
    /// second, and a take turbo admits can be refused on XL.
    func testAnXLDiTLowersTheMemoryLimits() throws {
        let gib: UInt64 = 1 << 30
        let mem = 36 * gib
        let turbo = MusicMemoryAdvisor.aceStepMaximumSeconds(physicalMemoryBytes: mem)
        let xl = MusicMemoryAdvisor.aceStepMaximumSeconds(physicalMemoryBytes: mem, dit: xlTurbo)
        let perSecond = Double(MusicMemoryAdvisor.memoryPerSecondBytes)
        XCTAssertEqual(turbo - xl, Double(MusicMemoryAdvisor.xlDiTExtraBytes) / perSecond, accuracy: 1)
        XCTAssertEqual(MusicMemoryAdvisor.aceStepMaximumSeconds(physicalMemoryBytes: mem, dit: sft), turbo)
        XCTAssertEqual(MusicMemoryAdvisor.aceStepMaximumSeconds(physicalMemoryBytes: mem, dit: xlSFT), xl)
        // Below the 300 s cap: about 176 s with the 2B DiT, none with XL.
        XCTAssertEqual(MusicMemoryAdvisor.restyleMaximumSeconds(physicalMemoryBytes: 28 * gib, dit: xlSFT), 0)
        XCTAssertGreaterThan(MusicMemoryAdvisor.restyleMaximumSeconds(physicalMemoryBytes: 28 * gib), 100)

        let profile = try XCTUnwrap(AudioCatalog.profiles().first { $0.identity.alias == ace })
        var recipe = AudioRecipe()
        recipe.durationSeconds = (turbo + xl) / 2
        XCTAssertNil(MusicMemoryAdvisor.validate(recipe: recipe, profile: profile, physicalMemoryBytes: mem))
        recipe.aceSettings.selectDiT(xlTurbo)
        XCTAssertNotNil(MusicMemoryAdvisor.validate(recipe: recipe, profile: profile, physicalMemoryBytes: mem))
    }

    func testTheVariantIsKeptOnTheRecipeAndOldRecipesDecode() throws {
        var settings = AudioAceStepSettings()
        settings.selectDiT(sft)
        settings.steps = 40
        settings.guidance = 6
        let data = try JSONEncoder().encode(settings)
        XCTAssertEqual(try JSONDecoder().decode(AudioAceStepSettings.self, from: data), settings)
        let old = try JSONDecoder().decode(AudioAceStepSettings.self, from: Data(#"{"bpm":120}"#.utf8))
        XCTAssertNil(old.dit)
        XCTAssertNil(old.steps)
        // Back to turbo with nothing else set leaves no settings.
        var recipe = AudioRecipe()
        recipe.aceSettings.selectDiT(base)
        XCTAssertNotNil(recipe.ace)
        recipe.aceSettings.selectDiT(nil)
        XCTAssertNil(recipe.ace)
    }
}
