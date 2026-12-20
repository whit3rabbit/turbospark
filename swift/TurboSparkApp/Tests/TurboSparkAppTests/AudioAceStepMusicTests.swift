import TurboSpark
import XCTest

@testable import TurboSparkApp

/// The Music page's models: which one is selected, what each is sent, and
/// the limits and progress that differ between them.
@MainActor
final class AudioAceStepMusicTests: XCTestCase {
    private let ace = AudioWorkspaceController.aceStepMusicAlias
    private let flash = AudioWorkspaceController.flashMusicAlias
    private let miniMax = AudioWorkspaceController.miniMaxMusicAlias
    private let gib: UInt64 = 1024 * 1024 * 1024

    private func withController(
        installed: [(alias: String, family: String)] = [],
        away: [(alias: String, family: String)] = [],
        _ body: (AudioWorkspaceController) async throws -> Void
    ) async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let vault = ProfileVaultStore(rootProvider: { root }, profileIDProvider: { "ace-music" }, migrateLegacyData: false)
        _ = try vault.prepareForLaunch()
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let record = { (entry: (alias: String, family: String)) in
            #"{"alias":"\#(entry.alias)","path":"/models/\#(entry.alias)","family":"\#(entry.family)","status":"runs","install_bytes":100}"#
        }
        let records = installed.map(record).joined(separator: ",")
        let disconnected = away.map { #"{"record":\#(record($0)),"library_name":"Music SSD"}"# }.joined(separator: ",")
        let report = try decoder.decode(AudioInstalledReport.self, from: Data("""
            {"installed":[\(records)],"not_connected":[\(disconnected)],"needs_adoption":[],"incompatible":[],"other_audio":[]}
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

    // MARK: - Selection

    func testFreshMusicListsEveryModelAndSelectsAceStepWithoutSavingAChoice() async throws {
        try await withController { controller in
            controller.selectPage(.music)
            XCTAssertEqual(controller.availableProfiles.map(\.identity.alias), [ace, flash, miniMax])
            XCTAssertEqual(controller.pickerProfiles.map(\.identity.alias), [ace, flash, miniMax])
            XCTAssertEqual(controller.recipe.modelID, ace)
            XCTAssertEqual(controller.recipe.durationSeconds, 30)
            XCTAssertEqual(controller.modelGate?.entries.map(\.identity.alias), [ace, flash, miniMax])
            controller.flushPreferences()
            XCTAssertNil(controller.preferences.selectedModels[AudioWorkspaceController.musicSelectionKey])
        }
    }

    func testAnInstalledModelBeatsTheDefaultAndASavedPickBeatsBoth() async throws {
        try await withController(installed: [(miniMax, "minimax_music3")]) { controller in
            controller.selectPage(.music)
            XCTAssertEqual(controller.recipe.modelID, miniMax)
            XCTAssertNil(controller.modelGate)

            controller.selectModel(ace)
            XCTAssertEqual(controller.recipe.modelID, ace)
            XCTAssertEqual(controller.preferences.selectedModels[AudioWorkspaceController.musicSelectionKey], ace)
            // Advanced keeps its own choice.
            XCTAssertNil(controller.preferences.selectedModels[AudioTask.music.rawValue])

            controller.selectPage(.library)
            controller.selectPage(.music)
            XCTAssertEqual(controller.recipe.modelID, ace)
        }
    }

    func testEachModelKeepsItsOwnDuration() async throws {
        try await withController { controller in
            controller.selectPage(.music)
            controller.recipe.durationSeconds = 120
            controller.selectModel(miniMax)
            controller.recipe.durationSeconds = 15
            controller.selectModel(ace)
            XCTAssertEqual(controller.recipe.durationSeconds, 120)
            controller.selectModel(miniMax)
            XCTAssertEqual(controller.recipe.durationSeconds, 15)
        }
    }

    func testReplayingAMiniMaxTakeStaysOnMusicWithThatModel() async throws {
        try await withController(installed: [(ace, "ace_step15")]) { controller in
            controller.selectPage(.music)
            var recipe = AudioRecipe()
            recipe.task = AudioTask.music.rawValue
            recipe.modelID = miniMax
            recipe.durationSeconds = 12
            controller.restoreRecipe(recipe, replaying: true)
            XCTAssertEqual(controller.page, .music)
            XCTAssertEqual(controller.recipe.modelID, miniMax, "the card offers its download; no substitution")
            XCTAssertEqual(controller.recipe.durationSeconds, 12)
        }
    }

    func testADurationNeverCarriesToTheOtherModel() async throws {
        try await withController(installed: [(ace, "ace_step15")]) { controller in
            controller.selectPage(.music)
            controller.recipe.durationSeconds = 60
            // Another page leaves its own value in the shared recipe.
            controller.selectPage(.library)
            controller.recipe.durationSeconds = 360
            controller.selectPage(.music)
            XCTAssertEqual(controller.recipe.durationSeconds, 60)
            XCTAssertEqual(controller.preferences.musicDurations?["ace_step15"], 60)

            // Deleting the model switches to the other one with its own value.
            controller.selectModel(miniMax)
            controller.recipe.durationSeconds = 15
            controller.selectModel(ace)
            controller.installedPaths[ace] = nil
            controller.installedRecords.removeAll()
            controller.installedPaths[miniMax] = "/models/\(miniMax)"
            controller.forgetChoices(of: ace)
            controller.flushPreferences()
            XCTAssertEqual(controller.recipe.modelID, miniMax)
            XCTAssertEqual(controller.recipe.durationSeconds, 15)
            XCTAssertEqual(controller.preferences.musicDurations?["minimax_music3"], 15)
        }
    }

    func testAnInstalledModelBeatsOneOnADisconnectedDrive() async throws {
        try await withController(installed: [(miniMax, "minimax_music3")], away: [(ace, "ace_step15")]) { controller in
            controller.selectPage(.music)
            XCTAssertEqual(controller.recipe.modelID, miniMax)
        }
    }

    func testALoadedPromptBringsItsOwnInstrumentalSwitchAndTempo() async throws {
        try await withController { controller in
            controller.selectPage(.music)
            controller.recipe.instrumental = true
            controller.recipe.aceSettings.bpm = 200
            controller.recipe.aceSettings.shift = 1
            var saved = AudioRecipe()
            saved.task = AudioTask.music.rawValue
            saved.caption = "Ballad"
            saved.lyrics = "[Verse]\nwords"
            saved.aceSettings.bpm = 72
            controller.loadPrompt(AudioPreset(name: "Ballad", recipe: saved))
            XCTAssertNil(controller.recipe.instrumental)
            XCTAssertEqual(controller.recipe.lyrics, "[Verse]\nwords")
            XCTAssertEqual(controller.recipe.aceSettings.bpm, 72)
            XCTAssertEqual(controller.recipe.aceSettings.shift, 1)
        }
    }

    // MARK: - Saved data

    func testRecipesAndPreferencesSavedBeforeAceStepStillDecode() throws {
        var old = AudioRecipe()
        old.caption = "piano"
        let preferences = AudioWorkspacePreferences()
        for (value, keys) in [
            (try JSONEncoder().encode(old), ["ace", "instrumental"]),
            (try JSONEncoder().encode(preferences), ["musicDurations"]),
        ] {
            let object = try XCTUnwrap(JSONSerialization.jsonObject(with: value) as? [String: Any])
            for key in keys { XCTAssertNil(object[key], key) }
        }
        XCTAssertEqual(try JSONDecoder().decode(AudioRecipe.self, from: JSONEncoder().encode(old)), old)
    }

    func testAceSettingsAtTheirDefaultsAreNotStored() {
        var recipe = AudioRecipe()
        recipe.aceSettings.bpm = 90
        XCTAssertEqual(recipe.ace, AudioAceStepSettings(bpm: 90))
        recipe.aceSettings.bpm = nil
        XCTAssertNil(recipe.ace)
    }

    // MARK: - Requests

    private func shaped(_ recipe: AudioRecipe, family: String, seed: UInt64 = 42) -> AudioRequest {
        AudioWorkspaceController.musicRequest(
            AudioWorkspaceController.request(from: recipe, task: .music),
            recipe: recipe, family: family, freshSeed: { seed })
    }

    func testAceStepRequestCarriesItsSettingsAndNoMiniMaxOnes() {
        var recipe = AudioRecipe()
        recipe.caption = "piano"
        recipe.language = "fr"
        recipe.steps = 12
        recipe.musicStepsOverride = 12
        recipe.ace = AudioAceStepSettings(
            bpm: 92, keyScale: "F# minor", timeSignature: "3", vocalLanguage: "ja", shift: 1, dcw: false)
        let request = shaped(recipe, family: "ace_step15")
        XCTAssertNil(request.maxFrames)
        XCTAssertNil(request.contextSize)
        XCTAssertNil(request.steps)
        XCTAssertEqual(request.language, "ja")
        XCTAssertEqual(request.bpm, 92)
        XCTAssertEqual(request.keyScale, "F# minor")
        XCTAssertEqual(request.timeSignature, "3")
        XCTAssertEqual(request.shift, 1)
        XCTAssertEqual(request.dcw, false)
        XCTAssertEqual(request.lyrics, "[Instrumental]")
    }

    func testAceStepDefaultsLeaveItsSettingsUnsetAndIgnoreTheSharedLanguage() {
        var recipe = AudioRecipe()
        recipe.language = "fr"
        let request = shaped(recipe, family: "ace_step15")
        XCTAssertEqual(request.language, "en")
        XCTAssertNil(request.bpm)
        XCTAssertNil(request.keyScale)
        XCTAssertNil(request.timeSignature)
        XCTAssertNil(request.shift)
        XCTAssertNil(request.dcw)
    }

    func testMiniMaxRequestIsUnchangedByAceStepSettings() {
        var recipe = AudioRecipe()
        recipe.caption = "piano"
        recipe.ace = AudioAceStepSettings(bpm: 92, dcw: false)
        let base = AudioWorkspaceController.request(from: recipe, task: .music)
        let request = shaped(recipe, family: "minimax_music3")
        XCTAssertEqual(request.maxFrames, base.maxFrames)
        XCTAssertEqual(request.contextSize, base.contextSize)
        XCTAssertEqual(request.lyrics, "[instrumental]")
        XCTAssertEqual(request.seed, 0)
        XCTAssertNil(request.bpm)
        XCTAssertNil(request.dcw)
    }

    func testAceStepSeedZeroDrawsAndAChosenSeedIsKept() {
        var recipe = AudioRecipe()
        XCTAssertEqual(shaped(recipe, family: "ace_step15", seed: 42).seed, 42)
        recipe.seed = 7
        XCTAssertEqual(shaped(recipe, family: "ace_step15", seed: 42).seed, 7)
    }

    func testInstrumentalSwitchSendsTheTokenAndKeepsTheDraft() {
        var recipe = AudioRecipe()
        recipe.lyrics = "[Verse]\nwords"
        XCTAssertEqual(shaped(recipe, family: "ace_step15").lyrics, "[Verse]\nwords")
        recipe.instrumental = true
        XCTAssertEqual(shaped(recipe, family: "ace_step15").lyrics, "[Instrumental]")
        XCTAssertEqual(shaped(recipe, family: "minimax_music3").lyrics, "[instrumental]")
        XCTAssertEqual(recipe.lyrics, "[Verse]\nwords")
    }

    func testAddingATagReplacesEitherInstrumentalSpelling() {
        for token in ["[instrumental]", "[Instrumental]"] {
            XCTAssertEqual(MusicLyricsGuide.appending(["Verse"], to: token), "[Verse]\n")
        }
    }

    // MARK: - Progress and limits

    func testAceStepStagesAdvanceTheProgressCard() {
        var progress = AudioGenerationProgress()
        progress.receive(AudioProgress(stage: "text", completed: 0, total: nil))
        XCTAssertEqual(progress.phase, .preparing)
        progress.receive(AudioProgress(stage: "dit_step", completed: 3, total: 8))
        XCTAssertEqual(progress.phase, .composing)
        XCTAssertEqual(progress.completed, 3)
        XCTAssertEqual(progress.total, 8)
        XCTAssertEqual(progress.counter, "\(AppStrings.localized("Steps")): 3 / 8")
        progress.receive(AudioProgress(stage: "decode", completed: 0, total: nil))
        XCTAssertEqual(progress.phase, .rendering)
        XCTAssertNil(progress.total)
    }

    func testAceStepLimitFollowsRustAdmissionByMemorySize() {
        XCTAssertEqual(MusicMemoryAdvisor.aceStepMaximumSeconds(physicalMemoryBytes: 16 * gib), 0)
        let onThirtySix = MusicMemoryAdvisor.aceStepMaximumSeconds(physicalMemoryBytes: 36 * gib)
        XCTAssertGreaterThan(onThirtySix, 200)
        XCTAssertLessThan(onThirtySix, 260)
        XCTAssertGreaterThan(MusicMemoryAdvisor.aceStepMaximumSeconds(physicalMemoryBytes: 64 * gib), 500)
        XCTAssertEqual(MusicMemoryAdvisor.aceStepMaximumSeconds(physicalMemoryBytes: 128 * gib), 600)
    }

    func testAceStepValidationNamesTheProblem() throws {
        let profile = try XCTUnwrap(AudioCatalog.profiles().first { $0.identity.alias == ace })
        var recipe = AudioRecipe()
        recipe.durationSeconds = 30
        func problem(_ memory: UInt64) -> String? {
            MusicMemoryAdvisor.validate(recipe: recipe, profile: profile, physicalMemoryBytes: memory * gib)
        }
        XCTAssertNil(problem(36))
        XCTAssertNotNil(problem(16))
        recipe.durationSeconds = 5
        XCTAssertNotNil(problem(36))
        recipe.durationSeconds = 400
        XCTAssertNotNil(problem(36))
        XCTAssertNil(problem(128))
        recipe.durationSeconds = 30
        recipe.aceSettings.bpm = 301
        XCTAssertNotNil(problem(36))
    }

    func testTruncationNoticeNamesWhatWasCut() {
        XCTAssertNil(AudioWorkspaceController.truncationNotice(captionCut: false, lyricsCut: false))
        let caption = AudioWorkspaceController.truncationNotice(captionCut: true, lyricsCut: false)
        let lyrics = AudioWorkspaceController.truncationNotice(captionCut: false, lyricsCut: true)
        XCTAssertNotNil(caption)
        XCTAssertNotNil(lyrics)
        XCTAssertNotEqual(caption, lyrics)
    }

    // MARK: - Take actions

    private func musicTake(seconds: Double, favorite: Bool = false, age: TimeInterval = 0,
                           status: AudioLibraryItem.Status = .completed) -> AudioLibraryItem {
        var item = AudioLibraryItem(title: "Take", kind: .music)
        item.status = status
        item.favorite = favorite
        item.createdAt = Date(timeIntervalSince1970: 1_000_000 - age)
        item.clips = [AudioLibraryClip(assetReference: "fixture", sampleRate: 48_000, channels: 2,
                                       frameCount: Int64(seconds * 48_000))]
        item.recipe.task = AudioTask.music.rawValue
        item.recipe.modelID = ace
        return item
    }

    func testTakeDetailsShowTheSeedTheTakeRanWith() {
        var item = musicTake(seconds: 30)
        XCTAssertEqual(item.displaySeed, 0)
        item.resolvedSeed = 77
        XCTAssertEqual(item.displaySeed, 77, "A take that asked for 0 shows the seed ACE-Step drew")
        item.recipe.seed = 5
        item.resolvedSeed = 5
        XCTAssertEqual(item.displaySeed, 5)
    }

    func testDetailsNameTheMeterAsThePickerDoes() {
        // The model stores beats per bar; details once showed a bare "4".
        XCTAssertEqual(AudioAceStepSettings.timeSignatures.map(AudioAceStepSettings.meterName),
                       ["2/4", "3/4", "4/4", "6/8"])
    }

    func testUseSettingsRestoresATakeWithoutRunningIt() async throws {
        try await withController { controller in
            controller.selectPage(.library)
            var take = musicTake(seconds: 30)
            take.recipe.caption = "warm lo-fi piano"
            take.recipe.durationSeconds = 60
            take.recipe.aceSettings.bpm = 84
            take.resolvedSeed = 9
            controller.useSettings(of: take)
            XCTAssertEqual(controller.page, .music)
            XCTAssertEqual(controller.recipe.caption, "warm lo-fi piano")
            XCTAssertEqual(controller.recipe.durationSeconds, 60)
            XCTAssertEqual(controller.recipe.aceSettings.bpm, 84)
            XCTAssertEqual(controller.recipe.seed, 0, "The editor keeps asking for a new seed; Run again replays one")
            XCTAssertFalse(controller.isBusy)
            XCTAssertNil(controller.activeRunID)

            controller.isBusy = true
            var other = take
            other.recipe.caption = "something else"
            controller.useSettings(of: other)
            XCTAssertEqual(controller.recipe.caption, "warm lo-fi piano", "A busy workspace keeps its recipe")
            controller.isBusy = false
        }
    }

    func testRestyleThisTakeNeedsAceStepAndARestyleLength() async throws {
        try await withController { controller in
            controller.selectPage(.music)
            XCTAssertEqual(controller.recipe.modelID, ace)
            let take = musicTake(seconds: 30)
            XCTAssertTrue(controller.canRestyle(take))
            XCTAssertFalse(controller.canRestyle(musicTake(seconds: 3)), "Shorter than a restyle accepts")
            XCTAssertFalse(controller.canRestyle(musicTake(seconds: 301)), "Longer than a restyle accepts")

            controller.restyleTake(take)
            XCTAssertEqual(controller.recipe.restyling, true)
            XCTAssertEqual(controller.recipe.restyle?.source?.sourceID, take.id)
            XCTAssertTrue(controller.isRestyling)

            controller.selectModel(miniMax)
            XCTAssertFalse(controller.canRestyle(take), "Only ACE-Step restyles")
        }
    }

    func testRepaintActionsSetTheSectionWithoutRunning() async throws {
        try await withController { controller in
            controller.selectPage(.music)
            let take = musicTake(seconds: 30)
            XCTAssertNil(controller.regenerateRegion(for: take), "Only a take that is playing has a playhead")
            controller.playbackItemID = take.id
            controller.playbackTime = 12.7
            XCTAssertEqual(controller.regenerateRegion(for: take), AudioRepaintRegion(start: 12, end: 30))
            controller.playbackTime = 29.5
            XCTAssertNil(controller.regenerateRegion(for: take), "Too close to the end to regenerate")

            controller.repaintTake(take, region: AudioRepaintRegion(start: 12, end: 30))
            XCTAssertTrue(controller.isRepainting)
            XCTAssertEqual(controller.recipe.musicMode, .repaint)
            XCTAssertEqual(controller.recipe.restyle?.source?.sourceID, take.id)
            XCTAssertEqual(controller.recipe.restyle?.repaint, AudioRepaintRegion(start: 12, end: 30))
            XCTAssertNil(controller.activeRunID)

            let extend = try XCTUnwrap(controller.extendRegion(for: take))
            XCTAssertEqual(extend, AudioRepaintRegion(start: 30, end: 60))
            controller.repaintTake(take, region: extend)
            XCTAssertEqual(controller.recipe.restyle?.repaint, extend)
            XCTAssertNil(controller.repaintValidationMessage)
            XCTAssertNil(controller.extendRegion(for: musicTake(seconds: 600)), "Already as long as a repaint allows")

            // A section that does not fit the song is refused, not run.
            controller.recipe.restyle?.repaint = AudioRepaintRegion(start: 31, end: 40)
            XCTAssertNotNil(controller.repaintValidationMessage)
            XCTAssertNotNil(controller.musicValidationMessage)

            // Restyle this take leaves Repaint.
            controller.restyleTake(take)
            XCTAssertFalse(controller.isRepainting)
            XCTAssertNil(controller.recipe.restyle?.repaint)
        }
    }

    func testTakesListDraftCopiesAndCanPutFavoritesFirst() async throws {
        try await withController { controller in
            controller.selectPage(.music)
            let newest = musicTake(seconds: 30, age: 0)
            let favorite = musicTake(seconds: 30, favorite: true, age: 20)
            let draftCopy = musicTake(seconds: 30, age: 10, status: .draft)
            var emptyDraft = musicTake(seconds: 30, age: 5, status: .draft)
            emptyDraft.clips = []
            let failed = musicTake(seconds: 30, age: 1, status: .failed)
            controller.items = [favorite, failed, emptyDraft, draftCopy, newest]

            XCTAssertEqual(controller.orderedMusicTakes.map(\.id), [newest.id, draftCopy.id, favorite.id],
                           "A duplicated take stays on the page; drafts without audio and failures do not")
            controller.musicTakeOrder = .favorites
            XCTAssertEqual(controller.orderedMusicTakes.map(\.id), [favorite.id, newest.id, draftCopy.id])
            // What the Takes list draws, not just the array it is given: day
            // groups sort by date and once undid this order on screen.
            let drawn = AudioLibraryList.sections(controller.orderedMusicTakes,
                                                  groupsByDay: controller.musicTakesGroupByDay)
            XCTAssertEqual(drawn.flatMap(\.items).map(\.id), [favorite.id, newest.id, draftCopy.id])
            XCTAssertEqual(drawn.map(\.group), [nil], "Favorites order draws one untitled section")
            controller.musicTakeOrder = .newest
            XCTAssertFalse(AudioLibraryList.sections(controller.orderedMusicTakes,
                                                     groupsByDay: controller.musicTakesGroupByDay)
                .contains { $0.group == nil }, "Newest keeps the day headers")
        }
    }

    // MARK: - Variations

    func testVariationReachesTheRequestOnlyForAceStep() {
        var recipe = AudioRecipe()
        recipe.seed = 31
        recipe.aceSettings.variation = AudioMusicVariation(seed: 9, strength: 0.1)
        let request = shaped(recipe, family: "ace_step15")
        XCTAssertEqual(request.seed, 31)
        XCTAssertEqual(request.variationSeed, 9)
        XCTAssertEqual(request.variationStrength, 0.1)
        let plain = shaped(AudioRecipe(), family: "ace_step15")
        XCTAssertNil(plain.variationSeed)
        XCTAssertNil(plain.variationStrength)
        let miniMax = shaped(recipe, family: "minimax_music3")
        XCTAssertNil(miniMax.variationSeed, "MiniMax refuses the variation keys")
        XCTAssertNil(miniMax.variationStrength)
    }

    func testReplayFixesTheSeedAVariationVaries() {
        var take = musicTake(seconds: 30)
        take.modelFamily = MusicModelDescriptor.aceStepFamily
        take.resolvedSeed = 77
        let editor = take.recipe
        let plain = AudioWorkspaceController.replayInputs(editor, of: take, variation: nil)
        XCTAssertEqual(plain.seed, 77)
        XCTAssertNil(plain.ace?.variation)

        let new = AudioMusicVariation(seed: 5, strength: AudioMusicVariation.subtle)
        let varied = AudioWorkspaceController.replayInputs(editor, of: take, variation: new)
        XCTAssertEqual(varied.seed, 77, "The variation mixes into the take's own noise")
        XCTAssertEqual(varied.ace?.variation, new)

        // Run again on the variation take replays its variation, which the
        // editor dropped on restore.
        var variationTake = take
        variationTake.recipe = varied
        var restored = varied
        restored.aceSettings.variation = nil
        let replayed = AudioWorkspaceController.replayInputs(restored, of: variationTake, variation: nil)
        XCTAssertEqual(replayed.seed, 77)
        XCTAssertEqual(replayed.ace?.variation, new)

        var miniMaxTake = take
        miniMaxTake.modelFamily = "minimax_music3"
        XCTAssertEqual(AudioWorkspaceController.replayInputs(editor, of: miniMaxTake, variation: new).seed, 0)
    }

    func testMakeVariationNeedsAnAceStepTakeWithAKnownSeed() async throws {
        try await withController { controller in
            var take = musicTake(seconds: 30)
            XCTAssertFalse(controller.canMakeVariation(take), "No model family")
            take.modelFamily = MusicModelDescriptor.aceStepFamily
            XCTAssertFalse(controller.canMakeVariation(take), "Seed 0 with none drawn")
            take.resolvedSeed = 12
            XCTAssertTrue(controller.canMakeVariation(take))
            take.recipe.modelID = nil
            XCTAssertFalse(controller.canMakeVariation(take), "Run again cannot replay it")
        }
    }

    func testRestoringAVariationTakeLeavesTheEditorWithoutOne() async throws {
        try await withController { controller in
            var take = musicTake(seconds: 30)
            take.recipe.seed = 77
            take.recipe.aceSettings.bpm = 90
            take.recipe.aceSettings.variation = AudioMusicVariation(seed: 5, strength: 0.5)
            controller.useSettings(of: take)
            XCTAssertNil(controller.recipe.aceSettings.variation, "The editor has no control to show or clear it")
            XCTAssertEqual(controller.recipe.aceSettings.bpm, 90)
            XCTAssertEqual(controller.recipe.seed, 77)
        }
    }
}
