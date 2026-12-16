import TurboSpark
import XCTest

@testable import TurboSparkApp

/// Restyle mode: what it sends, what it keeps and when it may run.
@MainActor
final class AudioRestyleTests: XCTestCase {
    private let gib: UInt64 = 1024 * 1024 * 1024
    private let clip = AudioLibraryClip(
        assetReference: "turbospark-asset://source", sampleRate: 44_100, channels: 2, frameCount: 441_000)

    private func recipe(restyling: Bool = true, source: Bool = true) -> AudioRecipe {
        var recipe = AudioRecipe()
        recipe.task = AudioTask.music.rawValue
        recipe.caption = "Bossa nova"
        recipe.restyling = restyling ? true : nil
        recipe.restyle = AudioRestyleSettings(
            source: source ? AudioRestyleSource(sourceID: UUID(), title: "Song", clips: [clip]) : nil,
            strength: 0.75, noiseStrength: 0.2)
        return recipe
    }

    private func shaped(_ recipe: AudioRecipe, family: String = "ace_step15") -> AudioRequest {
        AudioWorkspaceController.musicRequest(
            AudioWorkspaceController.request(from: recipe, task: .music),
            recipe: recipe, family: family, freshSeed: { 9 })
    }

    func testARestyleSendsTheStrengthsAndLetsTheSourceSetTheLength() {
        let request = shaped(recipe())
        XCTAssertEqual(request.coverStrength, 0.75)
        XCTAssertEqual(request.coverNoiseStrength, 0.2)
        XCTAssertEqual(request.inputSampleRate, 48_000)
        XCTAssertEqual(request.inputChannels, 2)
        XCTAssertNil(request.durationSeconds)
    }

    func testOnlyAceStepInRestyleModeWithASourceRestyles() {
        for (value, family) in [
            (recipe(), "minimax_music3"),
            (recipe(restyling: false), "ace_step15"),
            (recipe(source: false), "ace_step15"),
        ] {
            XCTAssertNil(value.restyleRun(family: family))
            let request = shaped(value, family: family)
            XCTAssertNil(request.coverStrength, family)
            XCTAssertNil(request.coverNoiseStrength, family)
            XCTAssertNil(request.inputSampleRate, family)
            XCTAssertNotNil(request.durationSeconds, family)
        }
    }

    func testTheSourceAudioIsRetainedByRecipesThatPointAtIt() {
        XCTAssertEqual(recipe().assetReferences, [clip.assetReference])
        var take = AudioLibraryItem(title: "Take", kind: .music)
        take.recipe = recipe()
        XCTAssertEqual(take.assetReferences, [clip.assetReference])
        XCTAssertEqual(take.recipe.restyle?.source?.duration, 10)
    }

    func testRestyleLimitsFollowTheSourceAndThisMacsMemory() {
        func problem(_ seconds: Double, memory: UInt64) -> String? {
            MusicMemoryAdvisor.validateRestyle(
                recipe: recipe(), duration: seconds, profile: nil, physicalMemoryBytes: memory * gib)
        }
        XCTAssertNil(problem(30, memory: 36))
        XCTAssertNotNil(problem(3, memory: 36))
        XCTAssertNotNil(problem(301, memory: 128))
        // 24 GB runs ACE-Step but not a restyle, whose source encode is larger.
        XCTAssertNotNil(problem(30, memory: 24))
        XCTAssertEqual(MusicMemoryAdvisor.restyleMaximumSeconds(physicalMemoryBytes: 24 * gib), 0)
        XCTAssertEqual(MusicMemoryAdvisor.restyleMaximumSeconds(physicalMemoryBytes: 32 * gib), 300)
    }

    func testOnlyARestyleKeepsTheSourceInWhatIsStored() {
        let restyle = recipe()
        XCTAssertEqual(restyle.droppingUnusedRestyle(for: .music), restyle)
        for (value, task) in [(recipe(), AudioTask.speechToText), (recipe(restyling: false), .music)] {
            let stored = value.droppingUnusedRestyle(for: task)
            XCTAssertNil(stored.restyle)
            XCTAssertNil(stored.restyling)
            XCTAssertTrue(stored.assetReferences.isEmpty)
        }
    }

    private func repaint(_ region: AudioRepaintRegion) -> AudioRecipe {
        var value = recipe()
        value.restyle?.repaint = region
        return value
    }

    func testARepaintSendsItsSectionAndNoCoverStrengths() {
        let request = shaped(repaint(AudioRepaintRegion(start: 2, end: 6.5, strength: 0.3)))
        XCTAssertEqual(request.repaintStartSeconds, 2)
        XCTAssertEqual(request.repaintEndSeconds, 6.5)
        XCTAssertEqual(request.repaintStrength, 0.3)
        XCTAssertNil(request.coverStrength)
        XCTAssertNil(request.coverNoiseStrength)
        XCTAssertEqual(request.inputSampleRate, 48_000)
        // A restyle sends no section.
        let restyle = shaped(recipe())
        XCTAssertNil(restyle.repaintStartSeconds)
        XCTAssertNil(restyle.repaintEndSeconds)
        XCTAssertNil(restyle.repaintStrength)
    }

    func testTheModeFollowsTheSectionAndKeepsTheSource() {
        var value = recipe()
        XCTAssertEqual(value.musicMode, .restyle)
        value.musicMode = .repaint
        // The fixture source is 10 s: the first section is its second half.
        XCTAssertEqual(value.restyle?.repaint, AudioRepaintRegion(start: 5, end: 10))
        XCTAssertEqual(value.musicMode, .repaint)
        value.musicMode = .restyle
        XCTAssertNil(value.restyle?.repaint)
        XCTAssertNotNil(value.restyle?.source)
        value.musicMode = .create
        XCTAssertNil(value.restyling)
        XCTAssertEqual(value.musicMode, .create)
    }

    func testASectionFitsWhenItStartsInTheSongAndEndsAfterIt() {
        XCTAssertTrue(AudioRepaintRegion(start: 0, end: 10).fits(duration: 10))
        // Starting at the end extends the song.
        XCTAssertTrue(AudioRepaintRegion(start: 10, end: 40).fits(duration: 10))
        XCTAssertFalse(AudioRepaintRegion(start: 10.5, end: 40).fits(duration: 10))
        XCTAssertFalse(AudioRepaintRegion(start: 4, end: 4).fits(duration: 10))
        XCTAssertFalse(AudioRepaintRegion(start: -1, end: 4).fits(duration: 10))
        XCTAssertFalse(AudioRepaintRegion(start: 4, end: 601).fits(duration: 10))
        XCTAssertFalse(AudioRepaintRegion(start: 4, end: 8, strength: 1.5).fits(duration: 10))
        XCTAssertFalse(AudioRepaintRegion(start: .nan, end: 8).fits(duration: 10))
        XCTAssertEqual(AudioRepaintRegion(start: 10, end: 40).resultDuration(source: 10), 40)
        XCTAssertEqual(AudioRepaintRegion(start: 2, end: 4).resultDuration(source: 10), 10)
    }

    func testAnExtendIsSizedByTheSongItGrowsInto() {
        func problem(end: Double, memory: UInt64) -> String? {
            MusicMemoryAdvisor.validateRestyle(
                recipe: recipe(), duration: 30, profile: nil, extendedTo: end, physicalMemoryBytes: memory * gib)
        }
        XCTAssertNil(problem(end: 20, memory: 36))
        XCTAssertNil(problem(end: 60, memory: 36))
        let longest = MusicMemoryAdvisor.extendMaximumSeconds(physicalMemoryBytes: 36 * gib)
        XCTAssertGreaterThan(longest, 60)
        XCTAssertLessThanOrEqual(longest, AudioRepaintRegion.maximumEnd)
        XCTAssertNil(problem(end: longest, memory: 36))
        if longest < AudioRepaintRegion.maximumEnd {
            XCTAssertNotNil(problem(end: longest + 1, memory: 36))
        }
        XCTAssertEqual(MusicMemoryAdvisor.extendMaximumSeconds(physicalMemoryBytes: 128 * gib), 600)
    }

    func testAnExtendStartIsFittedToTheSourceAsRead() {
        var request = shaped(repaint(AudioRepaintRegion(start: 10, end: 40)))
        // Read 3 samples short of 10 s: the start moves onto the end.
        let short = AudioWorkspaceController.fittingRepaint(request, sourceFrames: 480_000 - 3)
        XCTAssertEqual(short.repaintStartSeconds, Double(480_000 - 3) / 48_000)
        XCTAssertEqual(short.repaintEndSeconds, 40)
        // A full read, or a start well past the read, is left alone.
        XCTAssertEqual(AudioWorkspaceController.fittingRepaint(request, sourceFrames: 480_000).repaintStartSeconds, 10)
        XCTAssertEqual(AudioWorkspaceController.fittingRepaint(request, sourceFrames: 240_000).repaintStartSeconds, 10)
        request.repaintStartSeconds = nil
        XCTAssertNil(AudioWorkspaceController.fittingRepaint(request, sourceFrames: 1).repaintStartSeconds)
    }

    func testOldSettingsWithoutASectionStillDecode() throws {
        let data = Data(#"{"strength":0.5,"noiseStrength":0}"#.utf8)
        let settings = try JSONDecoder().decode(AudioRestyleSettings.self, from: data)
        XCTAssertNil(settings.repaint)
    }

    func testARunInProgressPinsItsSource() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let vault = ProfileVaultStore(rootProvider: { root }, profileIDProvider: { "restyle-pins" }, migrateLegacyData: false)
        _ = try vault.prepareForLaunch()
        let controller = AudioWorkspaceController(
            library: AudioLibraryStore(repository: ProfileRepository(store: vault)),
            assets: ManagedAssetStore(vault: vault))
        defer { controller.shutdown() }
        let reference = ManagedAssetStore.referencePrefix + String(repeating: "a", count: 64)
        var take = AudioLibraryItem(title: "Running", kind: .music)
        take.recipe = recipe()
        take.recipe.restyle?.source?.clips = [AudioLibraryClip(
            assetReference: reference, sampleRate: 48_000, channels: 2, frameCount: 48_000)]
        let expected = try XCTUnwrap(
            ManagedAssetStore.assetID(from: reference), "the fixture reference must be a managed one")
        controller.activeGeneration = take
        XCTAssertTrue(ManagedAssetPins.allPinned().contains(expected))
        controller.activeGeneration = nil
        XCTAssertFalse(ManagedAssetPins.allPinned().contains(expected))
    }
}
