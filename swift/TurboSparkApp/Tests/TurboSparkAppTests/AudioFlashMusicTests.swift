import AppKit
import TurboSpark
import XCTest

@testable import TurboSparkApp

/// ACE Music V1 Flash on the Music page: what a run sends, what the editor
/// offers, and the credit its license asks for.
@MainActor
final class AudioFlashMusicTests: XCTestCase {
    private let family = MusicModelDescriptor.flashFamily
    private let gib: UInt64 = 1024 * 1024 * 1024

    private func profile() throws -> AudioProfile {
        try XCTUnwrap(try AudioCatalog.profiles().first {
            $0.identity.alias == AudioWorkspaceController.flashMusicAlias
        })
    }

    private func recipe(_ edit: (inout AudioRecipe) -> Void = { _ in }) -> AudioRecipe {
        var recipe = AudioRecipe()
        recipe.task = AudioTask.music.rawValue
        recipe.caption = "Warm folk"
        recipe.lyrics = "[Verse]\nHello"
        recipe.durationSeconds = 30
        edit(&recipe)
        return recipe
    }

    private func request(_ recipe: AudioRecipe) -> AudioRequest {
        var base = AudioRequest(task: .music)
        base.maxFrames = 750
        base.contextSize = 4096
        base.steps = 4
        base.language = "speech page"
        base.seed = recipe.seed
        return AudioWorkspaceController.musicRequest(base, recipe: recipe, family: family, freshSeed: { 99 })
    }

    func testTheCatalogRowIsAFlashModelOfThisPage() throws {
        let profile = try profile()
        XCTAssertEqual(profile.family, family)
        XCTAssertEqual(MusicModelDescriptor.of(profile.family), .flash)
        XCTAssertTrue(profile.capabilities.canRun)
        XCTAssertTrue(profile.capabilities.supportsLyrics)
        XCTAssertEqual(AudioWorkspaceController.defaultMusicProfileAlias, AudioWorkspaceController.aceStepMusicAlias)
    }

    func testARequestCarriesTheMusicalSettingsAndNothingOfAceStep() {
        let sent = request(recipe {
            $0.aceSettings.bpm = 96
            $0.aceSettings.keyScale = "F# minor"
            $0.aceSettings.timeSignature = "3"
            $0.aceSettings.vocalLanguage = "ja"
            // Left from ACE-Step, which the runtime would refuse here.
            $0.aceSettings.shift = 2
            $0.aceSettings.dcw = false
            $0.aceSettings.dit = AudioWorkspaceController.sftDiTAlias
            $0.aceSettings.plan = true
            $0.aceSettings.lora = "/loras/a"
            $0.aceSettings.loraStrength = 0.5
            $0.aceSettings.variation = AudioMusicVariation(seed: 3, strength: 0.1)
        })
        XCTAssertEqual(sent.bpm, 96)
        XCTAssertEqual(sent.keyScale, "F# minor")
        XCTAssertEqual(sent.timeSignature, "3")
        XCTAssertEqual(sent.language, "ja")
        XCTAssertEqual(sent.seed, 99)
        XCTAssertNil(sent.maxFrames)
        XCTAssertNil(sent.contextSize)
        XCTAssertNil(sent.steps)
        XCTAssertNil(sent.shift)
        XCTAssertNil(sent.dcw)
        XCTAssertNil(sent.guidanceScale)
        XCTAssertNil(sent.planWithLm)
        XCTAssertNil(sent.loraStrength)
        XCTAssertNil(sent.variationSeed)
    }

    func testAutoLanguageIsLeftToTheModelAndAFixedSeedIsKept() {
        let sent = request(recipe {
            $0.aceSettings.vocalLanguage = AudioAceStepSettings.unknownVocalLanguage
            $0.seed = 7
        })
        XCTAssertNil(sent.language)
        XCTAssertEqual(sent.seed, 7)
        XCTAssertEqual(request(recipe()).language, "en")
        XCTAssertEqual(request(recipe { $0.instrumental = true }).lyrics, "[Instrumental]")
    }

    func testRunAgainReusesTheSeedTheTakeDrew() {
        var item = AudioLibraryItem(title: "Take", kind: .music)
        item.modelFamily = family
        item.resolvedSeed = 41
        let inputs = AudioWorkspaceController.replayInputs(
            recipe(), of: item, variation: AudioMusicVariation(seed: 3, strength: 0.1))
        XCTAssertEqual(inputs.seed, 41)
        XCTAssertNil(inputs.ace?.variation)
    }

    func testTheMemoryGateNamesThisModel() throws {
        let profile = try profile()
        let check = { (recipe: AudioRecipe, ram: UInt64) in
            MusicMemoryAdvisor.validate(recipe: recipe, profile: profile, physicalMemoryBytes: ram * self.gib)
        }
        XCTAssertNil(check(recipe(), 36))
        // Computed from the measured sizes; no 16 GB Mac has run it.
        XCTAssertNil(check(recipe { $0.durationSeconds = 600 }, 16))
        XCTAssertEqual(check(recipe(), 8), "This Mac does not have enough memory to run ACE Music V1 Flash.")
        XCTAssertEqual(check(recipe { $0.durationSeconds = 5 }, 36), "ACE Music V1 Flash takes are at least 10 seconds.")
        XCTAssertEqual(
            check(recipe { $0.durationSeconds = 601 }, 36),
            "ACE Music V1 Flash takes on this Mac are at most 600 seconds.")
        // The runtime reads the headings around the two as part of its limit.
        let longest = 4074 - 9
        XCTAssertNil(check(recipe { $0.lyrics = String(repeating: "a", count: longest) }, 36))
        XCTAssertEqual(
            check(recipe { $0.lyrics = String(repeating: "a", count: longest + 1) }, 36),
            "ACE Music V1 Flash reads up to 4074 characters of description and lyrics together.")
    }

    func testTheInstallAsksForItsWorkingSpaceAndItsTerms() throws {
        let profile = try profile()
        let working = try XCTUnwrap(profile.derived?.workingBytes)
        XCTAssertGreaterThan(working, profile.downloadBytes * 2)
        XCTAssertEqual(profile.installSpaceBytes, working)

        let terms = AudioModelPickerView.acknowledgmentText(profile)
        XCTAssertTrue(terms.contains("USD 500,000"), terms)
        XCTAssertTrue(terms.contains(profile.identity.revision), "the terms link the pinned license: \(terms)")
    }

    func testTheAboutPanelCreditsAceMusicWithALink() {
        let credits = ACEMusicAttribution.aboutCredits()
        let text = credits.string as NSString
        let name = text.range(of: "ACE Music", options: .backwards)
        XCTAssertEqual(NSMaxRange(name), text.length)
        let link = credits.attribute(.link, at: name.location, effectiveRange: nil) as? URL
        XCTAssertEqual(link?.absoluteString, "https://acemusic.ai")
    }

    /// The license asks for the credit on the About panel, whichever menu
    /// opens it, so no other file may open the panel itself.
    func testEveryAboutMenuShowsTheCredit() throws {
        let sources = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources/TurboSparkApp")
        let files = try XCTUnwrap(FileManager.default.enumerator(at: sources, includingPropertiesForKeys: nil))
        var openers: [String] = []
        for case let file as URL in files where file.pathExtension == "swift" {
            if try String(contentsOf: file, encoding: .utf8).contains("orderFrontStandardAboutPanel") {
                openers.append(file.lastPathComponent)
            }
        }
        XCTAssertEqual(openers, ["ACEMusicAttribution.swift"])
    }
}
