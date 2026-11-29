import XCTest

@testable import TurboSparkApp

final class MusicStylePresetTests: XCTestCase {
    private var all: [MusicStylePreset] { MusicStyleCatalog.styles + MusicStyleCatalog.examples }

    func testEveryPresetIsSomethingBothModelsAccept() {
        XCTAssertEqual(Set(all.map(\.name)).count, all.count)
        for preset in all {
            XCTAssertTrue(AudioAceStepSettings.bpmRange.contains(preset.bpm), preset.name)
            XCTAssertTrue(AudioAceStepSettings.keys.contains(preset.key), preset.name)
            XCTAssertTrue(AudioAceStepSettings.timeSignatures.contains(preset.timeSignature), preset.name)
            XCTAssertFalse(preset.description.isEmpty, preset.name)
        }
        XCTAssertTrue(MusicStyleCatalog.styles.allSatisfy { $0.lyrics == nil })
        XCTAssertTrue(MusicStyleCatalog.examples.allSatisfy { $0.lyrics?.contains("[Chorus]") == true })
        // An example borrows a style that exists.
        for example in MusicStyleCatalog.examples {
            XCTAssertTrue(MusicStyleCatalog.styles.contains { $0.description == example.description }, example.name)
        }
    }

    func testAStyleSetsTheDescriptionAndAceSettingsAndKeepsTheLyrics() throws {
        var recipe = AudioRecipe()
        recipe.lyrics = "my words"
        recipe.aceSettings.shift = 1
        let waltz = try XCTUnwrap(MusicStyleCatalog.styles.first { $0.name == "Solo piano waltz" })
        recipe.apply(waltz, family: "ace_step15")
        XCTAssertEqual(recipe.caption, waltz.description)
        XCTAssertEqual(recipe.ace?.bpm, 90)
        XCTAssertEqual(recipe.ace?.keyScale, "C major")
        XCTAssertEqual(recipe.ace?.timeSignature, "3")
        XCTAssertEqual(recipe.ace?.shift, 1, "sampler settings are not part of a style")
        XCTAssertEqual(recipe.instrumental, true)
        XCTAssertEqual(recipe.lyrics, "my words")
        XCTAssertFalse(recipe.wouldLoseLyrics(applying: waltz))

        // A vocal style turns the switch back off, and the draft is still there.
        recipe.apply(MusicStyleCatalog.styles[0], family: "ace_step15")
        XCTAssertNil(recipe.instrumental)
        XCTAssertEqual(recipe.lyrics, "my words")
    }

    func testMiniMaxGetsTheTempoInTheDescriptionAndLowercaseTags() {
        var recipe = AudioRecipe()
        let example = MusicStyleCatalog.examples[0]
        recipe.apply(example, family: "minimax_music3")
        XCTAssertEqual(recipe.caption, "\(example.description) Around \(example.bpm) BPM.")
        XCTAssertNil(recipe.ace)
        XCTAssertTrue(recipe.lyrics.contains("[verse]\n"))
        XCTAssertTrue(recipe.lyrics.contains("Streetlights slide"), "only tag lines change case")
    }

    func testAnExampleAsksBeforeReplacingWrittenLyricsOnly() {
        let example = MusicStyleCatalog.examples[1]
        var recipe = AudioRecipe()
        XCTAssertFalse(recipe.wouldLoseLyrics(applying: example))
        recipe.lyrics = "[instrumental]"
        XCTAssertFalse(recipe.wouldLoseLyrics(applying: example))
        recipe.lyrics = "my words"
        XCTAssertTrue(recipe.wouldLoseLyrics(applying: example))
        recipe.apply(example, family: "ace_step15")
        XCTAssertEqual(recipe.lyrics, example.lyrics)
        XCTAssertFalse(recipe.wouldLoseLyrics(applying: example))
    }
}
