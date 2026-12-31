import TurboSpark
import XCTest

@testable import TurboSparkApp

@MainActor
final class AudioModelDescriptionTests: XCTestCase {
    /// A model added to one of these pages without a description would sit
    /// beside described ones with nothing to compare.
    func testEveryModelAChoicePageOffersIsDescribed() throws {
        let profiles = try AudioCatalog.profiles()
        let offered = AudioWorkspaceController.curatedMusicAliases
            + AudioWorkspaceController.curatedCloneAliases
            + [AudioWorkspaceController.sftDiTAlias, AudioWorkspaceController.baseDiTAlias,
               AudioWorkspaceController.xlTurboDiTAlias, AudioWorkspaceController.xlSFTDiTAlias]
        for alias in offered {
            XCTAssertNotNil(AudioModelDescription.of(alias), alias)
        }
        // A renamed alias would silently drop its description.
        let known = Set(profiles.map(\.identity.alias))
        XCTAssertEqual(AudioModelDescription.all.keys.filter { !known.contains($0) }, [])
        XCTAssertEqual(Set(AudioModelDescription.all.values.map(\.summary)).count, AudioModelDescription.all.count)
        XCTAssertNil(AudioModelDescription.of(nil))
    }

    func testReleaseMonthIsWrittenInTheAppLanguage() throws {
        let turbo = try XCTUnwrap(AudioModelDescription.of(AudioWorkspaceController.aceStepMusicAlias))
        XCTAssertEqual(turbo.released(locale: Locale(identifier: "en")), "February 2026")
        XCTAssertEqual(turbo.released(locale: Locale(identifier: "de")), "Februar 2026")
        XCTAssertEqual(turbo.released(locale: Locale(identifier: "ja")), "2026\u{5E74}2\u{6708}")
    }
}
