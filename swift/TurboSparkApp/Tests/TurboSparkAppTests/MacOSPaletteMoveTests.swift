import XCTest
@testable import TurboSparkApp

/// Profiles from 0.18.0 hold the old macOS colors in their appearance record. An
/// exact copy moves to the current colors once. Anything the user chose stays.
@MainActor
final class MacOSPaletteMoveTests: XCTestCase {
    /// A file as 0.18.0 wrote it: no revision key, colors as literals so a
    /// change to the app's own constants cannot make these pass by accident.
    private func file(
        light: [String: Any] = [:], dark: [String: Any] = [:], themeID: String? = "macos",
        savedThemes: [SavedTheme] = [], revision: Int? = nil
    ) throws -> Data {
        func config(_ accent: String, _ page: String, _ text: String, _ contrast: Double, _ edits: [String: Any]) -> [String: Any] {
            [
                "preset": "macOS", "accentName": "Blue", "accentHex": accent, "backgroundHex": page,
                "foregroundHex": text, "uiFontFamily": "Inter", "uiFontWeight": "Medium",
                "codeFontFamily": "Fira Code", "codeFontWeight": "Regular",
                "translucentSidebar": true, "contrast": contrast
            ].merging(edits) { $1 }
        }
        var json: [String: Any] = [
            "textSize": "large",
            "lightConfig": config("#0071E3", "#FFFFFF", "#1D1D1F", 50, light),
            "darkConfig": config("#0A84FF", "#1E1E1E", "#F5F5F7", 60, dark),
            "savedThemes": try JSONSerialization.jsonObject(with: JSONEncoder().encode(savedThemes))
        ]
        json["selectedThemeID"] = themeID
        json["macOSPaletteRevision"] = revision
        return try JSONSerialization.data(withJSONObject: json)
    }

    private func load(_ data: Data) throws -> AppearanceArchive {
        try JSONDecoder().decode(AppearanceArchive.self, from: data)
    }

    func testASavedCopyOfTheOldThemeMovesAndKeepsEverythingElse() throws {
        for themeID in ["macos", nil] {
            let archive = try load(file(light: ["accentHex": "#0071e3"], themeID: themeID))
            XCTAssertEqual(archive.lightConfig.accentHex, "#0088FF")
            XCTAssertEqual(archive.darkConfig.accentHex, "#0091FF")
            XCTAssertEqual(archive.darkConfig.backgroundHex, "#1B1C1F")
            XCTAssertEqual(archive.selectedThemeID, "macos", "stored id: \(themeID ?? "none")")
            XCTAssertEqual(archive.textSize, "large")
            for config in [archive.lightConfig, archive.darkConfig] {
                XCTAssertEqual(config.uiFontFamily, "Inter")
                XCTAssertEqual(config.uiFontWeight, "Medium")
                XCTAssertEqual(config.codeFontFamily, "Fira Code")
            }
        }
    }

    func testAnyEditToAModeKeepsThatMode() throws {
        let edits: [[String: Any]] = [
            ["accentHex": "#C084FC"], ["backgroundHex": "#101010"], ["foregroundHex": "#FFFFFF"],
            ["contrast": 72.0], ["translucentSidebar": false]
        ]
        for edit in edits {
            let archive = try load(file(dark: edit, themeID: nil))
            XCTAssertEqual(archive.darkConfig.accentHex, edit["accentHex"] as? String ?? "#0A84FF", "\(edit)")
            XCTAssertEqual(archive.darkConfig.backgroundHex, edit["backgroundHex"] as? String ?? "#1E1E1E", "\(edit)")
            XCTAssertEqual(archive.lightConfig.accentHex, "#0088FF", "the untouched mode still moves: \(edit)")
            XCTAssertNil(archive.selectedThemeID, "\(edit)")
        }
    }

    func testAThemeSavedByNameKeepsTheOldColors() throws {
        let old = try load(file(revision: 1))
        let mine = SavedTheme(id: "mine", name: "Mine", light: old.lightConfig, dark: old.darkConfig)

        let selected = try load(file(themeID: "mine", savedThemes: [mine]))
        XCTAssertEqual(selected.lightConfig.accentHex, "#0071E3")
        XCTAssertEqual(selected.darkConfig.accentHex, "#0A84FF")
        XCTAssertEqual(selected.selectedThemeID, "mine")

        let unselected = try load(file(savedThemes: [mine]))
        XCTAssertEqual(unselected.darkConfig.accentHex, "#0091FF")
        XCTAssertEqual(unselected.savedThemes.first?.dark.accentHex, "#0A84FF", "the library copy is not touched")
    }

    /// Through the real store and the manager: the first save records the move,
    /// and the old colors chosen after it survive the next launch.
    func testTheMoveHappensOnce() throws {
        let key = try XCTUnwrap(ProfileRepository.protectedRecordKey(for: AppearanceFileStore.fileURL))
        let before = try ProfileRepository.shared.rawRecord(key: key)
        defer {
            if let before {
                try? ProfileRepository.shared.saveRawRecord(before, key: key)
            } else {
                try? ProfileRepository.shared.deleteRecord(key: key)
            }
        }
        try ProfileRepository.shared.saveRawRecord(file(), key: key)

        let first = AppearanceManager()
        XCTAssertEqual(first.darkConfig.accentHex, "#0091FF")
        XCTAssertEqual(first.currentThemeID, "macos")
        first.darkConfig.accentHex = "#0A84FF"
        first.darkConfig.backgroundHex = "#1E1E1E"

        let second = AppearanceManager()
        XCTAssertEqual(second.darkConfig.accentHex, "#0A84FF")
        XCTAssertEqual(second.darkConfig.backgroundHex, "#1E1E1E")
        XCTAssertEqual(second.lightConfig.accentHex, "#0088FF")
    }
}
