import Foundation
import TurboSpark
import XCTest

@testable import TurboSparkApp

final class Int4StripsSettingsTests: XCTestCase {
    func testSettingDefaultsToAutoAndRoundTrips() throws {
        var settings = MacAppSettings()
        XCTAssertEqual(settings.int4Strips, "auto")

        settings.int4Strips = "off"
        let restored = try JSONDecoder().decode(
            MacAppSettings.self, from: JSONEncoder().encode(settings))
        XCTAssertEqual(restored.int4Strips, "off")

        let legacy = Data(#"{"contextTokens":0,"temperature":0.2}"#.utf8)
        XCTAssertEqual(
            try JSONDecoder().decode(MacAppSettings.self, from: legacy).int4Strips, "auto")
    }

    /// DFlash2 runs at temperature 0 only, so a sampled chat must not hold
    /// the weights in memory for it. A choice made by name is sent as it is.
    func testAutoAsksTheEngineOnlyAtTemperatureZero() {
        XCTAssertEqual(AppInt4StripsOption.auto.openOption(temperature: 0), .auto)
        XCTAssertEqual(AppInt4StripsOption.auto.openOption(temperature: 0.2), .off)
        for temperature in [0, 0.2] {
            XCTAssertEqual(AppInt4StripsOption.on.openOption(temperature: temperature), .on)
            XCTAssertEqual(AppInt4StripsOption.off.openOption(temperature: temperature), .off)
        }
    }

    /// The setting reaches the options a chat model is opened with.
    @MainActor
    func testTheOpenOptionsCarryTheSettingAndTheTemperature() {
        let model = AppModel()
        model.runtimeOptions.int4Strips = .auto
        model.temperature = 0
        XCTAssertEqual(model.buildOpenOptions().int4Strips, .auto)
        model.temperature = 0.2
        XCTAssertEqual(model.buildOpenOptions().int4Strips, .off)
        model.runtimeOptions.int4Strips = .off
        model.temperature = 0
        XCTAssertEqual(model.buildOpenOptions().int4Strips, .off)
    }

    func testSpellingsAndReportMatchTheEngine() throws {
        // The engine parses these exact strings (`int4Strips`).
        for option in [OpenOptions.Int4Strips.auto, .on, .off] {
            let encoded = try JSONEncoder().encode(OpenOptions(int4Strips: option))
            let json = try XCTUnwrap(String(data: encoded, encoding: .utf8))
            XCTAssertTrue(json.contains(#""int4Strips":"\#(option.rawValue)""#), json)
        }
        let report = Data(#"{"requested":"auto","active":false,"reason":"no room"}"#.utf8)
        let info = try JSONDecoder().decode(SessionInfo.Int4Strips.self, from: report)
        XCTAssertFalse(info.active)
        XCTAssertEqual(info.reason, "no room")
    }
}
