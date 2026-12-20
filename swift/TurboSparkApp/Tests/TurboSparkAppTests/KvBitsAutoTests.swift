import Foundation
import XCTest

@testable import TurboSparkApp

final class KvBitsAutoTests: XCTestCase {
    /// The install accepts a width, so an Auto that asked for one would show
    /// here. `kvQuantEligible` is checked first or the test could pass on an
    /// install that was never eligible.
    @MainActor
    func testAutoSendsNoWidthOnAnInstallThatAcceptsOne() throws {
        XCTAssertTrue(
            ModelFeatureDescriptor.kvQuantEligible(
                family: "qwen2", fullHeadDim: 128, fullAttentionLayerMask: [1, 1, 1, 1],
                numLayers: 4))
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let manifest = #"""
            {"arch":{"family":"qwen2","fullHeadDim":128,"fullAttentionLayerMask":[1,1,1,1],"numLayers":4}}
            """#
        try Data(manifest.utf8).write(to: dir.appendingPathComponent("manifest.json"))

        let model = AppModel()
        model.runtimeOptions.kvBits = .auto
        XCTAssertNil(model.buildOpenOptions(modelPath: dir.path).kvBits)
        model.runtimeOptions.kvBits = .off
        XCTAssertNil(model.buildOpenOptions(modelPath: dir.path).kvBits)
        model.runtimeOptions.kvBits = .four
        XCTAssertEqual(model.buildOpenOptions(modelPath: dir.path).kvBits, .four)
        model.runtimeOptions.kvBits = .six
        XCTAssertEqual(model.buildOpenOptions(modelPath: dir.path).kvBits, .six)
    }

    /// The raw value is what settings store, so a renamed case would quietly
    /// read a saved 6-bit choice back as Auto.
    func testSavedSixBitWidthIsRestored() throws {
        let saved = try JSONDecoder().decode(
            MacAppSettings.self, from: Data(#"{"kvBits":"6"}"#.utf8))
        XCTAssertEqual(AppKvBitsOption(rawValue: saved.kvBits), .six)
    }

    func testAutoIsTheDefaultForNewAndOlderSettings() throws {
        XCTAssertEqual(AppRuntimeOptions().kvBits, .auto)
        let legacy = try JSONDecoder().decode(MacAppSettings.self, from: Data("{}".utf8))
        XCTAssertEqual(AppKvBitsOption(rawValue: legacy.kvBits), .auto)
    }
}
