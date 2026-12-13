import Foundation
import TurboSpark
import XCTest

@testable import TurboSparkApp

/// Installed > Audio groups rows as the catalog's installed report does,
/// adds local folders, and offers only pinned models this Mac can run.
@MainActor
final class AudioInstalledCatalogTests: XCTestCase {
    private func profile(_ alias: String, task: AudioTask = .speechToText, revision: String = "abcdef0123",
                         family: String = "whisper", backend: String = "metal") -> AudioProfile {
        AudioProfile(
            identity: AudioProfileIdentity(task: task, alias: alias, repository: "o/\(alias)", revision: revision, assetFingerprint: "f"),
            family: family, displayName: alias,
            capabilities: AudioCapabilities(operations: ["transcribe"], backend: backend, cancellation: "window", canRun: backend != "swift_coreml"),
            pcmFormat: AudioPCMFormat(sampleRate: 16_000, channels: 1), readiness: "qualified")
    }

    /// The engine's records have no public initializer; the app decodes them.
    private func decode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
        try JSONDecoder().decode(T.self, from: Data(json.utf8))
    }

    private func record(_ alias: String) -> String {
        #"{"alias":"\#(alias)","path":"/models/\#(alias)","family":"whisper","status":"verified","installBytes":1000}"#
    }

    private func identity(_ alias: String) -> String {
        #"{"task":"speech_to_text","alias":"\#(alias)","repository":"o/\#(alias)","revision":"abcdef0123","assetFingerprint":"f"}"#
    }

    func testRowsFollowTheInstalledReportThenDownloads() throws {
        let profiles = [
            profile("installed-model"), profile("adopt-me"), profile("broken"), profile("downloadable"),
            profile("music-model", task: .music), profile("cannot-run-here"), profile("no-revision", revision: ""),
            profile("aligner", task: .alignment),
        ]
        let installed = [try decode(AudioInstalledRecord.self, record("installed-model"))]
        let adoption = [try decode(AudioLegacyInstall.self, #"{"record":\#(record("adopt-me")),"identity":\#(identity("adopt-me"))}"#)]
        let incompatible = [try decode(AudioIncompatibleInstall.self, #"{"record":\#(record("broken")),"identity":null,"error":"bad receipt"}"#)]
        let other = [try decode(AudioInstalledRecord.self, record("retired-model"))]
        let entries = AudioInstalledCatalog.entries(
            profiles: profiles, installed: installed, needsAdoption: adoption, incompatible: incompatible, otherAudio: other,
            localModels: ["downloadable"], canRun: { $0.identity.alias != "cannot-run-here" })

        let groups = AudioInstalledCatalog.grouped(entries).map { ($0.group, $0.entries.map(\.alias)) }
        XCTAssertEqual(groups.map(\.0), [.installed, .local, .needsAdoption, .needsAttention, .otherAudio, .available])
        XCTAssertEqual(groups[0].1, ["installed-model"])
        XCTAssertEqual(groups[1].1, ["downloadable"], "a chosen folder is its own row")
        XCTAssertEqual(groups[2].1, ["adopt-me"])
        XCTAssertEqual(groups[3].1, ["broken"])
        XCTAssertEqual(entries.first { $0.group == .needsAttention }?.error, "bad receipt")
        XCTAssertEqual(groups[4].1, ["retired-model"])
        XCTAssertNil(entries.first { $0.group == .otherAudio }?.profile, "the catalog no longer lists it")
        // Speech-to-Text sorts before music by task order. Models on disk,
        // models this Mac cannot run, unpinned rows and tasks the engine
        // cannot open are never offered for download.
        XCTAssertEqual(groups[5].1, ["downloadable", "music-model"])
        XCTAssertEqual(entries.first { $0.alias == "installed-model" }?.installBytes, 1000)
    }

    func testRowIdentityIsUniqueAcrossGroups() {
        let entries = AudioInstalledCatalog.entries(
            profiles: [profile("downloadable")], installed: [], needsAdoption: [], incompatible: [], otherAudio: [],
            localModels: ["downloadable"], canRun: { _ in true })
        XCTAssertEqual(entries.count, 2)
        XCTAssertEqual(Set(entries.map(\.id)).count, 2, "a model with a local folder and a download is two rows")
    }

    /// A row the CLI installed for a Swift-hosted family this build cannot run
    /// stays under Installed so it can be deleted, says that nothing uses it,
    /// and is never offered for download.
    func testInstalledRowsStayListedWhenNoRuntimeCanUseThem() throws {
        let kokoro = profile("kokoro-82m-coreml", task: .textToSpeech, family: FluidAudioFamily.kokoroANE.rawValue, backend: "swift_coreml")
        let parakeet = profile("parakeet-ja-coreml", family: FluidAudioFamily.parakeetJa.rawValue, backend: "swift_coreml")
        XCTAssertEqual(AudioRuntimeProvider(kokoro), .unsupported, "the fixture must be a family without an adapter")
        XCTAssertEqual(AudioRuntimeProvider(parakeet), .fluidAudio(.parakeetJa))
        let verdict: (AudioProfile) -> Bool = { AudioRuntimeProvider($0).canRun($0) }

        let installed = [try decode(AudioInstalledRecord.self, record("kokoro-82m-coreml")),
                         try decode(AudioInstalledRecord.self, record("parakeet-ja-coreml"))]
        let entries = AudioInstalledCatalog.entries(
            profiles: [kokoro, parakeet], installed: installed, needsAdoption: [], incompatible: [], otherAudio: [],
            localModels: [], canRun: verdict)
        XCTAssertEqual(entries.map(\.group), [.installed, .installed], "an install stays listed whatever its runtime")
        XCTAssertEqual(entries.first { $0.alias == "kokoro-82m-coreml" }?.runtimeUnsupported, true)
        XCTAssertEqual(entries.first { $0.alias == "parakeet-ja-coreml" }?.runtimeUnsupported, false)

        let offered = AudioInstalledCatalog.entries(
            profiles: [kokoro, parakeet], installed: [], needsAdoption: [], incompatible: [], otherAudio: [],
            localModels: [], canRun: verdict)
        XCTAssertEqual(offered.map(\.alias), ["parakeet-ja-coreml"], "only a row with a runtime is offered for download")
        XCTAssertEqual(offered.first?.runtimeUnsupported, false)
    }

    /// Every model on this Mac counts in the header, a broken install is
    /// counted apart, and only working installs add to the disk total.
    func testSummaryCountsEveryModelOnThisMacAndAttentionApart() throws {
        let installed = try decode(AudioInstalledRecord.self, record("a"))
        let broken = try decode(AudioInstalledRecord.self, record("b"))
        let entries = [
            AudioInstalledEntry(group: .installed, alias: "a", record: installed),
            AudioInstalledEntry(group: .local, alias: "l"),
            AudioInstalledEntry(group: .otherAudio, alias: "o", record: installed),
            AudioInstalledEntry(group: .needsAttention, alias: "b", record: broken),
            AudioInstalledEntry(group: .needsAttention, alias: "c"),
            AudioInstalledEntry(group: .available, alias: "d"),
        ]
        let summary = AudioInstalledCatalog.summary(entries)
        XCTAssertEqual(summary.models, 3)
        XCTAssertEqual(summary.needsAttention, 2)
        XCTAssertEqual(summary.bytes, 2_000)
    }
}
