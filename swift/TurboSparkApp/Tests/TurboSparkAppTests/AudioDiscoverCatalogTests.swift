import XCTest
import TurboSpark
@testable import TurboSparkApp

final class AudioDiscoverCatalogTests: XCTestCase {
    private func profile(
        _ alias: String,
        task: AudioTask = .speechToText,
        family: String = "parakeet_tdt",
        operations: [String],
        backend: String = "coreml",
        canRun: Bool = true,
        downloadBytes: UInt64 = 100
    ) -> AudioProfile {
        AudioProfile(
            identity: AudioProfileIdentity(task: task, alias: alias, repository: "FluidInference/\(alias)", revision: "revision", assetFingerprint: "fingerprint"),
            family: family,
            displayName: alias,
            capabilities: AudioCapabilities(operations: operations, backend: backend, cancellation: "window", canRun: canRun),
            pcmFormat: AudioPCMFormat(sampleRate: 16_000, channels: 1),
            downloadBytes: downloadBytes,
            readiness: "qualified")
    }

    private var profiles: [AudioProfile] {
        [
            profile("parakeet-unified-en-coreml", family: "parakeet_unified", operations: ["stream_transcribe"]),
            profile("parakeet-ultra-coreml", operations: ["transcribe"], downloadBytes: 300),
            profile("fluid-speech-pro-coreml", operations: ["transcribe"], downloadBytes: 250),
            profile("parakeet-redux-coreml", operations: ["transcribe"], downloadBytes: 200),
            profile("speaker-diarization-coreml", task: .diarization, family: "pyannote_community1", operations: ["diarize"]),
            profile(AudioWorkspaceController.aceStepMusicAlias, task: .music, family: "ace_step15",
                    operations: ["generate_music"], backend: "metal", downloadBytes: 350),
            profile(AudioWorkspaceController.flashMusicAlias, task: .music, family: "ace_flash",
                    operations: ["generate_music"], backend: "metal", downloadBytes: 375),
            profile(AudioWorkspaceController.miniMaxMusicAlias, task: .music, family: "minimax_music3",
                    operations: ["generate_music"], backend: "metal", downloadBytes: 400),
            profile("minimax-music3-4bit", task: .music, family: "minimax_music3", operations: ["generate_music"], backend: "metal"),
            profile("parakeet-ultra-unsupported", operations: ["transcribe"], canRun: false),
            profile("parakeet-redux-wrong-operation", operations: ["stream_transcribe"]),
        ]
    }

    func testListsRunnableRecommendationsInTheirJobGroups() {
        let entries = AudioDiscoverCatalog.entries(profiles: profiles, canRun: \.capabilities.canRun)
        XCTAssertEqual(entries.map(\.id), [
            "parakeet-unified-en-coreml",
            "parakeet-ultra-coreml",
            "fluid-speech-pro-coreml",
            "parakeet-redux-coreml",
            "speaker-diarization-coreml",
            AudioWorkspaceController.aceStepMusicAlias,
            AudioWorkspaceController.flashMusicAlias,
            AudioWorkspaceController.miniMaxMusicAlias,
        ])
        XCTAssertEqual(AudioDiscoverCatalog.grouped(entries).map(\.group), [.liveText, .finalTranscript, .speakers, .music])
        XCTAssertEqual(AudioDiscoverCatalog.grouped(entries).map { $0.entries.map(\.id) }, [
            ["parakeet-unified-en-coreml"],
            ["parakeet-ultra-coreml", "fluid-speech-pro-coreml", "parakeet-redux-coreml"],
            ["speaker-diarization-coreml"],
            AudioWorkspaceController.curatedMusicAliases,
        ])
        XCTAssertEqual(entries.first?.installedEntry.group, .available)
        XCTAssertEqual(entries.first?.installedEntry.profile?.identity.alias, "parakeet-unified-en-coreml")
    }

    func testMusicSearchFindsTheCuratedRecommendations() {
        let found = { (query: String) in
            AudioDiscoverCatalog.entries(profiles: self.profiles, searchText: query, canRun: \.capabilities.canRun).map(\.id)
        }
        XCTAssertEqual(found("Music"), AudioWorkspaceController.curatedMusicAliases)
        XCTAssertEqual(found("MiniMax"), [AudioWorkspaceController.miniMaxMusicAlias])
        XCTAssertEqual(found("ace-step"), [AudioWorkspaceController.aceStepMusicAlias])
    }

    func testMusicRequiresTheMusicTaskOperationAndRunnableProvider() {
        let alias = AudioWorkspaceController.defaultMusicProfileAlias
        let invalid = [
            profile(alias, operations: ["generate_music"]),
            profile(alias, task: .music, operations: ["transcribe"]),
            profile(alias, task: .music, operations: ["generate_music"], canRun: false),
        ]
        for candidate in invalid {
            XCTAssertTrue(AudioDiscoverCatalog.entries(profiles: [candidate], canRun: \.capabilities.canRun).isEmpty)
        }
    }

    func testSearchMatchesAliasesAndTaskNames() {
        XCTAssertEqual(
            AudioDiscoverCatalog.entries(profiles: profiles, searchText: "redux", canRun: \.capabilities.canRun).map(\.id),
            ["parakeet-redux-coreml"])
        XCTAssertEqual(
            AudioDiscoverCatalog.entries(profiles: profiles, searchText: "speakers", canRun: \.capabilities.canRun).map(\.id),
            ["speaker-diarization-coreml"])
    }

    func testSortBySizeChangesOrderWithoutChangingRecommendations() {
        let entries = AudioDiscoverCatalog.entries(profiles: profiles, sort: .size, canRun: \.capabilities.canRun)
        XCTAssertEqual(entries.map(\.id), [
            "parakeet-unified-en-coreml",
            "speaker-diarization-coreml",
            "parakeet-redux-coreml",
            "fluid-speech-pro-coreml",
            "parakeet-ultra-coreml",
            AudioWorkspaceController.aceStepMusicAlias,
            AudioWorkspaceController.flashMusicAlias,
            AudioWorkspaceController.miniMaxMusicAlias,
        ])
    }
}
