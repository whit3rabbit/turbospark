import Foundation
import LocalAuthentication
@testable import TurboSparkApp
import XCTest

private final class FakeProfileVaultKeychain: ProfileVaultKeychainProtocol, @unchecked Sendable {
    enum Failure: Error { case unavailable }

    var available = true
    var stored: [String: Data] = [:]

    func save(masterKey: Data, profileID: String) throws {
        guard available else { throw Failure.unavailable }
        stored[profileID] = masterKey
    }

    func load(profileID: String, context _: LAContext) throws -> Data {
        guard available, let key = stored[profileID] else { throw Failure.unavailable }
        return key
    }

    func delete(profileID: String) { stored.removeValue(forKey: profileID) }
    func canUseSystemAuthentication() -> Bool { available }
}

final class ProfileVaultTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ProfileVaultTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    func testMemoryLedgerRowsProjectionAndRollbackShareOneTransaction() throws {
        let vault = makeStore(id: "memory-ledger")
        _ = try vault.prepareForLaunch()
        let repository = ProfileRepository(store: vault)
        var state = MemoryLedgerState()
        let source = "I prefer short answers."
        let evidence = MemoryEvidence(chatID: UUID(), messageID: UUID(),
                                      quote: source, source: source)
        let claim = MemoryClaim(scope: "profile", kind: "preference", text: "Prefers short answers",
                                status: .active, evidence: [evidence])
        state.claims = [claim]
        let original = try JSONEncoder().encode(state)
        let projectionKey = "memory:file:profile/MEMORY.md"
        let projection = Data("approved claim".utf8)
        try repository.saveMemoryLedger(original, projections: [projectionKey: projection])
        XCTAssertEqual(try repository.loadMemoryLedger(), original)
        XCTAssertEqual(try repository.rawRecord(key: projectionKey), projection)
        XCTAssertEqual(try repository.memoryClaimSearchIDs(query: "short", limit: 5), [claim.id])

        var duplicate = evidence
        duplicate.chatID = UUID()
        state.claims[0].evidence.append(duplicate)
        let invalid = try JSONEncoder().encode(state)
        XCTAssertThrowsError(try repository.saveMemoryLedger(
            invalid, projections: [projectionKey: Data("half written".utf8)]))
        XCTAssertEqual(try repository.loadMemoryLedger(), original)
        XCTAssertEqual(try repository.rawRecord(key: projectionKey), projection)
        XCTAssertEqual(try repository.memoryClaimSearchIDs(query: "short", limit: 5), [claim.id])

        try repository.saveMemoryEmbeddings([MemoryClaimEmbedding(
            claimID: claim.id, model: "test-model", sourceHash: MemoryLedgerStore.hash(claim.text),
            vector: [0.5, 0.5])])
        XCTAssertEqual(try repository.loadMemoryEmbeddings(model: "test-model").count, 1)
        try repository.saveMemoryEmbeddings([MemoryClaimEmbedding(
            claimID: claim.id, model: "other-model", sourceHash: MemoryLedgerStore.hash(claim.text),
            vector: [0.3, 0.7])])
        XCTAssertEqual(try repository.loadMemoryEmbeddings(model: "test-model").count, 1)
        XCTAssertEqual(try repository.loadMemoryEmbeddings(model: "other-model").count, 1)
        state.claims[0].evidence = []
        state.claims[0].text = ""
        state.claims[0].status = .retracted
        try repository.saveMemoryLedger(try JSONEncoder().encode(state), projections: [:])
        XCTAssertTrue(try repository.memoryClaimSearchIDs(query: "short", limit: 5).isEmpty)
        XCTAssertTrue(try repository.loadMemoryEmbeddings(model: "test-model").isEmpty)
        XCTAssertTrue(try repository.loadMemoryEmbeddings(model: "other-model").isEmpty)
        XCTAssertNil(try repository.rawRecord(key: projectionKey))
        try repository.saveMemoryEmbeddings([MemoryClaimEmbedding(
            claimID: claim.id, model: "test-model", sourceHash: MemoryLedgerStore.hash(claim.text),
            vector: [0.5, 0.5])])
        XCTAssertTrue(try repository.loadMemoryEmbeddings(model: "test-model").isEmpty)
    }

    func testPBKDF2KnownVectorAndCanonicalUnicode() throws {
        let derived = try ProfileVaultCrypto.derivePassphraseKey(
            passphrase: "passwordpassword", salt: Data("salt".utf8), rounds: 1)
        XCTAssertEqual(
            hex(derived),
            "67e5786e265622603e1815e56744e237d7dd6a44d14a9a9c4d0f23b3f7174411")

        let composed = try ProfileVaultCrypto.derivePassphraseKey(
            passphrase: "ééééééééééééééé", salt: Data("salt".utf8), rounds: 2)
        let decomposed = try ProfileVaultCrypto.derivePassphraseKey(
            passphrase: String(repeating: "e\u{301}", count: 15),
            salt: Data("salt".utf8), rounds: 2)
        XCTAssertEqual(composed, decomposed)
    }

    func testProtectionRejectsWrongPasswordAndWrapperTampering() throws {
        let store = makeStore(id: "protected")
        _ = try store.prepareForLaunch()
        try ProfileRepository(store: store).save("private", key: "value")
        try store.protect(passphrase: "correct horse battery", enableQuickUnlock: false)
        store.lockVault()
        XCTAssertThrowsError(try store.unlock(passphrase: "incorrect passphrase"))
        XCTAssertEqual(
            try ProfileRepository(store: storeAfterUnlock(store, "correct horse battery"))
                .load(String.self, key: "value"),
            "private")

        store.lockVault()
        let manifestURL = root.appendingPathComponent("protected/security.json")
        var manifest = try JSONDecoder().decode(
            ProfileSecurityManifest.self, from: Data(contentsOf: manifestURL))
        manifest.wrappedMasterKey![manifest.wrappedMasterKey!.startIndex] ^= 0x01
        try JSONEncoder().encode(manifest).write(to: manifestURL, options: .atomic)
        store.resetForTests()
        XCTAssertThrowsError(try store.unlock(passphrase: "correct horse battery"))
    }

    func testQuickUnlockUsesInjectedKeychainAndPassphraseRemainsFallback() throws {
        let keychain = FakeProfileVaultKeychain()
        let vault = root.appendingPathComponent("quick", isDirectory: true)
        let store = ProfileVaultStore(
            rootProvider: { vault },
            profileIDProvider: { "quick" },
            keychain: keychain,
            migrateLegacyData: false)
        _ = try store.prepareForLaunch()
        try ProfileRepository(store: store).save("private", key: "value")
        try store.protect(passphrase: "correct horse battery", enableQuickUnlock: true)
        XCTAssertTrue(store.manifest?.quickUnlockEnabled == true)

        store.lockVault()
        _ = try store.unlockWithSystemAuthentication(context: LAContext())
        XCTAssertEqual(
            try ProfileRepository(store: store).load(String.self, key: "value"),
            "private")

        store.lockVault()
        keychain.available = false
        XCTAssertThrowsError(try store.unlockWithSystemAuthentication(context: LAContext()))
        _ = try store.unlock(passphrase: "correct horse battery")
        XCTAssertEqual(
            try ProfileRepository(store: store).load(String.self, key: "value"),
            "private")
    }

    func testSQLCipherAndManagedAssetsHidePlaintextAndDetectTampering() throws {
        let store = makeStore(id: "asset")
        let session = try XCTUnwrap(try store.prepareForLaunch())
        let secret = "recognizable-chat-secret-41d7"
        let chat = AppChat(
            title: "Private",
            messages: [AppChatMessage(role: .user, content: secret)])
        try ProfileRepository(store: store).saveChatArchive(
            AppChatArchive(selectedChatID: chat.id, chats: [chat]))
        let bytes = Data(repeating: 0x5a, count: 1_048_576 + 73)
        let assets = ManagedAssetStore(vault: store)
        let descriptor = try assets.store(
            data: bytes, fileName: "picture.png", mimeType: "image/png")
        var opened = Data()
        try assets.streamDecrypted(reference: descriptor.storedReference) { opened.append($0) }
        XCTAssertEqual(opened, bytes)
        enum ConsumerFailure: Error { case stopped }
        XCTAssertThrowsError(try assets.streamDecrypted(reference: descriptor.storedReference) { _ in
            throw ConsumerFailure.stopped
        }) { error in
            XCTAssertTrue(error is ConsumerFailure)
        }
        try session.database.checkpoint()
        store.lockVault()

        for suffix in ["", "-wal", "-shm"] {
            let url = root.appendingPathComponent("asset/profile.sqlite3\(suffix)")
            if let data = try? Data(contentsOf: url) {
                XCTAssertNil(data.range(of: Data(secret.utf8)))
            }
        }
        let wrongKey = Data(repeating: 0x22, count: 32)
        XCTAssertThrowsError(try ProfileDatabase(
            url: root.appendingPathComponent("asset/profile.sqlite3"), key: wrongKey))

        _ = try store.prepareForLaunch()
        let assetURL = root.appendingPathComponent(
            "asset/assets/\(descriptor.id.prefix(2))/\(descriptor.id).tsasset")
        var encrypted = try Data(contentsOf: assetURL)
        encrypted[encrypted.index(before: encrypted.endIndex)] ^= 0x01
        try encrypted.write(to: assetURL, options: .atomic)
        XCTAssertThrowsError(try assets.streamDecrypted(
            reference: descriptor.storedReference) { _ in })
    }

    func testProjectsAndToolObservationsUseNormalizedEncryptedStorage() throws {
        let store = makeStore(id: "records")
        let session = try XCTUnwrap(try store.prepareForLaunch())
        let repository = ProfileRepository(store: store)
        let project = AppProject(name: "Secret Project")
        let archive = AppProjectArchive(selectedProjectID: project.id, projects: [project])
        try repository.saveProjectArchive(archive)
        let loaded = try XCTUnwrap(repository.loadProjectArchive())
        XCTAssertEqual(loaded.selectedProjectID, project.id)
        XCTAssertEqual(loaded.projects, [project])

        let observations = ToolObservationStore(rootURL: nil, repository: repository)
        let chatID = UUID()
        let secret = Data("private tool output".utf8)
        let reference = try observations.archive(secret, chatID: chatID)
        XCTAssertEqual(try observations.load(reference, chatID: chatID), secret)
        observations.delete(chatID: chatID)
        XCTAssertThrowsError(try observations.load(reference, chatID: chatID))

        try session.database.checkpoint()
        for suffix in ["", "-wal", "-shm"] {
            let url = root.appendingPathComponent("records/profile.sqlite3\(suffix)")
            if let bytes = try? Data(contentsOf: url) {
                XCTAssertNil(bytes.range(of: Data("Secret Project".utf8)))
                XCTAssertNil(bytes.range(of: secret))
            }
        }
    }

    func testEncryptedBackupRoundTripWrongPasswordAndTampering() async throws {
        let source = makeStore(id: "source")
        _ = try source.prepareForLaunch()
        let assetStore = ManagedAssetStore(vault: source)
        let asset = try assetStore.store(
            data: Data("image bytes".utf8), fileName: "generated.png", mimeType: "image/png")
        let chat = AppChat(
            title: "Backup secret",
            messages: [AppChatMessage(
                role: .assistant, content: "restored text", imagePaths: [asset.storedReference])])
        try ProfileRepository(store: source).saveChatArchive(
            AppChatArchive(selectedChatID: chat.id, chats: [chat]))
        var memory = MemoryLedgerState()
        let remembered = MemoryClaim(scope: "profile", kind: "preference",
                                     text: "Keep answers concise", status: .active)
        memory.claims = [remembered]
        try ProfileRepository(store: source).saveMemoryLedger(
            JSONEncoder().encode(memory), projections: [
                "memory:file:profile/MEMORY.md": Data("Keep answers concise".utf8),
            ])
        let archive = root.appendingPathComponent("profile.turbospark-profile")
        let password = "portable backup password"
        _ = try EncryptedProfileBackup.export(
            profile: UserProfile(id: "source", name: "Secret Name"),
            destination: archive,
            passphrase: password,
            appVersion: "tests",
            store: source)
        XCTAssertNil(try Data(contentsOf: archive).range(of: Data("restored text".utf8)))

        let wrongOutput = root.appendingPathComponent("wrong.zip")
        XCTAssertThrowsError(try ProfileEncryptedChunkWriter.decrypt(
            archive: archive,
            passphrase: "wrong backup password",
            destination: wrongOutput))

        let inspectionZIP = root.appendingPathComponent("inspection.zip")
        _ = try ProfileEncryptedChunkWriter.decrypt(
            archive: archive, passphrase: password, destination: inspectionZIP)
        let inspection = try await ProcessExecutor.run(
            executableURL: ProfileBackupImport.zipinfoURL,
            arguments: ["-1", inspectionZIP.path], timeoutSeconds: 30)
        let inspectionEntries = try ProfileBackupImport.entries(from: inspection)
        XCTAssertTrue(inspectionEntries.contains(
            "vault/assets/\(asset.id.prefix(2))/\(asset.id).tsasset"),
            "entries: \(inspectionEntries)")

        let destination = root.appendingPathComponent("restored", isDirectory: true)
        _ = try await EncryptedProfileBackup.restore(
            archive: archive,
            destination: destination,
            newProfileID: "restored",
            displayName: "Restored Name",
            passphrase: password)
        let restored = ProfileVaultStore(
            rootProvider: { destination.appendingPathComponent("private-vault") },
            profileIDProvider: { "restored" },
            migrateLegacyData: false)
        XCTAssertNil(try restored.prepareForLaunch())
        _ = try restored.unlock(passphrase: password)
        let restoredArchive = try XCTUnwrap(
            try ProfileRepository(store: restored).loadChatArchive())
        XCTAssertEqual(restoredArchive.chats.first?.messages.first?.content, "restored text")
        let restoredRepository = ProfileRepository(store: restored)
        let restoredMemory = try XCTUnwrap(restoredRepository.loadMemoryLedger())
        XCTAssertEqual(try JSONDecoder().decode(MemoryLedgerState.self, from: restoredMemory).claims.first?.id,
                       remembered.id)
        XCTAssertEqual(try restoredRepository.rawRecord(key: "memory:file:profile/MEMORY.md"),
                       Data("Keep answers concise".utf8))
        let restoredAssetURL = destination.appendingPathComponent(
            "private-vault/assets/\(asset.id.prefix(2))/\(asset.id).tsasset")
        XCTAssertTrue(
            FileManager.default.fileExists(atPath: restoredAssetURL.path),
            "restored asset missing at \(restoredAssetURL.path)")
        var restoredAsset = Data()
        try ManagedAssetStore(vault: restored).streamDecrypted(
            reference: asset.storedReference) { restoredAsset.append($0) }
        XCTAssertEqual(restoredAsset, Data("image bytes".utf8))

        var tampered = try Data(contentsOf: archive)
        tampered[tampered.index(before: tampered.endIndex)] ^= 0x01
        let tamperedURL = root.appendingPathComponent("tampered.turbospark-profile")
        try tampered.write(to: tamperedURL)
        XCTAssertThrowsError(try ProfileEncryptedChunkWriter.decrypt(
            archive: tamperedURL,
            passphrase: password,
            destination: root.appendingPathComponent("tampered.zip")))
    }

    func testOpenExportUsesStrictCategoriesAndStreamsOriginalAssets() async throws {
        let store = makeStore(id: "open")
        _ = try store.prepareForLaunch()
        let assetStore = ManagedAssetStore(vault: store)
        let asset = try assetStore.store(
            data: Data("portable-image".utf8), fileName: "image.png", mimeType: "image/png")
        let chat = AppChat(
            title: "Portable",
            messages: [AppChatMessage(
                role: .assistant, content: "plain transcript", imagePaths: [asset.storedReference])],
            artifacts: [AppArtifact(
                chatID: UUID(), path: asset.storedReference, title: "Image",
                origin: .imageGeneration)])
        let snapshot = ProfileExportSnapshot(
            profile: UserProfile(id: "open", name: "Open"),
            exportedAt: Date(timeIntervalSince1970: 1_700_000_000),
            appVersion: "tests",
            modelAlias: "model",
            chats: [chat],
            projects: .empty(),
            settingsFiles: [
                "settings.json": Data("{\"private\":true}".utf8),
                "appearance.json": Data("{\"theme\":\"dark\"}".utf8),
                "global_mcp_servers.json": Data("{\"env\":{\"GITHUB_TOKEN\":\"x\"}}".utf8),
            ],
            chatFiles: [],
            memoryFiles: [])
        let zipURL = root.appendingPathComponent("open.zip")
        try OpenProfileExport.export(
            snapshot: snapshot,
            included: ["chats", "generated-images"],
            destination: zipURL,
            assets: assetStore)
        let listing = try await ProcessExecutor.run(
            executableURL: ProfileBackupImport.zipinfoURL,
            arguments: ["-1", zipURL.path], timeoutSeconds: 30)
        let entries = try ProfileBackupImport.entries(from: listing)
        XCTAssertTrue(entries.contains(where: { $0.hasSuffix("/messages.jsonl") }))
        XCTAssertTrue(entries.contains(where: { $0.hasPrefix("assets/generated-images/") }))
        XCTAssertFalse(entries.contains("settings/settings.json"))
        XCTAssertFalse(entries.contains("projects/projects.json"))

        let settingsURL = root.appendingPathComponent("settings.zip")
        try OpenProfileExport.export(
            snapshot: snapshot, included: ["settings"], destination: settingsURL,
            assets: assetStore)
        let settingsListing = try await ProcessExecutor.run(
            executableURL: ProfileBackupImport.zipinfoURL,
            arguments: ["-1", settingsURL.path], timeoutSeconds: 30)
        let settingsEntries = Set(try ProfileBackupImport.entries(from: settingsListing))
        XCTAssertTrue(settingsEntries.contains("settings/settings.json"))
        XCTAssertTrue(settingsEntries.contains("settings/appearance.json"))
        // MCP server env/headers hold tokens; the open export must not carry them.
        XCTAssertFalse(settingsEntries.contains("settings/global_mcp_servers.json"))

        let emptyURL = root.appendingPathComponent("empty.zip")
        try OpenProfileExport.export(
            snapshot: snapshot, included: [], destination: emptyURL, assets: assetStore)
        let emptyListing = try await ProcessExecutor.run(
            executableURL: ProfileBackupImport.zipinfoURL,
            arguments: ["-1", emptyURL.path], timeoutSeconds: 30)
        XCTAssertEqual(
            Set(try ProfileBackupImport.entries(from: emptyListing)),
            Set(["manifest.json", "checksums.sha256"]))
    }

    func testToolMediaAssetRoundTripsWithChatAndReconcilesReferences() throws {
        let store = makeStore(id: "tool-media")
        let session = try XCTUnwrap(try store.prepareForLaunch())
        let assets = ManagedAssetStore(vault: store)
        let bytes = try AppToolMediaPNGFixture.make(width: 160, height: 90, noisy: false)
        let outcome = AppToolMediaPolicy.storeScreenshot(
            pngData: bytes,
            capability: .imageBearingToolResults(),
            assetStore: assets)
        XCTAssertEqual(outcome.disposition, .kept)
        let reference = try XCTUnwrap(outcome.reference)
        let descriptor = try XCTUnwrap(assets.descriptor(for: reference.assetReference))
        let duplicate = try assets.store(
            data: bytes,
            fileName: "browser-screenshot.png",
            mimeType: "image/png")
        XCTAssertEqual(duplicate.id, descriptor.id)
        let result = AppToolResult(
            callID: UUID(),
            output: "Captured browser screenshot \(reference.pixelWidth)x\(reference.pixelHeight).",
            mediaReferences: [reference],
            mediaDisposition: .kept)
        let chat = AppChat(
            title: "Media result",
            messages: [AppChatMessage(role: .assistant, content: "", toolResults: [result])])
        let repository = ProfileRepository(store: store)
        try repository.saveChatArchive(AppChatArchive(selectedChatID: chat.id, chats: [chat]))

        let loaded = try XCTUnwrap(repository.loadChatArchive())
        let loadedResult = try XCTUnwrap(loaded.chats[0].messages[0].toolResults.first)
        XCTAssertEqual(loadedResult.mediaReferences, [reference])
        XCTAssertEqual(loadedResult.mediaDisposition, .kept)
        XCTAssertEqual(
            try assets.descriptor(for: reference.assetReference)?.byteCount,
            Int64(bytes.count))
        let metadata = try XCTUnwrap(
            session.database.allAssetMetadata().first(where: { $0.id == descriptor.id }))
        XCTAssertEqual(metadata.referenceCount, 1)
    }

    func testRefusedScreenshotCreatesNoManagedAssetOrReference() throws {
        let store = makeStore(id: "refused-tool-media")
        let session = try XCTUnwrap(try store.prepareForLaunch())
        let assets = ManagedAssetStore(vault: store)
        let before = try session.database.allAssetMetadata()

        let outcome = AppToolMediaPolicy.storeScreenshot(
            pngData: Data("invalid image".utf8),
            capability: .imageBearingToolResults(),
            assetStore: assets)

        XCTAssertNil(outcome.reference)
        XCTAssertEqual(outcome.disposition, .refused)
        XCTAssertEqual(try session.database.allAssetMetadata(), before)
    }

    func testLegacyMigrationImportsNestedTreesBeforeDeletingThem() throws {
        let manager = FileManager.default
        let profileDir = ProfileMemoryStore.shared.directory
        let memoryBase = MemoryStore.defaultBase()
        defer {
            try? manager.removeItem(at: profileDir)
            try? manager.removeItem(at: memoryBase)
        }
        // Nested layouts exactly as the legacy plaintext stores wrote them.
        let projectMemory = memoryBase
            .appendingPathComponent("projects/proj-key/memory", isDirectory: true)
        try manager.createDirectory(at: projectMemory, withIntermediateDirectories: true)
        try Data("project note".utf8).write(to: projectMemory.appendingPathComponent("topic.md"))
        try manager.createDirectory(at: profileDir, withIntermediateDirectories: true)
        try Data("profile memory".utf8).write(to: profileDir.appendingPathComponent("MEMORY.md"))
        let chat = UUID().uuidString
        let observationDir = root.appendingPathComponent("tool-observations/\(chat)", isDirectory: true)
        try manager.createDirectory(at: observationDir, withIntermediateDirectories: true)
        try Data("obs bytes".utf8).write(to: observationDir.appendingPathComponent("o1.bin"))
        // A hidden file is not imported, so the tree holding it must survive.
        try Data("keep".utf8).write(to: observationDir.appendingPathComponent(".keep"))

        let vault = root.appendingPathComponent("legacy", isDirectory: true)
        let store = ProfileVaultStore(
            rootProvider: { vault }, profileIDProvider: { "legacy" }, migrateLegacyData: true)
        _ = try store.prepareForLaunch()
        let repository = ProfileRepository(store: store)

        XCTAssertEqual(
            try repository.rawRecord(key: "memory:file:projects/proj-key/memory/topic.md"),
            Data("project note".utf8))
        XCTAssertEqual(
            try repository.rawRecord(key: "memory:file:profile/MEMORY.md"), Data("profile memory".utf8))
        XCTAssertEqual(
            try repository.rawRecord(key: ToolObservationStore.recordKey(
                relativePath: "\(chat)/o1.bin")),
            Data("obs bytes".utf8))
        // Fully imported memory roots are removed; the observation tree with an
        // unimported hidden file keeps that file but loses the imported one.
        XCTAssertFalse(manager.fileExists(atPath: profileDir.path))
        XCTAssertFalse(manager.fileExists(atPath: observationDir.appendingPathComponent("o1.bin").path))
        XCTAssertTrue(manager.fileExists(atPath: observationDir.appendingPathComponent(".keep").path))
    }

    func testExactBackupIgnoresOrphanAssetsAndRestoresIntoFreshStorageRoot() async throws {
        let source = makeStore(id: "orphan-source")
        _ = try source.prepareForLaunch()
        let assetStore = ManagedAssetStore(vault: source)
        let asset = try assetStore.store(
            data: Data("kept bytes".utf8), fileName: "kept.bin", mimeType: nil)
        // A ciphertext with no database row (failed retain, crash before GC)
        // plus a stray in-flight temp file: neither belongs in the backup.
        let orphanID = String(repeating: "ab", count: 32)
        let orphanDirectory = source.assetsURL.appendingPathComponent("ab", isDirectory: true)
        try FileManager.default.createDirectory(at: orphanDirectory, withIntermediateDirectories: true)
        try Data("junk".utf8).write(to: orphanDirectory.appendingPathComponent("\(orphanID).tsasset"))
        try Data("junk".utf8).write(to: orphanDirectory.appendingPathComponent(".\(orphanID).x.tmp"))

        let archive = root.appendingPathComponent("orphan.turbospark-profile")
        let password = "orphan backup password"
        _ = try EncryptedProfileBackup.export(
            profile: UserProfile(id: "orphan-source", name: "Orphan"),
            destination: archive, passphrase: password, appVersion: "tests", store: source)

        // profiles/ does not exist under this fresh storage root.
        let freshRoot = root.appendingPathComponent("fresh-root", isDirectory: true)
        let destination = freshRoot
            .appendingPathComponent("profiles", isDirectory: true)
            .appendingPathComponent("restored-id", isDirectory: true)
        XCTAssertFalse(FileManager.default.fileExists(atPath: freshRoot.path))
        _ = try await EncryptedProfileBackup.restore(
            archive: archive, destination: destination, newProfileID: "restored-id",
            displayName: "Restored", passphrase: password)

        let installed = destination.appendingPathComponent("private-vault/assets", isDirectory: true)
        XCTAssertTrue(FileManager.default.fileExists(atPath: installed
            .appendingPathComponent("\(asset.id.prefix(2))/\(asset.id).tsasset").path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: installed
            .appendingPathComponent("ab/\(orphanID).tsasset").path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: installed
            .appendingPathComponent("ab/.\(orphanID).x.tmp").path))
    }

    func testSymlinkedSourceStoresAndRoundTrips() throws {
        let store = makeStore(id: "symlink-asset")
        _ = try store.prepareForLaunch()
        let assets = ManagedAssetStore(vault: store)
        let payload = Data((0..<5000).map { UInt8($0 % 251) })
        let target = root.appendingPathComponent("target.bin")
        try payload.write(to: target)
        let link = root.appendingPathComponent("link.bin")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: target)

        let descriptor = try assets.store(fileURL: link)
        // lstat of a symlink reports the link's own tiny length, not the target's.
        XCTAssertEqual(descriptor.byteCount, Int64(payload.count))
        XCTAssertEqual(descriptor.fileName, "link.bin")
        var out = Data()
        try assets.streamDecrypted(reference: descriptor.storedReference) { out.append($0) }
        XCTAssertEqual(out, payload)
        // Same content through the real path dedups onto the same asset.
        XCTAssertEqual(try assets.store(fileURL: target).id, descriptor.id)
    }

    func testTranscoderCacheUsesPrivateDecryptedDirectory() throws {
        let profileID = "image-cache-\(UUID().uuidString)"
        let vault = makeStore(id: profileID)
        _ = try vault.prepareForLaunch()
        let assets = ManagedAssetStore(vault: vault)
        defer {
            try? FileManager.default.removeItem(
                at: ManagedAssetStore.decryptedCachePath(profileID: profileID))
        }

        let cache = try XCTUnwrap(assets.imageTranscoderCacheDirectory())
        let cacheMode = try XCTUnwrap(
            FileManager.default.attributesOfItem(atPath: cache.path)[.posixPermissions] as? NSNumber)
        let parentMode = try XCTUnwrap(
            FileManager.default.attributesOfItem(atPath: cache.deletingLastPathComponent().path)[
                .posixPermissions] as? NSNumber)

        XCTAssertEqual(cache, ManagedAssetStore.imageTranscoderCachePath(profileID: profileID))
        XCTAssertEqual(cacheMode.intValue & 0o777, 0o700)
        XCTAssertEqual(parentMode.intValue & 0o777, 0o700)
    }

    func testManagedAssetReleaseRemovesItsTranscodedDerivative() throws {
        let profileID = "image-release-\(UUID().uuidString)"
        let vault = makeStore(id: profileID)
        _ = try vault.prepareForLaunch()
        let assets = ManagedAssetStore(vault: vault)
        let descriptor = try assets.store(data: Data("source image".utf8), fileName: "source.tiff")
        let cache = ManagedAssetStore.imageTranscoderCachePath(profileID: profileID)
        defer {
            try? FileManager.default.removeItem(
                at: ManagedAssetStore.decryptedCachePath(profileID: profileID))
        }
        try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
        let derivative = cache.appendingPathComponent("\(descriptor.id).png")
        try Data("decoded pixels".utf8).write(to: derivative)

        try assets.release(reference: descriptor.storedReference)

        XCTAssertFalse(FileManager.default.fileExists(atPath: derivative.path))
    }

    func testDecryptedCachePurgeRemovesTranscodedDerivatives() throws {
        let profileID = "image-purge-\(UUID().uuidString)"
        let vault = makeStore(id: profileID)
        _ = try vault.prepareForLaunch()
        let assets = ManagedAssetStore(vault: vault)
        let cache = ManagedAssetStore.imageTranscoderCachePath(profileID: profileID)
        defer {
            try? FileManager.default.removeItem(
                at: ManagedAssetStore.decryptedCachePath(profileID: profileID))
        }
        try FileManager.default.createDirectory(at: cache, withIntermediateDirectories: true)
        let derivative = cache.appendingPathComponent("fixture.png")
        try Data("decoded pixels".utf8).write(to: derivative)

        assets.purgeDecryptedCache()

        XCTAssertFalse(FileManager.default.fileExists(atPath: derivative.path))
    }

    private func makeStore(id: String) -> ProfileVaultStore {
        let vault = root.appendingPathComponent(id, isDirectory: true)
        return ProfileVaultStore(
            rootProvider: { vault },
            profileIDProvider: { id },
            migrateLegacyData: false)
    }

    private func storeAfterUnlock(
        _ store: ProfileVaultStore,
        _ passphrase: String
    ) throws -> ProfileVaultStore {
        _ = try store.unlock(passphrase: passphrase)
        return store
    }

    private func hex(_ data: Data) -> String {
        data.map { String(format: "%02x", $0) }.joined()
    }

    /// Ages every asset past the 60 s window that protects fresh writes.
    private func ageAssets(_ session: ProfileVaultSession) throws {
        try session.database.execute("UPDATE assets SET created_at = created_at - 3600")
    }

    func testNoImageIsCollectedWhileAChatCannotBeRead() throws {
        let store = makeStore(id: "undecodable-assets")
        let session = try XCTUnwrap(try store.prepareForLaunch())
        let repository = ProfileRepository(store: store)
        let asset = try ManagedAssetStore(vault: store).store(
            data: Data("image".utf8), fileName: "image.png", mimeType: "image/png")
        let keep = AppChat(title: "keep", messages: [])
        let other = AppChat(
            title: "other",
            messages: [AppChatMessage(role: .assistant, content: "", imagePaths: [asset.storedReference])])
        try repository.saveChatArchive(AppChatArchive(selectedChatID: keep.id, chats: [keep, other]))
        try ageAssets(session)
        try session.database.execute(
            "UPDATE chats SET payload = X'6E6F74206A736F6E' WHERE id = '\(other.id.uuidString)'")

        let loaded = try XCTUnwrap(repository.loadChatArchive())
        XCTAssertEqual(loaded.chats.map(\.id), [keep.id], "Precondition: the other chat does not decode.")
        try repository.saveChatArchive(loaded)

        XCTAssertEqual(try session.database.allAssetMetadata().map(\.id), [asset.id])
    }

    func testAnImageOnlyAQueuedPromptUsesOutlivesASaveAndAnAudioDelete() throws {
        let store = makeStore(id: "retained-assets")
        let session = try XCTUnwrap(try store.prepareForLaunch())
        let repository = ProfileRepository(store: store)
        let asset = try ManagedAssetStore(vault: store).store(
            data: Data("queued".utf8), fileName: "queued.png", mimeType: "image/png")
        try ageAssets(session)
        let chat = AppChat(title: "chat", messages: [])
        var archive = AppChatArchive(selectedChatID: chat.id, chats: [chat])
        archive.retainedAssetIDs = [asset.id]

        try repository.saveChatArchive(archive)
        XCTAssertEqual(try session.database.allAssetMetadata().map(\.id), [asset.id])
        try repository.collectUnusedAudioAssets()
        XCTAssertEqual(try session.database.allAssetMetadata().map(\.id), [asset.id])

        archive.retainedAssetIDs = []
        try repository.saveChatArchive(archive)
        XCTAssertTrue(try session.database.allAssetMetadata().isEmpty, "Unused images are still collected.")
    }

    func testAFailedOpenExportKeepsTheExportItWouldReplace() throws {
        let store = makeStore(id: "failed-export")
        _ = try store.prepareForLaunch()
        let assets = ManagedAssetStore(vault: store)
        let asset = try assets.store(
            data: Data("image".utf8), fileName: "image.png", mimeType: "image/png")
        try FileManager.default.removeItem(
            at: root.appendingPathComponent("failed-export/assets/\(asset.id.prefix(2))/\(asset.id).tsasset"))
        let snapshot = ProfileExportSnapshot(
            profile: UserProfile(id: "open", name: "Open"),
            exportedAt: Date(timeIntervalSince1970: 1_700_000_000),
            appVersion: "tests",
            modelAlias: "model",
            chats: [AppChat(
                title: "chat",
                messages: [AppChatMessage(
                    role: .assistant, content: "", imagePaths: [asset.storedReference])],
                artifacts: [AppArtifact(
                    chatID: UUID(), path: asset.storedReference, title: "Image",
                    origin: .imageGeneration)])],
            projects: .empty(),
            settingsFiles: [:],
            chatFiles: [],
            memoryFiles: [])
        let folder = root.appendingPathComponent("exports", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let destination = folder.appendingPathComponent("backup.zip")
        let previous = Data("the previous good export".utf8)
        try previous.write(to: destination)

        XCTAssertThrowsError(try OpenProfileExport.export(
            snapshot: snapshot, included: ["chats", "generated-images"], destination: destination,
            assets: assets))
        XCTAssertEqual(try Data(contentsOf: destination), previous)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: folder.path), ["backup.zip"])

        try OpenProfileExport.export(
            snapshot: snapshot, included: [], destination: destination, assets: assets)
        XCTAssertNotEqual(try Data(contentsOf: destination), previous)
        let mode = try FileManager.default.attributesOfItem(atPath: destination.path)[.posixPermissions]
        XCTAssertEqual(mode as? Int, 0o600, "A replaced file must not keep its old mode.")
    }
}
