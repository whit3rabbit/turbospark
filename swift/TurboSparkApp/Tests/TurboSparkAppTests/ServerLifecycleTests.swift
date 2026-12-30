import TurboSpark
import XCTest

@testable import TurboSparkApp

/// F2 (state#28): a stop pressed while a start was still binding used to
/// vanish.
///
/// `AppModel.server` is published only after the awaited bind, so
/// `stopServer()` found nil and returned -- leaving a server LISTENING that
/// the UI showed as stopped, with no control left that could reach it.
///
/// **THIS NEEDS A REAL BIND AND GETS ONE.** `ts_server_start` takes a nullable
/// session (`crates/ffi/CLAUDE.md` Gotcha 14), so a server starts with no
/// model at all -- no install, no Metal, milliseconds. The ordering is
/// deterministic rather than racy: `startServer()` sets `serverBusy`
/// synchronously and then spawns a `Task`, whose body cannot run until the
/// synchronous caller yields, so a `stopServer()` on the next line always
/// arrives mid-flight.
@MainActor
final class ServerLifecycleTests: XCTestCase {
    /// A port the OS just handed out and released. Racy in principle, fine in
    /// a test, and far better than a hardcoded number that collides with
    /// whatever else the developer happens to be running.
    private func borrowFreePort() throws -> UInt16 {
        let probe = try TurboSparkServer.start(options: ServerOptions(port: 0))
        let port = try probe.info().port
        probe.stop()
        return port
    }

    private func waitUntil(_ condition: () -> Bool, timeout: TimeInterval = 5) async throws {
        let deadline = Date().addingTimeInterval(timeout)
        while !condition() && Date() < deadline {
            try await Task.sleep(nanoseconds: 20_000_000)
        }
    }

    // MARK: - state#72: a stop during an ATTACH must not orphan the session

    func testAnAttachDoesNotCompleteAgainstAServerThatIsGoneOrReplaced() throws {
        // `attachModelToServer` captures `server` as a local, awaits a model
        // open that runs for tens of seconds on a real install, and then
        // writes into `serverAttachedSessions`. `stopServer()` in between
        // clears both -- and every remover starts with `guard let server`, so
        // the resurrected entry is unreachable and the weights stay resident
        // for the life of the process.
        //
        // The call site itself needs a real install to reach (the guard sits
        // after `TurboSparkSession(modelPath:)`), so what is asserted here is
        // the decision it makes.
        let first = try TurboSparkServer.start(options: ServerOptions(port: 0))
        defer { first.stop() }

        XCTAssertFalse(
            AppModel.attachMayComplete(captured: first, current: nil),
            "The server was stopped while the model was loading: nothing may be attached to it.")
        XCTAssertTrue(
            AppModel.attachMayComplete(captured: first, current: first),
            "The ordinary case must still attach, or the guard is a blanket refusal.")

        let second = try TurboSparkServer.start(options: ServerOptions(port: 0))
        defer { second.stop() }
        XCTAssertFalse(
            AppModel.attachMayComplete(captured: first, current: second),
            "Stop-then-Start leaves a DIFFERENT server running, and a model opened for the first "
                + "one must not be served by it.")
    }

    func testAStopDuringAStartDoesNotLeaveAServerListening() async throws {
        let appModel = AppModel()
        let port = try borrowFreePort()
        appModel.serverPinnedPort = port

        appModel.startServer()
        XCTAssertTrue(appModel.serverBusy, "Precondition: the bind has not run yet.")
        appModel.stopServer()

        try await waitUntil { !appModel.serverBusy }
        XCTAssertNil(appModel.server, "The UI must show no server.")

        // **THE DISCRIMINATING ASSERTION.** "The UI shows nil" was already
        // true with the bug -- that IS the bug. What separates the two states
        // is whether the port is still held: binding it again succeeds only
        // if the aborted start really stopped what it started.
        let rebind = try TurboSparkServer.start(options: ServerOptions(port: port))
        defer { rebind.stop() }
        XCTAssertEqual(
            try rebind.info().port, port,
            "The port must be free. A server left listening here is unreachable by any control.")
    }

    func testAnOrdinaryStartAndStopStillWorks() async throws {
        // The guard above must not be a blanket refusal: a start nobody
        // cancelled has to publish its server as it always did.
        let appModel = AppModel()
        appModel.startServer()
        try await waitUntil { !appModel.serverBusy }

        XCTAssertNotNil(appModel.server, "A start nobody cancelled must publish its server.")
        XCTAssertNotNil(appModel.serverInfo)

        appModel.stopServer()
        XCTAssertNil(appModel.server)
    }

    func testStoppingWhenNothingIsRunningIsHarmless() {
        let appModel = AppModel()
        appModel.stopServer()
        XCTAssertNil(appModel.server)
        XCTAssertFalse(appModel.serverBusy)
    }

    // MARK: - model work off the main thread

    /// What a detached worker saw, read back on the main actor.
    private final class WorkerProbe: @unchecked Sendable {
        private let lock = NSLock()
        private var onMain: [Bool] = []
        private var sawCancel = false
        let gate = DispatchSemaphore(value: 0)
        func enter() { lock.withLock { onMain.append(pthread_main_np() != 0) } }
        func cancelled() { lock.withLock { sawCancel = true } }
        var threads: [Bool] { lock.withLock { onMain } }
        var wasCancelled: Bool { lock.withLock { sawCancel } }
    }

    func testAStopDuringAnAudioAttachWaitsForItOffTheMainThread() async throws {
        let appModel = AppModel()
        defer { appModel.stopCronScheduler() }
        let server = try TurboSparkServer.start(options: ServerOptions(port: 0))
        defer { server.stop() }
        appModel.server = server
        let probe = WorkerProbe()
        appModel.serverAudioAttach = { _, _, _ in
            probe.enter()
            probe.gate.wait()
            return "voice"
        }

        appModel.attachAudioModelToServer(path: "/tmp/voice")
        try await waitUntil { !probe.threads.isEmpty }
        XCTAssertEqual(probe.threads, [false], "Opening the model must not block the app.")
        XCTAssertTrue(appModel.serverAttachHoldsLock)
        appModel.stopServer()
        XCTAssertNotNil(appModel.server, "Stop would wait on the lock the attach holds.")

        probe.gate.signal()
        try await waitUntil { appModel.server == nil }
        XCTAssertNil(appModel.server, "The stop is applied once the attach returns.")
        XCTAssertFalse(appModel.serverBusy)
        XCTAssertFalse(appModel.serverStopAfterAttach)
    }

    private func speechServer(_ appModel: AppModel) throws -> (TurboSparkServer, URLRequest) {
        let server = try TurboSparkServer.start(options: ServerOptions(port: 0))
        try server.attachAudioSpeechModel(id: "voice")
        appModel.server = server
        appModel.serverSpeechAttachedModel = try JSONDecoder().decode(
            AudioInstalledRecord.self,
            from: Data(#"{"alias":"voice","path":"/tmp/voice","family":"qwen3_tts","status":"ready","installBytes":1}"#.utf8))
        let base = try XCTUnwrap(try server.info().baseURL)
        var request = URLRequest(url: base.appendingPathComponent("v1/audio/speech"))
        request.httpMethod = "POST"
        request.timeoutInterval = 20
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = Data(
            #"{"model":"voice","input":"Hello","voice":"default","response_format":"wav"}"#.utf8)
        return (server, request)
    }

    func testServedSpeechIsSynthesizedOffTheMainThread() async throws {
        let appModel = AppModel()
        defer { appModel.stopCronScheduler() }
        let (server, request) = try speechServer(appModel)
        defer { server.stop() }
        let probe = WorkerProbe()
        appModel.serverSpeechSynthesizer = { job, onTokens in
            probe.enter()
            XCTAssertEqual(job.text, "Hello")
            onTokens(0)
            return [Float](repeating: 0.1, count: 2_400)
        }

        let client = Task { try await URLSession.shared.data(for: request) }
        try await waitUntil {
            appModel.handleServerSpeechEvents(server)
            return !probe.threads.isEmpty
        }
        let (data, response) = try await client.value

        XCTAssertEqual(probe.threads, [false], "Synthesis froze the app while it ran.")
        XCTAssertEqual((response as? HTTPURLResponse)?.statusCode, 200)
        XCTAssertGreaterThan(data.count, 44)
        try await waitUntil { appModel.serverSpeechProgress == "Ready" }
        XCTAssertEqual(appModel.serverSpeechProgress, "Ready")
    }

    func testDetachingCancelsTheSpeechWorker() async throws {
        let appModel = AppModel()
        defer { appModel.stopCronScheduler() }
        let (server, request) = try speechServer(appModel)
        defer { server.stop() }
        let probe = WorkerProbe()
        appModel.serverSpeechSynthesizer = { _, _ in
            probe.enter()
            for _ in 0..<500 where !Task.isCancelled { usleep(10_000) }
            if Task.isCancelled { probe.cancelled() }
            try Task.checkCancellation()
            return [0.1]
        }
        let client = Task { try? await URLSession.shared.data(for: request) }
        try await waitUntil {
            appModel.handleServerSpeechEvents(server)
            return !probe.threads.isEmpty
        }

        appModel.detachAudioSpeechModelFromServer()

        try await waitUntil { probe.wasCancelled }
        XCTAssertTrue(probe.wasCancelled)
        _ = await client.value
    }
}
