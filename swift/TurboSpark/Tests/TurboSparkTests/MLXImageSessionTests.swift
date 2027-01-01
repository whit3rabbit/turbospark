import Foundation
import XCTest

@testable import TurboSpark

/// The helper is a shell script here, so these cover the process handling and
/// not MLX. The last test runs the real one.
final class MLXImageSessionTests: XCTestCase {
    private var folder: URL!

    override func setUpWithError() throws {
        folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    }

    override func tearDown() { try? FileManager.default.removeItem(at: folder) }

    private func helper(_ body: String) throws -> URL {
        let url = folder.appendingPathComponent("helper.sh")
        try Data("#!/bin/bash\n\(body)\n".utf8).write(to: url)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
        return url
    }

    private func model(family: String = "anima-turbo", source: String? = nil) -> ImageInstalledModel {
        ImageInstalledModel(
            alias: "anima-test", modelID: "m", revision: "r", path: folder.path, width: 1024,
            height: 1024, schedulerSteps: 8, sourcePath: source ?? folder.path, family: family)
    }

    private func message(_ body: () async throws -> Void) async -> String {
        do { try await body() } catch { return (error as? TurboSparkError)?.message ?? "\(error)" }
        return "no error"
    }

    func testDrawsWithTheRequestAndReportsStages() async throws {
        let seen = folder.appendingPathComponent("arguments")
        let script = try helper("""
            printf '%s\\n' "$@" > '\(seen.path)'
            echo 'progress load 0 1'
            echo 'a line that is not progress'
            head -c 300000 /dev/zero >&2
            echo 'progress transformer 3 8'
            printf PNG > "${@: -1}"
            """)
        let lora = folder.appendingPathComponent("a:b.safetensors")
        try Data("x".utf8).write(to: lora)

        var events: [TurboSparkMLXImageSession.Event] = []
        let session = try TurboSparkMLXImageSession(model: model(), helper: script)
        for try await event in session.generate(
            prompt: "--seed 9", seed: .max, width: 512, height: 640,
            loras: [.init(url: lora, strength: 0.6)])
        { events.append(event) }

        XCTAssertEqual(events, [
            .stage(name: "load", completed: 0, total: 1),
            .stage(name: "transformer", completed: 3, total: 8),
            .finished(Data("PNG".utf8)),
        ])
        let arguments = try String(contentsOf: seen, encoding: .utf8).split(separator: "\n").map(String.init)
        XCTAssertEqual(Array(arguments.dropLast()), [
            "--family", "anima-turbo", "--source", folder.path, "--prompt", "--seed 9",
            "--width", "512", "--height", "640", "--steps", "8", "--seed", "18446744073709551615",
            "--lora", "0.6:\(lora.path)", "--output",
        ])
        let output = URL(fileURLWithPath: try XCTUnwrap(arguments.last))
        XCTAssertFalse(FileManager.default.fileExists(atPath: output.deletingLastPathComponent().path))
    }

    func testAFailureCarriesTheHelpersReason() async throws {
        let script = try helper("echo 'error: that LoRA is for another model' >&2; exit 1")
        let session = try TurboSparkMLXImageSession(model: model(), helper: script)
        let reason = await message { for try await _ in session.generate(prompt: "a fox", seed: 1) {} }
        XCTAssertEqual(reason, "that LoRA is for another model")
    }

    func testCancellingStopsTheHelperAndFreesTheQueue() async throws {
        let pid = folder.appendingPathComponent("pid")
        let slow = try helper("echo $$ > '\(pid.path)'; echo 'progress load 0 1'; exec sleep 60")
        let session = try TurboSparkMLXImageSession(model: model(), helper: slow)
        let started = expectation(description: "started")
        let task = Task {
            for try await _ in session.generate(prompt: "a fox", seed: 1) { started.fulfill() }
        }
        await fulfillment(of: [started], timeout: 10)
        let number = try XCTUnwrap(Int32(String(contentsOf: pid, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines)))
        task.cancel()
        _ = await task.result

        // Runs only once the cancelled job has left the queue.
        let quick = try helper("printf PNG > \"${@: -1}\"")
        let next = try TurboSparkMLXImageSession(model: model(), helper: quick)
        let begun = Date()
        for try await _ in next.generate(prompt: "a fox", seed: 1) {}
        XCTAssertLessThan(Date().timeIntervalSince(begun), 20)
        XCTAssertNotEqual(kill(number, 0), 0, "the helper is still running")
    }

    func testRefusesWhatTheHelperMustNotSee() async throws {
        let marker = folder.appendingPathComponent("ran")
        let script = try helper("touch '\(marker.path)'")
        XCTAssertThrowsError(try TurboSparkMLXImageSession(model: model(family: "krea-2-turbo"), helper: script))
        XCTAssertThrowsError(
            try TurboSparkMLXImageSession(model: model(source: "/nonexistent"), helper: script))

        let session = try TurboSparkMLXImageSession(model: model(), helper: script)
        let file = folder.appendingPathComponent("l.safetensors")
        try Data("x".utf8).write(to: file)
        let missing = folder.appendingPathComponent("none.safetensors")
        let cases: [(String, [TurboSparkMLXImageSession.LoRAFile], String)] = [
            (" \n", [], "prompt is empty"),
            ("a fox", Array(repeating: .init(url: file), count: 9), "at most 8"),
            ("a fox", [.init(url: file, strength: 4.5)], "between -4 and 4"),
            ("a fox", [.init(url: file, strength: .nan)], "between -4 and 4"),
            ("a fox", [.init(url: missing)], "no LoRA file"),
        ]
        for (prompt, loras, expected) in cases {
            let reason = await message {
                for try await _ in session.generate(prompt: prompt, seed: 1, loras: loras) {}
            }
            XCTAssertTrue(reason.contains(expected), reason)
        }
        for (width, height) in [(1040, 1024), (1024, 496), (1000, 1024)] as [(UInt32, UInt32)] {
            let reason = await message {
                for try await _ in session.generate(prompt: "a fox", seed: 1, width: width, height: height) {}
            }
            XCTAssertTrue(reason.contains("multiples of 16"), reason)
        }
        // Qwen-Image would round the size down and say nothing.
        let qwen = try TurboSparkMLXImageSession(
            model: model(family: "qwen-image-2.1-turbo"), helper: script)
        let reason = await message {
            for try await _ in qwen.generate(prompt: "a fox", seed: 1, width: 1024, height: 1008) {}
        }
        XCTAssertTrue(reason.contains("multiples of 32"), reason)
        XCTAssertFalse(FileManager.default.fileExists(atPath: marker.path))
    }

    /// Needs the real helper, an Anima Turbo source folder and one LoRA.
    func testRealHelperDrawsWithAndWithoutALoRA() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["TURBOSPARK_IMAGE_MLX_BIN"] != nil,
              let source = environment["TURBOSPARK_TEST_ANIMA_SOURCE"],
              let lora = environment["TURBOSPARK_TEST_ANIMA_LORA"]
        else {
            throw XCTSkip(
                "set TURBOSPARK_IMAGE_MLX_BIN, TURBOSPARK_TEST_ANIMA_SOURCE and TURBOSPARK_TEST_ANIMA_LORA")
        }
        let session = try TurboSparkMLXImageSession(model: model(source: source))
        func draw(_ loras: [TurboSparkMLXImageSession.LoRAFile]) async throws -> Data {
            var png = Data()
            for try await event in session.generate(
                prompt: "masterpiece, best quality, score_7, safe, scenery, lighthouse", seed: 42,
                width: 512, height: 512, loras: loras)
            { if case let .finished(data) = event { png = data } }
            return png
        }
        let plain = try await draw([])
        let styled = try await draw([.init(url: URL(fileURLWithPath: lora), strength: 0.6)])
        XCTAssertEqual(Array(plain.prefix(4)), [137, 80, 78, 71])
        XCTAssertEqual(Array(styled.prefix(4)), [137, 80, 78, 71])
        XCTAssertNotEqual(plain, styled)
    }
}
