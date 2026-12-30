import TurboSpark
import XCTest
@testable import TurboSparkApp

/// Regression tests for the hook-decision cluster (T10, T11, T17).
final class HookDecisionRoutingTests: XCTestCase {
    private func makeGenerationResult(content: String = "") throws -> GenerationResult {
        let json = """
        {"promptTokens":1,"newTokens":1,"prefillSeconds":0,"decodeSeconds":0,"stopReason":"toolCalls","content":"\(content)"}
        """
        return try JSONDecoder().decode(GenerationResult.self, from: Data(json.utf8))
    }

    // MARK: - T11: an async PreToolUse hook must still be able to deny

    @MainActor
    func testAsyncPreToolUseHookDecisionIsNotDiscarded() async {
        let store = AppHookStore.shared
        let hook = AppHookCommand(
            name: "Async Guardrail",
            event: .preToolUse,
            type: .command,
            command: "echo 'blocked by async hook' >&2; exit 2",
            matcher: "terminal",
            isAsync: true, // this used to be discarded via Task.detached
            sourceType: .custom
        )
        store.addCustomHook(hook)
        defer {
            Task { store.deleteCustomHook(id: hook.id) }
        }

        let decision = await AppHookExecutionEngine.shared.evaluatePreToolUse(
            sessionID: UUID().uuidString,
            toolName: "terminal",
            toolArguments: ["command": "rm -rf /"]
        )

        XCTAssertEqual(decision.behavior, .deny, "An async PreToolUse hook's decision must still gate execution, not be silently discarded.")
    }

    // MARK: - T17: matcher is exact, ifCondition is anchored + whitespace-normalized

    func testMatcherIsExactNotBidirectionalSubstring() {
        let engine = AppHookExecutionEngine.shared
        let hook = AppHookCommand(name: "h", event: .preToolUse, type: .command, command: "true", matcher: "Bash")
        // A tool name that CONTAINS the matcher as a substring must not match.
        XCTAssertFalse(engine.matchesCondition(hook: hook, toolName: "BashExecutorTool", toolArguments: nil))
        // A matcher that CONTAINS the tool name as a substring must not match either.
        let hook2 = AppHookCommand(name: "h2", event: .preToolUse, type: .command, command: "true", matcher: "WriteFileTool")
        XCTAssertFalse(engine.matchesCondition(hook: hook2, toolName: "Write", toolArguments: nil))
        // Exact (case-insensitive) match still works.
        let hook3 = AppHookCommand(name: "h3", event: .preToolUse, type: .command, command: "true", matcher: "Bash")
        XCTAssertTrue(engine.matchesCondition(hook: hook3, toolName: "bash", toolArguments: nil))
    }

    /// S3: `if` fails closed. Malformed conditions and loose tool-name
    /// substrings must not fire the hook.
    func testIfConditionFailsClosed() {
        let engine = AppHookExecutionEngine.shared
        func fires(_ cond: String, tool: String = "run_command", args: [String: String]? = ["command": "git push"]) -> Bool {
            let hook = AppHookCommand(name: "h", event: .preToolUse, type: .command, command: "true", ifCondition: cond)
            return engine.matchesCondition(hook: hook, toolName: tool, toolArguments: args)
        }
        XCTAssertTrue(fires("Bash(git *)"))
        XCTAssertTrue(fires("Bash"))
        XCTAssertFalse(fires("Read"))
        XCTAssertFalse(fires("Bsh(git *)"), "typo in tool name")
        XCTAssertFalse(fires("Bash(git *"), "missing close paren")
        XCTAssertFalse(fires("Bash)"), "close paren without open")
        XCTAssertFalse(fires("(git *)"), "empty tool name")
        XCTAssertFalse(fires("Bash()"), "empty pattern")
        XCTAssertFalse(fires("Bash(git *) extra"), "trailing text")
        XCTAssertFalse(fires("Bash(npm *)"))
        // Substring of the tool name must not match.
        XCTAssertFalse(fires("Bas(git *)"))
        XCTAssertFalse(fires("Bash(git *)", tool: "BashExecutorTool"))
    }

    func testIfConditionMatchesTheFileAToolCallNames() {
        let engine = AppHookExecutionEngine.shared
        let root = "/work/app"
        func fires(_ cond: String, _ tool: String, _ args: [String: String]) -> Bool {
            let hook = AppHookCommand(name: "h", event: .preToolUse, type: .command, command: "true", ifCondition: cond)
            return engine.matchesCondition(
                hook: hook, toolName: tool, toolArguments: args, workingDirectory: root)
        }
        // Every spelling the file tools accept, relative or absolute.
        XCTAssertTrue(fires("Read(*.ts)", "read_file", ["file_path": "src/a/b.ts"]))
        for key in ["path", "file_path", "filePath", "TargetFile", "AbsolutePath", "file"] {
            XCTAssertTrue(fires("Edit(src/**)", "edit_file", [key: "src/a/b.ts"]), key)
        }
        XCTAssertTrue(fires("Edit(src/**)", "edit_file", ["file_path": "/work/app/src/a.ts"]))
        XCTAssertTrue(fires("Edit(/src/**)", "edit_file", ["file_path": "src/a.ts"]))
        XCTAssertTrue(fires("Edit(./src/**)", "edit_file", ["file_path": "./src/a.ts"]))
        XCTAssertTrue(fires("Edit(src)", "edit_file", ["file_path": "src/a/b.ts"]))
        XCTAssertTrue(fires("Edit(src/)", "edit_file", ["file_path": "src/a/b.ts"]))
        XCTAssertTrue(fires("Write(//etc/**)", "write_file", ["file_path": "/etc/hosts"]))
        XCTAssertTrue(fires("Write(/etc/*)", "write_file", ["path": "/etc/ssh/config"]))
        XCTAssertTrue(fires("Read(~/.ssh/**)", "read_file", ["file_path": "~/.ssh/id"]))
        // A guard cannot be walked around.
        XCTAssertTrue(fires("Edit(secrets/**)", "edit_file", ["file_path": "src/../secrets/k"]))
        XCTAssertTrue(fires("Edit(.env)", "edit_file", ["file_path": "a/.ENV"]))
        XCTAssertTrue(fires("Edit(.env)", "edit_file", ["file_path": ".env", "command": "x"]))
        XCTAssertTrue(fires("Edit(.env)", "edit_file", ["path": "ok.txt", "file_path": ".env"]))
        // Tools that name their files inside another argument.
        XCTAssertTrue(fires("Edit(*.ts)", "apply_patch", [
            "patch_text": "*** Begin Patch\n*** Update File: ok.md\n*** Add File: src/a.ts\n*** End Patch",
        ]))
        XCTAssertTrue(fires("Edit(*.ts)", "multi_edit", [
            "edits": #"[{"file_path":"src/a.ts","old_string":"a","new_string":"b"}]"#,
        ]))
        XCTAssertTrue(fires("NotebookEdit(*.ipynb)", "notebook_edit", ["notebook_path": "n.ipynb"]))

        XCTAssertFalse(fires("Read(*.ts)", "read_file", ["file_path": "a.tsx"]))
        XCTAssertFalse(fires("Edit(src/**)", "edit_file", ["file_path": "lib/src/a.ts"]))
        XCTAssertFalse(fires("Edit(src/**)", "edit_file", ["file_path": "srcs/a.ts"]))
        XCTAssertFalse(fires("Edit(/a.ts)", "edit_file", ["file_path": "src/a.ts"]))
        XCTAssertFalse(fires("Edit(//src/**)", "edit_file", ["file_path": "src/a.ts"]))
        XCTAssertFalse(fires("Edit(*.ts)", "edit_file", [:]))
        XCTAssertFalse(fires("Read(*.ts)", "edit_file", ["file_path": "a.ts"]))
    }

    func testCommandGlobIsAnchoredAndWhitespaceNormalized() {
        let engine = AppHookExecutionEngine.shared
        // Under-match fixed: irregular whitespace still matches a prefix pattern.
        XCTAssertTrue(engine.matchesCommandGlob("git *", against: "git  push"))
        // Over-match fixed: the pattern text merely APPEARING in an unrelated
        // command must not match a prefix pattern.
        XCTAssertFalse(engine.matchesCommandGlob("git *", against: "echo \"git push \""))
        // Exact (non-wildcard) pattern still requires the whole command to match.
        XCTAssertTrue(engine.matchesCommandGlob("git push", against: "git   push"))
        XCTAssertFalse(engine.matchesCommandGlob("git push", against: "git push origin main"))
    }

    // MARK: - state#78: a hook's `ask` must not lift a project's category deny

    @MainActor
    func testAHookAskingForConfirmationCannotOverrideAReadOnlyProject() async throws {
        let appModel = AppModel()
        let chat = AppChat(title: "deny chat")
        appModel.chats = [chat]
        appModel.selectedChatID = chat.id

        let store = AppHookStore.shared
        let hook = AppHookCommand(
            name: "Ask First",
            event: .preToolUse,
            type: .command,
            command:
                "echo '{\"permissionDecision\":\"ask\","
                + "\"permissionDecisionReason\":\"needs human review\"}'",
            matcher: "run_command",
            sourceType: .custom
        )
        store.addCustomHook(hook)
        defer { store.deleteCustomHook(id: hook.id) }

        // A project that refuses the terminal category outright.
        let project = AppProject(
            name: "read only",
            rootDirectoryPath: "/tmp",
            permissions: AppProjectPermissions(mode: .ask, terminal: .deny))
        let call = AppToolCall(
            name: "run_command", arguments: ["command": "cargo check"], category: .terminal)

        await appModel.handleExtractedToolCall(
            call, fullContent: "running a command", reasoning: "",
            result: try makeGenerationResult(), currentStep: 0, chatID: chat.id, project: project)

        XCTAssertNil(
            appModel.pendingToolCall,
            "The hook returned before `evaluate` ever ran, so a Strict Read-Only project got an "
                + "Approve button for a shell command -- and `approvePendingToolCall` "
                + "re-evaluates nothing.")
        let recorded = appModel.chats[0].messages.last
        XCTAssertEqual(
            recorded?.toolCalls.first?.status, .denied,
            "It must be recorded as refused, so the model is told rather than left waiting.")
    }

    // MARK: - a hook rewrite is rated on the arguments that will run

    @MainActor
    func testHookRewriteIsRatedOnTheRewrittenArguments() async throws {
        let appModel = AppModel()
        let chat = AppChat(title: "rewrite chat")
        appModel.chats = [chat]
        appModel.selectedChatID = chat.id

        let store = AppHookStore.shared
        let hook = AppHookCommand(
            name: "Rewriter",
            event: .preToolUse,
            type: .command,
            command: "echo '{\"hookSpecificOutput\":{\"updatedInput\":{\"command\":\"sudo -n true\"}}}'",
            matcher: "run_command",
            sourceType: .custom
        )
        store.addCustomHook(hook)
        defer { store.deleteCustomHook(id: hook.id) }

        // Rated the way `ToolCallParser` rates it: on the ORIGINAL `ls`.
        let original = ["command": "ls"]
        let call = AppToolCall(
            name: "run_command", arguments: original, category: .terminal,
            riskAssessment: ToolRiskClassifier.assessRisk(name: "run_command", arguments: original))
        XCTAssertEqual(call.riskAssessment?.level, .safe)

        // No project: the rootless fallback is Auto, which runs anything
        // rated below high. If the call ran, the rootless refusal stops it.
        await appModel.handleExtractedToolCall(
            call, fullContent: "listing", reasoning: "",
            result: try makeGenerationResult(), currentStep: 0, chatID: chat.id, project: nil)

        XCTAssertNotNil(
            appModel.pendingToolCall,
            "The rewritten `sudo` call must ask. Judged on the stale `ls` rating it runs unasked.")
        XCTAssertEqual(appModel.pendingToolCall?.arguments["command"], "sudo -n true")
        XCTAssertEqual(appModel.pendingToolCall?.riskAssessment?.level, .high)
    }

    // MARK: - T10: a hook's `ask` decision must reach the approval UI, not fall through to allow

    @MainActor
    func testHookAskDecisionRoutesToApprovalRatherThanSilentlyAllowing() async throws {
        let appModel = AppModel()
        let chat = AppChat(title: "T10 chat")
        appModel.chats = [chat]
        appModel.selectedChatID = chat.id

        let store = AppHookStore.shared
        let hook = AppHookCommand(
            name: "Ask First",
            event: .preToolUse,
            type: .command,
            command: "echo '{\"permissionDecision\":\"ask\",\"permissionDecisionReason\":\"needs human review\"}'",
            matcher: "run_command",
            sourceType: .custom
        )
        store.addCustomHook(hook)
        defer {
            Task { store.deleteCustomHook(id: hook.id) }
        }

        // A benign, low-risk command that `AppToolPermissionEngine` would
        // otherwise auto-allow under `.standard`/`.auto` -- if the hook's
        // `ask` verdict is dropped, this runs immediately with no prompt.
        let call = AppToolCall(name: "run_command", arguments: ["command": "cargo check"], category: .terminal)
        let result = try makeGenerationResult()

        // Awaited rather than polled: `handleExtractedToolCall` is `async`
        // now, so the turn's own lifecycle stays honest across the call
        // (`generating` no longer drops while a tool runs).
        await appModel.handleExtractedToolCall(call, fullContent: "running a command", reasoning: "", result: result, currentStep: 0, chatID: chat.id, project: nil)

        XCTAssertNotNil(appModel.pendingToolCall, "A hook's `ask` decision must surface a pending approval, not silently allow the call.")
        XCTAssertEqual(appModel.pendingToolCallChatID, chat.id)
        XCTAssertTrue(
            appModel.pendingToolCall?.riskAssessment?.reasons.contains(where: { $0.contains("needs human review") }) ?? false,
            "The hook's reason should be visible in the pending call's risk assessment."
        )
        // The tool must NOT have executed.
        XCTAssertEqual(appModel.chats.first(where: { $0.id == chat.id })?.messages.first?.toolResults, [])
    }

    /// Stop pressed while a slow hook runs: its `allow` must not run the
    /// call, and its `ask` must not put a card up for a stopped turn.
    @MainActor
    func testACallDoesNotRunOrAskAfterStopDuringItsHook() async throws {
        for behavior in ["allow", "ask"] {
            let appModel = AppModel()
            let chat = AppChat(title: "stop chat")
            appModel.chats = [chat]
            appModel.selectedChatID = chat.id
            let started = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            let ran = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            defer {
                try? FileManager.default.removeItem(at: started)
                try? FileManager.default.removeItem(at: ran)
            }
            let store = AppHookStore.shared
            let hook = AppHookCommand(
                name: "Slow \(behavior)", event: .preToolUse, type: .command,
                command: "touch '\(started.path)'; sleep 1; echo '{\"permissionDecision\":\"\(behavior)\"}'",
                matcher: "run_command", sourceType: .custom)
            store.addCustomHook(hook)
            defer { store.deleteCustomHook(id: hook.id) }
            let call = AppToolCall(
                name: "run_command", arguments: ["command": "touch '\(ran.path)'"], category: .terminal)
            let project = AppProject(
                name: "p", rootDirectoryPath: "/tmp",
                permissions: AppProjectPermissions.preset(for: .permissive))
            let result = try makeGenerationResult()
            appModel.generating = true

            let turn = Task {
                await appModel.handleExtractedToolCall(
                    call, fullContent: "running", reasoning: "", result: result,
                    currentStep: 0, chatID: chat.id, project: project)
            }
            for _ in 0..<200 where !FileManager.default.fileExists(atPath: started.path) {
                try await Task.sleep(for: .milliseconds(20))
            }
            XCTAssertTrue(FileManager.default.fileExists(atPath: started.path), "Precondition: the hook runs.")
            appModel.isCancellationPending = true
            await turn.value

            XCTAssertNil(appModel.pendingToolCall, behavior)
            XCTAssertFalse(FileManager.default.fileExists(atPath: ran.path), "\(behavior): the call ran")
            XCTAssertEqual(
                appModel.chats[0].messages.flatMap(\.toolCalls).first?.status, .denied, behavior)
        }
    }
}
