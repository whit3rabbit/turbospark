import Foundation
import TurboSpark

/// Which tools exist, what each one is for, and how a call is classified.
///
/// **FOUR LISTS DESCRIBE ONE VOCABULARY AND THEY ARE KEPT IN STEP BY HAND.**
/// `standardTools` is what the model is TOLD about, `supportedToolNames` is
/// what `execute` actually implements, `workspaceRootedToolNames` is the
/// subset that cannot run without a project root, and `category(for:)` is
/// what the permission engine gates on. A name missing from one of them is a
/// silent, specific failure every time: absent from the second it is
/// refused as unimplemented; absent from the third it runs at the
/// `/dev/null` placeholder (state#70); absent from the fourth it falls to
/// `.automation` and is gated on the wrong switch (state#71).
///
/// They are in one file so the four can be read against each other. Merging
/// them into a single table is the real fix and is a bigger change than a
/// move: `standardTools` carries prose, `category` has arms for names none
/// of the others list (MCP prefixes, `notebookedit`), and custom tools enter
/// three of the four at runtime.
extension AppToolRegistry {
    public static let standardTools: [AppToolDefinition] = [
        AppToolDefinition(
            name: "list_directory",
            category: .fileRead,
            description: "List contents of a directory (defaults to project root).",
            usageExample: "<tool_call>\n<name>list_directory</name>\n<arguments>{\"path\": \".\"}</arguments>\n</tool_call>"
        ),
        AppToolDefinition(
            name: "read_file",
            category: .fileRead,
            description: "Read text contents of a file with optional start_line and end_line bounds.",
            usageExample: "<tool_call>\n<name>read_file</name>\n<arguments>{\"path\": \"src/main.rs\", \"start_line\": \"1\", \"end_line\": \"100\"}</arguments>\n</tool_call>"
        ),
        AppToolDefinition(
            name: "write_file",
            category: .fileWrite,
            description: "Create or replace the contents of a file at the given relative path.",
            usageExample: "<tool_call>\n<name>write_file</name>\n<arguments>{\"path\": \"src/lib.rs\", \"content\": \"// code here\"}</arguments>\n</tool_call>"
        ),
        AppToolDefinition(
            name: "search_code",
            category: .fileRead,
            description: "Search for a text pattern or symbol across files in the codebase.",
            usageExample: "<tool_call>\n<name>search_code</name>\n<arguments>{\"pattern\": \"struct AppModel\", \"path\": \".\"}</arguments>\n</tool_call>"
        ),
        AppToolDefinition(
            name: "run_command",
            category: .terminal,
            description: "Execute a shell command inside the project root directory.",
            usageExample: "<tool_call>\n<name>run_command</name>\n<arguments>{\"command\": \"cargo check\"}</arguments>\n</tool_call>"
        )
    ]

    /// Resolves category for a tool name. `projectURL` is what makes a
    /// PROJECT-scoped custom tool resolvable (state#71).
    public static func category(for toolName: String, projectURL: URL? = nil) -> AppToolCategory {
        return AppToolCatalog.category(for: toolName, projectURL: projectURL)
    }

    /// Active session provider for running subagent tasks.
    public static var activeSessionProvider: (@Sendable @MainActor () -> TurboSparkSession?)?

    /// The app-wide default system prompt, for a subagent spawned by the
    /// `agent` TOOL rather than from `AppModel+Agents`.
    ///
    /// A provider for `activeSessionProvider`'s reason: this type is not the
    /// model and cannot reach it. Without it the two ways to start a subagent
    /// would disagree about whether the user's prompt applies, which is the
    /// divergence `SubagentRunner.buildSystemPrompt`'s own comment warns about.
    public static var userSystemPromptProvider: (@Sendable @MainActor () -> String)?

    /// The user's sampling preferences, for a subagent spawned by the
    /// `agent` TOOL. A provider for `activeSessionProvider`'s reason: every
    /// subagent turn ran at a hardcoded `temperature: 0.2` regardless of this
    /// setting until this provider existed
    /// (`swift/docs/SWIFT_SETTINGS_AUDIT.md`), and `AppModel.samplingOptions()` is
    /// the one place that reads it.
    public static var subagentSamplingOptionsProvider: (@Sendable @MainActor () -> GenerateOptions)?

    /// The composer web-tools switch. Execution consults this independently
    /// from prompt construction so stale or forged calls cannot bypass it.
    public static var webToolsEnabledProvider: (@Sendable @MainActor () -> Bool)?
    /// Whether a chat may hold off-peak tasks (false for a ghost chat).
    /// Nil (no app model, as in a unit test) allows it.
    public static var offPeakChatEligibleProvider: (@Sendable @MainActor (UUID) -> Bool)?

    /// Current browser automation runtime. The provider resolves the active
    /// tab, backend manifest, and call-scoped permission context on MainActor.
    public static var browserToolRuntimeProvider: (
        @Sendable @MainActor (AppToolCall, AppProject?) -> BrowserToolRuntime?
    )?

    /// The current feature, WebKit manifest, and model media contract for catalog construction.
    public static var browserToolAvailabilityProvider: (
        @Sendable @MainActor () -> BrowserToolAvailability
    )?

    /// Checks a user approval scoped to one browser call, project, and origin.
    public static var browserActionApprovalProvider: (
        @Sendable @MainActor (AppToolCall, AppProject?, BrowserOrigin) -> Bool
    )?

    /// The computer-use runtime for one call: the chat's grant session, the
    /// helper connection, and the turn's availability. Nil means the feature
    /// is off or the helper is not connected.
    public static var computerUseToolRuntimeProvider: (
        @Sendable @MainActor (AppToolCall, UUID?) -> ComputerUseToolRuntime?
    )?

    /// Isolated managed storage for browser media-path integration tests. Nil uses the active profile store.
    static var browserScreenshotAssetStoreProvider: (
        @Sendable @MainActor () -> ManagedAssetStore?
    )?

    /// Progress sink for subagent runs, keyed by a host-chosen run key (a
    /// tool-call UUID for a foreground run, a `bga_N` id for a background
    /// one). The app installs one at startup, which routes the events into
    /// the published state the progress cards read; without it runs still
    /// work, they are just invisible while they run, as before.
    public static var subagentProgressSink: (@Sendable (String, SubagentProgressEvent) async -> Void)?

    /// Launches a BACKGROUND subagent and returns the immediate tool output
    /// (the `async_launched` text naming the task id). Installed by
    /// `AppModel`, which owns the task registry and the completion
    /// notification; this type cannot hold either.
    public static var backgroundAgentLauncher: (@Sendable (BackgroundAgentLaunch) async throws -> String)?

    /// Stops a running background subagent by id, returning its final
    /// status text. Throws for an id that is not a live background agent
    /// OWNED BY THE CALLING CHAT (second argument): another chat's agents are
    /// neither stoppable nor listed in the error.
    public static var backgroundAgentStopper: (@Sendable (String, UUID?) async throws -> String)?

    /// Continues a FINISHED background subagent with a follow-up message
    /// (`send_message`). Arguments: the subagent id, the message, and the
    /// calling chat. Throws for an unknown id, an id owned by another chat,
    /// a still-running subagent, or a run whose context is no longer retained.
    public static var backgroundAgentContinuer: (@Sendable (String, String, UUID?) async throws -> String)?

    /// Queues a mid-task message from a RUNNING background subagent to the
    /// chat that launched it (`respond_to_coordinator`). Arguments: the
    /// child's run id, its owning chat, and the message text.
    public static var subagentCoordinatorPoster: (@Sendable (String, UUID?, String) async throws -> String)?

    /// Installed by `AppModel` so registry execution can recall a normal
    /// on-disk observation or an encrypted Ghost observation without knowing
    /// which transcript implementation owns the chat.
    public static var observationRecaller: (@Sendable (UUID?, String, Int, Int) async throws -> String)?

    /// The names `execute` routes to the read, write and edit handlers.
    ///
    /// **ONE TABLE FOR DISPATCH AND CLASSIFICATION.** `execute` switches on
    /// these sets and `AppToolCatalog.builtInCategory` derives the permission
    /// category from them, so a name that reaches a write handler is always
    /// `.fileWrite`. The category table used to list its own, shorter copy:
    /// `create_file` reached `writeFile` but was gated as `.automation`,
    /// which skipped the sensitive-path check inside a `batch`.
    static let readFileAliases: Set<String> = [
        "read_file", "view_file", "cat", "fileread", "read",
    ]
    static let writeFileAliases: Set<String> = [
        "write_file", "save_file", "filewrite", "write", "create_file", "write_to_file",
    ]
    static let editFileAliases: Set<String> = [
        "edit_file", "fileedit", "edit", "replace_file_content", "editor",
    ]

    /// Tool names `execute(call:in:)` actually has a real handler for,
    /// independent of which `OpenAITool` DEFINITIONS `AppToolCatalog`
    /// advertises to the model. A name outside this set (and not a dynamic
    /// `mcp__server__tool` call, which resolves through `executeMcpCall`
    /// rather than a static name) falls to `execute`'s default case, which
    /// reports `isError` rather than fabricating success (T5). This set is
    /// also what lets `AppToolCatalog` avoid advertising a tool with no
    /// backing executor in the first place -- keep it in sync with the
    /// `switch` in `execute(call:in:)` below.
    static let supportedToolNames: Set<String> = Set<String>([
        "list_directory", "list_dir", "ls", "glob",
        "read_file", "view_file", "cat", "fileread", "read",
        "write_file", "save_file", "filewrite", "write",
        "edit_file", "fileedit", "edit", "editor",
        "apply_patch", "applypatch",
        "recall_tool_output",
        "search_code", "grep", "search", "grep_search",
        "run_command", "bash", "shell", "exec", "terminal",
        "bashoutput", "bash_output", "killshell", "kill_shell",
        "websearch", "web_search", "search_web",
        "webfetch", "web_fetch", "fetch_url", "read_url_content",
        "http_request", "httprequest",
        "image_search", "image_fetch",
        "document_write",
        "project_diagnostics", "document_symbols", "workspace_symbols",
        "skill",
        "todowrite", "todo_write",
        "agent", "subagent", "task",
        "batch",
        "codesearch", "code_search",
        "multiedit", "multi_edit",
        "stop_agent", "agentstop", "kill_agent", "stopagent",
        "send_message", "sendmessage",
        "respond_to_coordinator", "respondtocoordinator",
        "askuserquestion", "ask_user_question", "ask_question", "question",
        "gen_ui_render",
        "enterplanmode", "enter_plan_mode", "plan_mode", "plan",
        "exitplanmode", "exit_plan_mode",
        "reportfindings", "report_findings", "findings",
        "proposeskills", "propose_skills",
        "proposegoal", "propose_goal",
        "sendfeedback", "send_feedback",
        "notebookedit", "notebook_edit",
        "snip", "extract_snippet",
        "senduserfile", "send_user_file",
        "taskcreate", "task_create", "task_add",
        "taskget", "task_get",
        "tasklist", "task_list",
        "taskupdate", "task_update",
        "taskstop", "task_stop", "task_cancel",
        "taskoutput", "task_output",
        "croncreate", "cron_create",
        "crondelete", "cron_delete",
        "cronlist", "cron_list",
        "offpeakenqueue", "offpeak_enqueue", "offpeaklist", "offpeak_list",
        "offpeakcancel", "offpeak_cancel",
        "schedulewakeup", "schedule_wakeup",
        "sleep", "delay",
        "pushnotification", "push_notification", "notify",
        "config", "config_tool",
        "ctxinspect", "ctx_inspect",
        "enterworktree", "enter_worktree",
        "exitworktree", "exit_worktree",
        "memory", "remember", "memory_search", "memory_explain",
        "tool_search", "tool_describe", "tool_call",
        "browser_navigate", "browser_click", "browser_type", "browser_press_key",
        "browser_scroll", "browser_screenshot", "browser_snapshot", "browser_wait",
        "call_mcp_tool", "callmcptool", "mcp_tool",
        "listmcpresources", "list_mcp_resources", "list_resources",
        "readmcpresource", "read_mcp_resource", "read_resource"
    ]).union(writeFileAliases).union(editFileAliases).union(ComputerUseToolDefinitions.toolNames)

    /// Tool names whose handler resolves a filesystem path or spawns a
    /// process, and therefore cannot run without a working folder: the
    /// project's, or the chat's own (`ChatWorkingFolder`) when it has none.
    ///
    /// `memory_search` and `memory_explain` are deliberately NOT here: they
    /// read the profile-scoped ledger and work in a projectless chat (only
    /// `scope: project` needs a root, and the executor answers that itself).
    /// `memory` is here because its project-scope write resolves a root.
    ///
    /// Every `mcp__server__tool` call is treated as
    /// rooted too: `executeMcpCall` passes the root as the server's working
    /// directory, so there is no correct value to pass without one.
    ///
    /// Membership no longer decides what a projectless chat is offered;
    /// `projectOnlyToolNames` does.
    static let workspaceRootedToolNames: Set<String> = Set<String>([
        "list_directory", "list_dir", "ls", "glob",
        "read_file", "view_file", "cat", "fileread", "read",
        "write_file", "save_file", "filewrite", "write",
        "edit_file", "fileedit", "edit", "editor",
        "apply_patch", "applypatch",
        "multiedit", "multi_edit",
        "search_code", "grep", "search", "grep_search",
        "run_command", "bash", "shell", "exec", "terminal",
        "notebookedit", "notebook_edit",
        "snip", "extract_snippet",
        "senduserfile", "send_user_file",
        "image_fetch",
        "document_write",
        "project_diagnostics", "document_symbols", "workspace_symbols",
        "proposeskills", "propose_skills",
        "enterworktree", "enter_worktree",
        "exitworktree", "exit_worktree",
        "memory", "remember",
        "tool_call",
        "codemode",
        "call_mcp_tool", "callmcptool", "mcp_tool",
        "listmcpresources", "list_mcp_resources", "list_resources",
        "readmcpresource", "read_mcp_resource", "read_resource"
    ]).union(writeFileAliases).union(editFileAliases)

    /// The rooted tools that mean nothing without a project's own code: a
    /// worktree is a second checkout of a repository, and the language servers
    /// read a project's sources and settings. Neither offered nor run in a chat
    /// with no project folder. Everything else in `workspaceRootedToolNames`
    /// only needs a folder.
    static let projectOnlyToolNames: Set<String> = [
        "project_diagnostics", "document_symbols", "workspace_symbols",
        "enterworktree", "enter_worktree",
        "exitworktree", "exit_worktree",
    ]

    /// Whether `execute(call:in:)` has a real handler for `toolName`.
    public static func isImplemented(_ toolName: String, projectURL: URL? = nil) -> Bool {
        let lower = toolName.lowercased()
        if lower.contains("__") && lower.hasPrefix("mcp__") { return true }
        // `codemode` has a handler but is opt-in: the gate lives here, not
        // in `supportedToolNames`, so a disabled codemode disappears from
        // every advertised list the way memoryTools does.
        if lower == CodemodeToolDefinitions.toolName { return CodemodeSettings.isEnabled }
        if supportedToolNames.contains(lower) { return true }
        let custom = CustomToolManager.shared.resolveEffectiveTools(for: projectURL)
        return custom.contains(where: { $0.name.lowercased() == lower })
    }

    /// Generates system prompt instructions for tool use.
    public static func systemPromptAddendum(for agentType: AppAgentType, tools: [AppToolDefinition] = standardTools) -> String {
        return AppToolCatalog.systemPromptAddendum(for: agentType)
    }
}
