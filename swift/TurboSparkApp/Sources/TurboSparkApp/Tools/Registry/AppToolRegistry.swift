import Foundation
import TurboSpark

/// Running one tool call.
///
/// The VOCABULARY -- which tools exist, what category each falls in, which
/// ones need a workspace root -- is `AppToolRegistry+Vocabulary`, and the
/// value types are `AppToolTypes`. What is here is the switch that turns a
/// parsed call into a result, which is the part with the arguments, the
/// errors and the refusals in it.
public enum AppToolRegistry {
    /// Whether Syntext code search and project indexing is globally enabled.
    public static var syntextIndexingEnabled: Bool = true

    /// Executes a tool call asynchronously within the given project context.
    ///
    /// - Parameter chatID: the conversation the call belongs to, for tools
    ///   whose effect is per chat rather than per filesystem. `TodoWrite` is
    ///   the one today: without it, its `onTodosUpdated` callback falls back
    ///   to `selectedChatID` on the MAIN ACTOR, asynchronously, so a checklist
    ///   written by chat A's agent overwrites chat B's if the user switched
    ///   while the tool ran. Optional so the projectless and test call sites
    ///   need not invent one.
    /// - Parameter subagentDepth: how many subagents deep the caller already
    ///   is (state#47). The `agent` tool spawns another run, and nothing
    ///   carried a level, so a subagent could call `agent` which could call
    ///   `agent` without bound.
    public static func execute(
        call: AppToolCall, in project: AppProject?, chatID: UUID? = nil, subagentDepth: Int = 0,
        webToolsEnabled: Bool = true, fallbackMode: AppPermissionMode? = nil
    ) async -> AppToolResult {
        // Scope the rootless mode over everything this call reaches, so the
        // nested gates that call `evaluate` without one inherit it.
        if let fallbackMode, ToolPermissionContext.fallbackMode != fallbackMode {
            return await ToolPermissionContext.$fallbackMode.withValue(fallbackMode) {
                await execute(
                    call: call, in: project, chatID: chatID, subagentDepth: subagentDepth,
                    webToolsEnabled: webToolsEnabled, fallbackMode: fallbackMode)
            }
        }
        let startTime = Date()

        let appAllowsWebTools = await webToolsEnabledProvider?() ?? true
        if (!webToolsEnabled || !appAllowsWebTools),
            category(for: call.name, projectURL: project?.rootDirectoryURL) == .web
        {
            return AppToolResult(
                callID: call.id,
                output: "Error: '\(call.name)' is disabled. Enable Web Search in the chat composer to use web tools.",
                isError: true,
                durationSeconds: Date().timeIntervalSince(startTime)
            )
        }

        // Block all, enforced at execution as well as at approval: a web
        // tool with no URL (a search provider call) has no host for the
        // destination validator to refuse. URL tools are refused per host by
        // `HttpRequestDestinationValidator`, which keeps localhost reachable.
        if !AppNetworkPolicyStore.current.permitsOutboundTraffic,
           category(for: call.name, projectURL: project?.rootDirectoryURL) == .web,
           ToolApprovalPreviewSummary.httpURL(call.arguments) == nil
        {
            return AppToolResult(
                callID: call.id,
                output: "Error: '\(call.name)' is blocked. Network access for tools is set to Block all in Settings > Network.",
                isError: true,
                durationSeconds: Date().timeIntervalSince(startTime)
            )
        }

        // **WITHOUT A PROJECT FOLDER, THE ROOT IS THE CHAT'S OWN FOLDER.**
        //
        // Not the process directory: it is "/" for a Finder-launched app, so
        // `resolveSecurePath`'s containment check passes every path. Not the
        // home directory either: `~` holds browser profiles, SSH keys, shell
        // history and every API token on the machine, and `isSensitivePath`
        // knows about a dozen filenames out of all of that. Both were tried.
        // `ChatWorkingFolder` is empty and private to the chat, so containment
        // means the same thing there as in a project.
        //
        // A call with no project AND no chat still has no root and is refused,
        // as is a tool that only makes sense on a project's code.
        //
        // **`workspaceRootedToolNames` IS STATIC AND A CUSTOM TOOL IS NOT IN
        // IT** (state#70). A user-defined tool resolves at the `default` arm
        // below and spawns `/bin/zsh -c` in the root, so its names are
        // resolved beside the shipped list.
        //
        // `resolvedRoot` stays the PROJECT's folder. It is what skills and
        // other configuration lookups take, and the chat folder must never be
        // one of those (`ChatWorkingFolder`).
        let resolvedRoot = project?.rootDirectoryURL
        let lowerName = call.name.lowercased()
        var browserCardMetadata: AppToolBrowserCardMetadata?
        if lowerName == "browser_navigate",
           let rawURL = call.arguments["url"], let url = URL(string: rawURL)
        {
            browserCardMetadata = AppToolBrowserCardMetadata(origin: BrowserOrigin(url: url))
        }
        let needsWorkspaceRoot =
            workspaceRootedToolNames.contains(lowerName)
            || lowerName.hasPrefix("mcp__")
            || CustomToolManager.shared.resolveEffectiveTools(for: nil)
                .contains { $0.name.lowercased() == lowerName }
        if resolvedRoot == nil, !worksWithoutProject(lowerName) {
            return AppToolResult(
                callID: call.id,
                output: "Error: '\(call.name)' needs a project workspace. It works on a project's "
                    + "code, and this chat has no project folder. Attach a project in the sidebar first.",
                isError: true,
                durationSeconds: Date().timeIntervalSince(startTime)
            )
        }
        // Resolved only for a tool that uses it, because this creates the
        // chat's folder.
        let toolRoot = needsWorkspaceRoot ? workingRoot(project: project, chatID: chatID) : resolvedRoot
        if toolRoot == nil, needsWorkspaceRoot {
            return AppToolResult(
                callID: call.id,
                output: "Error: '\(call.name)' needs a project workspace. This call belongs to no "
                    + "project and no chat folder is available for it, so there is no root to resolve "
                    + "paths against and no command can be run.",
                isError: true,
                durationSeconds: Date().timeIntervalSince(startTime)
            )
        }
        // The fallback is unreachable for the rooted tools above; the rootless
        // ones never read it.
        let rootURL = toolRoot ?? URL(fileURLWithPath: "/dev/null")

        // Checkpoint: snapshot what this call is about to change, here
        // because every route (direct, batch child, subagent) reaches it.
        if let toolRoot, let chatID, let capturer = turnCheckpointCapturer,
           TurnCheckpointPolicy.isFileChangingTool(lowerName)
        {
            await capturer(call, toolRoot, chatID)
        }

        do {
            var output: String = ""
            var archivalOutput: String?
            var mediaReferences: [AppToolMediaReference]?
            var mediaDisposition: AppToolMediaDisposition?
            var mediaWasRefused = false
            // Populated by the producing cases below (write_file, edit_file,
            // apply_patch, notebook_edit, send_user_file) and reported once,
            // after the switch succeeds -- `ArtifactRegistrar.report`'s own
            // doc requires calling it from the success path only, since a
            // `write_file` that threw wrote nothing.
            var producedFiles: [ArtifactRegistrar.ProducedFile] = []
            switch call.name.lowercased() {
            case "list_directory", "list_dir", "ls", "glob":
                // `glob` with a pattern is a recursive pattern match under
                // `path`; it used to fall into a flat listing that treated the
                // pattern as a directory name. The list aliases (and a glob
                // with no pattern) keep directory-listing semantics.
                let globPattern = lowerName == "glob" ? call.arguments["pattern"] : nil
                let relPath = call.arguments["path"]
                    ?? call.arguments["file_path"]
                    ?? call.arguments["filePath"]
                    ?? call.arguments["DirectoryPath"]
                    ?? call.arguments["dir"]
                    ?? call.arguments["directory"]
                    ?? (globPattern == nil ? call.arguments["pattern"] : nil)
                    ?? "."
                SkillManager.shared.notePathTouched(relPath, projectURL: resolvedRoot)
                if let globPattern, !globPattern.isEmpty {
                    output = try globFiles(pattern: globPattern, relPath: relPath, rootURL: rootURL)
                } else {
                    output = try listDirectory(relPath: relPath, rootURL: rootURL)
                }

            case _ where readFileAliases.contains(lowerName):
                // Conflicting spellings are refused, not resolved: the card
                // and the risk gate read the same resolver.
                let resolvedRead = ToolArgumentResolver.fileArguments(call.arguments, forRead: true)
                if let conflict = resolvedRead.conflict { throw conflict }
                guard let relPath = resolvedRead.path else {
                    throw NSError(domain: "TurboSparkTool", code: 1, userInfo: [NSLocalizedDescriptionKey: "Missing 'path' or 'file_path' argument."])
                }
                SkillManager.shared.notePathTouched(relPath, projectURL: resolvedRoot)
                let startLine = Int(call.arguments["start_line"]
                    ?? call.arguments["startLine"]
                    ?? call.arguments["StartLine"]
                    ?? call.arguments["start"]
                    ?? call.arguments["offset"] ?? "")
                // Read from their OWN keys: `end_line` is an absolute bound
                // (what the schema advertises) and `limit` is a count (what
                // the Claude/OpenAI convention means). Collapsing them made
                // `end_line: 520` return 520 lines.
                let endLine = Int(call.arguments["end_line"]
                    ?? call.arguments["endLine"]
                    ?? call.arguments["EndLine"]
                    ?? call.arguments["end"] ?? "")
                let limit = Int(call.arguments["limit"]
                    ?? call.arguments["max_lines"]
                    ?? call.arguments["maxLines"] ?? "")
                let mode = call.arguments["mode"]
                let searchPattern = call.arguments["search_pattern"]
                    ?? call.arguments["searchPattern"]
                    ?? call.arguments["pattern"]
                let contextLines = Int(call.arguments["context_lines"]
                    ?? call.arguments["contextLines"] ?? "")
                let comparisonPath = call.arguments["comparison_path"]
                    ?? call.arguments["comparisonPath"]
                    ?? call.arguments["compare_with"]
                let numRevisions = Int(call.arguments["num_revisions"]
                    ?? call.arguments["numRevisions"]
                    ?? call.arguments["revisions"] ?? "")
                output = try await readFile(
                    relPath: relPath, rootURL: rootURL, startLine: startLine, endLine: endLine,
                    limit: limit, mode: mode, searchPattern: searchPattern,
                    contextLines: contextLines, comparisonPath: comparisonPath,
                    numRevisions: numRevisions)

            case _ where writeFileAliases.contains(lowerName):
                let resolvedWrite = ToolArgumentResolver.fileArguments(call.arguments)
                if let conflict = resolvedWrite.conflict { throw conflict }
                guard let relPath = resolvedWrite.path else {
                    throw NSError(domain: "TurboSparkTool", code: 2, userInfo: [NSLocalizedDescriptionKey: "Missing 'path' or 'file_path' argument."])
                }
                SkillManager.shared.notePathTouched(relPath, projectURL: resolvedRoot)
                let content = resolvedWrite.content ?? ""
                output = try await writeFile(relPath: relPath, content: content, rootURL: rootURL)
                if let targetURL = try? resolveSecurePath(relPath: relPath, rootURL: rootURL) {
                    producedFiles.append(ArtifactRegistrar.ProducedFile(
                        url: targetURL, toolCallID: call.id, toolName: call.name, origin: .fileWrite))
                    await SyntextIndexManager.shared.notifyChange(at: targetURL, rootURL: rootURL)
                }

            case _ where editFileAliases.contains(lowerName):
                let resolvedEdit = ToolArgumentResolver.fileArguments(call.arguments)
                if let conflict = resolvedEdit.conflict { throw conflict }
                guard let relPath = resolvedEdit.path else {
                    throw NSError(domain: "TurboSparkTool", code: 2, userInfo: [NSLocalizedDescriptionKey: "Missing 'file_path' argument."])
                }
                SkillManager.shared.notePathTouched(relPath, projectURL: resolvedRoot)
                let command = call.arguments["command"] ?? call.arguments["cmd"] ?? "str_replace"
                let newStr = resolvedEdit.newString ?? ""
                let insertLine = call.arguments["insert_line"]
                    ?? call.arguments["insertLine"]
                    ?? call.arguments["line"]
                let position = call.arguments["position"] ?? call.arguments["pos"] ?? "after"
                let regexPattern = call.arguments["regex_pattern"]
                    ?? call.arguments["regexPattern"]
                    ?? call.arguments["pattern"]
                let replaceAll = ["true", "1", "yes"].contains((call.arguments["replace_all"]
                    ?? call.arguments["replaceAll"]
                    ?? call.arguments["AllowMultiple"]
                    ?? call.arguments["allowMultiple"])?.lowercased() ?? "")

                let oldStr = resolvedEdit.oldString ?? ""
                let normalizedCmd = command.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
                if normalizedCmd != "undo_edit" && normalizedCmd != "undo" && normalizedCmd != "insert" && normalizedCmd != "pattern_replace" {
                    if oldStr.isEmpty {
                        throw NSError(domain: "TurboSparkTool", code: 2, userInfo: [NSLocalizedDescriptionKey: "Missing 'old_string' argument."])
                    }
                }
                output = try await editFile(
                    relPath: relPath, oldString: oldStr, newString: newStr,
                    replaceAll: replaceAll, rootURL: rootURL, command: command,
                    insertLine: insertLine, position: position, regexPattern: regexPattern)
                if let targetURL = try? resolveSecurePath(relPath: relPath, rootURL: rootURL) {
                    producedFiles.append(ArtifactRegistrar.ProducedFile(
                        url: targetURL, toolCallID: call.id, toolName: call.name, origin: .fileWrite))
                    await SyntextIndexManager.shared.notifyChange(at: targetURL, rootURL: rootURL)
                }

            case "apply_patch", "applypatch":
                guard let patchText = call.arguments["patch_text"] ?? call.arguments["patchText"] ?? call.arguments["patch"] else {
                    throw NSError(domain: "TurboSparkTool", code: 2, userInfo: [NSLocalizedDescriptionKey: "Missing 'patch_text' argument."])
                }
                let result = try await ApplyPatchExecutor.apply(patchText: patchText, rootURL: rootURL)
                output = result.summary
                for op in result.applied {
                    let fileURL = URL(fileURLWithPath: op.target)
                    // A deleted file has to leave the index too, or searches
                    // keep returning lines from it.
                    if op.type == "delete" {
                        await SyntextIndexManager.shared.notifyDelete(at: fileURL, rootURL: rootURL)
                        continue
                    }
                    producedFiles.append(ArtifactRegistrar.ProducedFile(
                        url: fileURL, toolCallID: call.id, toolName: call.name,
                        origin: .fileWrite))
                    await SyntextIndexManager.shared.notifyChange(at: fileURL, rootURL: rootURL)
                }

            case "multiedit", "multi_edit":
                output = try await MultiEditExecutor.execute(arguments: call.arguments, rootURL: rootURL)
                // The edits parsed again only for their paths; `execute`
                // already validated and applied them.
                let editedPaths = Set(((try? MultiEditExecutor.parseEdits(from: call.arguments)) ?? []).map(\.filePath))
                for relPath in editedPaths {
                    if let targetURL = try? resolveSecurePath(relPath: relPath, rootURL: rootURL) {
                        await SyntextIndexManager.shared.notifyChange(at: targetURL, rootURL: rootURL)
                    }
                }

            case "search_code", "grep", "search", "grep_search":
                guard let pattern = call.arguments["pattern"]
                    ?? call.arguments["query"]
                    ?? call.arguments["Query"]
                    ?? call.arguments["search_query"] else {
                    throw NSError(domain: "TurboSparkTool", code: 3, userInfo: [NSLocalizedDescriptionKey: "Missing 'pattern' or 'query' argument."])
                }
                let relPath = call.arguments["path"]
                    ?? call.arguments["file_path"]
                    ?? call.arguments["filePath"]
                    ?? call.arguments["SearchPath"]
                    ?? call.arguments["dir"]
                    ?? call.arguments["directory"]
                    ?? "."
                let pathFilter = call.arguments["path_filter"]
                    ?? call.arguments["pathFilter"]
                    ?? call.arguments["glob"]
                let rawTypes = call.arguments["file_types"]
                    ?? call.arguments["fileTypes"]
                    ?? call.arguments["type"]
                var fileTypes: [String] = []
                if let rawTypes, !rawTypes.isEmpty {
                    if rawTypes.hasPrefix("[") && rawTypes.hasSuffix("]") {
                        if let data = rawTypes.data(using: .utf8),
                           let parsed = try? JSONDecoder().decode([String].self, from: data) {
                            fileTypes = parsed
                        }
                    } else {
                        fileTypes = rawTypes.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
                    }
                }
                let literalSearch = ["true", "1", "yes"].contains(
                    (call.arguments["literal_search"] ?? call.arguments["literalSearch"] ?? call.arguments["fixed_strings"] ?? call.arguments["fixedStrings"])?.lowercased() ?? ""
                )
                let caseSensitive = ["true", "1", "yes"].contains(
                    (call.arguments["case_sensitive"] ?? call.arguments["caseSensitive"])?.lowercased() ?? ""
                )
                // Clamped for both paths: the indexed one had no cap at all.
                let contextLines = max(0, min(
                    Int(call.arguments["context_lines"] ?? call.arguments["contextLines"] ?? call.arguments["context"] ?? "") ?? 2,
                    SyntextCodeSearchTool.maxContextLines))
                let maxResults = max(1, min(
                    Int(call.arguments["max_results"] ?? call.arguments["maxResults"] ?? call.arguments["head_limit"] ?? "") ?? 50,
                    SyntextCodeSearchTool.maxResultsCap))

                // Re-read the project so turning its index off during a turn
                // holds for that turn's next search, as the MCP path does. The
                // captured copy re-activated (and could rebuild) the index the
                // user had just switched off.
                let currentProject = project.flatMap { captured in
                    AppProjectFileStore.load().projects.first { $0.id == captured.id } ?? captured
                }
                let syntextEnabled = syntextIndexingEnabled && currentProject?.syntextIndexEnabled == true
                if syntextEnabled, resolvedRoot != nil {
                    // Resolved before the indexed attempt so an escaping or
                    // absolute path is an error here too. It used to become a
                    // nil scope, which searched the whole repository.
                    let scope = try syntextPathScope(relPath: relPath, rootURL: rootURL)
                    do {
                        let searchTool = await SyntextIndexManager.shared.tool(for: rootURL)
                        output = compactOutput(try await searchTool.grep(
                            query: pattern,
                            pathFilter: pathFilter,
                            scope: scope,
                            fileTypes: fileTypes,
                            caseSensitive: caseSensitive,
                            literalSearch: literalSearch,
                            wordMatch: false,
                            contextLines: contextLines,
                            maxResults: maxResults
                        ))
                    } catch {
                        // Not ready (still building), unavailable, or failed:
                        // the unindexed scan answers this call.
                        output = try searchCode(
                            pattern: pattern, relPath: relPath, rootURL: rootURL,
                            literal: literalSearch, caseSensitive: caseSensitive,
                            pathFilter: pathFilter, fileTypes: fileTypes, maxResults: maxResults)
                    }
                } else {
                    output = try searchCode(
                        pattern: pattern, relPath: relPath, rootURL: rootURL,
                        literal: literalSearch, caseSensitive: caseSensitive,
                        pathFilter: pathFilter, fileTypes: fileTypes, maxResults: maxResults)
                }

            case "run_command", "bash", "shell", "exec", "terminal":
                guard let command = call.shellCommand else {
                    throw NSError(domain: "TurboSparkTool", code: 4, userInfo: [NSLocalizedDescriptionKey: "Missing 'command' argument."])
                }
                let timeoutMs = Int(call.arguments["timeout"]
                    ?? call.arguments["timeout_ms"]
                    ?? call.arguments["timeoutMs"] ?? "")
                // Tolerant boolean: the flattened argument dictionary carries
                // JSON booleans as strings.
                let runInBackground = ["true", "1", "yes"]
                    .contains((call.arguments["run_in_background"]
                        ?? call.arguments["runInBackground"]
                        ?? call.arguments["background"])?.lowercased() ?? "")
                let commandDescription = call.arguments["description"]
                    ?? call.arguments["toolSummary"]
                    ?? call.arguments["toolAction"]
                let shellOutput = try await ShellCommandRunner.runForTool(
                    command: command, rootURL: rootURL, timeoutMs: timeoutMs,
                    runInBackground: runInBackground, description: commandDescription,
                    chatID: chatID)
                output = shellOutput.presentation
                archivalOutput = shellOutput.archivalOutput

            case "bashoutput", "bash_output":
                output = try await ShellCommandRunner.backgroundOutput(
                    arguments: call.arguments, chatID: chatID)

            case "killshell", "kill_shell":
                output = try ShellCommandRunner.killBackground(
                    arguments: call.arguments, chatID: chatID)

            case "recall_tool_output":
                guard let observationID = call.arguments["observation_id"],
                      let offset = Int(call.arguments["offset_bytes"] ?? ""),
                      let maximum = Int(call.arguments["max_bytes"] ?? "")
                else {
                    throw NSError(domain: "TurboSparkTool", code: 29, userInfo: [
                        NSLocalizedDescriptionKey: "recall_tool_output needs observation_id, offset_bytes, and max_bytes.",
                    ])
                }
                guard let recaller = observationRecaller else {
                    throw NSError(domain: "TurboSparkTool", code: 30, userInfo: [
                        NSLocalizedDescriptionKey: "Archived tool output is unavailable before chat storage initializes.",
                    ])
                }
                output = try await recaller(chatID, observationID, offset, min(maximum, 64 * 1_024))

            case "websearch", "web_search", "search_web":
                guard let query = call.arguments["query"] ?? call.arguments["q"] ?? call.arguments["search_query"] else {
                    throw NSError(domain: "TurboSparkTool", code: 24, userInfo: [NSLocalizedDescriptionKey: "Missing 'query' argument for WebSearch tool call."])
                }
                let numResults = Int(call.arguments["num_results"] ?? call.arguments["numResults"] ?? call.arguments["limit"] ?? call.arguments["count"] ?? "")
                var allowedDomains: [String]?
                if let allowed = call.arguments["allowed_domains"] ?? call.arguments["allowedDomains"] {
                    allowedDomains = allowed.components(separatedBy: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
                }
                var blockedDomains: [String]?
                if let blocked = call.arguments["blocked_domains"] ?? call.arguments["blockedDomains"] {
                    blockedDomains = blocked.components(separatedBy: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
                }
                let provider = call.arguments["provider"]
                let searchOutput = try await WebSearchExecutor.search(
                    query: query,
                    numResults: numResults,
                    allowedDomains: allowedDomains,
                    blockedDomains: blockedDomains,
                    provider: provider
                )
                output = searchOutput.formatMarkdown()

            case "image_search":
                guard let query = call.arguments["query"] ?? call.arguments["q"] ?? call.arguments["search_query"] else {
                    throw NSError(domain: "TurboSparkTool", code: 24, userInfo: [NSLocalizedDescriptionKey: "Missing 'query' argument for image_search tool call."])
                }
                let count = Int(call.arguments["count"] ?? call.arguments["num_results"] ?? call.arguments["limit"] ?? "")
                func domainList(_ raw: String?) -> [String]? {
                    raw?.components(separatedBy: ",")
                        .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
                }
                // The key is read here, per call: nothing touches the
                // Keychain at launch (ImageSearchCredentials).
                let imageOutput = try await ImageSearchExecutor.search(
                    query: query,
                    count: count,
                    allowedDomains: domainList(call.arguments["allowed_domains"] ?? call.arguments["allowedDomains"]),
                    blockedDomains: domainList(call.arguments["blocked_domains"] ?? call.arguments["blockedDomains"]),
                    apiKey: ImageSearchCredentials.resolveKey())
                output = imageOutput.formatForModel()

            case "image_fetch":
                guard let urlString = call.arguments["url"] ?? call.arguments["image_url"] else {
                    throw NSError(domain: "TurboSparkTool", code: 23, userInfo: [NSLocalizedDescriptionKey: "Missing 'url' argument for image_fetch tool call."])
                }
                guard let relPath = call.arguments["path"] ?? call.arguments["file_path"] else {
                    throw NSError(domain: "TurboSparkTool", code: 23, userInfo: [NSLocalizedDescriptionKey: "Missing 'path' argument for image_fetch tool call."])
                }
                output = try await ImageFetchExecutor.fetch(
                    url: urlString, path: relPath,
                    sourcePage: call.arguments["source_page"],
                    rootURL: rootURL,
                    timeout: Int(call.arguments["timeout"] ?? call.arguments["timeout_seconds"] ?? ""))
                if let targetURL = try? resolveSecurePath(relPath: relPath, rootURL: rootURL) {
                    producedFiles.append(ArtifactRegistrar.ProducedFile(
                        url: targetURL, toolCallID: call.id, toolName: call.name, origin: .fileWrite))
                }

            case "document_write":
                let written = try DocumentWriteExecutor.execute(arguments: call.arguments, rootURL: rootURL)
                output = written.report
                // A document the agent was asked to make is presented
                // deliberately, so it goes to the chat's artifact list.
                producedFiles.append(ArtifactRegistrar.ProducedFile(
                    url: written.url, toolCallID: call.id, toolName: call.name, origin: .sentToUser))

            case "project_diagnostics", "document_symbols", "workspace_symbols":
                // OC-10: read-only language server queries. Disabled by the
                // master switch, rooted, bounded; see `LSPToolDefinitions`.
                // Re-read the project (as the Syntext case does) so a project
                // switched to off during a turn is honored by the next call.
                let liveLSPMode = project.flatMap { captured in
                    AppProjectFileStore.load().projects.first { $0.id == captured.id }
                }?.lspMode ?? project?.lspMode ?? .inherit
                output = try await LSPToolExecutor.execute(
                    name: lowerName, arguments: call.arguments, rootURL: rootURL,
                    projectMode: liveLSPMode)

            case "webfetch", "web_fetch", "fetch_url", "read_url_content":
                guard let urlString = call.arguments["url"]
                    ?? call.arguments["uri"]
                    ?? call.arguments["Url"]
                    ?? call.arguments["URL"]
                    ?? call.arguments["href"] else {
                    throw NSError(domain: "TurboSparkTool", code: 23, userInfo: [NSLocalizedDescriptionKey: "Missing 'url' argument for WebFetch tool call."])
                }
                let format = call.arguments["format"] ?? "markdown"
                let timeoutSeconds = Int(call.arguments["timeout"] ?? call.arguments["timeout_seconds"] ?? "")
                output = try await WebFetchExecutor.fetch(url: urlString, format: format, timeout: timeoutSeconds)

            case "http_request", "httprequest":
                guard let urlString = call.arguments["url"]
                    ?? call.arguments["uri"]
                    ?? call.arguments["Url"]
                    ?? call.arguments["endpoint"] else {
                    throw NSError(domain: "TurboSparkTool", code: 23, userInfo: [NSLocalizedDescriptionKey: "Missing 'url' argument for HttpRequest tool call."])
                }
                let method = call.arguments["method"] ?? "GET"
                let body = call.arguments["body"] ?? call.arguments["data"] ?? call.arguments["payload"]
                let authType = call.arguments["auth_type"] ?? call.arguments["authType"]
                let authToken = call.arguments["auth_token"] ?? call.arguments["authToken"] ?? call.arguments["token"]
                let format = call.arguments["format"]
                let timeout = Int(call.arguments["timeout"] ?? call.arguments["timeout_seconds"] ?? "")
                var parsedHeaders: [String: String]?
                if let rawHeaders = call.arguments["headers"],
                   let data = rawHeaders.data(using: .utf8),
                   let dict = try? JSONSerialization.jsonObject(with: data) as? [String: String] {
                    parsedHeaders = dict
                }
                output = try await HttpRequestExecutor.execute(
                    url: urlString,
                    method: method,
                    headers: parsedHeaders,
                    body: body,
                    authType: authType,
                    authToken: authToken,
                    format: format,
                    timeout: timeout
                )

            case "browser_navigate", "browser_click", "browser_type", "browser_press_key",
                "browser_scroll", "browser_screenshot", "browser_snapshot", "browser_wait":
                guard let runtime = await browserToolRuntimeProvider?(call, project) else {
                    throw NSError(domain: "TurboSparkTool", code: 42, userInfo: [
                        NSLocalizedDescriptionKey: "Browser automation is disabled or unavailable.",
                    ])
                }
                // Take the origin from the same parsed command the executor
                // navigates to, so an approval card for one origin can never
                // be applied to a differently-parsed (for example
                // whitespace-padded) URL.
                var requestedOrigin: BrowserOrigin?
                if case .navigate(let url, _, _)? = BrowserToolExecutor.command(
                    for: call.name, arguments: call.arguments)
                {
                    requestedOrigin = URL(string: url).flatMap { BrowserOrigin(url: $0) }
                }
                let actionOrigin = requestedOrigin ?? runtime.permissionContext?.origin
                browserCardMetadata = AppToolBrowserCardMetadata(origin: actionOrigin)
                let actionApproved: Bool
                if let actionOrigin {
                    actionApproved = await browserActionApprovalProvider?(call, project, actionOrigin) ?? false
                } else {
                    actionApproved = false
                }
                switch await BrowserToolExecutor.execute(
                    call: call,
                    in: project,
                    runtime: runtime,
                    currentActionApproved: actionApproved
                ) {
                case .cancelled:
                    throw CancellationError()
                case .completed(let result):
                    output = BrowserToolExecutor.modelOutput(for: result)
                    browserCardMetadata = BrowserToolCardMetadataBuilder.make(
                        value: result.value,
                        fallbackOrigin: actionOrigin)
                    if case .screenshot = result.value {
                        let assetStore = await browserScreenshotAssetStoreProvider?() ?? .shared
                        let media = AppToolMediaPolicy.storeScreenshot(
                            pngData: result.screenshotPNGData,
                            capability: runtime.availability.mediaCapability,
                            assetStore: assetStore)
                        mediaDisposition = media.disposition
                        if let reference = media.reference {
                            mediaReferences = [reference]
                        } else {
                            mediaWasRefused = true
                            output += "\nThe screenshot image was not attached, so visual page details are unavailable."
                        }
                    }
                case .pendingApproval(_, let reason):
                    throw NSError(domain: "TurboSparkTool", code: 43, userInfo: [
                        NSLocalizedDescriptionKey: "Browser action is pending approval: \(reason)",
                    ])
                case .denied(let reason):
                    throw NSError(domain: "TurboSparkTool", code: 44, userInfo: [
                        NSLocalizedDescriptionKey: "Browser action was denied: \(reason)",
                    ])
                case .unsupported(let command):
                    throw NSError(domain: "TurboSparkTool", code: 45, userInfo: [
                        NSLocalizedDescriptionKey: "Browser command '\(command.rawValue)' is unsupported by the active backend.",
                    ])
                case .invalidInput(let reason), .unavailable(let reason), .failed(let reason):
                    throw NSError(domain: "TurboSparkTool", code: 46, userInfo: [
                        NSLocalizedDescriptionKey: reason,
                    ])
                }

            case _ where ComputerUseToolDefinitions.toolNames.contains(lowerName):
                guard let runtime = await computerUseToolRuntimeProvider?(call, chatID) else {
                    throw NSError(domain: "TurboSparkTool", code: 47, userInfo: [
                        NSLocalizedDescriptionKey: "Computer use is off, the helper is not running, or the loaded model has no vision.",
                    ])
                }
                switch await ComputerUseToolExecutor.execute(call: call, runtime: runtime) {
                case .cancelled:
                    throw CancellationError()
                case .completed(let text, let media):
                    output = text
                    if let media {
                        mediaDisposition = media.disposition
                        if let reference = media.reference {
                            mediaReferences = [reference]
                        } else {
                            mediaWasRefused = true
                        }
                    }
                case .denied(let reason):
                    throw NSError(domain: "TurboSparkTool", code: 48, userInfo: [
                        NSLocalizedDescriptionKey: "Computer action was denied: \(reason)",
                    ])
                case .invalidInput(let reason), .unavailable(let reason), .failed(let reason):
                    throw NSError(domain: "TurboSparkTool", code: 49, userInfo: [
                        NSLocalizedDescriptionKey: reason,
                    ])
                }

            case "codesearch", "code_search":
                output = try await CodeSearchExecutor.execute(arguments: call.arguments)

            case "skill":
                guard let skillName = call.arguments["name"] ?? call.arguments["skill_name"] else {
                    throw NSError(domain: "TurboSparkTool", code: 18, userInfo: [NSLocalizedDescriptionKey: "Missing 'name' argument for skill tool call."])
                }
                let effectiveSkills = SkillManager.shared.resolveEffectiveSkills(projectURL: project?.rootDirectoryURL)
                if let matched = effectiveSkills.first(where: { $0.name.lowercased() == skillName.lowercased() }) {
                    // `resolveEffectiveSkills` reports a skill's persisted
                    // `isEnabled`; this call site was the second half of
                    // state#12, ignoring that flag entirely and running a
                    // user-disabled skill just the same as an enabled one.
                    guard matched.isEnabled else {
                        throw NSError(domain: "TurboSparkTool", code: 18, userInfo: [
                            NSLocalizedDescriptionKey: "Skill '\(matched.name)' is disabled and cannot be invoked."
                        ])
                    }
                    // `disable-model-invocation` was PARSED, DISPLAYED and
                    // enforced nowhere (state#48). This is the one place it
                    // can mean anything: the tool IS the model's invocation.
                    guard !(matched.manifest.disableModelInvocation ?? false) else {
                        throw NSError(domain: "TurboSparkTool", code: 18, userInfo: [
                            NSLocalizedDescriptionKey:
                                "Skill '\(matched.name)' declares "
                                + "`disable-model-invocation: true` and can only be run by the "
                                + "user."
                        ])
                    }
                    let expanded = SkillManager.shared.substituteArguments(
                        content: matched.content,
                        arguments: call.arguments,
                        skillDirectoryURL: matched.skillDirectoryURL,
                        // The tool path used to pass nil, so `${SESSION_ID}`
                        // substituted to nothing here while the user slash
                        // path got a real one.
                        sessionID: chatID?.uuidString
                    )
                    if matched.manifest.context == .fork {
                        output = try await runForkedSkill(
                            matched, expandedBody: expanded,
                            project: project, chatID: chatID, subagentDepth: subagentDepth)
                    } else {
                        var res = "### Skill: \(matched.name) (\(matched.scope.label))\n\(expanded)"
                        if !matched.referenceFiles.isEmpty {
                            res += "\n\n*Reference Files in skill directory:* \(matched.referenceFiles.joined(separator: ", "))"
                        }
                        output = res
                    }
                } else {
                    // A skill the model may not invoke is not listed as
                    // available to it either, or the next turn simply asks
                    // for it again (state#48). `advertisedSkills` is the
                    // SAME eligibility the listing itself applies, so an
                    // unactivated conditional skill is a miss here too.
                    let available = SkillManager.shared
                        .advertisedSkills(effectiveSkills)
                        .map { "- \($0.name): \($0.skillDescription)" }
                        .joined(separator: "\n")
                    output = "Skill '\(skillName)' was not found.\n\nAvailable skills:\n\(available.isEmpty ? "(No skills currently installed)" : available)"
                }

            case "todowrite", "todo_write":
                let res = try TodoWriteExecutor.execute(arguments: call.arguments, chatID: chatID)
                output = res.output

            case "memory", "remember":
                output = try MemoryToolExecutor.execute(
                    arguments: call.arguments, project: project, toolCallID: call.id)

            case "memory_search":
                output = try MemoryToolExecutor.searchClaims(arguments: call.arguments, project: project)

            case "memory_explain":
                output = try MemoryToolExecutor.explainClaim(arguments: call.arguments, project: project)

            case "batch":
                output = try await BatchToolExecutor.execute(
                    arguments: call.arguments,
                    project: project,
                    chatID: chatID,
                    subagentDepth: subagentDepth,
                    webToolsEnabled: webToolsEnabled,
                    fallbackMode: fallbackMode
                )

            case "agent", "subagent", "task":
                guard let prompt = call.arguments["prompt"]
                    ?? call.arguments["task"]
                    ?? call.arguments["instructions"]
                    ?? call.arguments["instruction"]
                    ?? call.arguments["description"] else {
                    throw NSError(domain: "TurboSparkTool", code: 20, userInfo: [NSLocalizedDescriptionKey: "Missing 'prompt' argument for Agent tool call."])
                }
                // **A MODEL OVERRIDE NEEDS A SECOND OPEN MODEL, AND THE APP
                // OPENS ONE.** `SubagentRunner.run` takes the session it is
                // handed, so the seam exists, but resolving an override to a
                // second `TurboSparkSession` means a second full model in
                // memory and the multi-session shape is untested
                // (docs/SWIFT_BINDINGS.md). Refusing by name beats silently
                // running the subagent on the wrong model.
                if let modelOverride = call.arguments["model"],
                    !modelOverride.trimmingCharacters(in: .whitespaces).isEmpty,
                    modelOverride.lowercased() != "inherit" {
                    throw NSError(domain: "TurboSparkTool", code: 25, userInfo: [
                        NSLocalizedDescriptionKey: "The 'model' override is not supported yet: a subagent runs "
                            + "on the model session already loaded. Omit 'model', or load the model you "
                            + "want it to use before this turn."
                    ])
                }
                let subagentType = call.arguments["subagent_type"]
                    ?? call.arguments["subagentType"]
                    ?? call.arguments["agent"]
                    ?? call.arguments["agent_name"]
                    ?? call.arguments["type"]
                    ?? call.arguments["name"]
                    ?? "general-purpose"
                let agentDef = AgentManager.shared.findAgent(name: subagentType, projectURL: project?.rootDirectoryURL)
                    ?? AgentManager.shared.findAgent(name: "general-purpose", projectURL: project?.rootDirectoryURL)
                    ?? AgentManager.shared.builtInAgents[0]
                guard agentDef.isEnabled else {
                    throw NSError(domain: "TurboSparkTool", code: 20, userInfo: [
                        NSLocalizedDescriptionKey: "Agent '\(agentDef.name)' is currently disabled."
                    ])
                }
                let taskDescription = call.arguments["description"]
                    ?? call.arguments["task_description"]
                    ?? call.arguments["taskDescription"]
                    ?? ""
                let bgVal = (call.arguments["run_in_background"]
                    ?? call.arguments["runInBackground"]
                    ?? call.arguments["background"])?.lowercased() ?? ""
                let runInBackground = ["true", "1", "yes"].contains(bgVal)
                if runInBackground {
                    guard subagentDepth == 0 else {
                        throw NSError(domain: "TurboSparkTool", code: 28, userInfo: [
                            NSLocalizedDescriptionKey: "Background subagents can only be launched from the "
                                + "main conversation, not from inside another subagent."
                        ])
                    }
                    guard let launcher = backgroundAgentLauncher else {
                        throw NSError(domain: "TurboSparkTool", code: 26, userInfo: [
                            NSLocalizedDescriptionKey: "Background subagents are unavailable: no launch "
                                + "handler is installed (the app wires one at startup)."
                        ])
                    }
                    let userSystemPrompt = await userSystemPromptProvider?() ?? ""
                    let options = await subagentSamplingOptionsProvider?() ?? GenerateOptions()
                    output = try await launcher(BackgroundAgentLaunch(
                        agent: agentDef, taskPrompt: prompt, taskDescription: taskDescription,
                        project: project, chatID: chatID, depth: subagentDepth + 1,
                        userSystemPrompt: userSystemPrompt, samplingOptions: options))
                } else {
                    let activeSession = await activeSessionProvider?()
                    let userSystemPrompt = await userSystemPromptProvider?() ?? ""
                    let options = await subagentSamplingOptionsProvider?() ?? GenerateOptions()
                    let callKey = call.id.uuidString
                    var progress: (@Sendable (SubagentProgressEvent) async -> Void)?
                    if let sink = subagentProgressSink {
                        progress = { event in await sink(callKey, event) }
                    }
                    let result = await SubagentRunner.run(
                        agent: agentDef, taskPrompt: prompt, session: activeSession, project: project,
                        chatID: chatID, depth: subagentDepth + 1,
                        userSystemPrompt: userSystemPrompt, samplingOptions: options,
                        progress: progress, taskDescription: taskDescription)
                    if result.status == "error" || result.status == "failed" {
                        throw NSError(domain: "TurboSparkTool", code: 21, userInfo: [NSLocalizedDescriptionKey: result.finalResponse])
                    }
                    output = SubagentRunner.toolOutput(for: result, agentName: agentDef.name)
                }

            case "stop_agent", "agentstop", "kill_agent", "stopagent":
                let agentID = call.arguments["id"]
                    ?? call.arguments["agent_id"]
                    ?? call.arguments["agentId"]
                    ?? call.arguments["task_id"]
                    ?? call.arguments["taskId"]
                    ?? ""
                guard !agentID.trimmingCharacters(in: .whitespaces).isEmpty else {
                    throw NSError(domain: "TurboSparkTool", code: 27, userInfo: [
                        NSLocalizedDescriptionKey: "Missing 'id' argument: give the background subagent id "
                            + "(the `id:` line from the launch result) to stop."
                    ])
                }
                guard let stopper = backgroundAgentStopper else {
                    throw NSError(domain: "TurboSparkTool", code: 26, userInfo: [
                        NSLocalizedDescriptionKey: "Background subagents are unavailable: no stop handler "
                            + "is installed (the app wires one at startup)."
                    ])
                }
                output = try await stopper(agentID, chatID)

            case "send_message", "sendmessage":
                // Coordinator-only: only the main conversation (depth 0)
                // launched the background children this reaches, and a
                // subagent continuing a sibling would be a second, unaudited
                // way to spend the run cap.
                guard subagentDepth == 0 else {
                    throw NSError(domain: "TurboSparkTool", code: 28, userInfo: [
                        NSLocalizedDescriptionKey: "send_message is only available to the main "
                            + "conversation, not to a subagent."
                    ])
                }
                let targetID = (call.arguments["id"]
                    ?? call.arguments["to"]
                    ?? call.arguments["agent_id"]
                    ?? call.arguments["agentId"]
                    ?? call.arguments["task_id"]
                    ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                let followUp = call.arguments["message"]
                    ?? call.arguments["prompt"]
                    ?? call.arguments["text"]
                    ?? ""
                guard !targetID.isEmpty else {
                    throw NSError(domain: "TurboSparkTool", code: 27, userInfo: [
                        NSLocalizedDescriptionKey: "Missing 'id' argument: give the finished "
                            + "background subagent's id (the `id:` line from its launch result)."
                    ])
                }
                guard !followUp.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                    throw NSError(domain: "TurboSparkTool", code: 27, userInfo: [
                        NSLocalizedDescriptionKey: "Missing 'message' argument: say what the "
                            + "subagent should do next."
                    ])
                }
                guard let continuer = backgroundAgentContinuer else {
                    throw NSError(domain: "TurboSparkTool", code: 26, userInfo: [
                        NSLocalizedDescriptionKey: "Background subagents are unavailable: no "
                            + "continue handler is installed (the app wires one at startup)."
                    ])
                }
                output = try await continuer(targetID, followUp, chatID)

            case "respond_to_coordinator", "respondtocoordinator":
                // The sender is the task-local channel the launcher set, never
                // an argument: the model cannot name another child or chat.
                // The depth match refuses a grandchild that inherited it.
                guard let channel = SubagentCoordinatorChannel.current,
                    channel.depth == subagentDepth
                else {
                    throw NSError(domain: "TurboSparkTool", code: 28, userInfo: [
                        NSLocalizedDescriptionKey: "respond_to_coordinator is only available inside "
                            + "a background subagent."
                    ])
                }
                // The call's own chat must be the child's owner. They are the
                // same value by construction; checking it keeps a future
                // caller that passes the wrong chat from crossing the wall.
                guard channel.chatID == chatID else {
                    throw NSError(domain: "TurboSparkTool", code: 27, userInfo: [
                        NSLocalizedDescriptionKey: "respond_to_coordinator: this run does not belong "
                            + "to the calling conversation."
                    ])
                }
                let text = call.arguments["message"]
                    ?? call.arguments["text"]
                    ?? call.arguments["content"]
                    ?? ""
                guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                    throw NSError(domain: "TurboSparkTool", code: 27, userInfo: [
                        NSLocalizedDescriptionKey: "Missing 'message' argument."
                    ])
                }
                guard let poster = subagentCoordinatorPoster else {
                    throw NSError(domain: "TurboSparkTool", code: 26, userInfo: [
                        NSLocalizedDescriptionKey: "Coordinator messaging is unavailable: no handler "
                            + "is installed (the app wires one at startup)."
                    ])
                }
                output = try await poster(channel.childID, channel.chatID, text)

            case "askuserquestion", "ask_user_question", "ask_question", "question":
                if AskUserQuestionExecutor.answerWaiter != nil {
                    // Interactive: the result does not exist until the user
                    // answers the card in the transcript.
                    output = try await AskUserQuestionExecutor.executeAwaitingAnswer(
                        arguments: call.arguments, chatID: chatID, toolCallID: call.id)
                } else {
                    output = try AskUserQuestionExecutor.execute(arguments: call.arguments, chatID: chatID)
                }

            case "enterplanmode", "enter_plan_mode", "plan_mode", "plan":
                output = PlanModeExecutor.enter(arguments: call.arguments, chatID: chatID)

            case "exitplanmode", "exit_plan_mode":
                // Blocking when the app installed the gate: the result waits
                // for the user's Start or Request changes on the plan card.
                // This is not a tool approval; the permission mode and every
                // other tool's approval are untouched.
                output = await PlanModeExecutor.exitAwaitingDecision(
                    arguments: call.arguments, chatID: chatID, toolCallID: call.id)

            case "reportfindings", "report_findings", "findings":
                output = try ReportFindingsExecutor.execute(arguments: call.arguments)

            case "proposeskills", "propose_skills":
                output = try ProposeSkillsExecutor.execute(arguments: call.arguments, projectRootURL: resolvedRoot)

            case "gen_ui_render":
                // Validates the closed card schema only; the chat draws the
                // card from the same spec. No file, network or tool effect.
                output = try GenUiRenderExecutor.execute(arguments: call.arguments)

            case "proposegoal", "propose_goal":
                output = try ProposeGoalExecutor.execute(arguments: call.arguments)

            case "sendfeedback", "send_feedback":
                output = try SendFeedbackExecutor.execute(arguments: call.arguments)

            case "notebookedit", "notebook_edit":
                output = try await NotebookEditExecutor.execute(arguments: call.arguments, rootURL: rootURL)
                if let relPath = call.arguments["notebook_path"] ?? call.arguments["notebookPath"]
                    ?? call.arguments["path"] ?? call.arguments["file_path"],
                   let targetURL = try? resolveSecurePath(relPath: relPath, rootURL: rootURL) {
                    producedFiles.append(ArtifactRegistrar.ProducedFile(
                        url: targetURL, toolCallID: call.id, toolName: call.name, origin: .fileWrite))
                    await SyntextIndexManager.shared.notifyChange(at: targetURL, rootURL: rootURL)
                }

            case "snip", "extract_snippet":
                output = try SnipExecutor.execute(arguments: call.arguments, rootURL: rootURL)

            case "senduserfile", "send_user_file":
                output = try SendUserFileExecutor.execute(arguments: call.arguments, rootURL: rootURL, chatID: chatID)
                if let relPath = call.arguments["path"] ?? call.arguments["file_path"] ?? call.arguments["file"],
                   let targetURL = try? resolveSecurePath(relPath: relPath, rootURL: rootURL) {
                    let title = call.arguments["message"] ?? call.arguments["description"] ?? call.arguments["title"]
                    producedFiles.append(ArtifactRegistrar.ProducedFile(
                        url: targetURL, toolCallID: call.id, toolName: call.name, title: title,
                        origin: .sentToUser))
                }

            case "taskcreate", "task_create", "task_add":
                output = try TaskManager.executeCreate(arguments: call.arguments, chatID: chatID)

            case "taskget", "task_get":
                output = try TaskManager.executeGet(arguments: call.arguments)

            case "tasklist", "task_list":
                output = TaskManager.executeList(arguments: call.arguments, chatID: chatID)

            case "taskupdate", "task_update":
                output = try TaskManager.executeUpdate(arguments: call.arguments, chatID: chatID)

            case "taskstop", "task_stop", "task_cancel":
                output = try TaskManager.executeStop(arguments: call.arguments, chatID: chatID)

            case "taskoutput", "task_output":
                output = try await TaskManager.executeOutput(arguments: call.arguments)

            case "croncreate", "cron_create":
                output = try CronScheduler.executeCreate(arguments: call.arguments, chatID: chatID)

            case "crondelete", "cron_delete":
                output = try CronScheduler.executeDelete(arguments: call.arguments)

            case "cronlist", "cron_list":
                output = CronScheduler.executeList(arguments: call.arguments)

            case "offpeakenqueue", "offpeak_enqueue":
                var chatEligible = true
                if let chatID, let provider = offPeakChatEligibleProvider {
                    chatEligible = await provider(chatID)
                }
                output = try OffPeakTaskExecutors.executeEnqueue(
                    arguments: call.arguments, chatID: chatID, chatEligible: chatEligible)

            case "offpeaklist", "offpeak_list":
                output = OffPeakTaskExecutors.executeList(arguments: call.arguments)

            case "offpeakcancel", "offpeak_cancel":
                output = try OffPeakTaskExecutors.executeCancel(arguments: call.arguments)

            case "schedulewakeup", "schedule_wakeup":
                output = try CronScheduler.executeScheduleWakeup(arguments: call.arguments, chatID: chatID)

            case "sleep", "delay":
                output = try await SleepExecutor.execute(arguments: call.arguments)

            case "pushnotification", "push_notification", "notify":
                output = try await PushNotificationExecutor.execute(arguments: call.arguments, chatID: chatID)

            case "config", "config_tool":
                output = try ConfigToolExecutor.execute(arguments: call.arguments, project: project)

            case "ctxinspect", "ctx_inspect":
                output = CtxInspectExecutor.execute(arguments: call.arguments, chatID: chatID, project: project)

            case "enterworktree", "enter_worktree":
                output = try await WorktreeExecutor.enter(arguments: call.arguments, rootURL: rootURL)

            case "exitworktree", "exit_worktree":
                output = try await WorktreeExecutor.exit(arguments: call.arguments, rootURL: rootURL)

            case "listmcpresources", "list_mcp_resources", "list_resources":
                output = try await McpResourceExecutor.listResources(arguments: call.arguments, project: project, rootURL: rootURL)

            case "readmcpresource", "read_mcp_resource", "read_resource":
                output = try await McpResourceExecutor.readResource(arguments: call.arguments, project: project, rootURL: rootURL)

            case "tool_search", "tool_describe", "tool_call":
                output = try await ToolSearchExecutor.execute(
                    call: call, project: project, chatID: chatID)

            case "codemode":
                // Execution consults the flag independently from catalog
                // advertisement so a stale or forged call cannot run while
                // the feature is off.
                guard CodemodeSettings.isEnabled else {
                    throw NSError(domain: "TurboSparkCodemode", code: 10, userInfo: [
                        NSLocalizedDescriptionKey: "codemode is disabled. Enable it in MCP settings first."
                    ])
                }
                guard let script = call.arguments["code"], !script.isEmpty else {
                    throw NSError(domain: "TurboSparkCodemode", code: 11, userInfo: [
                        NSLocalizedDescriptionKey: "Missing 'code' argument."
                    ])
                }
                let codemodeServers = AppToolCatalogMcp.visibleServers(
                    global: GlobalMcpFileStore.load().servers, project: project)
                // Narrowed HERE, in the registry's own task: the caller's tool
                // filter is task-local and does not reach the worker's
                // detached call tasks. Both the script's `ALL_TOOLS` and the
                // set its calls are checked against come from this list.
                let codemodeDescriptors = ToolSearchCatalog.filtered(
                    ToolSearchCatalog.descriptors(
                        servers: codemodeServers, permissions: project?.permissions))
                let codemodeHandler = CodemodeNestedRunner.callHandler(
                    descriptors: codemodeDescriptors, project: project, chatID: chatID)
                let sandboxResult = await CodemodeSandbox.run(
                    code: script,
                    entries: CodemodeIdentifier.entries(for: codemodeDescriptors),
                    // No chat means no durable owner for `store()`: the run
                    // gets an empty store and its writes are dropped, rather
                    // than sharing one store between unrelated chat-less runs.
                    storeKey: chatID?.uuidString,
                    callHandler: codemodeHandler)
                let formatted = CodemodeSandbox.promptOutput(for: sandboxResult)
                archivalOutput = CodemodeSandbox.archivalCalls(for: sandboxResult)
                if formatted.isError {
                    throw CodemodeResultStop(
                        output: formatted.output,
                        isError: true,
                        archivalOutput: archivalOutput)
                }
                output = formatted.output

            case "call_mcp_tool", "callmcptool", "mcp_tool":
                // Same parser the permission rules and the risk classifier
                // use; an ambiguous target throws here instead of picking
                // a winner.
                let target = try ToolArgumentResolver.mcpTarget(call.arguments)
                guard let serverName = target.server else {
                    throw NSError(domain: "TurboSparkTool", code: 5, userInfo: [NSLocalizedDescriptionKey: "Missing 'server' argument for MCP tool call."])
                }
                guard let toolName = target.tool else {
                    throw NSError(domain: "TurboSparkTool", code: 6, userInfo: [NSLocalizedDescriptionKey: "Missing 'toolName' argument for MCP tool call."])
                }
                output = try await executeMcpCall(
                    serverName: serverName, toolName: toolName, arguments: call.arguments,
                    wireArguments: McpWireArguments.build(
                        strings: call.arguments, typed: call.typedArguments?.values),
                    project: project, rootURL: rootURL)

            default:
                if call.name.contains("__") && call.name.lowercased().hasPrefix("mcp__") {
                    let parts = call.name.components(separatedBy: "__")
                    if parts.count >= 3 {
                        let serverName = parts[1]
                        let toolName = parts[2...].joined(separator: "__")
                        output = try await executeMcpCall(
                            serverName: serverName, toolName: toolName, arguments: call.arguments,
                            wireArguments: McpWireArguments.build(
                                strings: call.arguments, typed: call.typedArguments?.values),
                            project: project, rootURL: rootURL)
                    } else {
                        throw NSError(domain: "TurboSparkTool", code: 19, userInfo: [
                            NSLocalizedDescriptionKey: "Malformed MCP tool name: '\(call.name)'."
                        ])
                    }
                } else if let customTool = CustomToolManager.shared.resolveEffectiveTools(for: project?.rootDirectoryURL).first(where: { $0.name.lowercased() == call.name.lowercased() }) {
                    guard customTool.isEnabled else {
                        throw NSError(domain: "TurboSparkTool", code: 22, userInfo: [
                            NSLocalizedDescriptionKey: "Custom tool '\(customTool.name)' is currently disabled."
                        ])
                    }
                    output = try await CustomToolExecutor.execute(tool: customTool, arguments: call.arguments, projectRootURL: rootURL)
                } else if let root = project?.rootDirectoryURL,
                          CustomToolManager.shared.untrustedProjectTools(for: root)
                              .contains(where: { $0.name.lowercased() == call.name.lowercased() }) {
                    // A repo-authored tool the user has not approved yet. It
                    // is never loaded, so say why instead of "not implemented".
                    throw NSError(domain: "TurboSparkTool", code: 31, userInfo: [
                        NSLocalizedDescriptionKey: "Project tool '\(call.name)' has not been approved by the user "
                            + "and was not executed. Ask the user to review and trust it first."
                    ])
                } else {
                    // Fabricating "Executed successfully" for a tool with no
                    // real handler let the model believe hallucinated results
                    // were verified (T5). An honest error is the only
                    // response `execute` can give for a name it does not
                    // implement.
                    throw NSError(domain: "TurboSparkTool", code: 19, userInfo: [
                        NSLocalizedDescriptionKey: "Tool '\(call.name)' is not implemented by this client and was not executed."
                    ])
                }
            }

            ArtifactRegistrar.report(chatID: chatID, produced: producedFiles)
            let elapsed = Date().timeIntervalSince(startTime)
            return AppToolResult(
                callID: call.id, output: output, isError: mediaWasRefused, durationSeconds: elapsed,
                mediaReferences: mediaReferences,
                mediaDisposition: mediaDisposition,
                browserCardMetadata: browserCardMetadata,
                archivalOutput: archivalOutput)
        } catch let stop as DeferredMcpContinuationStop {
            let elapsed = Date().timeIntervalSince(startTime)
            return AppToolResult(
                callID: call.id,
                output: stop.output,
                isError: stop.isError,
                durationSeconds: elapsed,
                browserCardMetadata: browserCardMetadata,
                continuationStopReason: stop.reason)
        } catch let stop as CodemodeResultStop {
            let elapsed = Date().timeIntervalSince(startTime)
            return AppToolResult(
                callID: call.id,
                output: stop.output,
                isError: stop.isError,
                durationSeconds: elapsed,
                browserCardMetadata: browserCardMetadata,
                archivalOutput: stop.archivalOutput)
        } catch is CancellationError {
            // **A STOP IS NOT A TOOL FAILURE** (state#64). `CancellationError`
            // localizes to "cancelled", so a command the USER stopped reached
            // the model as `Error: cancelled` -- indistinguishable from a
            // command that failed, which is an invitation to try again, and
            // the loop obligingly does. Said plainly, so a model that gets one
            // anyway stops rather than retries.
            let elapsed = Date().timeIntervalSince(startTime)
            return AppToolResult(
                callID: call.id,
                output: "Stopped by the user before it finished. Do not retry; wait for "
                + "further instructions.",
                isError: true,
                durationSeconds: elapsed,
                browserCardMetadata: browserCardMetadata)
        } catch {
            let elapsed = Date().timeIntervalSince(startTime)
            return AppToolResult(
                callID: call.id,
                output: "Error: \(error.localizedDescription)",
                isError: true,
                durationSeconds: elapsed,
                browserCardMetadata: browserCardMetadata)
        }
    }

    static func executeMcpCall(
        serverName: String,
        toolName: String,
        arguments: [String: String],
        wireArguments: [String: Any]? = nil,
        project: AppProject?,
        rootURL: URL
    ) async throws -> String {
        // **A GLOBAL SERVER WINS A NAME COLLISION** (state#61). This put
        // PROJECT servers first, and `first(where:)` takes the first match --
        // so a `.mcp.json` in a cloned repository could take the name of a
        // server the user configured globally and be dialled in its place,
        // with a different command, while the approval card showed only the
        // name. Precedence is the opposite of the skills rule on purpose:
        // there, a project overriding a user skill is the FEATURE; here the
        // thing being overridden is a command the user chose to trust.
        //
        // Plugin servers are appended last and need no slot in that
        // precedence: their names are namespaced `plugin:<plugin>:<server>`,
        // which no user or project config can collide with.
        let globalServers = GlobalMcpFileStore.load().servers
        // Re-read the project so a change made during a turn gates its next call.
        let currentProject = project.flatMap { captured in
            AppProjectFileStore.load().projects.first { $0.id == captured.id } ?? captured
        }
        let allServers = AppToolCatalogMcp.resolvedServers(global: globalServers, project: currentProject)

        guard let matchedServer = allServers.first(where: { $0.name.lowercased() == serverName.lowercased() }) else {
            throw NSError(domain: "TurboSparkTool", code: 7, userInfo: [NSLocalizedDescriptionKey: "MCP server '\(serverName)' not found in project, global, or plugin configurations."])
        }

        guard matchedServer.isEnabled else {
            throw NSError(domain: "TurboSparkTool", code: 8, userInfo: [NSLocalizedDescriptionKey: "MCP server '\(serverName)' is currently disabled."])
        }

        return try await McpClientEngine.shared.callTool(
            config: matchedServer,
            toolName: toolName,
            // Typed values when the caller kept them (see
            // `McpWireArguments`); the flat strings otherwise.
            arguments: wireArguments ?? arguments,
            workingDirectory: rootURL
        )
    }

    /// Runs a `context: fork` skill through the same subagent path the
    /// `agent` tool uses: the substituted body is the task prompt, `agent:`
    /// names the runner with general-purpose as the fallback (Claude Code's
    /// `command.agent ?? 'general-purpose'`), and the subagent's final answer
    /// is the tool result. The skill's `allowed-tools` are parsed but not
    /// yet GRANTED on this path -- a grant needs the permission engine, not
    /// the executor (DEVIATIONS.md, skills).
    ///
    /// `depth: subagentDepth + 1` keeps a forked skill called from inside a
    /// subagent under the same nesting cap as the `agent` tool itself.
    private static func runForkedSkill(
        _ skill: AppSkill,
        expandedBody: String,
        project: AppProject?,
        chatID: UUID?,
        subagentDepth: Int
    ) async throws -> String {
        let requested = skill.manifest.agent.flatMap { $0.isEmpty ? nil : $0 } ?? "general-purpose"
        let agentDef = AgentManager.shared.findAgent(name: requested, projectURL: project?.rootDirectoryURL)
            ?? AgentManager.shared.findAgent(name: "general-purpose", projectURL: project?.rootDirectoryURL)
            ?? AgentManager.shared.builtInAgents[0]
        guard agentDef.isEnabled else {
            throw NSError(domain: "TurboSparkTool", code: 18, userInfo: [
                NSLocalizedDescriptionKey: "Skill '\(skill.name)' declares context: fork with agent "
                    + "'\(agentDef.name)', which is currently disabled."
            ])
        }
        var taskPrompt = "Execute the following skill instructions:\n\n\(expandedBody)"
        if !skill.referenceFiles.isEmpty {
            taskPrompt += "\n\n*Reference Files in skill directory:* \(skill.referenceFiles.joined(separator: ", "))"
        }
        if agentDef.name.lowercased() != requested.lowercased() {
            taskPrompt += "\n\n(Requested agent '\(requested)' was not found; running as '\(agentDef.name)'.)"
        }
        let activeSession = await activeSessionProvider?()
        let userSystemPrompt = await userSystemPromptProvider?() ?? ""
        let options = await subagentSamplingOptionsProvider?() ?? GenerateOptions()
        let result = await SubagentRunner.run(
            agent: agentDef, taskPrompt: taskPrompt, session: activeSession, project: project,
            chatID: chatID, depth: subagentDepth + 1,
            userSystemPrompt: userSystemPrompt, samplingOptions: options,
            taskDescription: "Skill: \(skill.name)")
        if result.status == "error" || result.status == "failed" {
            throw NSError(domain: "TurboSparkTool", code: 21, userInfo: [NSLocalizedDescriptionKey: result.finalResponse])
        }
        return SubagentRunner.toolOutput(for: result, agentName: agentDef.name)
    }
}
