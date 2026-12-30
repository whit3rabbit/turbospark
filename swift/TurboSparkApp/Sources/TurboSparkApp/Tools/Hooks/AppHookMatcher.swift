import Foundation

extension AppHookExecutionEngine {
    /// Whether `hook` fires for this call, per Claude Code's matcher
    /// dispatch order (https://code.claude.com/docs/en/hooks): empty/`*`/
    /// omitted matches everything; a pattern made only of letters, digits,
    /// `_`, `-`, spaces, `,` and `|` is an exact name or a comma/pipe
    /// separated list; anything else is an unanchored regex. Every name is
    /// checked through `AppHookToolNameAliases` so a matcher written for
    /// Claude Code's own tool names (`Bash`, `Write`, ...) fires on this
    /// app's tool names too, and vice versa.
    func matchesCondition(
        hook: AppHookCommand, toolName: String?, toolArguments: [String: String]?,
        workingDirectory: String? = nil
    ) -> Bool {
        if let matcher = hook.matcher, !matcher.isEmpty, let toolName {
            guard AppHookMatcherEvaluator.matches(pattern: matcher, toolName: toolName) else { return false }
        }

        // `if` uses Claude Code's permission-rule syntax: `Tool` (the whole
        // tool) or `Tool(pattern)`. Fails closed: a malformed condition, or a
        // tool name that is not an alias of the called tool, never fires the
        // hook (a typo must not turn a scoped hook into a catch-all).
        if let ifCond = hook.ifCondition, !ifCond.isEmpty, let toolName {
            let cond = ifCond.trimmingCharacters(in: .whitespaces)
            let toolPart: String
            var pattern: String?
            if let open = cond.firstIndex(of: "(") {
                guard cond.hasSuffix(")"), let close = cond.lastIndex(of: ")"), open < close else { return false }
                toolPart = String(cond[..<open])
                let inner = String(cond[cond.index(after: open)..<close]).trimmingCharacters(in: .whitespaces)
                guard !inner.isEmpty else { return false }
                pattern = inner
            } else {
                guard !cond.contains(")") else { return false }
                toolPart = cond
            }
            let name = toolPart.trimmingCharacters(in: .whitespaces).lowercased()
            guard !name.isEmpty,
                  AppHookToolNameAliases.equivalentNames(for: toolName).contains(name)
            else { return false }
            if let pattern {
                let arguments = toolArguments ?? [:]
                let command = arguments["command"] ?? arguments["cmd"] ?? ""
                // Either one is enough: a stray `command` argument on a file
                // tool must not hide the path from a guard.
                if pattern != "*" && !matchesCommandGlob(pattern, against: command)
                    && !Self.conditionPaths(toolName: toolName, arguments: arguments).contains(where: {
                        matchesPathGlob(pattern, against: $0, workingDirectory: workingDirectory)
                    })
                {
                    return false
                }
            }
        }

        return true
    }

    /// Every file path a call names, in any spelling the file tools accept.
    /// Conflicting spellings are all returned, and `apply_patch` and
    /// `multi_edit` name their files inside another argument.
    static func conditionPaths(toolName: String, arguments: [String: String]) -> [String] {
        var paths = ToolArgumentResolver.allPathValues(arguments)
        paths += ["notebook_path", "notebookPath"].compactMap { arguments[$0] }
        switch toolName.lowercased() {
        case "apply_patch", "applypatch":
            let call = AppToolCall(name: toolName, arguments: arguments, category: .fileWrite)
            paths += ToolActionFusion.patchEntries(call).map(\.path)
        case "multiedit", "multi_edit":
            paths += ((try? MultiEditExecutor.parseEdits(from: arguments)) ?? []).map(\.filePath)
        default:
            break
        }
        return paths
    }

    /// Matches a file path against a permission-rule path pattern: `*.ts` and
    /// `.env` match at any depth, `src/**` and `/src/**` are relative to the
    /// project, `//etc/**` and `~/x` are absolute, and naming a directory
    /// covers what is inside it. `/etc/**` also matches the absolute path.
    /// Case is ignored, because the default macOS volume ignores it.
    func matchesPathGlob(_ pattern: String, against path: String, workingDirectory: String?) -> Bool {
        let trimmed = path.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        // `src/../secrets/x` must match a guard on `secrets/**`.
        let expanded = (trimmed as NSString).expandingTildeInPath
        var absolute: String?
        var relative: String?
        if expanded.hasPrefix("/") {
            absolute = (expanded as NSString).standardizingPath
        } else if let workingDirectory {
            absolute = ((workingDirectory as NSString).appendingPathComponent(expanded) as NSString)
                .standardizingPath
        } else {
            let anchored = ("/" + expanded as NSString).standardizingPath
            relative = String(anchored.dropFirst())
        }
        if let absolute, let workingDirectory {
            let root = (workingDirectory as NSString).standardizingPath
            let prefix = root.hasSuffix("/") ? root : root + "/"
            if absolute.lowercased().hasPrefix(prefix.lowercased()) {
                relative = String(absolute.dropFirst(prefix.count))
            }
        }

        let globs: [(glob: String, target: String?)]
        if pattern.hasPrefix("//") {
            globs = [(String(pattern.dropFirst()), absolute)]
        } else if pattern.hasPrefix("~") {
            globs = [((pattern as NSString).expandingTildeInPath, absolute)]
        } else if pattern.hasPrefix("/") {
            // The slash stays on both sides: `/x.ts` is the project root's
            // file, not any `x.ts`.
            globs = [(pattern, absolute), (pattern, relative.map { "/" + $0 })]
        } else {
            globs = [(pattern, relative ?? absolute)]
        }
        return globs.contains { entry in
            guard let target = entry.target else { return false }
            var glob = entry.glob
            while glob.count > 1, glob.hasSuffix("/") { glob.removeLast() }
            // A name with no slash floats, so its contents must float too.
            let inside = (glob.contains("/") ? glob : "**/" + glob) + "/**"
            return [glob, inside].contains { candidate in
                guard let source = try? AppToolRegistry.globRegex(candidate),
                      let regex = try? NSRegularExpression(
                        pattern: source.pattern, options: [.caseInsensitive])
                else { return false }
                return regex.firstMatch(
                    in: target, range: NSRange(target.startIndex..., in: target)) != nil
            }
        }
    }

    /// Matches `text` against a simple glob whose only wildcard is a
    /// trailing `*` (a prefix match), after normalizing whitespace on both
    /// sides. Replaces a bare "contains the pattern with `*` stripped,
    /// anywhere" check that both UNDER-matched a command whose whitespace
    /// did not line up byte-for-byte with the pattern (`"git  push"` against
    /// `"git *"`) and OVER-matched any command that merely mentioned the
    /// pattern text as a substring (`echo "git push "` against the same
    /// pattern) rather than actually being that command (T17).
    func matchesCommandGlob(_ pattern: String, against text: String) -> Bool {
        func normalize(_ s: String) -> String {
            s.trimmingCharacters(in: .whitespacesAndNewlines)
                .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
                .lowercased()
        }
        let normalizedText = normalize(text)
        if pattern.hasSuffix("*") {
            let prefix = normalize(String(pattern.dropLast()))
            return normalizedText.hasPrefix(prefix)
        }
        return normalizedText == normalize(pattern)
    }
}

/// Evaluates one matcher pattern against a tool name, per the dispatch order
/// documented on `AppHookExecutionEngine.matchesCondition`.
enum AppHookMatcherEvaluator {
    static func matches(pattern: String, toolName: String) -> Bool {
        let trimmed = pattern.trimmingCharacters(in: .whitespaces)
        if trimmed.isEmpty || trimmed == "*" { return true }

        let aliases = AppHookToolNameAliases.equivalentNames(for: toolName)

        let listCharset = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "_- ,|"))
        let isListLike = trimmed.unicodeScalars.allSatisfy { listCharset.contains($0) }

        if isListLike {
            let parts = trimmed.components(separatedBy: CharacterSet(charactersIn: ",|"))
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty }
            if parts.isEmpty || parts.contains("*") { return true }
            return parts.contains { aliases.contains($0.lowercased()) }
        }

        // Regex path: unanchored, matched against every alias so a
        // Claude-Code-style matcher (`^Notebook`, `mcp__.*`) still fires on
        // this app's own tool vocabulary, and against the raw tool name for
        // a pattern (e.g. `mcp__.*`) that has no alias entry at all.
        guard let regex = try? NSRegularExpression(pattern: trimmed) else { return false }
        for candidate in aliases {
            let range = NSRange(candidate.startIndex..., in: candidate)
            if regex.firstMatch(in: candidate, range: range) != nil { return true }
        }
        let rawRange = NSRange(toolName.startIndex..., in: toolName)
        return regex.firstMatch(in: toolName, range: rawRange) != nil
    }
}
