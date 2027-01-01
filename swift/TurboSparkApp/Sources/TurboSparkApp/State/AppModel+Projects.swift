import Foundation

extension AppModel {
    /// Enter coding mode as one navigation action, without moving a running turn.
    public func chooseProjectForTask(id: UUID?) {
        guard !isRunning, !submitting, pendingToolCall == nil else { return }
        guard id == nil || projects.contains(where: { $0.id == id }) else { return }
        setInteractionMode(.projects)
        selectProject(id: id)
        // Clearing the sidebar filter alone leaves the old project chat active.
        if id == nil { createChat() }
    }

    /// Filtered list of chats according to the active project selection.
    ///
    /// Excludes ghost chats: they are session-scoped and entered through a
    /// dedicated action (`enterGhostChat()`), never through ordinary project
    /// or chat navigation. `selectProject` and `orderedChats` both read this,
    /// so a stray ghost row in here can surface as either landing back in
    /// Ghost Mode on a plain project switch, or Cmd+[/Cmd+] cycling into it.
    /// Archived chats are excluded for the same reachability reason (the
    /// qwen-code session-archive semantics): one leaves the lists, and
    /// returns only through the sidebar's Archived section or `/unarchive`.
    public var filteredChats: [AppChat] {
        guard let projectID = selectedProjectID else {
            return chats.filter { !$0.isGhost && !$0.isArchived }
        }
        return chats.filter { $0.projectID == projectID && !$0.isGhost && !$0.isArchived }
    }

    /// The project a chat belongs to, or nil.
    ///
    /// Resolved from `AppChat.projectID` rather than from `selectedProjectID`
    /// so it cannot move under a turn.
    public func project(forChat chatID: UUID) -> AppProject? {
        guard let index = chats.firstIndex(where: { $0.id == chatID }),
            let projectID = chats[index].projectID
        else { return nil }
        return projects.first { $0.id == projectID }
    }

    /// The project a GENERATION TURN runs under (state#30).
    ///
    /// **NOT `selectedProject`.** state#19 pinned the project an approved
    /// call executes against; the turn that FOLLOWS it took its system
    /// prompt, workspace root, agent type, step cap, skill-state toggle and
    /// the next call's permission evaluation from whatever was selected at
    /// that moment. `selectProject` guards only on `!generating`, which is
    /// false for the whole time a call sits at an approval card, so the
    /// switch is not merely possible -- it is legal precisely when a turn is
    /// mid-flight.
    ///
    /// The `interactionMode` gate is preserved from the call site this
    /// replaced: conversational Chat mode sends no project, hence no system
    /// prompt and no tool definitions, and `extractToolCalls` refuses to
    /// parse a call that was never offered.
    public func turnProject(chatID: UUID) -> AppProject? {
        guard interactionMode == .projects else { return nil }
        return project(forChat: chatID)
    }

    /// The project the card on screen was proposed under, nil included.
    ///
    /// A call proposed in a chat with no project carries a chat ID and a nil
    /// project. Reading that nil as "use the selected project" ran the approved
    /// command in a folder the card had not named. The selection is only the
    /// answer when nothing recorded where the call came from.
    var pendingCallProject: AppProject? {
        pendingToolCallChatID == nil ? pendingToolCallProject ?? selectedProject : pendingToolCallProject
    }

    /// The project the open chat's next turn runs under, and the only one the
    /// composer and the window title may name. The Chats view keeps the
    /// sidebar's project selected as a list filter, but its turns use none.
    var nextTurnProject: AppProject? { turnProject(chatID: selectedChatID) }

    /// Where the open chat's relative tool paths point, for showing a file a
    /// tool read or wrote.
    var selectedChatToolRoot: URL? {
        nextTurnProject?.rootDirectoryURL
            ?? ChatWorkingFolder.existing(for: selectedChatID) ?? selectedProject?.rootDirectoryURL
    }

    /// Creates and persists a new codebase project.
    @discardableResult
    public func createProject(
        name: String,
        rootDirectoryPath: String? = nil,
        agentType: AppAgentType = .coder,
        rulePreference: AppRulePreference = .agentsFirst,
        customInstructions: String = "",
        permissions: AppProjectPermissions = .newProjectDefault,
        maxAutonomousSteps: Int = 5,
        skillStateEnabled: Bool = false,
        forgeGuardrailsEnabled: Bool? = nil,
        syntextIndexEnabled: Bool = false,
        formatterMode: ProjectFormatterMode = .inherit,
        lspMode: ProjectLSPMode = .inherit
    ) -> AppProject {
        // **THE SAME GUARD `selectProject` CARRIES** (state#55). Creating a
        // project SELECTS it, rebinds `worktree` and rebinds `AppHookStore`,
        // so doing it mid-turn moves the workspace under a running tool
        // exactly as switching would -- and this had no guard at all.
        guard !generating, !submitting, pendingToolCall == nil else {
            return AppProject(name: name)
        }
        let project = AppProject(
            name: name,
            rootDirectoryPath: rootDirectoryPath,
            agentType: agentType,
            rulePreference: rulePreference,
            customInstructions: customInstructions,
            permissions: permissions,
            maxAutonomousSteps: maxAutonomousSteps,
            forgeGuardrailsEnabled: forgeGuardrailsEnabled,
            skillStateEnabled: skillStateEnabled,
            syntextIndexEnabled: syntextIndexEnabled,
            formatterMode: formatterMode,
            lspMode: lspMode
        )

        projects.insert(project, at: 0)
        selectedProjectID = project.id
        refreshSyntextActivation(for: project)
        // Stale-write hashes are per workspace; see `selectProject`. Creating
        // a project is a workspace switch like any other, and this was the
        // one such site that did not reset them.
        Task { await FileSnapshotStore.shared.reset() }
        if let path = project.rootDirectoryPath, !path.isEmpty {
            worktree = WorktreeModel(rootDirectoryPath: path)
        } else {
            worktree = nil
        }
        persistProjects()
        reloadSkills()
        reloadAgents()
        AppHookStore.shared.refresh(projectDirectory: project.rootDirectoryPath)
        // Warm the MCP tool cache and surface any config-declared servers
        // awaiting approval for the project just created.
        refreshMcpToolCatalog(for: project)
        detectProjectMcpServers(for: project)
        refreshPendingProjectTools(for: project)

        // Create initial chat for this project
        createChat(projectID: project.id)
        return project
    }

    /// Selects an active project or clears the project filter.
    public func selectProject(id: UUID?) {
        guard applyProjectSelection(id: id) else { return }
        selectFallbackChatForSelectedProject()
    }

    /// Opens a specific chat, moving the project selection to the chat's own
    /// project first WITHOUT `selectProject`'s fallback chat selection. That
    /// fallback would otherwise create an empty chat (firing SessionStart) or
    /// select the newest chat and drain its parked prompt before the
    /// requested chat is opened.
    public func openChat(id: UUID) {
        guard let chat = chats.first(where: { $0.id == id }), !chat.isGhost else { return }
        if selectedProjectID != chat.projectID {
            // A project switch needs a quiet app; check that BEFORE parking
            // the selected chat's card, or a refused switch would leave the
            // user in the chat with its card in the store.
            guard !generating, !submitting, !slotHoldsForeignApproval else { return }
            if id != selectedChatID { parkSlotApproval() }
            guard applyProjectSelection(id: chat.projectID) else { return }
        }
        selectChat(id: id)
    }

    /// The project switch itself. Returns false when refused mid-turn.
    func applyProjectSelection(id: UUID?) -> Bool {
        // **THE THREE FLAGS, NOT ONE** (state#77). The chat-side siblings
        // grew `pendingToolCall` and `submitting` (state#33, state#49) and
        // the project-side ones never did -- which is backwards, because a
        // project switch is the bigger move: it resets `FileSnapshotStore`,
        // which holds the hashes a pending `edit_file` was evaluated
        // against, so the call the user is looking at is re-checked against
        // nothing.
        guard !generating, !submitting, pendingToolCall == nil else { return false }
        selectedProjectID = id
        // Stale-write hashes are per workspace. Carrying them across a
        // project switch means an `edit_file` in the new project can be
        // refused (or, worse, allowed) on the strength of a hash recorded
        // against a same-named file in the old one. `FileSnapshotStore`
        // documented this clearing since it was written and nothing ever
        // called it.
        Task { await FileSnapshotStore.shared.reset() }
        if let id, let proj = projects.first(where: { $0.id == id }) {
            refreshSyntextActivation(for: proj)
            if let path = proj.rootDirectoryPath, !path.isEmpty {
                if let existing = worktree {
                    existing.updateRoot(path: path)
                } else {
                    worktree = WorktreeModel(rootDirectoryPath: path)
                }
            } else {
                worktree = nil
            }
        } else {
            worktree = nil
            refreshSyntextActivation(for: nil)
        }
        persistProjects()
        reloadSkills()
        reloadAgents()
        AppHookStore.shared.refresh(projectDirectory: selectedProject?.rootDirectoryPath)
        // Warm the MCP tool cache and surface any config-declared servers
        // awaiting approval for the newly selected project.
        refreshMcpToolCatalog(for: selectedProject)
        detectProjectMcpServers()
        refreshPendingProjectTools()
        return true
    }

    private func selectFallbackChatForSelectedProject() {
        let id = selectedProjectID
        // If the currently selected chat doesn't belong to the newly selected project, switch selection.
        // `filteredChats` already excludes ghosts and, since `selectedProjectID`
        // was just set to `id` above, is exactly this project's chat list --
        // switching to a project a ghost chat happens to be stamped with must
        // not silently reselect it (the same rule `deleteChat`'s sibling
        // selection follows).
        if id != nil {
            let matching = filteredChats
            if let first = matching.first {
                selectChat(id: first.id)
            } else {
                createChat(projectID: id)
            }
        }
    }

    /// Updates an existing project and persists changes.
    public func updateProject(_ project: AppProject) {
        guard let index = projects.firstIndex(where: { $0.id == project.id }) else { return }
        // A ROOT CHANGE is a workspace switch (state#55) and carries
        // `selectProject`'s guards with it (state#77); everything else here
        // is metadata and stays editable mid-turn, since refusing to rename
        // a project while a tool runs would be friction with no hazard
        // behind it.
        let rootChanged =
            (projects[index].rootDirectoryPath ?? "") != (project.rootDirectoryPath ?? "")
        if rootChanged, generating || submitting || pendingToolCall != nil {
            showToast(
                AppStrings.localized("Cannot change the workspace root while a turn is running."), style: .warning)
            return
        }
        var updated = project
        updated.updatedAt = Date()
        let previousRoot = projects[index].rootDirectoryPath ?? ""
        let policyChanged = !projects[index].permissions.hasSameApprovalPolicy(as: updated.permissions)
        let lspNarrowed = ProjectLSPMode.isNarrowing(from: projects[index].lspMode, to: updated.lspMode)
        projects[index] = updated
        persistProjects()
        if lspNarrowed, let rootURL = updated.rootDirectoryURL {
            // OC-10: a project that just turned its language servers off
            // loses the ones already running, now and not at the next use.
            Task { await LanguageServerRegistry.shared.stop(root: rootURL) }
        }
        if policyChanged {
            clearSessionApprovals { $0.projectID == project.id }
        }
        reloadSkills()
        reloadAgents()
        if selectedProjectID == project.id {
            AppHookStore.shared.refresh(projectDirectory: updated.rootDirectoryPath)
            // **A ROOT CHANGE IS A WORKSPACE SWITCH** (state#55). This
            // rebound the hook store and left `worktree` and the snapshot
            // hashes pointed at the OLD repository, so the git pane kept
            // rendering the previous checkout and an `edit_file` could be
            // allowed or refused on a hash recorded against a same-named
            // file somewhere else entirely.
            let newRoot = updated.rootDirectoryPath ?? ""
            if newRoot != previousRoot {
                Task { await FileSnapshotStore.shared.reset() }
                if newRoot.isEmpty {
                    worktree = nil
                } else if let existing = worktree {
                    existing.updateRoot(path: newRoot)
                } else {
                    worktree = WorktreeModel(rootDirectoryPath: newRoot)
                }
            }
        }
        if selectedProjectID == updated.id {
            refreshSyntextActivation(for: updated)
        }
    }

    /// Deletes a project and optionally clears project references from its chats.
    ///
    /// **DELETING MUST UNDO EVERYTHING SELECTING DID** (state#26). `createProject`,
    /// `selectProject` and `updateProject` all rebind `AppHookStore` to the
    /// project directory, and `selectProject` additionally clears `worktree`
    /// and resets `FileSnapshotStore`. This did none of it, and
    /// `AppHookStore` only rebuilds on refresh -- so after deleting a project
    /// the git pane kept rendering the deleted repository and its
    /// `PreToolUse` hooks kept running for every later tool call, in a
    /// workspace the user had just removed.
    public func deleteProject(id: UUID) {
        // As `selectProject` (state#77), plus one reason of its own: a
        // pending call captured `pendingToolCallProject` at proposal time
        // (state#19), so deleting that project leaves the card naming a
        // workspace that no longer exists.
        guard !generating, !submitting, pendingToolCall == nil else { return }
        let wasSelected = selectedProjectID == id
        let projectToDelete = projects.first { $0.id == id }
        projects.removeAll { $0.id == id }
        if let rootURL = projectToDelete?.rootDirectoryURL {
            // OC-10: the project's language servers die with the project.
            Task { await LanguageServerRegistry.shared.stop(root: rootURL) }
            Task.detached(priority: .utility) {
                try? await SyntextIndexManager.shared.deleteIndex(for: rootURL)
            }
        }
        if wasSelected {
            selectedProjectID = nil
        }
        for index in chats.indices where chats[index].projectID == id {
            chats[index].projectID = nil
        }
        if wasSelected {
            worktree = nil
            // Stale-write hashes are per workspace; see `selectProject`.
            Task { await FileSnapshotStore.shared.reset() }
        }
        persistProjects()
        persistChats()
        pruneWorkspaceTabs()
        reloadSkills()
        reloadAgents()
        if wasSelected {
            AppHookStore.shared.refresh(projectDirectory: selectedProject?.rootDirectoryPath)
        }
    }

    /// Applies the user-level indexing gate and the selected project's opt-in
    /// as one lifecycle decision. Turning either off unloads mmap-backed index
    /// state without deleting the reusable disk cache.
    public func setSyntextIndexingEnabled(_ enabled: Bool) {
        syntextIndexingEnabled = enabled
        persistSettingsDebounced()
        refreshSyntextActivation(for: selectedProject)
    }

    func refreshSyntextActivation(for project: AppProject?) {
        let rootURL = project?.rootDirectoryURL
        let shouldIndex = syntextIndexingEnabled && project?.syntextIndexEnabled == true
        // Numbered here, in call order, because the detached tasks below can
        // reach the manager in any order; it drops a stale one.
        Self.syntextActivationToken &+= 1
        let token = Self.syntextActivationToken
        Task.detached(priority: .utility) {
            await SyntextIndexManager.shared.activate(shouldIndex ? rootURL : nil, token: token)
        }
    }

    @MainActor private static var syntextActivationToken: UInt64 = 0

    /// Scans a local codebase directory for project instruction and context files.
    public func detectProjectRules(
        directoryPath: String,
        preference: AppRulePreference = .agentsFirst
    ) -> String? {
        ProjectRuleDetector.detectRules(in: directoryPath, preference: preference)?.content
    }

    /// Scans a local codebase directory and returns full detection details (conflicts, symlinks, status).
    public func detectProjectRulesDetails(
        directoryPath: String,
        preference: AppRulePreference = .agentsFirst
    ) -> ProjectRulesDetectionResult? {
        ProjectRuleDetector.detectRules(in: directoryPath, preference: preference)
    }

    /// Resolves repository instruction files for display and for the next
    /// prompt assembly without copying their text into the saved project.
    public func detectLiveProjectInstructions(
        directoryPath: String,
        preference: AppRulePreference = .agentsFirst
    ) -> ProjectLiveInstructions? {
        ProjectRuleDetector.liveInstructions(in: directoryPath, preference: preference)
    }
}
