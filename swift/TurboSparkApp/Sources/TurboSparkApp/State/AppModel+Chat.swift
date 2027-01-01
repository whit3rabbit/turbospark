import Foundation

extension AppModel {
    // MARK: - Reading the selected chat
    //
    // Moved off the base file, which the package's convention reserves for
    // published state and core lifecycle. These are chat operations reached
    // from chat views, and `materializeDraftChatIfNeeded` in particular is
    // called from exactly two places -- both of them the writers directly
    // below it.

    /// Index of the currently selected chat in `chats`.
    public var selectedChatIndex: Int? {
        chats.firstIndex { $0.id == selectedChatID }
    }

    /// The currently selected chat conversation.
    ///
    /// Pure: no mutation of `@Published` state on read (state#7 -- "Publishing
    /// changes from within view updates" is undefined behavior, and this
    /// getter is read from SwiftUI view bodies). `selectedChatID` is kept
    /// valid at the points where `chats` actually changes -- `loadChats()`,
    /// `selectChat`, `createChat`, `deleteChat` -- rather than patched
    /// lazily here; `activeDraftChat`'s identity is kept in sync by
    /// `selectedChatID`'s own `didSet` above.
    public var selectedChat: AppChat {
        if let index = selectedChatIndex {
            return chats[index]
        }
        return activeDraftChat
    }

    /// Active task checklist for the currently selected chat.
    public var currentTodos: [TodoItem] {
        // Ghost chats keep todos in the vault; their row fields are always
        // empty (see AppModel+Ghost.swift).
        selectedChat.isGhost
            ? ghostVault.payload(for: selectedChatID).todos
            : selectedChat.todos
    }

    /// Present continuous description of the active `in_progress` task, if any.
    public var activeTaskDescription: String? {
        if let inProgress = selectedChat.todos.first(where: { $0.isInProgress }) {
            return inProgress.activeForm.isEmpty ? inProgress.content : inProgress.activeForm
        }
        return nil
    }

    /// Updates the checklist items for a given chat and persists the change.
    public func updateTodos(for chatID: UUID, todos: [TodoItem]) {
        if let index = chats.firstIndex(where: { $0.id == chatID }) {
            if chats[index].isGhost {
                // Sealed in the vault; the row bump inside is what repaints
                // the checklist UI. Nothing reaches disk.
                mutateGhostPayload(for: chatID) { $0.todos = todos }
            } else {
                chats[index].todos = todos
                chats[index].updatedAt = Date()
                persistChats()
            }
        } else if activeDraftChat.id == chatID {
            activeDraftChat.todos = todos
            activeDraftChat.updatedAt = Date()
            materializeDraftChatIfNeeded()
        }
    }

    /// Registers files a tool call produced (`ArtifactRegistrar.onArtifactsProduced`)
    /// against the chat that produced them and persists the change.
    ///
    /// Mirrors `updateTodos(for:todos:)`'s chat-lookup shape. Unlike todos, a
    /// ghost chat's artifacts are NOT routed through `GhostChatVault`: the
    /// vault's sealed schema is messages/todos/draft/skillState/contextSummary,
    /// and extending it is a separate feature. `persistChats()` is still safe
    /// to call unconditionally -- `makeChatArchive` filters every `isGhost`
    /// row out of what it writes, whichever chat was just mutated -- so a
    /// ghost chat's artifacts update stays in memory for the session and
    /// never reaches `chats_archive.json`, consistent with Gotcha 53's rule.
    public func registerProducedArtifacts(chatID: UUID?, files: [ArtifactRegistrar.ProducedFile]) {
        guard let chatID, let index = chats.firstIndex(where: { $0.id == chatID }) else { return }
        let now = Date()
        for file in files {
            let artifact = AppArtifact(
                chatID: chatID,
                path: file.url.path,
                title: file.title?.isEmpty == false ? file.title! : file.url.lastPathComponent,
                origin: file.origin,
                toolCallID: file.toolCallID,
                createdAt: now,
                updatedAt: now,
                lastKnownByteSize: (try? FileManager.default.attributesOfItem(atPath: file.url.path)[.size] as? Int),
                lastKnownModified: (try? FileManager.default.attributesOfItem(atPath: file.url.path)[.modificationDate] as? Date)
            )
            // The SURVIVING row comes back, id stable across rewrites, which
            // is what the once-only auto-open decision has to read.
            let row = AppArtifact.upsert(artifact, into: &chats[index].artifacts)
            maybeAutoOpenArtifact(row)
        }
        chats[index].updatedAt = now
        persistChats()
    }

    /// Draft prompt text for the currently selected chat.
    ///
    /// A ghost chat's draft is sealed in the vault like its messages, and
    /// its setter deliberately skips `persistChatsDebounced()`: the archive
    /// filter would exclude the row anyway, and skipping keeps a keystroke
    /// in Ghost Mode from rewriting every real chat to disk.
    public var promptText: String {
        get {
            if selectedChat.isGhost {
                return ghostVault.payload(for: selectedChatID).draft
            }
            return selectedChat.draft
        }
        set {
            if let index = selectedChatIndex {
                if chats[index].isGhost {
                    mutateGhostPayload(for: selectedChatID) { $0.draft = newValue }
                    updateTokenEstimate()
                    return
                }
                chats[index].draft = newValue
                chats[index].updatedAt = Date()
                // Debounced: this is one keystroke, and the store rewrites
                // every chat in the archive on each call.
                persistChatsDebounced()
            } else {
                activeDraftChat.draft = newValue
                activeDraftChat.updatedAt = Date()
                materializeDraftChatIfNeeded()
            }
            updateTokenEstimate()
        }
    }

    /// Document attachments attached to the current prompt draft.
    public var promptAttachments: [AppPromptAttachment] {
        selectedChat.draftAttachments
    }

    /// Promotes the transient draft into `chats` once it has content.
    ///
    /// Called from the two writers (`promptText`, `updateTodos`) rather than
    /// from a timer, so the promotion happens at the moment there is
    /// something to lose. An empty draft is left alone: a chat row that
    /// appears when the window opens, before the user has typed anything, is
    /// noise -- and `createChat` reuses an empty selected chat anyway, so
    /// nothing accumulates. A per-chat sampling override counts as content:
    /// an Inspector edit on a brand-new chat is exactly "something to lose"
    /// with an empty prompt.
    @discardableResult
    func materializeDraftChatIfNeeded() -> Bool {
        guard selectedChatIndex == nil else { return false }
        let draft = activeDraftChat
        let hasContent =
            !draft.draft.isEmpty || !draft.draftAttachments.isEmpty || !draft.todos.isEmpty
            || !draft.messages.isEmpty || draft.samplingOverride != nil
        guard hasContent else { return false }
        // A draft that predates a project selection carries none, and this is
        // the last point before it becomes a real row (state#79).
        var draftToInsert = draft
        if draftToInsert.projectID == nil {
            draftToInsert.projectID = selectedProjectID
        }
        chats.insert(draftToInsert, at: 0)
        // `selectedChatID` already equals `draft.id` (the `didSet` above keeps
        // them in step), so this needs no re-selection.
        persistChats()
        return true
    }

    // MARK: - Chat lifecycle

    @discardableResult
    public func createChat(projectID: UUID? = nil) -> UUID {
        // `pendingToolCall == nil` for `selectChat`'s reason (state#49):
        // `generating` is false while a call waits, so this was legal, and
        // starting a new chat there strands the approval card on a
        // conversation the user can no longer see.
        // `!submitting` beside the other two (state#77): `run()` awaits its
        // `UserPromptSubmit` hook with `generating` still false, and a chat
        // created in that window is one the awaited submission then appends
        // its user turn into by captured id.
        //
        // **PER-CHAT, NOT BLANKET** (ZP-23): a turn that belongs to a chat
        // does not block creating another one, so a long reply no longer
        // freezes the sidebar. Work that is not a chat turn still does.
        guard laneVerdict(.select(target: nil)) == .allowed else { return selectedChatID }
        activeSection = .chat
        let assignedProjectID = projectID ?? selectedProjectID
        // If current chat is already empty and matches the target project, reset and stay on it.
        // **NEVER "REUSE" A GHOST CHAT** for a plain New Chat: its row fields
        // are empty by design (the content is vaulted), so the emptiness
        // check alone would reset and keep the user in Ghost Mode after
        // they explicitly asked for a persisted chat.
        if !selectedChat.isGhost && selectedChat.messages.isEmpty && selectedChat.draft.isEmpty && selectedChat.draftAttachments.isEmpty && selectedChat.projectID == assignedProjectID {
            resetLiveOutputIfNoTurnRuns()
            updateTokenEstimate()
            return selectedChatID
        }
        let chat = AppChat(projectID: assignedProjectID)
        chats.insert(chat, at: 0)
        // Leaving a chat that shows an approval card parks the card (ZP-23).
        parkSlotApproval()
        selectedChatID = chat.id
        resetLiveOutputIfNoTurnRuns()
        persistChats()
        updateTokenEstimate()
        let createdID = chat.id
        let createdProject = projects.first { $0.id == assignedProjectID }
        Task {
            _ = await self.dispatchLifecycleHook(
                event: .sessionStart, chatID: createdID, project: createdProject, source: "clear")
        }
        return chat.id
    }

    public func selectChat(id: UUID) {
        // A pending tool call already captures its own chat ID at proposal
        // time (state#9), so approving/denying it lands in the right place
        // regardless; this guard is the UX half -- switching away mid
        // approval, with `generating` already false, read as an ordinary
        // chat switch and made it easy to lose track of which chat is
        // waiting on a decision.
        //
        // **A GENERATING CHAT NO LONGER PINS THE USER TO IT** (ZP-23). Only
        // the cases `ChatGenerationCoordinator.verdict` names block a switch.
        // The live buffer is left alone while a turn runs: it belongs to that
        // turn's chat, and the views scope it by `generatingChatID`.
        guard laneVerdict(.select(target: id)) == .allowed else { return }
        activeSection = .chat
        guard id != selectedChatID else { return }
        // **LEAVING AN APPROVAL PARKS IT** (ZP-23, CUJ 2). The card moves to
        // the per-chat store, so the slot describes the chat now on screen
        // and each chat answers only its own approval.
        parkSlotApproval()
        selectedChatID = id
        resetLiveOutputIfNoTurnRuns()
        persistChats()
        updateTokenEstimate()
        // A proposal this chat parked while it was in the background replays
        // now that the user is looking at it (or waits for the lane).
        resumeParkedWork(inSelectedChat: id)
    }

    /// What a chat waited to do while it was in the background. Every path
    /// that puts a chat on screen calls this, or its approval card is dead.
    private func resumeParkedWork(inSelectedChat id: UUID) {
        if resumeDeferredProposalIfPossible(chatID: id) { return }
        // A card this chat parked when it was left comes back, re-validated.
        if restoreParkedApprovalIfPossible(chatID: id) { return }
        // Queued prompts drain on selection too. The turn tail covers the
        // chat the user STAYED on; this covers the chat the user LEFT and
        // came back to (and is how a cron prompt parked for a background
        // chat finally fires). The drain re-checks idleness, so a selection
        // made mid-turn parks cleanly again. Drain user prompts first because
        // starting one makes the chat busy and gives it priority over notes.
        drainPendingUserMessagesIfIdle(chatID: id)
        drainPendingTaskNotificationsIfIdle(chatID: id)
    }

    public func renameChat(id: UUID, title: String) {
        guard let index = chats.firstIndex(where: { $0.id == id }), !chats[index].isGhost else {
            return
        }
        let trimmed = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        invalidatePendingTitleGeneration(for: id)
        chats[index].title = String(trimmed.prefix(80))
        chats[index].titleProvenance = .user
        chats[index].titleGenerationAttempted = true
        chats[index].updatedAt = Date()
        persistChats()
    }

    /// Sets or clears THIS chat's own system prompt.
    ///
    /// Blank clears it back to `nil` rather than storing `""`, so "no override"
    /// has one representation on disk instead of two. `resolvedUserSystemPrompt`
    /// treats them alike, which keeps a chat persisted before this normalizing
    /// existed behaving the same.
    public func setChatSystemPrompt(id: UUID, prompt: String) {
        guard let index = chats.firstIndex(where: { $0.id == id }) else { return }
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        chats[index].systemPrompt = trimmed.isEmpty ? nil : trimmed
        chats[index].updatedAt = Date()
        persistChats()
    }

    public func deleteChat(id: UUID) {
        // **AND NOT MID-SUBMISSION** (state#77). `run()` captured this chat's
        // id before awaiting its hook and re-creates the row under the SAME
        // UUID if it is gone, so a chat deleted in that window comes back
        // carrying the prompt the user thought they had thrown away.
        //
        // **ONLY THE CHAT THAT OWNS THE RUNNING TURN IS PINNED** (ZP-23);
        // deleting any other chat while one generates is legal.
        guard laneVerdict(.delete(chat: id)) == .allowed,
            let index = chats.firstIndex(where: { $0.id == id })
        else { return }
        if let imageJob, imageJob.chatID == id,
            imageJob.status == .completed,
            imageJob.result != nil,
            imageJob.savedPath == nil
        {
            showToast(
                AppStrings.localized("Save the image before deleting this chat."),
                style: .error)
            return
        }
        // Converted pixels are disposable and may outlive the chat's model
        // references; remove them as part of the user's deletion action.
        EngineImageTranscoder.purgeCache()
        // Captured before the removal below: `SessionEnd` describes the chat
        // that is going away, and after `chats.remove` there is no row left
        // to resolve its project from (state#67).
        let deletedProject = project(forChat: id)
        let previousSelection = selectedChatID
        // A pending approval on THIS chat has no chat left to land its
        // decision in once it's gone -- Approve/Deny would silently no-op
        // against a stale ID (state#9's own reasoning, applied to deletion
        // rather than to a chat switch).
        if pendingToolCallChatID == id {
            // Through the helper, not three of its four fields open-coded
            // (state#49): `pendingToolCallProject` was left behind, which is
            // exactly the stale value the helper exists to prevent.
            clearPendingToolCall()
        }
        // A ghost row's content lives only in the vault (`AppModel+Ghost.swift`),
        // never on this row, so removing the row alone leaves its sealed
        // ciphertext behind in memory for the rest of the process. Wiped
        // here rather than relying on every deletion path (the sidebar's
        // Delete action included) to call `endGhostChat()` instead.
        if chats[index].isGhost {
            ghostVault.wipe(for: id)
        } else {
            ToolObservationStore.shared.delete(chatID: id)
            try? MemoryLedgerStore.shared.invalidateEvidence(chatID: id, messages: [])
            forgetConversationRecall(chatID: id)
            RolloutStore.shared.delete(chatID: id)
            deleteTurnCheckpoints(chatID: id)
        }
        invalidatePendingTitleGeneration(for: id)
        // A deleted chat's queued drafts are discarded WITH it: the user's
        // deletion is the older intent, and a prompt parked for a chat with
        // no row would sit in `pendingUserMessages` forever (nothing else
        // removes entries keyed by a dead chat).
        pendingUserMessages[id] = nil
        forgetLaneState(chatID: id)
        // Its background work dies with it too: an agent would run to
        // completion for an audience of nobody (the completion path drops
        // its notification once the chat row is gone), and a shell would
        // outlive the conversation that was its only scope.
        stopBackgroundWork(forDeletedChat: id)
        ChatWorkingFolder.remove(chatID: id)
        // The goal dies with the chat as well: its idle timer would
        // otherwise fire for a chat with no row and re-arm forever.
        teardownGoal(chatID: id)
        chats.remove(at: index)
        // Before the fallback selection below, so the follower does not
        // retarget the dead tab onto the replacement chat (OC-04).
        pruneSessionTabs()
        if chats.isEmpty {
            selectedChatID = UUID()
        } else if selectedChatID == id {
            // **FROM THE PROJECT'S OWN CHATS** (state#80). The replacement
            // was picked out of the UNFILTERED list, so deleting the last
            // chat under project A selected a project-B conversation the
            // sidebar does not even show -- the shape `selectProject`
            // already gets right. Ghost chats are excluded too: ending a
            // normal chat must not silently drop the user into the
            // temporary one.
            let siblings = chats.filter { $0.projectID == selectedProjectID && !$0.isGhost }
            if let replacement = siblings.first {
                selectedChatID = replacement.id
            } else {
                // Nothing left under this project (or, with none selected,
                // no other normal projectless chat). A fresh id rather than
                // another project's chat or the never-persisted ghost chat;
                // `selectedChatID`'s own `didSet` builds the draft with the
                // project stamped on it.
                selectedChatID = UUID()
            }
        }
        resetLiveOutputIfNoTurnRuns()
        persistChats()
        updateTokenEstimate()
        if selectedChatID != previousSelection { resumeParkedWork(inSelectedChat: selectedChatID) }
        Task {
            // The grants belonged to a conversation that no longer exists,
            // and the ids are UUIDs, so nothing would ever collect them
            // (state#49). Agent mode's counters and suspension are keyed on
            // the same id and die with the chat for the same reason.
            await SessionApprovalStore.shared.clear(sessionID: id.uuidString)
            await AgentModeGate.shared.clear(sessionID: id.uuidString)
            _ = await self.dispatchSessionEnd(
                reason: "clear", chatID: id, project: deletedProject)
        }
    }

    /// Clears the conversation.
    ///
    /// **FOUR THINGS OUTLIVED IT** (state#49), each of which describes the run
    /// that was just erased: the SKILL.state bookkeeping, a call still
    /// awaiting approval, the checklist, and the session's "always allow"
    /// grants. `resetSkillState()` and `SessionApprovalStore.clear` both
    /// existed for this and neither had a caller -- so a cleared conversation
    /// came back with a tool pre-approved on the strength of a call the user
    /// could no longer read.
    public func clearOutput() {
        guard !generating, !submitting else { return }
        let clearedChatID = selectedChatID
        let clearedProject = project(forChat: clearedChatID)
        if let index = selectedChatIndex {
                if chats[index].isGhost {
                    // The row fields are placeholders; the vault holds the
                    // conversation, so that is what Clear empties.
                    mutateGhostPayload(for: chats[index].id) {
                        $0.messages.removeAll()
                        $0.todos = []
                        $0.contextSummary = nil
                        $0.compactedMessageCount = 0
                        $0.skillState = nil
                    }
                } else {
                    chats[index].messages.removeAll()
                    forgetConversationRecall(chatID: chats[index].id)
                    RolloutStore.shared.delete(chatID: chats[index].id)
                    chats[index].contextSummary = nil
                    chats[index].compactedMessageCount = 0
                    chats[index].skillState = nil
                    chats[index].todos = []
                    chats[index].updatedAt = Date()
                }
        }
        try? MemoryLedgerStore.shared.invalidateEvidence(chatID: clearedChatID, messages: [])
        skillStateLastError = nil
        if pendingToolCallChatID == clearedChatID {
            clearPendingToolCall()
        }
        // A parked card describes the transcript just erased.
        parkedApprovals[clearedChatID] = nil
        turnCoordinator.unpark(clearedChatID)
        // A goal and queued prompts belong to the conversation just erased:
        // left behind, the goal loop would keep judging the old condition
        // and the idle timer would inject check-ins into the empty chat.
        clearGoal(chatID: clearedChatID)
        pendingUserMessages[clearedChatID] = nil
        outputText = ""
        outputReasoningText = ""
        outputPromptText = ""
        diagnostics = nil
        error = nil
        persistChats()
        updateTokenEstimate()
        Task {
            await SessionApprovalStore.shared.clear(sessionID: clearedChatID.uuidString)
            await AgentModeGate.shared.clear(sessionID: clearedChatID.uuidString)
            _ = await self.dispatchSessionEnd(
                reason: "clear", chatID: clearedChatID, project: clearedProject)
        }
    }

    public func addPromptAttachment(_ attachment: AppPromptAttachment, toChatID chatID: UUID? = nil) {
        guard !generating, !submitting else {
            error = AppStrings.localized("Cannot attach files while generating.")
            return
        }
        appendPromptAttachmentDuringSubmission(attachment, toChatID: chatID)
    }

    /// The tail of `addPromptAttachment` WITHOUT the interactive guard.
    ///
    /// The guard on the public entry exists to refuse a user clicking
    /// attach mid-turn. `MentionResolver` is not that caller: it runs inside
    /// the very submission it is resolving, where `submitting` is true by
    /// construction. Keep the guard on the public path -- lifting it would
    /// let the plus menu append onto a chat mid-generation again.
    func appendPromptAttachmentDuringSubmission(
        _ attachment: AppPromptAttachment,
        toChatID chatID: UUID?
    ) {
        let targetID = chatID ?? selectedChatID
        if let index = chats.firstIndex(where: { $0.id == targetID }) {
            chats[index].draftAttachments.append(attachment)
            chats[index].updatedAt = Date()
            persistChats()
        } else {
            var chat = AppChat(id: targetID, projectID: selectedProjectID)
            chat.draftAttachments.append(attachment)
            chats.insert(chat, at: 0)
            selectedChatID = targetID
            persistChats()
        }
        updateTokenEstimate()
    }

    public func removePromptAttachment(id: UUID) {
        guard !generating, let index = selectedChatIndex else { return }
        chats[index].draftAttachments.removeAll { $0.id == id }
        chats[index].updatedAt = Date()
        persistChats()
        updateTokenEstimate()
    }

    public func clearPromptAttachments() {
        guard !generating, let index = selectedChatIndex else { return }
        chats[index].draftAttachments.removeAll()
        chats[index].updatedAt = Date()
        persistChats()
        updateTokenEstimate()
    }

    /// Returns chats filtered by the active project, pinned first then by
    /// most recent update -- the same ordering the sidebar shows, so
    /// prev/next navigation walks the list the user sees.
    public var orderedChats: [AppChat] {
        AppChat.sortedForSidebar(filteredChats)
    }

    /// Selects the previous chat in the sorted conversation list.
    public func selectPreviousChat() {
        guard !generating else { return }
        let list = orderedChats
        guard !list.isEmpty else { return }
        guard let currentIndex = list.firstIndex(where: { $0.id == selectedChatID }) else {
            if let first = list.first { selectChat(id: first.id) }
            return
        }
        if currentIndex > 0 {
            selectChat(id: list[currentIndex - 1].id)
        }
    }

    /// Selects the next chat in the sorted conversation list.
    public func selectNextChat() {
        guard !generating else { return }
        let list = orderedChats
        guard !list.isEmpty else { return }
        guard let currentIndex = list.firstIndex(where: { $0.id == selectedChatID }) else {
            if let first = list.first { selectChat(id: first.id) }
            return
        }
        if currentIndex < list.count - 1 {
            selectChat(id: list[currentIndex + 1].id)
        }
    }

    /// Drops the session "Always Allow" grants of every matching chat.
    ///
    /// A grant was given under the policy in force at the time. Moving a
    /// project or the rootless chat to a stricter mode must not leave a
    /// grant from the looser one answering for it.
    func clearSessionApprovals(where matches: (AppChat) -> Bool) {
        let sessionIDs = chats.filter(matches).map(\.id.uuidString)
        guard !sessionIDs.isEmpty else { return }
        Task {
            for sessionID in sessionIDs {
                await SessionApprovalStore.shared.clear(sessionID: sessionID)
            }
        }
    }
}
