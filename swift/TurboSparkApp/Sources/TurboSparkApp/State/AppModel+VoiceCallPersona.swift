import Foundation
import TurboSpark

/// Persona call mode on the app side: which chat it runs on, the per-turn
/// plan the generation reads, and the two sends that start a turn without a
/// press of Send. Both sends go straight to `executeGenerationTurn`, never
/// through `run()`: `run()` dispatches `/` commands, `#` memory saves and
/// `!` shell commands, and a misheard line must never reach those.
extension AppModelVoiceCallPort: VoiceCallPersonaPort {
    func beginPersonaCall(chatID: UUID) -> VoiceCallPersonaStart { model.beginVoiceCallPersona(chatID: chatID) }
    func submitPersonaUtterance(_ text: String, chatID: UUID) -> Bool { model.submitPersonaUtterance(text, chatID: chatID) }
    func startCallTurn(_ cue: VoiceCallCue, chatID: UUID) -> Bool { model.startVoiceCallTurn(cue, chatID: chatID) }
    func endPersonaCall(chatID: UUID) { model.endVoiceCallPersona(chatID: chatID) }
}

extension AppModel {
    /// Persona mode runs on a local chat outside any project: a project
    /// brings its own instructions and tools, a remote model its own tool
    /// decision, and a Ghost chat's transcript lives in the vault.
    func beginVoiceCallPersona(chatID: UUID) -> VoiceCallPersonaStart {
        guard voiceCallVoice.persona else { return .off }
        let existing = chats.first { $0.id == chatID }
        let projectID = existing?.projectID ?? (existing == nil ? selectedProjectID : nil)
        guard projectID == nil, existing?.isGhost != true, remoteSelections[chatID] == nil else {
            return .refused(AppStrings.localized(
                "Persona mode works in a local chat outside a project. This call uses the composer."))
        }
        // A fresh window's chat exists only after its first prompt; a
        // persona turn may come first (the hello), so it is made here, as
        // `run()` does lazily.
        if existing == nil {
            chats.insert(AppChat(id: chatID, projectID: nil), at: 0)
        }
        voiceCallPersonaChatID = chatID
        voiceCallPersonaTurnIndex = 0
        voiceCallPendingNote = nil
        voiceCallPendingCue = nil
        return .on
    }

    func endVoiceCallPersona(chatID: UUID) {
        guard voiceCallPersonaChatID == chatID else { return }
        voiceCallPersonaChatID = nil
        voiceCallPendingNote = nil
        voiceCallPendingCue = nil
    }

    /// The plan for a turn on `chatID`, or nil outside persona mode. The
    /// transient note and cue are consumed: one turn, one note.
    func voiceCallTurnPlan(chatID: UUID) -> VoiceCallTurnPlan? {
        guard voiceCallPersonaChatID == chatID, let chat = chats.first(where: { $0.id == chatID }) else { return nil }
        defer { voiceCallPendingNote = nil; voiceCallPendingCue = nil }
        return VoiceCallTurnPlan(
            systemPrompt: VoiceCallPersona.systemPrompt(character: chat.systemPrompt ?? ""),
            note: voiceCallPendingNote, cue: voiceCallPendingCue)
    }

    private func personaGateFacts(chatID: UUID, text: String) -> VoiceCallPersonaSubmitGate.Facts {
        VoiceCallPersonaSubmitGate.Facts(
            personaOn: voiceCallVoice.persona,
            callEnabled: voiceCallEnabled,
            personaChat: voiceCallPersonaChatID == chatID,
            selected: selectedChatID == chatID,
            // The plan is what turns tools off, and it exists exactly while
            // this chat is the persona chat.
            toolsOff: voiceCallPersonaChatID == chatID && remoteSelections[chatID] == nil,
            approvalPending: hasPendingVoiceCallApproval,
            turnBusy: generating || submitting,
            canRun: !imageModeEnabled && Self.canRunTerms(
                generating: generating, submitting: submitting, opening: opening,
                hasPendingCall: pendingToolCall != nil, hasSession: hasTurnModel, hasInput: true),
            text: text)
    }

    /// The caller's line as a turn. Re-checks every guard, runs the
    /// `UserPromptSubmit` hooks as a typed prompt would, then appends the
    /// line and generates with the persona plan. Returns whether it started.
    func submitPersonaUtterance(_ text: String, chatID: UUID) -> Bool {
        guard VoiceCallPersonaSubmitGate.permits(personaGateFacts(chatID: chatID, text: text)) else { return false }
        submitting = true
        submissionTask = Task {
            defer {
                self.submitting = false
                self.submissionTask = nil
                if !self.generating { self.isCancellationPending = false }
            }
            let verdict = await self.evaluateUserPromptSubmit(prompt: text, chatID: chatID, project: nil)
            guard !Task.isCancelled else { return }
            if verdict.preventContinuation {
                self.error = verdict.continuationStopReason ?? "A hook declined to continue this prompt."
                return
            }
            if verdict.isBlocked {
                self.error = verdict.blockReason ?? AppStrings.localized("Prompt blocked by a UserPromptSubmit hook.")
                return
            }
            // The call may have ended or moved while the hook ran.
            guard self.session != nil, self.voiceCallPersonaChatID == chatID,
                  self.chats.contains(where: { $0.id == chatID }) else { return }
            var content = UnicodeSanitization.sanitize(text)
            if let context = verdict.additionalContext, !context.isEmpty {
                content += "\n\n<hook_context>\n\(context)\n</hook_context>"
            }
            self.voiceCallPendingNote = VoiceCallSizeNote.note(
                for: text, seed: "\(chatID.uuidString)-\(self.voiceCallPersonaTurnIndex)")
            self.voiceCallPersonaTurnIndex += 1
            self.recordTitleGenerationAttempt(chatID: chatID, firstUserMessage: content)
            self.mutateRecoveryState(for: chatID) { messages, anchor in
                messages.append(AppChatMessage(role: .user, content: content))
                anchor = nil
            }
            self.executeGenerationTurn(step: 0, chatID: chatID)
        }
        return true
    }

    /// A turn the caller did not speak: the cue rides as a transient
    /// caller-side message, so nothing is stored but the reply.
    func startVoiceCallTurn(_ cue: VoiceCallCue, chatID: UUID) -> Bool {
        guard VoiceCallPersonaSubmitGate.permits(personaGateFacts(chatID: chatID, text: cue.rawValue)),
              session != nil else { return false }
        voiceCallPendingCue = cue
        executeGenerationTurn(step: 0, chatID: chatID)
        return true
    }
}
