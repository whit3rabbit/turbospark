import Foundation
import TurboSpark

/// One automatic repair of a broken `ui` card on the local model.
///
/// A small local model sometimes writes what OpenUI Lang does not have, most
/// often a formula with `^`. The parser drops that part, so the card draws a
/// wrong number with no error. The Rust side names each problem and judges
/// the answer: a repair is used only when it has strictly fewer problems.
enum AppGenUiCardRepair {
    static let maxNewTokens: UInt32 = 1_024

    typealias Completion = ([ChatMessage], GenerateOptions) async throws -> String

    struct Fence: Equatable {
        /// The program, without the fence lines.
        let body: Range<String.Index>
        let source: String
    }

    /// The first `ui` fence of a finished reply whose card has a problem.
    static func brokenCard(in content: String) -> Fence? {
        guard content.contains("```ui") || content.contains("~~~ui") else { return nil }
        return fences(in: content).first { ((try? GenUi.repairPrompt($0.source)) ?? nil) != nil }
    }

    /// `ui` fences as CommonMark closes them: a line of the same character,
    /// at least as long as the opening one. An unclosed fence runs to the end.
    static func fences(in content: String) -> [Fence] {
        var out: [Fence] = []
        var open: (mark: Character, count: Int, isCard: Bool, start: String.Index)?
        var line = content.startIndex
        while line < content.endIndex {
            let end = content[line...].firstIndex(where: \.isNewline) ?? content.endIndex
            let next = end < content.endIndex ? content.index(after: end) : end
            let text = content[line..<end].drop { $0 == " " }
            if let mark = text.first, mark == "`" || mark == "~" {
                let count = text.prefix { $0 == mark }.count
                let info = text.dropFirst(count).trimmingCharacters(in: .whitespaces)
                if let current = open {
                    if mark == current.mark, count >= current.count, info.isEmpty {
                        append(content, current.start..<line, isCard: current.isCard, to: &out)
                        open = nil
                    }
                } else if count >= 3 {
                    open = (mark, count, GenUiLibrary(fence: CodeFenceInfo.parse(info).language) == .cards, next)
                }
            }
            line = next
        }
        if let current = open {
            append(content, current.start..<content.endIndex, isCard: current.isCard, to: &out)
        }
        return out
    }

    private static func append(_ content: String, _ range: Range<String.Index>, isCard: Bool, to out: inout [Fence]) {
        guard isCard else { return }
        out.append(Fence(body: range, source: String(content[range])))
    }

    /// The reply with its broken card repaired, or nil when there is nothing
    /// to repair, the model failed, or its answer is no better.
    static func repaired(_ content: String, completion: Completion) async -> String? {
        guard let fence = brokenCard(in: content),
            let ask = (try? GenUi.repairPrompt(fence.source)) ?? nil,
            let library = try? GenUi.cardsSystemPrompt()
        else { return nil }
        let messages = [
            ChatMessage.system(library),
            ChatMessage.user("```ui\n\(fence.source)\n```\n\n\(ask)"),
        ]
        var options = GenerateOptions()
        options.reasoning = .off
        options.temperature = 0.2
        options.maxNewTokens = maxNewTokens
        guard let reply = try? await completion(messages, options), !Task.isCancelled,
            let fixed = (try? GenUi.applyRepair(fence.source, reply: reply)) ?? nil,
            // A program holding a fence line would end the block early.
            !fixed.contains("```"), !fixed.contains("~~~")
        else { return nil }
        return content.replacingCharacters(in: fence.body, with: fixed + "\n")
    }

    static func repaired(_ content: String, session: TurboSparkSession) async -> String? {
        await repaired(content) { messages, options in
            var response = ""
            for try await event in session.generateAnswer(messages, options: options) {
                try Task.checkCancellation()
                if case .content(let chunk) = event { response += chunk }
            }
            return response
        }
    }
}

struct PendingGenUiCardRepair: Equatable, Sendable {
    let chatID: UUID
    let messageID: UUID
}

extension AppModel {
    /// Queues the reply just committed to `chatID` if its card is broken.
    /// Called once per committed reply, which is what limits a card to one
    /// repair. Local chats only: a remote provider is never sent a request
    /// the person did not make.
    func recordGenUiCardRepair(chatID: UUID) {
        guard genUiCardsEnabled, remoteSelections[chatID] == nil,
            let message = turnMessages(for: chatID).last,
            message.role == .assistant, AppGenUiCardRepair.brokenCard(in: message.content) != nil
        else { return }
        // Ids only: a vault lock must not leave the text behind in a queue.
        pendingGenUiCardRepairs.append(PendingGenUiCardRepair(chatID: chatID, messageID: message.id))
    }

    /// Runs queued repairs once the foreground turn has drained, under the
    /// same idleness rule as title generation, which waits behind them: the
    /// person is looking at the card.
    func drainPendingGenUiCardRepairsIfIdle(session: TurboSparkSession? = nil) {
        guard !generating, !submitting, pendingToolCall == nil, genUiCardRepairTask == nil,
            genUiCardRepairOverride != nil || session != nil, !pendingGenUiCardRepairs.isEmpty
        else { return }
        let pending = pendingGenUiCardRepairs.removeFirst()
        guard let content = turnMessages(for: pending.chatID).first(where: { $0.id == pending.messageID })?.content
        else { return drainPendingGenUiCardRepairsIfIdle(session: session) }
        let override = genUiCardRepairOverride
        repairingGenUiMessageID = pending.messageID
        genUiCardRepairTask = Task { @MainActor [weak self] in
            var fixed: String?
            if let override {
                fixed = await AppGenUiCardRepair.repaired(content, completion: override)
            } else if let session {
                fixed = await AppGenUiCardRepair.repaired(content, session: session)
            }
            guard let self else { return }
            if let fixed, !Task.isCancelled { self.applyGenUiCardRepair(pending, from: content, to: fixed) }
            self.repairingGenUiMessageID = nil
            self.genUiCardRepairTask = nil
            self.drainPendingGenUiCardRepairsIfIdle(session: session)
            self.drainPendingTitleGenerationIfIdle(session: session)
        }
    }

    /// Foreground work takes the session; the card keeps its notice.
    func interruptGenUiCardRepairForForeground() async {
        guard let task = genUiCardRepairTask else { return }
        task.cancel()
        await task.value
    }

    /// Only if the reply is still what was repaired: the person may have
    /// edited, retried or deleted it meanwhile.
    private func applyGenUiCardRepair(_ pending: PendingGenUiCardRepair, from original: String, to content: String) {
        guard turnMessages(for: pending.chatID).contains(where: { $0.id == pending.messageID && $0.content == original })
        else { return }
        mutateTurnMessages(for: pending.chatID) { messages in
            guard let index = messages.firstIndex(where: { $0.id == pending.messageID }) else { return }
            messages[index].content = content
        }
    }
}
