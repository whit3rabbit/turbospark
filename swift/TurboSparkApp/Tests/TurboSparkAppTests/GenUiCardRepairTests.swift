import TurboSpark
import XCTest

@testable import TurboSparkApp

/// The one automatic repair of a broken `ui` card, with the model replaced by
/// a closure. The Rust side judges the answer, so its real code runs here.
@MainActor
final class GenUiCardRepairTests: XCTestCase {
    private static let broken = "root = Col([t])\n$r = 2\nt = Text(\"Total \" + (1 + $r)^3)"
    private static let fix = "t = Text(\"Total \" + @Pow(1 + $r, 3))"

    private func reply(_ card: String) -> String { "Here it is:\n\n```ui\n\(card)\n```\n\nDone." }

    private func makeModel(_ content: String) -> (AppModel, UUID, UUID) {
        AppChatFileStore.save(.empty())
        let model = AppModel()
        model.stopCronScheduler()
        let message = AppChatMessage(role: .assistant, content: content)
        let chat = AppChat(title: "T", messages: [AppChatMessage(role: .user, content: "q"), message])
        model.chats = [chat]
        model.genUiCardsEnabled = true
        return (model, chat.id, message.id)
    }

    func testFencesFollowCommonMark() {
        let text = "~~~~ui\na\n~~~\n~~~~\n```swift\n```ui\n```\n  ```UI\nb\n```\n```ui\nopen"
        XCTAssertEqual(AppGenUiCardRepair.fences(in: text).map(\.source), ["a\n~~~\n", "b\n", "open"])
        XCTAssertNil(AppGenUiCardRepair.brokenCard(in: "no card, 2 ^ 3"))
        XCTAssertNil(AppGenUiCardRepair.brokenCard(in: reply("root = Col([Text(\"fine\")])")))
        XCTAssertNotNil(AppGenUiCardRepair.brokenCard(in: reply(Self.broken)))
    }

    func testARepairReplacesOnlyTheCard() async throws {
        var asked: [ChatMessage] = []
        var used = GenerateOptions()
        let out = await AppGenUiCardRepair.repaired(reply(Self.broken)) { messages, options in
            asked = messages
            used = options
            return "```ui\n\(Self.fix)\n```"
        }
        let fixed = try XCTUnwrap(out)
        XCTAssertTrue(fixed.hasPrefix("Here it is:\n\n```ui\nroot = ") && fixed.hasSuffix("\n```\n\nDone."), fixed)
        XCTAssertTrue(fixed.contains("@Pow(1 + $r, 3)") && !fixed.contains("^"), fixed)
        XCTAssertNil(AppGenUiCardRepair.brokenCard(in: fixed))
        XCTAssertTrue(asked.last?.content.contains("(1 + $r)^3") ?? false, "the model sees its own program")
        XCTAssertEqual(used.maxNewTokens, AppGenUiCardRepair.maxNewTokens)
    }

    func testAnUnusableAnswerKeepsTheReply() async {
        for answer in ["", "Sorry, I cannot.", "t = Text(\"Total \" + (1 + $r)^4)", "root = Col([Html()])"] {
            let out = await AppGenUiCardRepair.repaired(reply(Self.broken)) { _, _ in answer }
            XCTAssertNil(out, answer)
        }
        let failed = await AppGenUiCardRepair.repaired(reply(Self.broken)) { _, _ in throw CancellationError() }
        XCTAssertNil(failed)
    }

    func testTheTurnTailRepairsACommittedCardOnce() async {
        let (model, chat, message) = makeModel(reply(Self.broken))
        var calls = 0
        model.genUiCardRepairOverride = { _, _ in calls += 1; return "t = Text(\"Total \" + (1 + $r)^4)" }
        model.recordGenUiCardRepair(chatID: chat)

        model.generating = true
        model.drainPendingGenUiCardRepairsIfIdle()
        XCTAssertNil(model.genUiCardRepairTask, "a running turn owns the session")
        model.generating = false

        model.drainPendingGenUiCardRepairsIfIdle()
        XCTAssertEqual(model.repairingGenUiMessageID, message)
        await model.genUiCardRepairTask?.value
        XCTAssertNil(model.repairingGenUiMessageID)
        model.drainPendingGenUiCardRepairsIfIdle()
        XCTAssertNil(model.genUiCardRepairTask, "a failed repair is not tried again")
        XCTAssertEqual(calls, 1)
        XCTAssertEqual(model.turnMessages(for: chat).last?.content, reply(Self.broken))

        model.genUiCardRepairOverride = { _, _ in Self.fix }
        model.recordGenUiCardRepair(chatID: chat)
        model.drainPendingGenUiCardRepairsIfIdle()
        await model.genUiCardRepairTask?.value
        XCTAssertTrue(model.turnMessages(for: chat).last?.content.contains("@Pow") ?? false)
    }

    func testForegroundWorkAndEditsWinOverARepair() async {
        let (model, chat, message) = makeModel(reply(Self.broken))
        model.genUiCardRepairOverride = { _, _ in
            try await Task.sleep(for: .seconds(30))
            return Self.fix
        }
        model.recordGenUiCardRepair(chatID: chat)
        model.drainPendingGenUiCardRepairsIfIdle()
        await model.interruptGenUiCardRepairForForeground()
        XCTAssertNil(model.genUiCardRepairTask)
        XCTAssertEqual(model.turnMessages(for: chat).last?.content, reply(Self.broken))

        // Edited while the model was writing: the edit stays.
        model.genUiCardRepairOverride = { _, _ in
            await MainActor.run {
                model.mutateTurnMessages(for: chat) { rows in
                    rows[rows.firstIndex { $0.id == message }!].content = "edited"
                }
            }
            return Self.fix
        }
        model.recordGenUiCardRepair(chatID: chat)
        model.drainPendingGenUiCardRepairsIfIdle()
        await model.genUiCardRepairTask?.value
        XCTAssertEqual(model.turnMessages(for: chat).last?.content, "edited")
    }

    func testOnlyLocalChatsWithCardsOnAreRepaired() {
        let (model, chat, _) = makeModel(reply(Self.broken))
        model.genUiCardsEnabled = false
        model.recordGenUiCardRepair(chatID: chat)
        XCTAssertTrue(model.pendingGenUiCardRepairs.isEmpty)
        model.genUiCardsEnabled = true
        model.remoteSelections[chat] = RemoteModelSelection(providerID: UUID(), modelID: "m")
        model.recordGenUiCardRepair(chatID: chat)
        XCTAssertTrue(model.pendingGenUiCardRepairs.isEmpty, "nothing is sent to a provider on its own")
        model.remoteSelections[chat] = nil
        model.recordGenUiCardRepair(chatID: chat)
        XCTAssertEqual(model.pendingGenUiCardRepairs.count, 1)
    }
}
