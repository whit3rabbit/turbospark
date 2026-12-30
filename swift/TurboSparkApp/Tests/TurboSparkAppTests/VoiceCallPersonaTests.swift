import Foundation
import XCTest

@testable import TurboSpark
@testable import TurboSparkApp

/// Persona call mode: the send gate, the seeded size note, the history the
/// model sees, and the controller's hello and silence ladder.
@MainActor
final class FakePersonaPort: VoiceCallPersonaPort {
    var start: VoiceCallPersonaStart = .on
    var accepts = true
    var begun: [UUID] = []
    var ended: [UUID] = []
    var utterances: [String] = []
    var cues: [VoiceCallCue] = []
    /// Called when a turn starts, so a test can raise the chat's turn.
    var onTurn: (@MainActor () -> Void)?
    func beginPersonaCall(chatID: UUID) -> VoiceCallPersonaStart { begun.append(chatID); return start }
    func submitPersonaUtterance(_ text: String, chatID: UUID) -> Bool {
        utterances.append(text)
        if accepts { onTurn?() }
        return accepts
    }
    func startCallTurn(_ cue: VoiceCallCue, chatID: UUID) -> Bool {
        cues.append(cue)
        if accepts { onTurn?() }
        return accepts
    }
    func endPersonaCall(chatID: UUID) { ended.append(chatID) }
}

@MainActor
final class VoiceCallPersonaTests: XCTestCase {
    // MARK: - Gate

    private let open = VoiceCallPersonaSubmitGate.Facts(
        personaOn: true, callEnabled: true, personaChat: true, selected: true, toolsOff: true,
        approvalPending: false, turnBusy: false, canRun: true, text: "hi there")

    func testGatePermitsOnlyWhenEveryFactHolds() {
        XCTAssertTrue(VoiceCallPersonaSubmitGate.permits(open))
        let flips: [(String, (inout VoiceCallPersonaSubmitGate.Facts) -> Void)] = [
            ("personaOn", { $0.personaOn = false }),
            ("callEnabled", { $0.callEnabled = false }),
            ("personaChat", { $0.personaChat = false }),
            ("selected", { $0.selected = false }),
            ("toolsOff", { $0.toolsOff = false }),
            ("approvalPending", { $0.approvalPending = true }),
            ("turnBusy", { $0.turnBusy = true }),
            ("canRun", { $0.canRun = false }),
            ("text", { $0.text = "  \n" }),
        ]
        for (name, flip) in flips {
            var facts = open
            flip(&facts)
            XCTAssertFalse(VoiceCallPersonaSubmitGate.permits(facts), name)
        }
    }

    // MARK: - Size note

    func testSizeNoteIsSeededAndStable() {
        let line = "I went hiking today and it was lovely"
        let first = VoiceCallSizeNote.note(for: line, seed: "chat-3")
        XCTAssertEqual(first, VoiceCallSizeNote.note(for: line, seed: "chat-3"))
        XCTAssertNotNil(first)
        // Different turns draw differently somewhere across a handful of seeds.
        let bands = Set((0..<20).map { VoiceCallSizeNote.band(for: line, seed: "chat-\($0)") })
        XCTAssertGreaterThan(bands.count, 1)
    }

    func testSizeNoteSkipsAndGoodbye() {
        XCTAssertEqual(VoiceCallSizeNote.note(for: "ok bye for now", seed: "s"), VoiceCallSizeNote.goodbyeNote)
        XCTAssertNil(VoiceCallSizeNote.note(for: "I'm going to hang up", seed: "s"))
        XCTAssertNil(VoiceCallSizeNote.note(for: "shut up", seed: "s"))
        XCTAssertNil(VoiceCallSizeNote.note(for: "what's the weather tomorrow", seed: "s"))
        // Whole words: "maybe" is not "bye".
        XCTAssertNotEqual(VoiceCallSizeNote.note(for: "maybe later", seed: "s"), VoiceCallSizeNote.goodbyeNote)
    }

    func testSizeNoteKindsAndWeights() {
        XCTAssertEqual(VoiceCallSizeNote.kind(of: "what do you think I should do"), .advice)
        XCTAssertEqual(VoiceCallSizeNote.kind(of: "guess what happened"), .news)
        XCTAssertEqual(VoiceCallSizeNote.kind(of: "nice"), .other)
        for kind in [VoiceCallSizeNote.LineKind.advice, .news, .other] {
            XCTAssertEqual(VoiceCallSizeNote.weights(kind).reduce(0, +), 1, accuracy: 1e-9)
        }
    }

    func testAQuestionNeverGetsABareReply() {
        for index in 0..<200 {
            XCTAssertNotEqual(VoiceCallSizeNote.band(for: "how are you?", seed: "q-\(index)"), .bare)
        }
    }

    func testDrawsAreInUnitRange() {
        for index in 0..<50 {
            let (a, b) = VoiceCallSizeNote.draws("seed-\(index)")
            XCTAssertTrue((0..<1).contains(a) && (0..<1).contains(b))
        }
    }

    // MARK: - History and plan

    private func personaModel() -> (AppModel, UUID) {
        let model = AppModel()
        model.selectedSystemPromptID = nil
        model.selectedPersonalityID = nil
        var chat = AppChat(title: "call")
        chat.messages = [AppChatMessage(role: .user, content: "hello")]
        model.chats = [chat]
        return (model, chat.id)
    }

    func testNilPlanLeavesHistoryUnchanged() {
        let (model, _) = personaModel()
        let plain = model.buildAppendOnlyHistoryProjection(chatIndex: 0, project: nil)
        let withNil = model.buildAppendOnlyHistoryProjection(chatIndex: 0, project: nil, callPlan: nil)
        XCTAssertEqual(plain.messages.map(\.content), withNil.messages.map(\.content))
        XCTAssertEqual(plain.messages.map(\.role), withNil.messages.map(\.role))
        XCTAssertEqual(plain.sourceRowIndexByMessage, withNil.sourceRowIndexByMessage)
    }

    func testPlanSetsPromptNoteAndCueWithoutStoringThem() {
        let (model, _) = personaModel()
        let plan = VoiceCallTurnPlan(systemPrompt: "PERSONA-SENTINEL", note: "NOTE-SENTINEL", cue: .checkIn)
        let projection = model.buildAppendOnlyHistoryProjection(chatIndex: 0, project: nil, callPlan: plan)
        let system = projection.messages.filter { $0.role == .system }.map(\.content).joined()
        XCTAssertTrue(system.contains("PERSONA-SENTINEL"))
        let users = projection.messages.filter { $0.role == .user }
        XCTAssertEqual(users.first?.content, "hello\n\nNOTE-SENTINEL")
        XCTAssertEqual(projection.messages.last?.role, .user)
        XCTAssertEqual(projection.messages.last?.content, VoiceCallCue.checkIn.text)
        XCTAssertNil(projection.sourceRowIndexByMessage.last ?? nil)
        // Nothing was written to the transcript.
        XCTAssertEqual(model.chats[0].messages.map(\.content), ["hello"])
    }

    func testPlanExistsOnlyForThePersonaChatAndConsumesItsNote() {
        let (model, chatID) = personaModel()
        XCTAssertNil(model.voiceCallTurnPlan(chatID: chatID))
        model.voiceCallVoice.persona = true
        XCTAssertEqual(model.beginVoiceCallPersona(chatID: chatID), .on)
        model.voiceCallPendingNote = "N"
        model.voiceCallPendingCue = .hello
        let plan = model.voiceCallTurnPlan(chatID: chatID)
        XCTAssertEqual(plan?.note, "N")
        XCTAssertEqual(plan?.cue, .hello)
        XCTAssertTrue(plan?.systemPrompt.contains(VoiceCallPersona.defaultCharacter) == true)
        let again = model.voiceCallTurnPlan(chatID: chatID)
        XCTAssertNil(again?.note)
        XCTAssertNil(again?.cue)
        XCTAssertNil(model.voiceCallTurnPlan(chatID: UUID()))
        model.endVoiceCallPersona(chatID: chatID)
        XCTAssertNil(model.voiceCallTurnPlan(chatID: chatID))
    }

    func testPersonaIsOffOrRefusedOutsideALocalChat() {
        let (model, chatID) = personaModel()
        XCTAssertEqual(model.beginVoiceCallPersona(chatID: chatID), .off)
        model.voiceCallVoice.persona = true
        let project = AppProject(name: "p", rootDirectoryPath: "/tmp/p", agentType: .coder,
                                 customInstructions: "", permissions: .standard, maxAutonomousSteps: 5)
        model.projects.append(project)
        model.chats[0].projectID = project.id
        if case .refused = model.beginVoiceCallPersona(chatID: chatID) {} else { XCTFail("project chat must refuse") }
        XCTAssertNil(model.voiceCallPersonaChatID)
    }

    func testPersonaSendRefusesWithoutAModelAndStoresNothing() {
        let (model, chatID) = personaModel()
        model.voiceCallVoice.persona = true
        model.voiceCallEnabled = true
        model.selectedChatID = chatID
        _ = model.beginVoiceCallPersona(chatID: chatID)
        XCTAssertFalse(model.submitPersonaUtterance("!ls", chatID: chatID))
        XCTAssertFalse(model.startVoiceCallTurn(.hello, chatID: chatID))
        XCTAssertEqual(model.chats[0].messages.map(\.content), ["hello"])
        XCTAssertNil(model.voiceCallPendingCue)
    }

    /// A misheard "!ls" must never reach `run()`, which runs `!` commands.
    func testPersonaPathNeverCallsRun() throws {
        let url = VoiceCallSources.directory().appendingPathComponent("State/AppModel+VoiceCallPersona.swift")
        let source = try String(contentsOf: url, encoding: .utf8)
        let code = source.split(separator: "\n").filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("///")
            && !$0.trimmingCharacters(in: .whitespaces).hasPrefix("//") }.joined(separator: "\n")
        XCTAssertNil(code.range(of: #"\brun\("#, options: .regularExpression))
        XCTAssertTrue(code.contains("executeGenerationTurn(step: 0, chatID: chatID)"))
    }

    // MARK: - Controller

    private func personaHarness(_ port: FakePersonaPort) -> CallHarness {
        let harness = CallHarness(persona: port)
        port.onTurn = { [unowned harness] in
            harness.chat.isTurnBusy = true
            harness.chat.emit(.turnStarted)
        }
        harness.controller.silenceNudgeSeconds = 2
        return harness
    }

    func testHelloOnceWhenTheRecognizerIsReady() async {
        let port = FakePersonaPort()
        let h = personaHarness(port)
        await h.startCall()
        XCTAssertEqual(port.begun, [h.chat.selectedChatID])
        XCTAssertEqual(port.cues, [.hello])
    }

    func testNoHelloWhenPersonaIsOff() async {
        let port = FakePersonaPort()
        port.start = .off
        let h = personaHarness(port)
        await h.startCall()
        XCTAssertEqual(port.cues, [])
        h.silence(5)
        XCTAssertEqual(port.cues, [])
    }

    func testUtteranceGoesToPersonaNotTheDraft() async {
        let port = FakePersonaPort()
        let h = personaHarness(port)
        port.accepts = false
        await h.startCall()
        port.accepts = true
        await h.speakUtterance("tell me about your day")
        XCTAssertEqual(port.utterances, ["tell me about your day"])
        XCTAssertEqual(h.chat.draft, "")
        XCTAssertTrue(h.chat.autoSubmits.isEmpty)
    }

    func testRefusedPersonaSendFallsBackToTheDraft() async {
        let port = FakePersonaPort()
        port.accepts = false
        let h = personaHarness(port)
        await h.startCall()
        await h.speakUtterance("hello you")
        XCTAssertEqual(port.utterances, ["hello you"])
        XCTAssertTrue(h.chat.draft.contains("hello you"))
    }

    func testSilenceLadderStepsAndEndsAfterGiveUp() async {
        let port = FakePersonaPort()
        port.accepts = false
        let h = personaHarness(port)
        await h.startCall()
        port.cues = []
        port.accepts = true
        let finishTurn = {
            h.chat.isTurnBusy = false
            h.chat.emit(.turnFinished(finalReply: nil))
        }
        h.silence(2.1)
        XCTAssertEqual(port.cues, [.nextWord])
        finishTurn()
        await h.settle()
        h.silence(2.1)
        XCTAssertEqual(port.cues, [.nextWord, .checkIn])
        finishTurn()
        await h.settle()
        h.silence(2.1)
        XCTAssertEqual(port.cues, [.nextWord, .checkIn, .giveUp])
        finishTurn()
        await h.settle()
        XCTAssertEqual(h.controller.state, .idle)
        XCTAssertEqual(port.ended.count, 1)
    }

    func testSpeakingOverTheGoodbyeKeepsTheCall() async {
        let port = FakePersonaPort()
        port.accepts = false
        let h = personaHarness(port)
        await h.startCall()
        port.cues = []
        port.accepts = true
        for _ in 0..<2 {
            h.silence(2.1)
            h.chat.isTurnBusy = false
            h.chat.emit(.turnFinished(finalReply: nil))
            await h.settle()
        }
        h.silence(2.1)
        XCTAssertEqual(port.cues.last, .giveUp)
        h.chat.emit(.reply("Goodbye then. Take care"))
        XCTAssertEqual(h.controller.state, .speaking)
        h.talk(0.4, amplitude: 0.2)
        h.chat.isTurnBusy = false
        h.chat.emit(.turnFinished(finalReply: nil))
        await h.settle()
        XCTAssertNotEqual(h.controller.state, .idle)
        XCTAssertTrue(port.ended.isEmpty)
    }

    func testSpeechResetsTheLadder() async {
        let port = FakePersonaPort()
        port.accepts = false
        let h = personaHarness(port)
        await h.startCall()
        port.cues = []
        port.accepts = true
        h.silence(2.1)
        XCTAssertEqual(port.cues, [.nextWord])
        h.chat.isTurnBusy = false
        h.chat.emit(.turnFinished(finalReply: nil))
        await h.settle()
        port.accepts = false
        await h.speakUtterance("still here")
        port.accepts = true
        h.chat.draft = ""
        port.cues = []
        h.silence(2.1)
        XCTAssertEqual(port.cues, [.nextWord])
    }
}
