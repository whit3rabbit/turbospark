import XCTest
import TurboSpark
@testable import TurboSparkApp

final class AppTitleGenerationTests: XCTestCase {
    func testUsableOutputUsesSmallPlainTextLocalCompletion() async {
        let title = await AppTitleGeneration.generateTitle(
            firstUserMessage: "Explain how a local session model works.",
            completion: { messages, options in
                XCTAssertEqual(messages.map(\.role), [.system, .user])
                XCTAssertTrue(messages[0].content.localizedCaseInsensitiveContains("plain text"))
                XCTAssertEqual(messages[1].content, "Explain how a local session model works.")
                XCTAssertEqual(options.reasoning, .off)
                XCTAssertEqual(options.temperature, 0.2)
                XCTAssertEqual(options.maxNewTokens, 64)
                return "  Local session models  "
            })

        XCTAssertEqual(title, "Local session models")
    }

    /// Against a real model, through the session the app uses:
    ///
    ///     TURBOSPARK_TEST_MODEL=~/.turbospark/models/text/museglimmer-1.5.gturbo \
    ///       swift test -Xbuild-tools-swiftc -suppress-warnings --filter AppTitleGenerationTests
    func testRealModelWritesATitle() async throws {
        guard let path = ProcessInfo.processInfo.environment["TURBOSPARK_TEST_MODEL"], !path.isEmpty
        else { throw XCTSkip("set TURBOSPARK_TEST_MODEL to a .gturbo install to run this") }
        var open = OpenOptions()
        open.maxContext = .fixed(4096)
        let session = try await TurboSparkSession(modelPath: path, options: open)

        let title = await AppTitleGeneration.generateTitle(
            session: session,
            firstUserMessage: "Explain how coastal wetlands reduce flood damage.")

        print("TITLE \(title ?? "nil") levels \(session.info.reasoningEfforts)")
        XCTAssertNotNil(title)
    }

    private func turn(_ messages: [ChatMessage], reply: String, _ options: GenerateOptions) -> AppTitleTurn {
        AppTitleTurn(
            chatID: UUID(), sessionID: ObjectIdentifier(self), messages: messages,
            reply: reply, options: options)
    }

    /// The prompt must open with exactly what the engine already read. Tools
    /// and reasoning are written into it, so both must match the turn.
    func testATitleAskedInTheChatRepeatsTheTurnsPrompt() async {
        var options = GenerateOptions()
        options.reasoning = .low
        options.temperature = 0.9
        options.maxNewTokens = 4096
        options.tools = [ToolSpec(name: "read_file", description: "Reads a file")]
        let chat: [ChatMessage] = [.system("Rules"), .user("Explain tides.")]
        let expected = chat + [.assistant("The moon."), .user(AppTitleGeneration.inChatRequest)]

        let title = await AppTitleGeneration.generateTitle(
            firstUserMessage: "Explain tides.", turn: turn(chat, reply: "The moon.", options)
        ) { messages, sent in
            XCTAssertEqual(messages, expected)
            XCTAssertEqual(sent.tools, options.tools)
            XCTAssertEqual(sent.reasoning, .low)
            XCTAssertEqual(sent.maxNewTokens, 64 + AppAnswerStream.thinkingTokens)
            XCTAssertEqual(sent.temperature, 0.2)
            return "How Tides Work"
        }
        XCTAssertEqual(title, "How Tides Work")

        // A reply that ran past the output limit is one assistant row, because
        // a template can refuse two in a row.
        let continued = turn(chat + [.assistant("The mo")], reply: "on.", options)
        XCTAssertEqual(continued.titleRequest, expected)
    }

    func testATurnThatCannotBeReusedAsksSeparately() async {
        let image = ChatMessage(role: .user, content: "What is this?", images: [.path("/tmp/a.png")])
        for unusable in [
            turn([.user("hi")], reply: "", GenerateOptions()),
            turn([image], reply: "A cat.", GenerateOptions()),
        ] {
            _ = await AppTitleGeneration.generateTitle(firstUserMessage: "hi", turn: unusable) {
                messages, options in
                XCTAssertEqual(messages.map(\.role), [.system, .user])
                XCTAssertEqual(options.maxNewTokens, 64)
                return "A title"
            }
        }
    }

    func testMarkupIsNotATitle() {
        for reply in ["```ui\nroot = Card([])\n```", "<tool_call>{}</tool_call>", "{\"name\": \"x\"}"] {
            XCTAssertNil(AppTitleGeneration.candidateTitle(from: "hi", replyHint: reply), reply)
        }
    }

    func testEmptyOutputIsRejected() async {
        let title = await AppTitleGeneration.generateTitle(
            firstUserMessage: "Explain local sessions.",
            completion: { _, _ in " \n\t  " })

        XCTAssertNil(title)
    }

    func testMultilineOutputUsesFirstNonemptyLineAsOneLine() async {
        let title = await AppTitleGeneration.generateTitle(
            firstUserMessage: "Explain local sessions.",
            completion: { _, _ in " \n  Local   session\tmodels \nExtra explanation" })

        XCTAssertEqual(title, "Local session models")
    }

    func testVerboseOutputIsCappedAtEightyCharacters() async {
        let firstLine = String(repeating: "Title ", count: 20)
        let title = await AppTitleGeneration.generateTitle(
            firstUserMessage: "Explain local sessions.",
            completion: { _, _ in "\(firstLine)\nIgnore this explanation" })

        XCTAssertEqual(title?.count, 80)
        let normalizedFirstLine = firstLine.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        XCTAssertEqual(title, String(normalizedFirstLine.prefix(80)))
    }

    func testNormalizedWholeMessageEchoIsRejected() async {
        let message = "Explain   local sessions\nwith a short example."
        let title = await AppTitleGeneration.generateTitle(
            firstUserMessage: message,
            completion: { _, _ in " explain local SESSIONS with a short example. " })

        XCTAssertNil(title)
    }

    func testExactMultilineWholeMessageEchoIsRejected() async {
        let message = "Explain local sessions\nwith a short example."
        let title = await AppTitleGeneration.generateTitle(
            firstUserMessage: message,
            completion: { _, _ in message })

        XCTAssertNil(title)
    }

    func testSidecarFailureReturnsNil() async {
        enum SidecarFailure: Error { case unavailable }

        let title = await AppTitleGeneration.generateTitle(
            firstUserMessage: "Explain local sessions.",
            completion: { _, _ in throw SidecarFailure.unavailable })

        XCTAssertNil(title)
    }
}
