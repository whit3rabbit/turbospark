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

    /// Muse Glimmer reasons on every turn, whatever level is asked for.
    func testModelThatReasonsDespiteOffIsAskedAgainAtItsLowestLevelWithRoomToAnswer() async {
        var requests: [GenerateOptions] = []
        let title = await AppTitleGeneration.generateTitle(
            firstUserMessage: "Explain how coastal wetlands reduce flood damage.",
            lowestReasoning: .medium,
            completion: { _, options in
                requests.append(options)
                return options.reasoning == .off ? nil : "Coastal Wetlands and Floods"
            })

        XCTAssertEqual(title, "Coastal Wetlands and Floods")
        XCTAssertEqual(requests.map(\.reasoning), [.off, .medium])
        XCTAssertEqual(requests.map(\.maxNewTokens), [64, 512])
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
