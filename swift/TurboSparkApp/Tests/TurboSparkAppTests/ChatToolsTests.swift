import XCTest

@testable import TurboSparkApp

/// Tools in Chat. A Chat turn has no project, so its file and shell tools work
/// in the chat's own folder (`ChatWorkingFolderTests`) and the toggle decides
/// whether it is offered any tools at all.
@MainActor
final class ChatToolsTests: XCTestCase {
    private func chatTools(enabled: Bool) -> TurnAvailableTools {
        AppToolCatalog.captureTurnAvailableTools(
            for: nil,
            chatToolsEnabled: enabled,
            globalMcpServers: [],
            contextTokens: nil,
            webToolsEnabled: true)
    }

    func testChatOffersEveryToolThatDoesNotNeedAProject() {
        let names = Set(chatTools(enabled: true).definitions.map { $0.function.name.lowercased() })
        for name in ["websearch", "bash", "bashoutput", "killshell", "fileread", "filewrite", "fileedit", "grep"] {
            XCTAssertTrue(names.contains(name), "\(name) must be offered in Chat: \(names.sorted())")
        }
        XCTAssertTrue(
            names.isDisjoint(with: AppToolRegistry.projectOnlyToolNames),
            "\(names.intersection(AppToolRegistry.projectOnlyToolNames)) need a project's code.")
    }

    func testChatOffersNothingWhenTheToggleIsOff() {
        XCTAssertTrue(chatTools(enabled: false).definitions.isEmpty)
    }

    func testToolCallsAreParsedInChatOnlyWhileTheToggleIsOn() {
        let model = AppModel()
        model.interactionMode = .chat
        let reply = """
            <tool_call>
            <name>websearch</name>
            <arguments>{"query": "anything"}</arguments>
            </tool_call>
            """
        model.chatToolsEnabled = true
        XCTAssertEqual(model.extractToolCalls(from: reply, project: nil).count, 1)
        model.chatToolsEnabled = false
        XCTAssertTrue(model.extractToolCalls(from: reply, project: nil).isEmpty)
    }

    func testChatToolsDefaultOnAndSurviveARoundTrip() throws {
        XCTAssertTrue(MacAppSettings().chatToolsEnabled)
        var settings = MacAppSettings()
        settings.chatToolsEnabled = false
        let data = try JSONEncoder().encode(settings)
        let decoded = try JSONDecoder().decode(MacAppSettings.self, from: data)
        XCTAssertFalse(decoded.chatToolsEnabled)
    }

    func testSettingsWrittenBeforeTheToggleExistedDecodeAsOn() throws {
        let decoded = try JSONDecoder().decode(MacAppSettings.self, from: Data("{}".utf8))
        XCTAssertTrue(decoded.chatToolsEnabled)
    }
}
