import Foundation
import TurboSpark
import XCTest

@testable import TurboSparkApp

/// Gen UI: OpenUI Lang through the real Rust renderer, read into the closed
/// node set. The node reader and the step filter are the security boundary
/// on the Swift side, so each refusal is pinned. There is no web view on this
/// path, so markup can only ever be inert text.
final class GenUiTests: XCTestCase {
    private func card(_ source: String, state: [String: JSONValue] = [:]) -> GenUiCard? {
        GenUiCardSource.card(source, isFinal: true, state: state)
    }

    private let loan = """
        root = Card("Loan", [s, t, b])
        $rate = 3
        s = Slider("Rate", $rate, 0, 10, 0.5, "%")
        t = Text("Rate is " + $rate)
        b = Button("Ask", @ToAssistant("Explain " + $rate + "%"))
        """

    func testEveryComponentKindReadsIntoANode() throws {
        let source = """
            root = Card("All", [Stack([a, b], "row"), c, d, e, f, g, h])
            $n = 2
            $on = true
            $mode = "b"
            a = Text("Head", "heading")
            b = Slider("N", $n, 0, 5)
            c = Stepper("N", $n, 0, 5, 1, "x")
            d = Toggle("On", $on)
            e = Picker("Mode", ["a", "b"], $mode)
            f = Table(["k", "v"], [["one", 1], ["two", true]])
            g = Bars("B", [Bar("q1", 3), Bar("q2", 4.5)])
            h = Button("Go", @Set($n, 4))
            """
        let parsed = try XCTUnwrap(card(source))
        XCTAssertEqual(parsed.title, "All")
        XCTAssertEqual(parsed.children.count, 7)
        guard case .stack(let row, true) = parsed.children[0] else { return XCTFail("\(parsed.children[0])") }
        XCTAssertEqual(row.first, .text("Head", .heading))
        XCTAssertEqual(parsed.children[2], .toggle(label: "On", binding: "$on", value: true))
        XCTAssertEqual(parsed.children[3], .picker(label: "Mode", options: ["a", "b"], binding: "$mode", selected: "b"))
        XCTAssertEqual(parsed.children[4], .table(header: ["k", "v"], rows: [["one", "1"], ["two", "true"]]))
        XCTAssertEqual(parsed.children[6], .button(label: "Go", steps: [.set("$n", .int(4))]))
    }

    func testUserStateFlowsIntoDependentTextAndButtons() throws {
        let parsed = try XCTUnwrap(card(loan, state: ["$rate": .double(7.5)]))
        guard case .slider(let c) = parsed.children[0] else { return XCTFail() }
        XCTAssertEqual(c.value, 7.5)
        XCTAssertEqual(c.binding, "$rate")
        XCTAssertEqual(parsed.children[1], .text("Rate is 7.5", .body))
        XCTAssertEqual(parsed.children[2], .button(label: "Ask", steps: [.compose("Explain 7.5%")]))
    }

    func testOnlyComposeSetAndResetSurvive() throws {
        let source = """
            root = Card("T", [a, b])
            a = Button("Web", @OpenUrl("https://example.com"))
            b = Button("Mixed", Action([@OpenUrl("https://example.com"), @ToAssistant("hi", {secret: 1}), @Reset($x)]))
            $x = 1
            """
        let parsed = try XCTUnwrap(card(source))
        // The OpenUrl-only button has no step left, so it is not drawn at all.
        XCTAssertEqual(parsed.children, [.button(label: "Mixed", steps: [.compose("hi"), .reset(["$x"])])])
    }

    func testMarkupAndScriptStayInertText() throws {
        let parsed = try XCTUnwrap(card(#"root = Card("<b>T</b>", [Text("<script>alert(1)</script>")])"#))
        XCTAssertEqual(parsed.title, "<b>T</b>")
        XCTAssertEqual(parsed.children, [.text("<script>alert(1)</script>", .body)])
    }

    func testUnknownComponentsAndBadControlsAreDropped() throws {
        let source = """
            root = Card("T", [Html("x"), bad, ok])
            bad = Slider("Inverted", $v, 10, 0)
            ok = Text("kept")
            $v = 5
            """
        XCTAssertEqual(try XCTUnwrap(card(source)).children, [.text("kept", .body)])
        XCTAssertNil(card(#"root = Card("T", [Html("x")])"#), "a card with nothing drawable is no card")
        XCTAssertNil(card(#"root = Stack([Text("x")])"#), "the root must be a Card")
    }

    func testBoundsAreEnforced() throws {
        let many = (0..<60).map { "Text(\"t\($0)\")" }.joined(separator: ", ")
        XCTAssertEqual(try XCTUnwrap(card("root = Card(\"T\", [\(many)])")).children.count, GenUiLimits.maxNodes)

        let rows = (0..<30).map { "[\"\($0)\"]" }.joined(separator: ", ")
        guard case .table(_, let kept) = try XCTUnwrap(card("root = Card(\"T\", [Table([\"a\"], [\(rows)])])")).children[0]
        else { return XCTFail() }
        XCTAssertEqual(kept.count, GenUiLimits.maxTableRows)

        XCTAssertNil(card(#"root = Card("T", [Slider("Huge", $v, 0, 1000000, 0.001)])"#), "too many steps")

        let long = String(repeating: "x", count: GenUiLimits.maxTextLength + 50)
        guard case .text(let text, _) = try XCTUnwrap(card("root = Card(\"T\", [Text(\"\(long)\")])")).children[0]
        else { return XCTFail() }
        XCTAssertEqual(text.count, GenUiLimits.maxTextLength)
    }

    func testControlCharactersAreDropped() throws {
        let parsed = try XCTUnwrap(card("root = Card(\"T\", [Text(\"a\\u0007b\\nc\")])"))
        XCTAssertEqual(parsed.children, [.text("ab\nc", .body)])
    }

    func testToolSitsAtTheSafeAutomationRungWithNoToolAuthority() {
        XCTAssertEqual(AppToolCatalog.builtInCategory(for: "gen_ui_render"), .automation)
        let assessment = ToolRiskClassifier.assessRisk(name: "gen_ui_render", arguments: ["card": "root = Col([])"])
        XCTAssertEqual(assessment.level, .safe)
        XCTAssertTrue(AppToolRegistry.supportedToolNames.contains("gen_ui_render"))
        XCTAssertFalse(AppToolRegistry.workspaceRootedToolNames.contains("gen_ui_render"), "works without a project")
        XCTAssertEqual(ToolPresentation.resolve("gen_ui_render").label, "Show Card")
    }

    @MainActor
    func testCardPromptSectionFollowsTheSetting() {
        let model = AppModel()
        model.genUiCardsEnabled = true
        let section = model.buildSystemPromptSections(for: nil).first { $0.section == .genUi }
        XCTAssertTrue(section?.content.contains("```ui ") ?? false)
        model.genUiCardsEnabled = false
        XCTAssertFalse(model.buildSystemPromptSections(for: nil).contains { $0.section == .genUi })
    }

    /// The encoder writes every field, so a file from before cards were on by
    /// default holds an explicit `false` nobody chose. Only a value saved
    /// since then counts.
    func testCardsAreOnByDefaultAndALaterOffStays() throws {
        func decode(_ json: String) throws -> MacAppSettings {
            try JSONDecoder().decode(MacAppSettings.self, from: Data(json.utf8))
        }
        XCTAssertTrue(MacAppSettings().genUiCardsEnabled)
        XCTAssertTrue(try decode("{}").genUiCardsEnabled)
        XCTAssertTrue(try decode(#"{"genUiCardsEnabled": false}"#).genUiCardsEnabled)

        var settings = try decode(#"{"genUiCardsEnabled": false}"#)
        settings.genUiCardsEnabled = false
        let restored = try JSONDecoder().decode(MacAppSettings.self, from: JSONEncoder().encode(settings))
        XCTAssertFalse(restored.genUiCardsEnabled, "a choice made under the new default is kept")
    }

    /// The whole path the composer chip uses, through the real store.
    @MainActor
    func testTurningCardsOffReachesTheNextLaunch() {
        let model = AppModel()
        XCTAssertTrue(model.genUiCardsEnabled)
        defer {
            model.genUiCardsEnabled = true
            model.persistSettings()
        }
        model.genUiCardsEnabled = false
        model.persistSettings()
        XCTAssertFalse(AppModel().genUiCardsEnabled)
    }

    func testCardSectionNeedsAWindowFourTimesItsSize() {
        XCTAssertFalse(AppModel.genUiCardsFit(windowTokens: 4_096))
        XCTAssertFalse(AppModel.genUiCardsFit(windowTokens: 16_384))
        XCTAssertTrue(AppModel.genUiCardsFit(windowTokens: 32_768))
        XCTAssertTrue(AppModel.genUiCardsFit(windowTokens: 0), "unknown until a model loads")
    }

    /// The window is the provider's for a remote chat, and the turn's own
    /// prompt follows it, not only the composer chip.
    @MainActor
    func testARemoteModelsWindowDecidesForItsChat() throws {
        let model = AppModel()
        model.genUiCardsEnabled = true
        let chat = AppChat(title: "cards")
        model.chats = [chat]
        let chatID = chat.id
        let provider = try model.remoteProviders.add(
            name: "Acme", family: .openAICompatible, baseURL: "https://api.acme.example/v1")
        defer { model.remoteProviders.remove(provider.id) }
        model.remoteProviders.setModels(
            [RemoteProviderModel(id: "small", displayName: "Small", contextWindow: 8_192),
             RemoteProviderModel(id: "large", displayName: "Large", contextWindow: 128_000)],
            for: provider.id)
        func promptHasCards(_ modelID: String) -> Bool {
            model.remoteSelections[chatID] = RemoteModelSelection(providerID: provider.id, modelID: modelID)
            return model.buildAppendOnlyHistory(chatIndex: 0, project: nil)
                .contains { $0.role == .system && $0.content.contains("```ui ") }
        }
        XCTAssertFalse(promptHasCards("small"))
        XCTAssertFalse(model.genUiCardsFitWindow(chatID: chatID))
        XCTAssertTrue(promptHasCards("large"))
    }

    @MainActor
    func testTurnPromptLeavesCardsOutOfAPersonaCall() {
        let model = AppModel()
        model.genUiCardsEnabled = true
        let chat = AppChat(title: "cards")
        model.chats = [chat]
        let chatID = chat.id
        func systemText() -> String {
            model.buildAppendOnlyHistory(chatIndex: 0, project: nil).first { $0.role == .system }?.content ?? ""
        }
        XCTAssertTrue(systemText().contains("```ui "))
        model.voiceCallPersonaChatID = chatID
        XCTAssertFalse(systemText().contains("```ui "))
    }

    /// Memory carries the current time, so anything after it is prefilled
    /// again on every turn.
    @MainActor
    func testCardSectionComesBeforeMemory() throws {
        let model = AppModel()
        model.genUiCardsEnabled = true
        model.memoryEnabled = true
        defer { model.memoryEnabled = false }
        let order = model.buildSystemPromptSections(for: nil, userPrompt: "Hi").map(\.section)
        let cards = try XCTUnwrap(order.firstIndex(of: .genUi))
        XCTAssertLessThan(cards, try XCTUnwrap(order.firstIndex(of: .memory)))
    }
}
