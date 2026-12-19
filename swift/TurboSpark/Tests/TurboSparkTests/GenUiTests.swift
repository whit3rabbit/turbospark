import XCTest

@testable import TurboSpark

/// `ts_genui_*` through the real static library: the Swift types must decode
/// what the Rust side writes, and user state must round-trip.
final class GenUiBindingTests: XCTestCase {
    private let loan = """
        root = Card("Loan", [s, t])
        s = Slider("Rate", $rate, 0, 10, 1, "%")
        t = Text("Rate is " + $rate)
        $rate = 3
        """

    func testRenderDecodesTheTreeAndState() throws {
        let r = try GenUi.render(loan, isFinal: true)
        XCTAssertEqual(r.errors, [])
        XCTAssertFalse(r.incomplete)
        guard case .object(let root) = r.root, case .string(let type) = root["type"] else {
            return XCTFail("no root: \(String(describing: r.root))")
        }
        XCTAssertEqual(type, "Card")
        XCTAssertEqual(r.state["$rate"], .int(3))
    }

    func testUserStateRerendersDependents() throws {
        let r = try GenUi.render(loan, isFinal: true, state: ["$rate": .int(8)])
        guard case .object(let root) = r.root, case .object(let props) = root["props"],
              case .array(let kids) = props["children"], case .object(let text) = kids[1],
              case .object(let textProps) = text["props"]
        else { return XCTFail("unexpected shape") }
        XCTAssertEqual(textProps["text"], .string("Rate is 8"))
    }

    func testErrorsDecodeWithModelFeedback() throws {
        let r = try GenUi.render(#"root = Card("T", [Html("x")])"#, isFinal: true)
        let error = try XCTUnwrap(r.errors.first { $0.code == "unknown-component" })
        XCTAssertTrue(error.modelFeedback.hasPrefix("[unknown-component]"))
    }

    func testSystemPromptTeachesTheFence() throws {
        let prompt = try GenUi.systemPrompt()
        XCTAssertTrue(prompt.contains("```openui-lang"))
        XCTAssertTrue(prompt.contains("Slider("))
    }

    // MARK: - The `ui` library

    private func firstText(_ render: GenUiRender) -> JSONValue? {
        guard case .object(let root)? = render.root, case .object(let props)? = root["props"],
            case .array(let kids)? = props["children"], case .object(let text)? = kids.first,
            case .object(let textProps)? = text["props"]
        else { return nil }
        return textProps["text"]
    }

    func testCardsRenderReportsWhatTheParserDropped() throws {
        let clean = try GenUi.renderCard(#"root = Col([Text("n " + $n)])"# + "\n$n = 1", isFinal: true, state: ["$n": .int(4)])
        XCTAssertFalse(clean.hasProblems)
        XCTAssertEqual(firstText(clean), .string("n 4"))
        let wrong = try GenUi.renderCard("root = Col([Text(\"n \" + n)])\nn = (1 + 2)^3", isFinal: true)
        XCTAssertEqual(wrong.errors, [], "the loss is not an error, which is why diagnostics exist")
        XCTAssertTrue(wrong.hasProblems)
        XCTAssertTrue(wrong.diagnostics.contains { $0.modelFeedback.hasPrefix("[trailing-tokens]") }, "\(wrong.diagnostics)")
    }

    func testDatesUseThePersonsZoneOnBothSidesOfAClockChange() throws {
        let zone = try XCTUnwrap(TimeZone(identifier: "America/New_York"))
        let source = #"root = Col([Text(@Today())])"#
        // 03:30 UTC: still the day before in New York, at -5 and at -4.
        for (utc, day) in [(1_768_534_200.0, "2026-01-15"), (1_784_172_600.0, "2026-07-15")] {
            let env = GenUiEnvironment(now: Date(timeIntervalSince1970: utc), timeZone: zone)
            let render = try GenUi.renderCard(source, isFinal: true, environment: env)
            XCTAssertFalse(render.hasProblems, "\(render)")
            XCTAssertEqual(firstText(render), .string(day))
        }
        for id in ["Asia/Kolkata", "UTC", "Australia/Lord_Howe", "Africa/Casablanca"] {
            let env = GenUiEnvironment(now: Date(), timeZone: try XCTUnwrap(TimeZone(identifier: id)))
            XCTAssertNoThrow(try GenUi.renderCard(source, isFinal: true, environment: env), id)
        }
    }

    func testRepairPromptAndApply() throws {
        let broken = "root = Col([t])\nt = Text(\"n \" + (1 + 2)^3)"
        let ask = try XCTUnwrap(try GenUi.repairPrompt(broken))
        XCTAssertTrue(ask.contains("`t`"), ask)
        let fixed = try XCTUnwrap(try GenUi.applyRepair(broken, reply: "t = Text(\"n \" + @Pow(1 + 2, 3))"))
        XCTAssertNil(try GenUi.repairPrompt(fixed))
        XCTAssertNil(try GenUi.applyRepair(broken, reply: "no"))
    }

    func testCardsPromptNamesTheNewFence() throws {
        let prompt = try GenUi.cardsSystemPrompt()
        XCTAssertTrue(prompt.contains("```ui ") && prompt.contains("SegmentedControl("))
    }
}
