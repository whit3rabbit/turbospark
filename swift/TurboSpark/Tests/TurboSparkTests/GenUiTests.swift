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
}
