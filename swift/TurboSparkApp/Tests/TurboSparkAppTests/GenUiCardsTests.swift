import Foundation
import TurboSpark
import XCTest

@testable import TurboSparkApp

/// The `ui` library through the real Rust renderer, read into the closed node
/// set. `GenUiTests` pins the older library the same way.
final class GenUiCardsTests: XCTestCase {
    private func card(_ source: String, state: [String: JSONValue] = [:]) -> GenUiCard? {
        GenUiCardSource.card(source, library: .cards, isFinal: true, state: state)
    }

    /// The nodes directly inside a root Col.
    private func nodes(_ source: String, state: [String: JSONValue] = [:]) throws -> [GenUiNode] {
        let card = try XCTUnwrap(card(source, state: state), source)
        guard case .column(let kids, _, _)? = card.children.first else {
            XCTFail("\(card.children)")
            return []
        }
        return kids
    }

    private func one(_ expression: String, _ rest: String = "") throws -> GenUiNode? {
        try nodes("root = Col([\(expression)])\n\(rest)").first
    }

    /// The Rust tests check that this program names all 24 components and
    /// `ListItem` with every prop.
    static func everything() throws -> String {
        let file = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("crates/ffi/src/genui/cards/everything.ui")
        return try String(contentsOf: file, encoding: .utf8)
    }

    static func kinds(_ nodes: [GenUiNode]) -> Set<String> {
        var out: Set<String> = []
        for node in nodes {
            switch node {
            case .column(let kids, _, _): out.formUnion(kinds(kids)); out.insert("Col")
            case .row(let kids, _): out.formUnion(kinds(kids)); out.insert("Row")
            case .grid(let kids, _, _, _): out.formUnion(kinds(kids)); out.insert("Grid")
            case .panel(let kids, let panel):
                out.formUnion(kinds(kids)); out.insert(panel.radius == .lg ? "Card" : "Box")
            case .divider: out.insert("Divider")
            case .spacer: out.insert("Spacer")
            case .title: out.insert("Title")
            case .prose(_, let style): out.insert(style.size == .xs ? "Caption" : "Text")
            case .phrase: out.insert("Text")
            case .badge: out.insert("Badge")
            case .list(let items, _, _):
                out.insert("List")
                for item in items { out.formUnion(kinds(item.children)) }
            case .markdown: out.insert("Markdown")
            case .quote: out.insert("Quote")
            case .code: out.insert("Code")
            case .button: out.insert("Button")
            case .input: out.insert("Input")
            case .choice(let choice):
                out.insert(["Select", "SegmentedControl", "RadioGroup"][[.menu, .segmented, .radio].firstIndex(of: choice.style)!])
            case .slider: out.insert("Slider")
            case .checkbox: out.insert("Checkbox")
            case .dataTable: out.insert("Table")
            case .chart(let spec): out.insert("Chart"); out.insert("chart.\(spec.kind)")
            case .scatter: out.insert("chart.scatter")
            default: XCTFail("a node of the older library: \(node)")
            }
        }
        return out
    }

    func testAll24ComponentsAndSixChartKindsReadIntoNodes() throws {
        let card = try XCTUnwrap(card(try Self.everything()))
        XCTAssertEqual(card.title, "Trip planner")
        XCTAssertFalse(card.hasProblems)
        XCTAssertFalse(card.isTruncated)
        let components: Set<String> = [
            "Col", "Row", "Box", "Grid", "Card", "Divider", "Spacer", "Title", "Text", "Caption", "Badge", "List",
            "Markdown", "Quote", "Code", "Button", "Input", "Select", "SegmentedControl", "Slider", "Checkbox",
            "RadioGroup", "Table", "Chart",
        ]
        XCTAssertEqual(components.count, 24)
        let charts = Set(["bar", "line", "area", "pie", "donut", "scatter"].map { "chart." + $0 })
        XCTAssertEqual(Self.kinds(card.children), components.union(charts))
    }

    func testInputsReadAndFollowTheirVariables() throws {
        let source = """
            root = Col([s, c, sel, t])
            $n = 5
            $done = false
            $city = "lis"
            s = Slider($n, 0, 10, 0.5, "Rate", "%")
            c = Checkbox($done, "Packed", true)
            sel = Select($city, [{value: "lis", label: "Lisbon"}, "Porto"], "City", "Choose")
            t = Text($n + " " + $done + " " + $city)
            """
        let kids = try nodes(source, state: ["$n": .double(7.5), "$done": .bool(true), "$city": .string("Porto")])
        XCTAssertEqual(kids[0], .slider(GenUiNumberControl(
            label: "Rate", binding: "$n", value: 7.5, min: 0, max: 10, step: 0.5, unit: "%", unitStyle: .tight)))
        XCTAssertEqual(kids[1], .checkbox(label: "Packed", binding: "$done", value: true, strikes: true))
        guard case .choice(let choice) = kids[2] else { return XCTFail("\(kids[2])") }
        XCTAssertEqual(choice.options.map(\.label), ["Lisbon", "Porto"])
        XCTAssertEqual(choice.selected, "Porto")
        XCTAssertEqual(kids[3], .prose("7.5 true Porto", GenUiProse()))
    }

    func testAValueThatIsNoOptionSelectsNothing() throws {
        guard case .choice(let choice)? = try one(#"RadioGroup($x, ["a", "b", "a"])"#, "$x = \"z\"") else { return XCTFail() }
        XCTAssertNil(choice.selected)
        XCTAssertEqual(choice.options.map(\.value), ["a", "b"], "a repeated value cannot be selected apart")
    }

    func testNumberFieldsStoreNumbersAndNullWhenEmptied() {
        let field = GenUiInput(label: "", placeholder: "", binding: "$n", text: "", isNumber: true)
        let us = Locale(identifier: "en_US")
        XCTAssertEqual(GenUiInputView.value(of: "12.5", input: field, locale: us), .double(12.5))
        XCTAssertEqual(GenUiInputView.value(of: "12,5", input: field, locale: Locale(identifier: "de_DE")), .double(12.5))
        XCTAssertEqual(GenUiInputView.value(of: " ", input: field, locale: us), .null)
        XCTAssertNil(GenUiInputView.value(of: "-", input: field, locale: us))
        XCTAssertNil(GenUiInputView.value(of: "inf", input: field, locale: us))
        let words = GenUiInput(label: "", placeholder: "", binding: "$n", text: "", isNumber: false)
        XCTAssertEqual(GenUiInputView.value(of: "12.5", input: words, locale: us), .string("12.5"))
    }

    // MARK: What a button may do

    func testButtonsKeepOnlyDraftSetAndReset() throws {
        XCTAssertNil(card(#"root = Col([Button("Web", @OpenUrl("https://example.com"))])"#),
            "a refused action must not become a draft")
        XCTAssertEqual(try one(#"Button("Suggest a hotel")"#),
            .button(label: "Suggest a hotel", steps: [.compose("Suggest a hotel")], role: .primary))
        XCTAssertEqual(try one(#"Button("Go", @ToAssistant("hi", {secret: 1}), "ghost")"#),
            .button(label: "Go", steps: [.compose("hi")], role: .quiet))
    }

    func testACardHasOnePrimaryAction() throws {
        let kids = try nodes(#"root = Col([Button("A"), Button("B"), Button("C", null, "solid", "danger")])"#)
        let roles = kids.map { node -> GenUiButtonRole? in
            if case .button(_, _, let role, _) = node { return role }
            return nil
        }
        XCTAssertEqual(roles, [.primary, .secondary, .destructive])
    }

    // MARK: Text

    func testInlineMarkdownKeepsStyleAndDropsAddresses() {
        let text = GenUiCardsTree.inline("**Pay** [here](https://example.com) ![x](https://example.com/a.png) <b>`5`</b>")
        XCTAssertTrue(text.runs.allSatisfy { $0.link == nil && $0.imageURL == nil })
        XCTAssertTrue(String(text.characters).hasPrefix("Pay here"))
        XCTAssertTrue(text.runs.contains { $0.inlinePresentationIntent == .stronglyEmphasized })
        XCTAssertEqual(String(GenUiCardsTree.inline("2 * 3 * 4\nnext").characters), "2 * 3 * 4\nnext")
    }

    // MARK: Data

    func testTablesAlignNumbersAndKeepComponentCells() throws {
        let node = try one(#"Table(["Item", "Price", "Left"], [["Train", "$1,024.50", 3], [Badge("Sum", "info"), 310, "n/a"], ["Bus"]])"#)
        XCTAssertEqual(node, .dataTable(GenUiTable(
            columns: ["Item", "Price", "Left"],
            rows: [
                [.text("Train"), .text("$1,024.50"), .number(3, isYear: false)],
                [.node(.badge("Sum", .info)), .number(310, isYear: false), .text("n/a")],
                [.text("Bus"), .text(""), .text("")],
            ], numeric: [1, 2])), "a missing value says nothing about the column")

        guard case .dataTable(let words)? = try one(#"Table(["a", "b"], [["12", "n/a"], ["soon", "-"]])"#) else { return XCTFail() }
        XCTAssertEqual(words.numeric, [], "a word, and a column with no value at all")
        guard case .dataTable(let buttons)? = try one(#"Table(["a"], [[Button("Pick", null, "ghost")]])"#) else { return XCTFail() }
        XCTAssertEqual(buttons.rows[0][0], .node(.button(label: "Pick", steps: [.compose("Pick")], role: .quiet)))
    }

    func testWhatReadsAsANumber() {
        for yes in ["12", "-6.5%", "\u{2212}6.5%", "$1,200.50", "\u{20B9}90", "12 \u{20AC}", "1.2M", "3k", "4 bn", "-$5"] {
            XCTAssertTrue(GenUiCardsTree.isNumeric(yes), yes)
        }
        for no in ["nan", "inf", "1e5", "0x10", "12 34", "12px", "", "%", "v1.2", "3 of 4"] {
            XCTAssertFalse(GenUiCardsTree.isNumeric(no), no)
        }
    }

    func testTableNumbersAreGroupedButYearsAreNot() throws {
        guard case .dataTable(let table)? = try one(#"Table(["Year", "Sold"], [[2024, 12000], [2025, 1950]])"#) else { return XCTFail() }
        XCTAssertEqual(table.rows[0], [.number(2024, isYear: true), .number(12000, isYear: false)])
        XCTAssertEqual(table.numeric, [1], "years read from the left, like names")
        let us = Locale(identifier: "en_US")
        XCTAssertEqual(GenUiTableView.written(2024, isYear: true, locale: us), "2024")
        XCTAssertEqual(GenUiTableView.written(12000, isYear: false, locale: us), "12,000")
        XCTAssertEqual(GenUiTableView.written(0.1 + 0.2, isYear: false, locale: us), "0.3")
        XCTAssertEqual(GenUiTableView.written(0.00012, isYear: false, locale: us), "0.00012")
        XCTAssertEqual(GenUiTableView.written(1234.5, isYear: false, locale: Locale(identifier: "de_DE")), "1.234,5")
    }

    func testChartsKeepRowOrderAndFallBackToATable() throws {
        let rows = #"[{day: "Mon", zeta: 1, alpha: 2}, {day: "Tue", zeta: 3, alpha: 4}]"#
        guard case .chart(let spec)? = try one("Chart(\"area\", \(rows), \"day\")") else { return XCTFail() }
        XCTAssertEqual(spec.labels, ["Mon", "Tue"])
        XCTAssertEqual(spec.series.map(\.name), ["zeta", "alpha"], "in the order the rows name them")
        XCTAssertEqual(spec.series[1].values, [2, 4])

        // Each would misstate the data as a chart, so it is drawn as a table.
        for bad in [
            #"Chart("bar", [{d: "Mon", v: 1}, {d: "Mon", v: 2}], "d", ["v"])"#,
            #"Chart("line", [{d: "Mon", v: 1}, {d: "Tue"}], "d", ["v"])"#,
            #"Chart("pie", [{d: "Mon", v: -1}, {d: "Tue", v: 2}], "d", ["v"])"#,
        ] {
            guard case .dataTable(let table)? = try one(bad) else { return XCTFail(bad) }
            XCTAssertEqual(table.columns, ["d", "v"], bad)
            XCTAssertEqual(table.rows.count, 2, bad)
        }
    }

    // MARK: Bounds and honesty

    func testWhatIsCutIsReported() throws {
        let many = (0..<200).map { "Text(\"t\($0)\")" }.joined(separator: ", ")
        let big = try XCTUnwrap(card("root = Col([\(many)])"))
        XCTAssertTrue(big.isTruncated)
        guard case .column(let kids, _, _)? = big.children.first else { return XCTFail() }
        XCTAssertEqual(kids.count, GenUiCardsTree.Limits.nodes - 1, "the root counts")

        let rows = (0..<60).map { "[\($0)]" }.joined(separator: ", ")
        XCTAssertTrue(try XCTUnwrap(card("root = Col([Table([\"n\"], [\(rows)])])")).isTruncated)
        let deep = String(repeating: "Box([", count: 14) + "Text(\"x\")" + String(repeating: "])", count: 14)
        XCTAssertNil(card("root = Col([\(deep)])"), "nothing above the depth limit is drawable")
        XCTAssertFalse(try XCTUnwrap(card(#"root = Col([Text("x")])"#)).isTruncated)
    }

    /// `^` is dropped by the parser: the text reads "3" with no error.
    func testAWrongNumberIsFlagged() throws {
        let wrong = try XCTUnwrap(card(#"root = Col([Text("Total " + (1 + 2)^3)])"#))
        XCTAssertTrue(wrong.hasProblems)
        let right = try XCTUnwrap(card(#"root = Col([Text("Total " + @Pow(1 + 2, 3))])"#))
        XCTAssertFalse(right.hasProblems)
        XCTAssertEqual(right.children, [.column([.prose("Total 27", GenUiProse())], gap: nil, align: .start)])
    }

    // MARK: The tool

    func testToolExampleDrawsAndTheDescriptionNamesEveryComponent() throws {
        let render = try GenUi.renderCard(GenUiToolDefinitions.cardExample, isFinal: true)
        XCTAssertFalse(render.hasProblems, "\(render)")
        XCTAssertEqual(render.orphans, [])
        let encoded = String(decoding: try JSONEncoder().encode(GenUiToolDefinitions.render), as: UTF8.self)
        XCTAssertTrue(encoded.contains("Tip on $40"))
        for name in ["Col", "Row", "Box", "Grid", "Card", "Divider", "Spacer", "Title", "Text", "Caption", "Badge", "List",
            "ListItem", "Markdown", "Quote", "Code", "Button", "Input", "Select", "SegmentedControl", "Slider", "Checkbox",
            "RadioGroup", "Table", "Chart"] {
            XCTAssertTrue(encoded.contains(name + "("), name)
        }
    }

    func testToolRefusesACardThatWouldShowAWrongNumber() throws {
        let ok = try GenUiRenderExecutor.execute(arguments: ["card": GenUiToolDefinitions.cardExample])
        XCTAssertTrue(ok.contains("\"Tip\""), ok)
        for (bad, code) in [
            ("root = Col([Text(\"Total \" + n)])\nn = (1 + 2)^3", "trailing-tokens"),
            (#"root = Col([Text("Total " + (1 + 2)^3)])"#, "skipped-character"),
            (#"root = Col([Text("a"), missing])"#, "missing"),
            (#"root = Col([Html("x")])"#, "unknown-component"),
        ] {
            XCTAssertThrowsError(try GenUiRenderExecutor.execute(arguments: ["card": bad]), bad) {
                XCTAssertTrue($0.localizedDescription.contains(code), $0.localizedDescription)
            }
        }
        XCTAssertThrowsError(try GenUiRenderExecutor.execute(arguments: ["source": "root = Card(\"T\", [Text(\"x\")])"]),
            "a new call uses the new argument")
    }

    // MARK: Saved cards

    func testSavedCardsKeepTheLibraryTheyWereWrittenFor() throws {
        let old = #"root = Card("Loan", [Slider("Rate", $r, 0, 10)])"# + "\n$r = 3"
        let saved = try XCTUnwrap(GenUiRenderExecutor.program(in: ["source": old]))
        XCTAssertEqual(saved.library, .legacy)
        XCTAssertEqual(GenUiCardSource.card(saved.source, library: saved.library, isFinal: true)?.title, "Loan")
        XCTAssertEqual(GenUiRenderExecutor.program(in: ["card": "x"])?.library, .cards)
        XCTAssertNil(GenUiRenderExecutor.program(in: ["spec": "{}"]))

        XCTAssertEqual(GenUiLibrary(fence: "openui-lang"), .legacy)
        XCTAssertEqual(GenUiLibrary(fence: "openui"), .legacy)
        XCTAssertEqual(GenUiLibrary(fence: "UI"), .cards)
        XCTAssertNil(GenUiLibrary(fence: "swift"))
        XCTAssertNil(GenUiLibrary(fence: nil))
    }
}
