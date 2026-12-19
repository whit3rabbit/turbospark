import AppKit
import SwiftUI
import TurboSpark
import XCTest

@testable import TurboSparkApp

/// Arguments OpenUI's library has and the card prompt leaves out. A model that
/// knows that library writes them, so each must be drawn, or ignored without
/// losing anything the person needs.
final class GenUiCardsOpenUITests: XCTestCase {
    private func kids(_ expression: String, _ rest: String = "", state: [String: JSONValue] = [:]) throws -> [GenUiNode] {
        let source = "root = Col([\(expression)])\n\(rest)"
        let card = try XCTUnwrap(GenUiCardSource.card(source, library: .cards, isFinal: true, state: state), source)
        XCTAssertFalse(card.hasProblems, source)
        XCTAssertFalse(card.isTruncated, source)
        guard case .column(let kids, _, _)? = card.children.first else {
            XCTFail("\(card.children)")
            return []
        }
        return kids
    }

    // MARK: What the arguments mean

    /// Without it a Back button at the first step takes the step below zero.
    func testADisabledButtonIsDisabled() throws {
        let back = #"Button("Back", @Set($i, $i - 1), "outline", null, "sm", "arrow-left", $i == 0)"#
        func look(_ state: [String: JSONValue]) throws -> GenUiButtonLook? {
            guard case .button(_, _, _, let look)? = try kids(back, "$i = 0", state: state).first else { return nil }
            return look
        }
        XCTAssertEqual(try look([:]), GenUiButtonLook(isDisabled: true))
        XCTAssertEqual(try look(["$i": .double(1)]), GenUiButtonLook())
        XCTAssertEqual(
            try kids(#"Button("Book", null, "solid", null, "lg", null, false, true)"#).first,
            .button(label: "Book", steps: [.compose("Book")], role: .primary, look: GenUiButtonLook(isLarge: true, isBlock: true)))
    }

    func testATextMadeOfPiecesKeepsThemAll() throws {
        let node = try kids(#"Text(["Leaves at ", Badge("9:40", "info"), " from ", Text("Gate 4", "sm", null, "semibold"), 5], "sm", "muted")"#).first
        XCTAssertEqual(node, .phrase([
            .words("Leaves at ", nil), .badge("9:40", .info), .words(" from ", nil),
            .words("Gate 4", GenUiProse(size: .sm, weight: .semibold)), .words("5", nil),
        ], GenUiProse(size: .sm, tone: .muted)))

        // A control cannot sit in a paragraph, so the pieces stand in a line.
        guard case .row(let parts, let row)? = try kids(#"Text(["Pick ", Button("Go", null, "ghost")])"#).first else { return XCTFail() }
        XCTAssertTrue(row.wraps)
        XCTAssertEqual(parts, [.prose("Pick ", GenUiProse()), .button(label: "Go", steps: [.compose("Go")], role: .quiet)])
    }

    func testBareTextIsAChildAndNeighboursJoin() throws {
        XCTAssertEqual(try kids(#""Total: ", 5, Divider(), "end""#),
            [.prose("Total: 5", GenUiProse()), .divider, .prose("end", GenUiProse())])
    }

    func testTextStylesAreRead() throws {
        XCTAssertEqual(try kids(#"Text("x", "sm", "faint", null, false, true, true, 2)"#).first,
            .prose("x", GenUiProse(size: .sm, tone: .muted, strikes: true, isTabular: true, maxLines: 2)))
    }

    func testListItemsKeepTheirChildren() throws {
        let node = try kids(#"List([ListItem("Snacks", null, "9:00", [Row([Badge("Nuts")], 1)])], "number", true)"#).first
        XCTAssertEqual(node, .list([
            GenUiListItem(title: "Snacks", marker: "9:00", children: [.row([.badge("Nuts", .muted)], GenUiRow(gap: 4))]),
        ], .number, isTimeline: true))
    }

    /// Names map to the theme; a CSS color does not get past it.
    func testColorsBecomeThemeRoles() throws {
        XCTAssertEqual(GenUiTone(text: "purple"), .purple)
        XCTAssertEqual(GenUiTone(text: "chart3"), .chart3)
        XCTAssertEqual(GenUiTone(text: "faint"), .muted)
        XCTAssertEqual(GenUiTone(text: "#FFFFFF"), .ink, "white text on a white card would vanish")
        XCTAssertEqual(GenUiTone(fill: "#1d3557"), .muted, "a box that asked for a fill keeps one")
        guard case .panel(_, let panel)? = try kids(
            ##"Box([Text("x")], "row", 1, 3, "#1d3557", 99, false, "110px", 64, 1, "end", "between", true)"##).first
        else { return XCTFail() }
        XCTAssertEqual(panel, GenUiPanel(
            isRow: true, wraps: true, align: .end, justify: .between, gap: 4, padding: 12, background: .muted,
            radius: .points(40), width: 110, height: 64))
        guard case .panel(_, let share)? = try kids(#"Box([Text("x")], null, 1, 3, "info", "xl", false, "50%")"#).first else { return XCTFail() }
        XCTAssertNil(share.width)
        XCTAssertEqual(share.radius, .xl)
    }

    func testSliderUnitsAndMarks() throws {
        guard case .slider(let rent)? = try kids(#"Slider($n, 0, 10, 1, "Rent", "$/month", [{value: 0, label: "None"}, {value: 99, label: "Off the track"}])"#, "$n = 4").first
        else { return XCTFail() }
        XCTAssertEqual(rent.unitStyle, .prefix)
        XCTAssertEqual(rent.marks, [GenUiMark(value: 0, label: "None")])
    }

    func testPillsAreSegmentsWhileTheyFit() throws {
        func style(_ expression: String) throws -> GenUiChoice.Style? {
            guard case .choice(let choice)? = try kids(expression, "$x = \"a\"").first else { return nil }
            return choice.style
        }
        XCTAssertEqual(try style(#"RadioGroup($x, ["a", "b"], "Pick", "pills")"#), .segmented)
        XCTAssertEqual(try style(#"RadioGroup($x, ["a", "b"], "Pick", "cards")"#), .radio)
        XCTAssertEqual(try style(#"SegmentedControl($x, ["a", "Somewhere far from the station", "Anywhere at all"])"#), .radio)
        XCTAssertEqual(try style(#"SegmentedControl($x, ["a", "b", "c", "d", "e", "f", "g"])"#), .radio)
    }

    func testAChartTakesAHeight() throws {
        guard case .chart(let spec)? = try kids(#"Chart("bar", [{d: "a", v: 1}], "d", ["v"], null, false, 9000)"#).first else { return XCTFail() }
        XCTAssertEqual(spec.height, 480)
    }

    // MARK: Spacing

    func testBlocksAreSpacedByWhatTheyAre() {
        let title = GenUiNode.title("T", .md, .ink)
        let text = GenUiNode.prose("t", GenUiProse())
        let caption = GenUiNode.prose("c", GenUiProse(size: .xs, tone: .muted))
        let badges = GenUiNode.row([.badge("b", .info)], GenUiRow())
        func space(_ a: GenUiNode, _ b: GenUiNode, nested: Bool = false) -> Double {
            GenUiFlow.space(after: a, before: b, isNested: nested)
        }
        for next in [text, caption, badges] { XCTAssertEqual(space(title, next), GenUiFlow.heading) }
        XCTAssertEqual(space(caption, title), GenUiFlow.heading)
        XCTAssertEqual(space(title, .divider), GenUiFlow.related)
        XCTAssertEqual(space(text, text), GenUiFlow.related)
        XCTAssertEqual(space(text, title), GenUiFlow.section)
        XCTAssertEqual(space(text, title, nested: true), GenUiFlow.related)
        XCTAssertLessThan(GenUiFlow.heading, GenUiFlow.related)
        XCTAssertLessThan(GenUiFlow.related, GenUiFlow.section)
    }

    // MARK: Layout

    /// Draws `count` fixed 100-point boxes in a row `width` wide.
    @MainActor
    private func rowHeight(_ count: Int, width: CGFloat, wraps: Bool) -> CGFloat {
        let row = GenUiRowLayout(gap: 8, align: .center, justify: .start, wraps: wraps) {
            ForEach(0..<count, id: \.self) { _ in Color.clear.frame(width: 100, height: 20) }
        }
        return NSHostingView(rootView: row.frame(width: width)).fittingSize.height
    }

    @MainActor
    func testARowWrapsLineByLineOnlyWhenAsked() {
        XCTAssertEqual(rowHeight(3, width: 400, wraps: true), 20)
        XCTAssertEqual(rowHeight(3, width: 250, wraps: true), 48, "two on the first line, one below")
        XCTAssertEqual(rowHeight(3, width: 250, wraps: false), 76, "a plain row stacks")
    }

    /// A menu keeps its width whatever it is offered.
    @MainActor
    func testARowDoesNotSqueezeAControlThatCannotShrink() {
        let row = GenUiRowLayout(gap: 8, align: .center, justify: .start) {
            Color.clear.frame(width: 240, height: 20)
            Color.clear.frame(width: 240, height: 20)
        }
        XCTAssertEqual(NSHostingView(rootView: row.frame(width: 400)).fittingSize.height, 48, "drawn over each other before")
    }

    func testSliderMarksStayInsideAndApart() {
        let size = CGSize(width: 40, height: 10)
        let frames = GenUiMarksLayout.frames([size, size, size, size], fractions: [0, 0.5, 0.55, 1], width: 200)
        XCTAssertEqual(frames.map { $0.minX.rounded() }, [0, 80, 89, 160])
        XCTAssertEqual(frames.map(\.minY), [0, 0, 10, 0], "the third would touch the second")
    }

    // MARK: Large text

    func testControlsGrowWithTheTextSetting() {
        func size(_ points: CGFloat, _ base: ControlSize) -> ControlSize {
            var theme = ResolvedAppTheme.fallback
            theme.uiFontDescriptor.size = points
            return theme.genUiControlSize(base)
        }
        XCTAssertEqual([14, 16, 18, 24].map { size($0, .small) }, [.small, .regular, .large, .large])
        XCTAssertEqual([14, 16, 18, 24].map { size($0, .regular) }, [.regular, .large, .extraLarge, .extraLarge])
    }

    /// The transcript's text can be selected. SwiftUI then drew the rows of a
    /// grid aligned by baselines closer than it had measured them, so an
    /// item's badges ran into the next item. Only a whole card shows it, and
    /// only once drawn, so this compares the lines of ink in two pictures.
    @MainActor
    func testSelectableTextKeepsListRowsApart() throws {
        let source = #"root = Col([List([ListItem("Arrive", "Check in first", "9:00", [Row([Badge("Hotel"), Badge("Paid", "success")], 1)]), "Lunch"], null, true)], 2)"#
        func lines(selectable: Bool) throws -> [Int] {
            let card = GenUiCardView(source: source, library: .cards, isFinal: true, framed: false) { _ in }
            let host = NSHostingView(rootView: Group {
                if selectable { card.textSelection(.enabled) } else { card.textSelection(.disabled) }
            }.frame(width: 260).background(.white).environment(\.colorScheme, .light))
            host.appearance = NSAppearance(named: .aqua)
            host.frame.size = host.fittingSize
            host.layoutSubtreeIfNeeded()
            let rep = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: rep)
            let scale = rep.pixelsWide / 260
            // Right of the dots and their line, as far as the titles reach.
            let hasInk = (0..<rep.pixelsHigh).map { y in
                (56 * scale..<90 * scale).contains { (rep.colorAt(x: $0, y: y)?.brightnessComponent ?? 1) < 0.5 }
            }
            return hasInk.indices.filter { hasInk[$0] && ($0 == 0 || !hasInk[$0 - 1]) }
        }
        let plain = try lines(selectable: false)
        XCTAssertGreaterThanOrEqual(plain.count, 4, "two titles, a detail and a badge")
        XCTAssertEqual(try lines(selectable: true), plain)
    }
}
