import AppKit
import SwiftUI
import TurboSpark
import XCTest

@testable import TurboSparkApp

/// Gen UI through a fake transcript: assistant replies that mix prose with
/// `openui-lang` fences, the way a model answers once Interactive cards in
/// replies is on. `GenUiTests` pins the node reader one program at a time;
/// this checks the fixture as a whole (every component kind, no evaluation
/// errors, the fences that must stay code) and draws it through the real
/// transcript row, so the cards come out as native AppKit controls.
///
/// Set `TURBOSPARK_GENUI_REVIEW_DIR` to also write PNGs of the transcript in
/// light, dark, narrow and large-text for a visual review.
@MainActor
final class GenUiTranscriptTests: XCTestCase {
    /// Programs that must draw as cards. Each uses `$variables` so the text,
    /// bars and button drafts follow the controls.
    static let loan = """
        root = Card("Mortgage payment", [intro, amount, rate, years, pay, total, ask])
        $amount = 300000
        $rate = 6.5
        $years = 30
        intro = Text("Move the sliders to see the monthly payment.", "caption")
        amount = Slider("Loan amount", $amount, 50000, 1000000, 10000, "USD")
        rate = Slider("Interest rate", $rate, 1, 12, 0.25, "%")
        years = Stepper("Term", $years, 5, 40, 5, "years")
        pay = Text("Monthly payment: " + @Round($amount * ($rate / 1200) / (1 - @Pow(1 + $rate / 1200, -12 * $years)), 2) + " USD", "heading")
        total = Text("Paid over the term: " + @Round(12 * $years * $amount * ($rate / 1200) / (1 - @Pow(1 + $rate / 1200, -12 * $years)), 0) + " USD")
        ask = Button("Explain this payment", @ToAssistant("Explain a " + $rate + "% " + $years + "-year mortgage on " + $amount + " USD"))
        """

    static let laptops = """
        root = Card("Laptop comparison", [specs, chart, prefs, ask])
        $budget = "Under 1500 USD"
        $battery = true
        specs = Table(["Model", "Weight", "Battery", "Price"], [["Air 13", "1.24 kg", "18 h", "1099 USD"], ["Pro 14", "1.55 kg", "22 h", "1599 USD"], ["Book 16", "2.10 kg", "11 h", "1249 USD"]])
        chart = Bars("Battery life (hours)", [Bar("Air 13", 18), Bar("Pro 14", 22), Bar("Book 16", 11)])
        prefs = Stack([budget, battery], "row")
        budget = Picker("Budget", ["Under 1000 USD", "Under 1500 USD", "Any"], $budget)
        battery = Toggle("Battery matters most", $battery)
        ask = Button("Recommend one", @ToAssistant("Recommend a laptop. Budget: " + $budget + ". Battery first: " + $battery))
        """

    static let workout = """
        root = Card("Interval timer", [Stack([heading, note]), work, rest, rounds, total, reset])
        $work = 40
        $rest = 20
        $rounds = 8
        heading = Text("Tabata-style set", "heading")
        note = Text("Adjust the intervals, then reset to the defaults.", "caption")
        work = Stepper("Work", $work, 10, 120, 5, "s")
        rest = Stepper("Rest", $rest, 5, 60, 5, "s")
        rounds = Slider("Rounds", $rounds, 1, 20, 1)
        total = Text("Total time: " + (($work + $rest) * $rounds) + " s")
        reset = Button("Reset", @Reset($work, $rest, $rounds))
        """

    /// A program that renders nothing drawable: it must stay a code block.
    static let unknownComponent = """
        root = Card("Not a card", [Html("<b>bold</b>")])
        """

    /// The middle of a streamed reply: the fence is cut off mid-statement.
    static let streamingPrefix = """
        root = Card("Loading", [a, b])
        a = Text("Arrived first")
        b = Slider("Not yet
        """

    static func fence(_ language: String, _ body: String) -> String {
        "```" + language + "\n" + body + "\n```"
    }

    static let transcript: [AppChatMessage] = [
        AppChatMessage(role: .user, content: "What would a 300k mortgage cost me each month?"),
        AppChatMessage(role: .assistant, content: """
            It depends on the rate and the term. Here is a calculator you can adjust:

            \(fence("openui-lang", loan))

            At 6.5% over 30 years the payment is a little under 1,900 USD a month.
            """),
        AppChatMessage(role: .user, content: "Compare three laptops for travel."),
        AppChatMessage(role: .assistant, content: """
            ## Travel laptops

            The lightest is the **Air 13**, the longest-lasting is the **Pro 14**.

            \(fence("openui-lang", laptops))

            Tell me your budget and I can narrow it down.
            """),
        AppChatMessage(role: .user, content: "Set up an interval workout, and show me the Swift for a timer."),
        AppChatMessage(role: .assistant, content: """
            \(fence("openui", workout))

            A minimal timer in Swift:

            \(fence("swift", "let timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { _ in tick() }"))

            And this one is not a card, so it stays code:

            \(fence("openui-lang", unknownComponent))
            """),
    ]

    /// The fenced blocks of a markdown reply, as (language, body).
    static func fences(in markdown: String) -> [(language: String, body: String)] {
        let pattern = try! NSRegularExpression(pattern: "```([A-Za-z-]*)\\n(.*?)\\n```", options: [.dotMatchesLineSeparators])
        let ns = markdown as NSString
        return pattern.matches(in: markdown, range: NSRange(location: 0, length: ns.length)).map {
            (ns.substring(with: $0.range(at: 1)), ns.substring(with: $0.range(at: 2)))
        }
    }

    // MARK: - Processing

    func testEveryCardInTheTranscriptRendersCleanAndCoversEveryComponent() throws {
        var kinds: Set<String> = []
        var cards = 0
        for message in Self.transcript where message.role == .assistant {
            for fence in Self.fences(in: message.content) where ["openui-lang", "openui"].contains(fence.language) {
                guard fence.body != Self.unknownComponent else { continue }
                let render = try GenUi.render(fence.body, isFinal: true)
                XCTAssertEqual(render.errors, [], fence.body)
                XCTAssertEqual(render.orphans, [], fence.body)
                let card = try XCTUnwrap(GenUiTree.card(from: render), fence.body)
                cards += 1
                kinds.insert("Card")
                collect(card.children, into: &kinds)
            }
        }
        XCTAssertEqual(cards, 3)
        XCTAssertEqual(kinds, ["Card", "Stack", "Text", "Slider", "Stepper", "Toggle", "Picker", "Table", "Bars", "Button"],
            "the fixture must exercise every component in the library")
    }

    func testComputedTextUsesTheLibraryFunctionsAndFollowsTheControls() throws {
        let card = try XCTUnwrap(GenUiCardSource.card(Self.loan, isFinal: true))
        XCTAssertTrue(card.children.contains(.text("Monthly payment: 1896.2 USD", .heading)), "\(card.children)")

        let moved = try XCTUnwrap(GenUiCardSource.card(Self.loan, isFinal: true, state: ["$rate": .double(3)]))
        XCTAssertTrue(moved.children.contains(.text("Monthly payment: 1264.81 USD", .heading)), "\(moved.children)")
        XCTAssertTrue(moved.children.contains(
            .button(label: "Explain this payment", steps: [.compose("Explain a 3% 30-year mortgage on 300000 USD")])))

        let workout = try XCTUnwrap(GenUiCardSource.card(Self.workout, isFinal: true, state: ["$rounds": .int(4)]))
        XCTAssertTrue(workout.children.contains(.text("Total time: 240 s", .body)), "\(workout.children)")
        XCTAssertTrue(workout.children.contains(.button(label: "Reset", steps: [.reset(["$work", "$rest", "$rounds"])])))
    }

    func testFencesThatAreNotCardsStayCode() throws {
        XCTAssertNil(GenUiCardSource.card(Self.unknownComponent, isFinal: false), "a card with nothing drawable stays code")
        let partial = try XCTUnwrap(GenUiCardSource.card(Self.streamingPrefix, isFinal: false),
            "a streamed prefix draws what has arrived")
        XCTAssertEqual(partial.children, [.text("Arrived first", .body)])
    }

    // MARK: - Drawing

    /// The transcript row draws cards as real AppKit controls. A fence that
    /// stayed code would contribute none of these.
    func testTranscriptRowDrawsCardsAsNativeControls() async throws {
        let model = AppModel()
        defer { model.stopCronScheduler() }
        let host = try await hostTranscript(model: model, scheme: .light, width: 760)
        // SwiftUI draws sliders, pickers and toggles itself on current macOS,
        // but a Stepper is still an AppKit view: one in the loan card and two
        // in the workout card. A fence that stayed code would draw none.
        XCTAssertEqual(steppers(in: host), 3)

        // The same reply outside the transcript (no draft handler) keeps its
        // fences as code.
        let plain = NSHostingView(rootView: ChatMessageMarkdownView(Self.transcript[1].content).frame(width: 760))
        plain.frame = NSRect(x: 0, y: 0, width: 760, height: 900)
        plain.layoutSubtreeIfNeeded()
        XCTAssertEqual(steppers(in: plain), 0)
    }

    /// The example of the card prompt and every component, for review.
    static func cardsTranscript() throws -> [AppChatMessage] {
        // Sets no gaps, so it shows the spacing and the wide pie a model's own
        // card gets.
        let plain = """
            root = Col([title, note, amount, rate, pay, chart, next, cost, ask])
            $amount = 300000
            $rate = 6.5
            title = Title("Mortgage payment")
            note = Text("Move the sliders to see what a month costs.", "sm", "muted")
            amount = Slider($amount, 50000, 1000000, 10000, "Loan amount", "$")
            rate = Slider($rate, 1, 12, 0.25, "Interest rate", "%")
            monthly = @Payment($amount, $rate / 12, 360)
            pay = Card([Caption("Monthly payment"), Title(@Format(monthly, "currency"), "2xl")], "soft")
            chart = Chart("donut", [{part: "Loan", total: $amount}, {part: "Interest", total: @Round(monthly * 360 - $amount)}], "part")
            next = Title("By year", "lg")
            cost = Table(["Year", "Interest paid", "Status"], [[2026, 19412, Badge("Now", "info")], [2027, 19180, Badge("Next", "purple")]])
            ask = Button("Explain this", @ToAssistant("Explain this mortgage"))
            """
        let wrong = "root = Col([Title(\"Compound interest\"), Text(\"After 3 years: \" + (1 + 2)^3)])"
        return [
            AppChatMessage(role: .assistant, content: "Every component:\n\n" + fence("ui", try GenUiCardsTests.everything())),
            AppChatMessage(role: .assistant, content: "Default spacing:\n\n" + fence("ui", plain)),
            AppChatMessage(role: .assistant, content: "Unrepaired:\n\n" + fence("ui", wrong)),
        ]
    }

    /// A committed `ui` fence draws as a card next to older ones.
    func testUiFencesDrawAsCards() async throws {
        let model = AppModel()
        defer { model.stopCronScheduler() }
        let messages = try Self.cardsTranscript()
        let host = try await hostTranscript(model: model, scheme: .light, width: 760, messages: messages)
        var fields = 0
        walk(host) { if $0 is NSTextField, ($0 as? NSTextField)?.isEditable == true { fields += 1 } }
        XCTAssertEqual(fields, 2, "the two Input components are real text fields")
    }

    func testRenderReviewArtifactsWhenRequested() async throws {
        guard let path = ProcessInfo.processInfo.environment["TURBOSPARK_GENUI_REVIEW_DIR"] else { return }
        let folder = URL(fileURLWithPath: path)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let model = AppModel()
        defer { model.stopCronScheduler() }
        // As if the pointer were on a bar and at the last point of a line.
        let spec = { (kind: ChatChartSpec.Kind) in
            ChatChartSpec(kind: kind, title: nil, labels: ["Mon", "Tue", "Wed"], series: [
                .init(name: "Walk", values: [4, 6, 12_500]), .init(name: "Train", values: [2, 1, 8_000]),
            ], isStacked: false)
        }
        let hover = NSHostingView(rootView: HStack {
            ChatChartView(spec: spec(.bar), hovered: "Mon")
            ChatChartView(spec: spec(.line), hovered: "Wed")
        }.padding().frame(width: 760).background(.white))
        hover.frame.size = hover.fittingSize
        hover.layoutSubtreeIfNeeded()
        let hoverRep = try XCTUnwrap(hover.bitmapImageRepForCachingDisplay(in: hover.bounds))
        hover.cacheDisplay(in: hover.bounds, to: hoverRep)
        try XCTUnwrap(hoverRep.representation(using: .png, properties: [:]))
            .write(to: folder.appendingPathComponent("genui-chart-hover.png"))
        for (name, scheme, width, large) in [
            ("light", ColorScheme.light, CGFloat(760), false),
            ("dark", ColorScheme.dark, CGFloat(760), false),
            ("narrow", ColorScheme.dark, CGFloat(420), false),
            ("large-text", ColorScheme.light, CGFloat(760), true),
        ] {
            let host = try await hostTranscript(model: model, scheme: scheme, width: width, largeText: large)
            let rep = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: rep)
            try XCTUnwrap(rep.representation(using: .png, properties: [:]))
                .write(to: folder.appendingPathComponent("genui-transcript-" + name + ".png"))
            let cards = try await hostTranscript(
                model: model, scheme: scheme, width: width, largeText: large, messages: try Self.cardsTranscript())
            let cardsRep = try XCTUnwrap(cards.bitmapImageRepForCachingDisplay(in: cards.bounds))
            cards.cacheDisplay(in: cards.bounds, to: cardsRep)
            try XCTUnwrap(cardsRep.representation(using: .png, properties: [:]))
                .write(to: folder.appendingPathComponent("genui-cards-" + name + ".png"))
        }
    }

    /// A real model's reply, checked and drawn like the fixture. Set
    /// `TURBOSPARK_GENUI_REPLY_FILE` to a reply's text; the review folder also
    /// gets the card prompt the app sends, for producing one.
    func testModelReplyFromFileRendersWhenRequested() async throws {
        guard let path = ProcessInfo.processInfo.environment["TURBOSPARK_GENUI_REPLY_FILE"] else { return }
        let reply = try String(contentsOfFile: path, encoding: .utf8)
        let fences = Self.fences(in: reply).filter { $0.language == "ui" }
        XCTAssertFalse(fences.isEmpty, "the reply has no ui fence")
        for fence in fences {
            let card = try XCTUnwrap(GenUiCardSource.card(fence.body, library: .cards, isFinal: true), fence.body)
            XCTAssertFalse(card.hasProblems, fence.body)
        }
        guard let dir = ProcessInfo.processInfo.environment["TURBOSPARK_GENUI_REVIEW_DIR"] else { return }
        let model = AppModel()
        defer { model.stopCronScheduler() }
        let messages = [AppChatMessage(role: .assistant, content: reply)]
        for (name, scheme) in [("light", ColorScheme.light), ("dark", ColorScheme.dark)] {
            let host = try await hostTranscript(model: model, scheme: scheme, width: 760, messages: messages)
            let rep = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: rep)
            try XCTUnwrap(rep.representation(using: .png, properties: [:]))
                .write(to: URL(fileURLWithPath: dir).appendingPathComponent("genui-model-reply-" + name + ".png"))
        }
    }

    func testWritesTheCardPromptWhenRequested() throws {
        guard let dir = ProcessInfo.processInfo.environment["TURBOSPARK_GENUI_REVIEW_DIR"] else { return }
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        try XCTUnwrap(AppModel.genUiSystemPrompt)
            .write(toFile: dir + "/genui-system-prompt.txt", atomically: true, encoding: .utf8)
    }

    /// A control the person moved keeps its value when the transcript row is
    /// built again (a text size change, scrolling a lazy list, switching
    /// chats). A fresh hosting view is the strongest form of that rebuild.
    func testControlValuesSurviveRebuildingTheTranscript() async throws {
        let model = AppModel()
        defer { model.stopCronScheduler() }
        // Fresh message ids, so no other test's writes are in the store.
        let messages = Self.transcript.map { message -> AppChatMessage in
            var copy = message
            copy.id = UUID()
            return copy
        }
        let first = try await hostTranscript(model: model, scheme: .light, width: 760, messages: messages)
        let untouched = pixels(of: first)
        // SwiftUI drives the NSStepper as bare arrows: one step up is a
        // value of 1 sent through its action, after which it returns to 0.
        let stepper = try XCTUnwrap(firstStepper(in: first))
        stepper.doubleValue = stepper.doubleValue + stepper.increment
        _ = stepper.sendAction(stepper.action, to: stepper.target)
        try await Task.sleep(for: .milliseconds(100))
        first.layoutSubtreeIfNeeded()
        let stepped = pixels(of: first)
        XCTAssertNotEqual(stepped, untouched, "the step did not reach the card")

        let rebuilt = try await hostTranscript(model: model, scheme: .light, width: 760, messages: messages)
        XCTAssertEqual(pixels(of: rebuilt), stepped, "the rebuilt card lost the stepped value")

        // The same program in another message starts from its own default.
        let other = try await hostTranscript(model: model, scheme: .light, width: 760)
        XCTAssertEqual(pixels(of: other), untouched)
    }

    // MARK: - Helpers

    private func pixels(of view: NSView) -> Data {
        guard let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { return Data() }
        view.cacheDisplay(in: view.bounds, to: rep)
        return rep.tiffRepresentation ?? Data()
    }

    private func firstStepper(in view: NSView) -> NSStepper? {
        var found: NSStepper?
        walk(view) { if found == nil, let stepper = $0 as? NSStepper { found = stepper } }
        return found
    }

    private func hostTranscript(
        model: AppModel, scheme: ColorScheme, width: CGFloat, largeText: Bool = false,
        messages: [AppChatMessage]? = nil
    ) async throws -> NSHostingView<AnyView> {
        var theme = ResolvedAppTheme.resolve(manager: AppearanceManager.shared, colorScheme: scheme)
        if largeText {
            theme.uiFontDescriptor.size = 22
            theme.codeFontDescriptor.size = 18
        }
        let content = VStack(alignment: .leading, spacing: 16) {
            ForEach(messages ?? Self.transcript) { message in
                MessageRowView(model: model, message: message)
            }
        }
        .padding(20)
        .frame(width: width, alignment: .topLeading)
        .background(.appPage)
        .environment(\.appTheme, theme).environment(\.colorScheme, scheme)
        .tint(theme.accent).foregroundStyle(theme.foreground).font(theme.uiFont)
        let host = NSHostingView(rootView: AnyView(content))
        host.appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua)
        host.frame = NSRect(x: 0, y: 0, width: width, height: 800)
        host.layoutSubtreeIfNeeded()
        host.frame.size.height = max(800, host.fittingSize.height)
        host.layoutSubtreeIfNeeded()
        try await Task.sleep(for: .milliseconds(200))
        host.layoutSubtreeIfNeeded()
        return host
    }

    private func steppers(in view: NSView) -> Int {
        var count = 0
        walk(view) { if $0 is NSStepper { count += 1 } }
        return count
    }

    private func walk(_ view: NSView, _ visit: (NSView) -> Void) {
        visit(view)
        for child in view.subviews { walk(child, visit) }
    }

    private func collect(_ nodes: [GenUiNode], into kinds: inout Set<String>) {
        for node in nodes {
            switch node {
            case .stack(let children, _): kinds.insert("Stack"); collect(children, into: &kinds)
            case .text: kinds.insert("Text")
            case .slider: kinds.insert("Slider")
            case .stepper: kinds.insert("Stepper")
            case .toggle: kinds.insert("Toggle")
            case .picker: kinds.insert("Picker")
            case .table: kinds.insert("Table")
            case .bars: kinds.insert("Bars")
            case .button: kinds.insert("Button")
            default: XCTFail("not a node of this library: \(node)")
            }
        }
    }
}

final class GenUiFormattingTests: XCTestCase {
    func testControlValuesGroupAndBarsDropTrailingZeros() {
        let us = Locale(identifier: "en_US")
        XCTAssertEqual(GenUiTree.formatted(300_000, step: 10_000, locale: us), "300,000")
        XCTAssertEqual(GenUiTree.formatted(6.5, step: 0.25, locale: us), "6.50")
        XCTAssertEqual(GenUiTree.formatted(18, step: 0.01, locale: us, trimZeros: true), "18")
        XCTAssertEqual(GenUiTree.formatted(2.5, step: 0.01, locale: us, trimZeros: true), "2.5")
        XCTAssertEqual(GenUiTree.formatted(300_000, step: 1, locale: Locale(identifier: "de_DE")), "300.000")
    }

    func testTableCellsStayUngroupedAndTrimmed() throws {
        let card = try XCTUnwrap(GenUiCardSource.card(#"root = Card("T", [Table(["a", "b"], [[1.5, 1234567.25]])])"#, isFinal: true))
        XCTAssertEqual(card.children, [.table(header: ["a", "b"], rows: [["1.5", "1234567.25"]])])
    }

    func testSnappingKeepsValuesOnTheStepGridInsideTheRange() {
        XCTAssertEqual(GenUiTree.snapped(312_345, min: 50_000, max: 1_000_000, step: 10_000), 310_000)
        XCTAssertEqual(GenUiTree.snapped(6.61, min: 1, max: 12, step: 0.25), 6.5)
        XCTAssertEqual(GenUiTree.snapped(2_000_000, min: 0, max: 10, step: 3), 10)
        XCTAssertEqual(GenUiTree.snapped(-5, min: 0, max: 10, step: 3), 0)
    }
}

@MainActor
final class GenUiCardStateStoreTests: XCTestCase {
    /// A card nobody touched is not kept, so a streaming reply (a new
    /// program text per token) adds nothing.
    func testOnlyTouchedCardsAreKept() {
        let store = GenUiCardStateStore(capacity: 4)
        for token in 0..<50 { _ = store.state(for: "partial \(token)") }
        XCTAssertEqual(store.count, 0)

        let state = store.state(for: "card")
        state.values["rate"] = .double(4.5)
        XCTAssertTrue(store.state(for: "card") === state)
        XCTAssertEqual(store.state(for: "card").values["rate"], .double(4.5))
    }

    func testOldestTouchedCardIsDroppedPastCapacity() {
        let store = GenUiCardStateStore(capacity: 2)
        for name in ["a", "b", "c"] { store.state(for: name).values["x"] = .double(1) }
        XCTAssertEqual(store.count, 2)
        XCTAssertTrue(store.state(for: "a").values.isEmpty)
        XCTAssertEqual(store.state(for: "c").values["x"], .double(1))
    }

    func testScopeSeparatesTheSameProgram() {
        XCTAssertNotEqual(
            GenUiCardStateStore.key(scope: "one", source: "root = Card()"),
            GenUiCardStateStore.key(scope: "two", source: "root = Card()"))
    }
}
