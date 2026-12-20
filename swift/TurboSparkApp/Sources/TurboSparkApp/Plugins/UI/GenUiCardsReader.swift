import Foundation
import TurboSpark

/// Reads a `ui` program's tree into nodes, with the same rules as
/// `GenUiTree`: closed set, checked props, capped counts, text cleaned.
enum GenUiCardsTree {
    enum Limits {
        /// Layout nests more here than in the first library, whose cards had
        /// no columns, grids or panels.
        static let nodes = 150
        static let depth = 10
        static let rows = 50
        static let options = 30
        static let listItems = 50
        static let markdown = 8_000
    }

    /// Nil when nothing drawable rendered. `Col` is the documented root; any
    /// other component is drawn as it is, since it cannot do more there.
    static func card(from render: GenUiRender) -> GenUiCard? {
        guard let root = render.root else { return nil }
        var reader = CardsReader(state: render.state)
        guard let node = reader.node(root, depth: 1) else { return nil }
        return GenUiCard(
            title: firstTitle(node) ?? "", children: [node], drawsTitle: false,
            isTruncated: reader.isTruncated, hasProblems: render.hasProblems)
    }

    private static func firstTitle(_ node: GenUiNode) -> String? {
        switch node {
        case .title(let text, _, _): return text
        case .column(let kids, _, _), .row(let kids, _), .grid(let kids, _, _, _), .panel(let kids, _):
            for kid in kids {
                if let title = firstTitle(kid) { return title }
            }
            return nil
        default: return nil
        }
    }

    /// `**bold**`, `*italic*` and `` `code` `` of a Text. Links and images
    /// keep their words and lose their address, so nothing here can open one.
    /// A table in a reply passes `keepsLinks`, as the prose around it has them.
    static func inline(_ text: String, keepsLinks: Bool = false) -> AttributedString {
        let options = AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        guard var out = try? AttributedString(markdown: text, options: options) else { return AttributedString(text) }
        if !keepsLinks { out.link = nil }
        out.imageURL = nil
        return out
    }
}

/// Split by what it reads: this file has layout, text and inputs, and
/// `GenUiCardsData.swift` tables and charts.
struct CardsReader {
    typealias Props = [String: JSONValue]
    typealias Limits = GenUiCardsTree.Limits

    let state: [String: JSONValue]
    var budget = Limits.nodes
    var isTruncated = false
    /// A surface has one primary action (DESIGN.md), whatever the model asks.
    var hasPrimary = false

    init(state: [String: JSONValue]) {
        self.state = state
    }

    // MARK: Props

    mutating func text(_ value: JSONValue?, limit: Int = GenUiLimits.maxLabelLength) -> String {
        let raw: String
        switch value {
        case .string(let s)?: raw = s
        case .int?, .double?, .bool?: raw = GenUiTree.cell(value!)
        default: return ""
        }
        let out = GenUiTree.clean(raw, limit: limit)
        if out.count == limit, raw.count > limit { isTruncated = true }
        return out
    }

    func pick<T: RawRepresentable>(_ value: JSONValue?, _ fallback: T) -> T where T.RawValue == String {
        GenUiTree.string(value).flatMap(T.init(rawValue:)) ?? fallback
    }

    func flag(_ value: JSONValue?) -> Bool {
        if case .bool(true)? = value { return true }
        return false
    }

    func tone(_ value: JSONValue?, _ fallback: GenUiTone) -> GenUiTone {
        GenUiTree.string(value).flatMap(GenUiTone.init(text:)) ?? fallback
    }

    /// Upstream counts gaps and paddings in 4px steps.
    func steps(_ value: JSONValue?) -> Double? {
        GenUiTree.number(value).map { min(max($0, 0), 8) * 4 }
    }

    func steps(_ value: JSONValue?, _ fallback: Double) -> Double {
        steps(value) ?? fallback * 4
    }

    /// A length in points: 110, "110" or "110px". A share of the parent
    /// ("50%") is what a box takes anyway, so any other unit is dropped.
    func points(_ value: JSONValue?, _ range: ClosedRange<Double>) -> Double? {
        let raw = GenUiTree.number(value) ?? GenUiTree.string(value).flatMap { text in
            Double(text.hasSuffix("px") ? String(text.dropLast(2)) : text)
        }
        guard let raw, raw.isFinite else { return nil }
        return min(max(raw, range.lowerBound), range.upperBound)
    }

    func radius(_ value: JSONValue?) -> GenUiRadius {
        if let points = GenUiTree.number(value) { return .points(min(max(points, 0), 40)) }
        switch GenUiTree.string(value) {
        case "sm"?: return .sm
        case "lg"?: return .lg
        case "xl"?: return .xl
        case "full"?: return .full
        default: return .md
        }
    }

    func resolved(_ value: JSONValue?) -> (binding: String?, value: JSONValue?) {
        if let name = GenUiTree.binding(value) { return (name, state[name]) }
        return (nil, value)
    }

    mutating func capped<T>(_ items: [T], _ limit: Int) -> ArraySlice<T> {
        if items.count > limit { isTruncated = true }
        return items.prefix(limit)
    }

    func array(_ value: JSONValue?) -> [JSONValue] {
        if case .array(let items)? = value { return items }
        return []
    }

    // MARK: Nodes

    mutating func children(_ value: JSONValue?, depth: Int) -> [GenUiNode] {
        let items = array(value)
        guard depth <= Limits.depth else {
            if !items.isEmpty { isTruncated = true }
            return []
        }
        var out: [GenUiNode] = []
        var words = ""
        // Bare text is a child too; neighbours read as one run, as on a page.
        func flush() {
            if !words.isEmpty { out.append(.prose(words, GenUiProse())) }
            words = ""
        }
        for item in items {
            switch item {
            case .string, .int, .double:
                guard !words.isEmpty || spend() else { continue }
                words += text(item, limit: GenUiLimits.maxTextLength)
            default:
                flush()
                if let node = node(item, depth: depth) { out.append(node) }
            }
        }
        flush()
        return out
    }

    /// Takes one node from the budget, or reports that the card was cut.
    private mutating func spend() -> Bool {
        guard budget > 0 else {
            isTruncated = true
            return false
        }
        budget -= 1
        return true
    }

    mutating func node(_ value: JSONValue, depth: Int) -> GenUiNode? {
        guard let (type, p) = GenUiTree.node(value), spend() else { return nil }
        return layout(type, p, depth: depth) ?? words(type, p, depth: depth) ?? input(type, p)
            ?? data(type, p, depth: depth)
    }

    mutating func layout(_ type: String, _ p: Props, depth: Int) -> GenUiNode? {
        guard ["Col", "Row", "Grid", "Card", "Box", "Divider", "Spacer"].contains(type) else { return nil }
        if type == "Divider" { return .divider }
        if type == "Spacer" { return .spacer }
        let kids = children(p["children"], depth: depth + 1)
        guard !kids.isEmpty else { return nil }
        switch type {
        case "Col":
            return .column(kids, gap: steps(p["gap"]), align: pick(p["align"], .start))
        case "Row":
            return .row(kids, GenUiRow(
                gap: steps(p["gap"], 2), align: pick(p["align"], .center), justify: pick(p["justify"], .start),
                wraps: flag(p["wrap"])))
        case "Grid":
            let columns = GenUiTree.number(p["columns"]).map { Int(min(max($0, 1), 6)) }
            let least = GenUiTree.number(p["minChildWidth"]).map { min(max($0, 60), 600) }
            // With only a width, as many columns as fit; with neither, two.
            return .grid(kids, columns: columns ?? (least == nil ? 2 : nil), minWidth: least ?? 120, gap: steps(p["gap"], 3))
        case "Card":
            let soft = GenUiTree.string(p["variant"]) == "soft"
            return .panel(kids, GenUiPanel(
                gap: steps(p["gap"]), padding: steps(p["padding"], 3), isSoft: soft, hasBorder: !soft, radius: .lg))
        default:
            let tone = GenUiTree.string(p["background"]).flatMap(GenUiTone.init(fill:))
            let border = flag(p["border"])
            let isRow = GenUiTree.string(p["direction"]) == "row"
            return .panel(kids, GenUiPanel(
                isRow: isRow, wraps: flag(p["wrap"]),
                align: GenUiTree.string(p["align"]).flatMap(GenUiAlign.init(rawValue:)),
                justify: pick(p["justify"], .start), gap: steps(p["gap"], 2),
                padding: steps(p["padding"], tone == nil && !border ? 0 : 3), background: tone,
                hasBorder: border, radius: radius(p["radius"]),
                width: points(p["width"], 24...2_000), height: points(p["height"], 0...600)))
        }
    }

    mutating func words(_ type: String, _ p: Props, depth: Int) -> GenUiNode? {
        let long = GenUiLimits.maxTextLength
        switch type {
        case "Title":
            let title = text(p["text"])
            return title.isEmpty ? nil : .title(title, pick(p["size"], .md), tone(p["color"], .ink))
        case "Text":
            if case .array(let parts)? = p["text"] { return phrase(parts, prose(p), depth: depth) }
            let body = text(p["text"], limit: long)
            return body.isEmpty ? nil : .prose(body, prose(p))
        case "Caption":
            let body = text(p["text"], limit: long)
            return body.isEmpty ? nil : .prose(body, GenUiProse(size: .xs, tone: tone(p["color"], .muted)))
        case "Badge":
            let label = text(p["text"])
            return label.isEmpty ? nil : .badge(label, tone(p["color"], .muted))
        case "List":
            var items: [GenUiListItem] = []
            for raw in capped(array(p["items"]), Limits.listItems) {
                if let (kind, q) = GenUiTree.node(raw) {
                    guard kind == "ListItem" else { continue }
                    items.append(GenUiListItem(
                        title: text(q["title"], limit: long), detail: text(q["description"], limit: long),
                        marker: text(q["marker"], limit: 24), children: children(q["children"], depth: depth + 1)))
                } else {
                    items.append(GenUiListItem(title: text(raw, limit: long)))
                }
            }
            items.removeAll { $0.title.isEmpty && $0.detail.isEmpty && $0.children.isEmpty }
            return items.isEmpty ? nil : .list(items, pick(p["marker"], .bullet), isTimeline: flag(p["timeline"]))
        case "Markdown":
            let body = text(p["text"], limit: Limits.markdown)
            return body.isEmpty ? nil : .markdown(body)
        case "Quote":
            let body = text(p["text"], limit: long)
            return body.isEmpty ? nil : .quote(body, cite: text(p["cite"]))
        case "Code":
            let body = text(p["code"], limit: Limits.markdown)
            return body.isEmpty ? nil : .code(body, language: text(p["language"], limit: 24))
        default: return nil
        }
    }

    private func prose(_ p: Props) -> GenUiProse {
        GenUiProse(
            size: pick(p["size"], .md), tone: tone(p["color"], .ink), weight: pick(p["weight"], .normal),
            italic: flag(p["italic"]), strikes: flag(p["lineThrough"]), isTabular: flag(p["tabularNums"]),
            maxLines: GenUiTree.number(p["maxLines"]).map { Int(min(max($0, 1), 100)) })
    }

    /// A Text whose `text` is a list. Words and badges flow as one paragraph;
    /// a list that holds anything else is a line of separate components.
    private mutating func phrase(_ items: [JSONValue], _ style: GenUiProse, depth: Int) -> GenUiNode? {
        var parts: [GenUiPart] = []
        for item in capped(items, Limits.listItems) {
            let words: String
            switch GenUiTree.node(item) {
            case nil:
                words = text(item, limit: GenUiLimits.maxTextLength)
                if !words.isEmpty { parts.append(.words(words, nil)) }
            case ("Badge", let p)?:
                words = text(p["text"])
                if !words.isEmpty { parts.append(.badge(words, tone(p["color"], .muted))) }
            case (let type, let p)? where (type == "Text" || type == "Caption") && GenUiTree.string(p["text"]) != nil:
                words = text(p["text"], limit: GenUiLimits.maxTextLength)
                let own = type == "Text" ? prose(p) : GenUiProse(size: .xs, tone: tone(p["color"], .muted))
                if !words.isEmpty { parts.append(.words(words, own)) }
            default:
                let kids = children(.array(items), depth: depth + 1)
                return kids.isEmpty ? nil : .row(kids, GenUiRow(wraps: true))
            }
        }
        return parts.isEmpty ? nil : .phrase(parts, style)
    }

    mutating func input(_ type: String, _ p: Props) -> GenUiNode? {
        let label = text(p["label"])
        switch type {
        case "Button":
            return button(p, label: label)
        case "Input":
            let (name, value) = resolved(p["value"])
            return .input(GenUiInput(
                label: label, placeholder: text(p["placeholder"]), binding: name,
                text: text(value, limit: GenUiLimits.maxTextLength),
                isNumber: GenUiTree.string(p["type"]) == "number"))
        case "Select": return choice(.menu, p, label: label)
        case "SegmentedControl": return choice(.segmented, p, label: label)
        case "RadioGroup":
            return choice(GenUiTree.string(p["variant"]) == "pills" ? .segmented : .radio, p, label: label)
        case "Checkbox":
            let (name, value) = resolved(p["checked"])
            return .checkbox(label: label, binding: name, value: flag(value), strikes: flag(p["lineThrough"]))
        case "Slider": return slider(p, label: label)
        default: return nil
        }
    }

    mutating func button(_ p: Props, label: String) -> GenUiNode? {
        guard !label.isEmpty else { return nil }
        var steps = GenUiTree.steps(p["action"])
        // No action drafts the label. An action the app does not take (a
        // link, a tool call) must not turn into a draft nobody asked for.
        if steps.isEmpty {
            switch p["action"] {
            case nil, .null?: steps = [.compose(label)]
            default: return nil
            }
        }
        let role: GenUiButtonRole
        if GenUiTree.string(p["color"]) == "danger" {
            role = .destructive
        } else {
            switch GenUiTree.string(p["variant"]) {
            case "ghost"?: role = .quiet
            case "outline"?, "soft"?: role = .secondary
            default:
                role = hasPrimary ? .secondary : .primary
                hasPrimary = true
            }
        }
        return .button(label: label, steps: steps, role: role, look: GenUiButtonLook(
            isLarge: GenUiTree.string(p["size"]) == "lg", isBlock: flag(p["block"]), isDisabled: flag(p["disabled"])))
    }

    mutating func choice(_ style: GenUiChoice.Style, _ p: Props, label: String) -> GenUiNode? {
        var options: [GenUiOption] = []
        for raw in capped(array(p["options"]), Limits.options) {
            let option: GenUiOption
            if case .object(let o) = raw {
                guard let value = GenUiTree.string(o["value"]) else { continue }
                option = GenUiOption(value: value, label: text(o["label"]), detail: text(o["description"]))
            } else {
                // The value is what the program compares, so only the label is cleaned.
                guard let value = GenUiTree.string(raw) else { continue }
                option = GenUiOption(value: value, label: text(raw))
            }
            // Two options with one value cannot both be selected.
            if !options.contains(where: { $0.value == option.value }) { options.append(option) }
        }
        guard !options.isEmpty else { return nil }
        let (name, value) = resolved(p["value"])
        let selected = GenUiTree.string(value).flatMap { v in options.contains { $0.value == v } ? v : nil }
        // Segments never wrap, so more or longer ones than fit a narrow card
        // are radio buttons.
        let fits = options.count <= 6 && options.reduce(0) { $0 + $1.label.count + 3 } <= 48
            && options.allSatisfy(\.detail.isEmpty)
        return .choice(GenUiChoice(
            style: style == .segmented && !fits ? .radio : style, label: label, placeholder: text(p["placeholder"]),
            options: options, binding: name, selected: selected, isBlock: flag(p["block"])))
    }

    mutating func slider(_ p: Props, label: String) -> GenUiNode? {
        let (name, raw) = resolved(p["value"])
        guard let least = GenUiTree.number(p["min"]), let most = GenUiTree.number(p["max"]),
            least < most, abs(least) <= 1e12, abs(most) <= 1e12
        else { return nil }
        let step = GenUiTree.number(p["step"]) ?? 1
        guard step > 0, (most - least) / step <= Double(GenUiLimits.maxSteps) else { return nil }
        // A `$variable` without a number yet still needs a thumb to drag.
        guard let value = GenUiTree.number(raw) ?? (name == nil ? nil : least) else { return nil }
        let unit = text(p["unit"], limit: 12)
        let unitStyle: GenUiUnitStyle = unit.first.map(GenUiCardsTree.currencies.contains) == true
            ? .prefix : (unit == "%" ? .tight : .spaced)
        var marks: [GenUiMark] = []
        for case .object(let mark) in capped(array(p["marks"]), 8) {
            let word = text(mark["label"], limit: 24)
            guard let at = GenUiTree.number(mark["value"]), at >= least, at <= most, !word.isEmpty else { continue }
            marks.append(GenUiMark(value: at, label: word))
        }
        return .slider(GenUiNumberControl(
            label: label, binding: name, value: min(max(value, least), most),
            min: least, max: most, step: step, unit: unit, unitStyle: unitStyle, marks: marks))
    }
}
