import Foundation
import TurboSpark

// Gen UI: the model writes an OpenUI Lang program, the Rust side (genui-lang,
// `GenUi.render`) parses and evaluates it against the app's component
// library, and this file turns the resulting JSON tree into a closed set of
// native nodes. There is no HTML, script or web view on this path. Unknown
// node types are skipped, every prop is type-checked, counts are capped, and
// all model text is drawn verbatim. A card's only outward effect is a
// message-box DRAFT the person reads and sends themselves.
//
// Two libraries share these nodes. `GenUiTree` (here) reads the first one,
// kept for `openui-lang` fences in saved chats; `GenUiCardsTree` reads the
// 24 components of `ui` fences.

enum GenUiLimits {
    static let maxNodes = 40
    static let maxDepth = 6
    static let maxLabelLength = 120
    static let maxTextLength = 1_000
    static let maxOptions = 12
    static let maxTableRows = 20
    static let maxTableColumns = 8
    static let maxBars = 24
    /// (max - min) / step, so a slider cannot ask for millions of steps.
    static let maxSteps = 10_000
    static let maxFollowUpLength = 2_000
    /// Above this many stops a slider drops its tick marks (they merge into a
    /// dotted rule) and snaps in its binding instead.
    static let maxTickStops = 20.0
}

enum GenUiTextStyle: String, Equatable {
    case heading, body, caption
}

struct GenUiNumberControl: Equatable {
    let label: String
    /// The `$name` the control writes, or nil for a fixed literal value.
    let binding: String?
    let value: Double
    let min: Double
    let max: Double
    let step: Double
    let unit: String
    var unitStyle = GenUiUnitStyle.spaced
    var marks: [GenUiMark] = []
}

/// A word under a slider's track: "None" at 0, "Usual" at 15.
struct GenUiMark: Equatable {
    let value: Double
    let label: String
}

/// Where a control's unit goes: "30 years", "$300,000", "6.5%".
enum GenUiUnitStyle: Equatable {
    case spaced, prefix, tight
}

struct GenUiBar: Equatable {
    let label: String
    let value: Double
}

/// What a button may do. Everything else an OpenUI action can name
/// (`@OpenUrl`, `@Run`, custom actions) is dropped when the tree is read.
enum GenUiStep: Equatable {
    /// `@ToAssistant`: fill the message box. Never sends.
    case compose(String)
    /// `@Set($name, value)`.
    case set(String, JSONValue)
    /// `@Reset($a, ...)`: back to the program's declared defaults.
    case reset([String])
}

indirect enum GenUiNode: Equatable {
    case stack([GenUiNode], horizontal: Bool)
    case text(String, GenUiTextStyle)
    case slider(GenUiNumberControl)
    case stepper(GenUiNumberControl)
    case toggle(label: String, binding: String?, value: Bool)
    case picker(label: String, options: [String], binding: String?, selected: String)
    case table(header: [String], rows: [[String]])
    case bars(title: String, items: [GenUiBar])
    case button(label: String, steps: [GenUiStep], role: GenUiButtonRole = .secondary, look: GenUiButtonLook = .init())

    // The `ui` library only. Types are in `GenUiCardsNode.swift`.
    /// A nil gap spaces the blocks by what they are (`GenUiFlow`).
    case column([GenUiNode], gap: Double?, align: GenUiAlign)
    case row([GenUiNode], GenUiRow)
    case grid([GenUiNode], columns: Int?, minWidth: Double, gap: Double)
    case panel([GenUiNode], GenUiPanel)
    case divider
    case spacer
    case title(String, GenUiTitleSize, GenUiTone)
    case prose(String, GenUiProse)
    case phrase([GenUiPart], GenUiProse)
    case badge(String, GenUiTone)
    case list([GenUiListItem], GenUiListMarker, isTimeline: Bool = false)
    case markdown(String)
    case quote(String, cite: String)
    case code(String, language: String)
    case input(GenUiInput)
    case choice(GenUiChoice)
    case checkbox(label: String, binding: String?, value: Bool, strikes: Bool)
    case dataTable(GenUiTable)
    case chart(ChatChartSpec)
    case scatter(GenUiScatter)
}

struct GenUiCard: Equatable {
    /// Names the card in the drafts its buttons write.
    let title: String
    let children: [GenUiNode]
    /// The older library keeps its title outside `children`.
    var drawsTitle = true
    /// Something was cut to keep the card inside `GenUiLimits`.
    var isTruncated = false
    /// Part of the program was dropped or misread.
    var hasProblems = false
}

/// Reads `GenUi.render`'s tree into `GenUiCard`. Pure, so it is tested
/// without SwiftUI.
enum GenUiTree {
    /// Nil when nothing drawable rendered: no root yet, a root that is not a
    /// Card, or a Card with no drawable children.
    static func card(from render: GenUiRender) -> GenUiCard? {
        guard let root = render.root, let (type, props) = node(root), type == "Card" else { return nil }
        var reader = Reader(state: render.state)
        let children = reader.children(props["children"], depth: 1)
        guard !children.isEmpty else { return nil }
        return GenUiCard(title: clean(string(props["title"]) ?? "", limit: GenUiLimits.maxLabelLength), children: children)
    }

    /// Control characters are dropped; the text is only ever drawn verbatim.
    static func clean(_ text: String, limit: Int) -> String {
        let scalars = text.unicodeScalars.filter { $0.value == 0x0a || ($0.value >= 0x20 && $0.value != 0x7f) }
        return String(String(String.UnicodeScalarView(scalars)).prefix(limit))
    }

    /// Decimal places implied by a step, at most 4.
    /// `value` with as many decimals as `step` has, grouped for `locale`
    /// (300,000 rather than 300000). `trimZeros` drops trailing zeros, for a
    /// bar whose value is whole (18 rather than 18.00).
    static func formatted(
        _ value: Double, step: Double, locale: Locale = .current, trimZeros: Bool = false, grouping: Bool = true
    ) -> String {
        var places = 0
        var scaled = step
        while places < 4, scaled.rounded() != scaled {
            scaled *= 10
            places += 1
        }
        let formatter = NumberFormatter()
        formatter.locale = locale
        formatter.numberStyle = .decimal
        formatter.usesGroupingSeparator = grouping
        formatter.minimumFractionDigits = trimZeros ? 0 : places
        formatter.maximumFractionDigits = places
        return formatter.string(from: NSNumber(value: value)) ?? String(format: "%.\(places)f", value)
    }

    /// `value` on the step grid from `min`, inside the range.
    static func snapped(_ value: Double, min: Double, max: Double, step: Double) -> Double {
        guard step > 0 else { return Swift.min(Swift.max(value, min), max) }
        let stops = ((value - min) / step).rounded()
        return Swift.min(Swift.max(min + stops * step, min), max)
    }

    // MARK: - JSON helpers

    static func node(_ value: JSONValue) -> (String, [String: JSONValue])? {
        guard case .object(let o) = value, case .string(let type)? = o["type"], case .object(let props)? = o["props"]
        else { return nil }
        return (type, props)
    }

    static func string(_ value: JSONValue?) -> String? {
        if case .string(let s)? = value { return s }
        return nil
    }

    static func number(_ value: JSONValue?) -> Double? {
        switch value {
        case .int(let i)?: return Double(i)
        case .double(let d)? where d.isFinite: return d
        default: return nil
        }
    }

    static func binding(_ value: JSONValue?) -> String? {
        guard case .object(let o)? = value, o.count == 1, case .string(let name)? = o["$binding"] else { return nil }
        return name
    }

    /// Cell text: strings verbatim, numbers formatted, booleans spelled.
    static func cell(_ value: JSONValue) -> String {
        switch value {
        case .string(let s): return clean(s, limit: GenUiLimits.maxLabelLength)
        case .int(let i): return String(i)
        // Ungrouped and locale-neutral like the `.int` case: a cell is the
        // model's data, not a control value.
        case .double(let d):
            return d.isFinite
                ? formatted(d, step: 0.0001, locale: Locale(identifier: "en_US_POSIX"), trimZeros: true, grouping: false) : ""
        case .bool(let b): return b ? "true" : "false"
        default: return ""
        }
    }

    /// `{"actions": [{"action": name, "args": [...]}]}`, kept to the steps a
    /// card may take.
    static func steps(_ value: JSONValue?) -> [GenUiStep] {
        guard case .object(let o)? = value, case .array(let raw)? = o["actions"] else { return [] }
        return raw.compactMap { step in
            guard case .object(let s) = step, case .string(let action)? = s["action"],
                case .array(let args)? = s["args"]
            else { return nil }
            switch action {
            case "ToAssistant":
                // The optional context argument is dropped on purpose: a
                // draft the person reads must be all that goes to the model.
                guard let message = string(args.first) else { return nil }
                let text = clean(message, limit: GenUiLimits.maxFollowUpLength)
                return text.isEmpty ? nil : .compose(text)
            case "Set":
                guard args.count == 2, let name = string(args[0]) else { return nil }
                return .set(name, args[1])
            case "Reset":
                let names = args.compactMap { string($0) }
                return names.isEmpty ? nil : .reset(names)
            default:
                return nil
            }
        }
    }
}

/// One walk over the tree, sharing the node budget.
private struct Reader {
    let state: [String: JSONValue]
    var budget = GenUiLimits.maxNodes

    /// A bound prop reads the state; a literal reads itself.
    func resolved(_ value: JSONValue?) -> (binding: String?, value: JSONValue?) {
        if let name = GenUiTree.binding(value) { return (name, state[name]) }
        return (nil, value)
    }

    mutating func children(_ value: JSONValue?, depth: Int) -> [GenUiNode] {
        guard depth <= GenUiLimits.maxDepth, case .array(let items)? = value else { return [] }
        var out: [GenUiNode] = []
        for item in items {
            guard budget > 0 else { break }
            if let node = node(item, depth: depth) {
                budget -= 1
                out.append(node)
            }
        }
        return out
    }

    mutating func node(_ value: JSONValue, depth: Int) -> GenUiNode? {
        guard let (type, p) = GenUiTree.node(value) else { return nil }
        let label = GenUiTree.clean(GenUiTree.string(p["label"]) ?? "", limit: GenUiLimits.maxLabelLength)
        switch type {
        case "Stack":
            let kids = children(p["children"], depth: depth + 1)
            return kids.isEmpty ? nil : .stack(kids, horizontal: GenUiTree.string(p["direction"]) == "row")
        case "Text":
            guard let text = GenUiTree.string(p["text"]) else { return nil }
            let style = GenUiTree.string(p["variant"]).flatMap(GenUiTextStyle.init(rawValue:)) ?? .body
            return .text(GenUiTree.clean(text, limit: GenUiLimits.maxTextLength), style)
        case "Slider", "Stepper":
            guard let control = numberControl(p, label: label) else { return nil }
            return type == "Slider" ? .slider(control) : .stepper(control)
        case "Toggle":
            let (name, v) = resolved(p["value"])
            guard case .bool(let on)? = v else { return nil }
            return .toggle(label: label, binding: name, value: on)
        case "Picker":
            guard case .array(let raw)? = p["options"] else { return nil }
            let options = Array(raw.compactMap { GenUiTree.string($0) }
                .map { GenUiTree.clean($0, limit: GenUiLimits.maxLabelLength) }
                .prefix(GenUiLimits.maxOptions))
            guard !options.isEmpty else { return nil }
            let (name, v) = resolved(p["value"])
            let selected = GenUiTree.string(v).flatMap { options.contains($0) ? $0 : nil } ?? options[0]
            return .picker(label: label, options: options, binding: name, selected: selected)
        case "Table":
            guard case .array(let rawHeader)? = p["header"], case .array(let rawRows)? = p["rows"] else { return nil }
            let header = Array(rawHeader.map(GenUiTree.cell).prefix(GenUiLimits.maxTableColumns))
            let rows: [[String]] = rawRows.prefix(GenUiLimits.maxTableRows).compactMap {
                guard case .array(let cells) = $0 else { return nil }
                return Array(cells.map(GenUiTree.cell).prefix(GenUiLimits.maxTableColumns))
            }
            return header.isEmpty && rows.isEmpty ? nil : .table(header: header, rows: rows)
        case "Bars":
            guard case .array(let raw)? = p["items"] else { return nil }
            let items: [GenUiBar] = raw.prefix(GenUiLimits.maxBars).compactMap {
                guard let (t, bp) = GenUiTree.node($0), t == "Bar", let v = GenUiTree.number(bp["value"]) else { return nil }
                return GenUiBar(label: GenUiTree.clean(GenUiTree.string(bp["label"]) ?? "", limit: GenUiLimits.maxLabelLength), value: v)
            }
            guard !items.isEmpty else { return nil }
            return .bars(title: GenUiTree.clean(GenUiTree.string(p["title"]) ?? "", limit: GenUiLimits.maxLabelLength), items: items)
        case "Button":
            let steps = GenUiTree.steps(p["action"])
            return steps.isEmpty || label.isEmpty ? nil : .button(label: label, steps: steps)
        default:
            return nil
        }
    }

    func numberControl(_ p: [String: JSONValue], label: String) -> GenUiNumberControl? {
        let (name, v) = resolved(p["value"])
        guard let min = GenUiTree.number(p["min"]), let max = GenUiTree.number(p["max"]),
            let value = GenUiTree.number(v), min < max, abs(min) <= 1e12, abs(max) <= 1e12
        else { return nil }
        let step = GenUiTree.number(p["step"]) ?? 1
        guard step > 0, (max - min) / step <= Double(GenUiLimits.maxSteps) else { return nil }
        return GenUiNumberControl(
            label: label, binding: name, value: Swift.min(Swift.max(value, min), max),
            min: min, max: max, step: step,
            unit: GenUiTree.clean(GenUiTree.string(p["unit"]) ?? "", limit: 12))
    }
}
