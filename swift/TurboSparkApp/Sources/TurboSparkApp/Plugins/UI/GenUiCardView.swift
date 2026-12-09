import SwiftUI
import TurboSpark

// The native renderer for an OpenUI Lang card. Every string the model
// supplied is drawn with `Text(verbatim:)`: no markdown, no links, no HTML.
// Controls are system controls, so keyboard and VoiceOver come free.
//
// The person's control values live in `GenUiCardStateStore`, keyed by the
// message (or tool call) and the program, not in the view: a transcript row is
// rebuilt on a text size change, lazy scrolling or a chat switch, and view
// state would snap every control back to the model's default. The card
// re-renders the program through `GenUi.render` whenever a value changes, so
// text, bars and button messages that read a `$variable` follow the controls.

/// Fills the message box with a card's draft. Set by the transcript; nil
/// elsewhere, where an `openui-lang` fence stays a code block.
struct GenUiComposeDraftKey: EnvironmentKey {
    static let defaultValue: (@MainActor (String) -> Void)? = nil
}

/// Names the transcript item a card belongs to (a message or tool call id),
/// so the same program in two replies keeps two sets of values.
struct GenUiCardScopeKey: EnvironmentKey {
    static let defaultValue: String? = nil
}

extension EnvironmentValues {
    var genUiComposeDraft: (@MainActor (String) -> Void)? {
        get { self[GenUiComposeDraftKey.self] }
        set { self[GenUiComposeDraftKey.self] = newValue }
    }

    var genUiCardScope: String? {
        get { self[GenUiCardScopeKey.self] }
        set { self[GenUiCardScopeKey.self] = newValue }
    }
}

/// One card's control values. Only values the person changed are stored;
/// a missing name renders the program's own default.
@MainActor
final class GenUiCardState: ObservableObject {
    let key: String
    private weak var store: GenUiCardStateStore?

    @Published var values: [String: JSONValue] = [:] {
        didSet { store?.remember(self) }
    }

    init(key: String, store: GenUiCardStateStore?) {
        self.key = key
        self.store = store
    }
}

/// Process-wide memory of card control values for this app session. Not
/// persisted: a relaunch shows each card at the model's defaults.
@MainActor
final class GenUiCardStateStore {
    static let shared = GenUiCardStateStore()

    /// Bounds memory in a long session. Only cards the person touched count,
    /// so streaming partial programs (each a new key) never evict real ones.
    let capacity: Int
    private var states: [String: GenUiCardState] = [:]
    private var order: [String] = []

    init(capacity: Int = 256) {
        self.capacity = capacity
    }

    static func key(scope: String?, source: String) -> String {
        (scope ?? "") + "\u{1F}" + source
    }

    /// The stored state, or a fresh one that is kept only after its first write.
    func state(for key: String) -> GenUiCardState {
        states[key] ?? GenUiCardState(key: key, store: self)
    }

    var count: Int { states.count }

    fileprivate func remember(_ state: GenUiCardState) {
        guard states[state.key] == nil else { return }
        states[state.key] = state
        order.append(state.key)
        while order.count > capacity {
            states.removeValue(forKey: order.removeFirst())
        }
    }
}

/// Program text to a drawable card, or nil when nothing drawable rendered.
enum GenUiCardSource {
    static func card(_ source: String, isFinal: Bool, state: [String: JSONValue] = [:]) -> GenUiCard? {
        guard let render = try? GenUi.render(source, isFinal: isFinal, state: state) else { return nil }
        return GenUiTree.card(from: render)
    }
}

@MainActor
struct GenUiCardView: View {
    @Environment(\.genUiCardScope) private var scope
    let source: String
    let isFinal: Bool
    /// Draws the card surface. Off where the host is already a surface (the
    /// transcript's code block frame), so the card does not get two borders.
    var framed = true
    /// Receives the labeled draft text. The caller fills the composer; this
    /// view never sends anything.
    let onCompose: (String) -> Void
    var store: GenUiCardStateStore = .shared

    var body: some View {
        GenUiCardContent(
            source: source, isFinal: isFinal, framed: framed, onCompose: onCompose,
            cardState: store.state(for: GenUiCardStateStore.key(scope: scope, source: source)))
    }
}

@MainActor
private struct GenUiCardContent: View {
    @Environment(\.appTheme) private var theme
    @Environment(\.locale) private var locale
    let source: String
    let isFinal: Bool
    let framed: Bool
    let onCompose: (String) -> Void
    @ObservedObject var cardState: GenUiCardState

    private var userState: [String: JSONValue] {
        get { cardState.values }
        nonmutating set { cardState.values = newValue }
    }

    var body: some View {
        if let card = GenUiCardSource.card(source, isFinal: isFinal, state: userState) {
            VStack(alignment: .leading, spacing: 10) {
                if !card.title.isEmpty {
                    Text(verbatim: card.title)
                        .themedFont(.small, weight: .semibold)
                        .accessibilityAddTraits(.isHeader)
                }
                nodes(card.children, title: card.title)
                Text("Interactive card from the assistant. It runs no code and reaches no network.", bundle: .module)
                    .themedFont(.tiny)
                    .foregroundStyle(.appSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .modifier(GenUiCardFrame(framed: framed))
            .accessibilityElement(children: .contain)
        }
    }

    private func nodes(_ list: [GenUiNode], title: String) -> some View {
        ForEach(Array(list.enumerated()), id: \.offset) { _, node in
            AnyView(row(node, title: title))
        }
    }

    @ViewBuilder
    private func row(_ node: GenUiNode, title: String) -> some View {
        switch node {
        case .stack(let kids, let horizontal):
            if horizontal {
                // A model-chosen row stacks instead of truncating its
                // controls in a narrow window or at a large text size.
                ViewThatFits(in: .horizontal) {
                    HStack(alignment: .center, spacing: 12) { nodes(kids, title: title) }.fixedSize(horizontal: true, vertical: false)
                    VStack(alignment: .leading, spacing: 10) { nodes(kids, title: title) }
                }
            } else {
                VStack(alignment: .leading, spacing: 10) { nodes(kids, title: title) }
            }
        case .text(let text, let style):
            Text(verbatim: text)
                .themedFont(style == .heading ? .base : (style == .caption ? .tiny : .small),
                            weight: style == .heading ? .semibold : .regular)
                .foregroundStyle(style == .caption ? AnyShapeStyle(.appSecondary) : AnyShapeStyle(.appText))
                .fixedSize(horizontal: false, vertical: true)
        case .slider(let c):
            numberRow(c) {
                slider(c)
                .labelsHidden()
                .disabled(c.binding == nil)
                .accessibilityValue(Text(verbatim: valueText(c)))
            }
        case .stepper(let c):
            // One row: the arrows sit beside the value they change.
            HStack(spacing: 8) {
                Text(verbatim: c.label).themedFont(.small)
                Spacer(minLength: 8)
                Text(verbatim: valueText(c)).themedFont(.small, weight: .semibold).foregroundStyle(.appSecondary)
                    .monospacedDigit()
                Stepper(value: numberBinding(c), in: c.min...c.max, step: c.step) {
                    Text(verbatim: c.label)
                }
                .labelsHidden()
                .disabled(c.binding == nil)
                .accessibilityLabel(Text(verbatim: c.label))
                .accessibilityValue(Text(verbatim: valueText(c)))
            }
        case .toggle(let label, let binding, let value):
            Toggle(isOn: Binding(get: { value }, set: { write(binding, .bool($0)) })) {
                Text(verbatim: label)
            }
            .themedFont(.small)
            .disabled(binding == nil)
        case .picker(let label, let options, let binding, let selected):
            Picker(selection: Binding(get: { selected }, set: { write(binding, .string($0)) })) {
                ForEach(options, id: \.self) { option in
                    Text(verbatim: option).tag(option)
                }
            } label: {
                Text(verbatim: label)
            }
            .pickerStyle(.menu)
            .fixedSize()
            .themedFont(.small)
            .disabled(binding == nil)
        case .table(let header, let rows):
            tableView(header: header, rows: rows)
        case .bars(let barsTitle, let items):
            barsView(title: barsTitle, items: items)
        case .button(let label, let steps):
            let composes = steps.contains { if case .compose = $0 { return true } else { return false } }
            Button {
                run(steps, title: title)
            } label: {
                Text(verbatim: label)
            }
            .appAction(.secondary, size: .small)
            .help(composes ? Text("Adds this to the message box. Nothing is sent until you send it.", bundle: .module) : Text(verbatim: label))
        }
    }

    /// Only a bound control writes, and only to its own `$name`.
    private func write(_ binding: String?, _ value: JSONValue) {
        guard let binding else { return }
        userState[binding] = value
    }

    private func run(_ steps: [GenUiStep], title: String) {
        for step in steps {
            switch step {
            case .compose(let text):
                onCompose(AppStrings.localized("From the interactive card \(title):") + "\n\n" + text)
            case .set(let name, let value):
                userState[name] = value
            case .reset(let names):
                // Dropping the override brings back the program's default.
                for name in names { userState.removeValue(forKey: name) }
            }
        }
    }

    private func numberBinding(_ c: GenUiNumberControl) -> Binding<Double> {
        Binding(get: { c.value }, set: { write(c.binding, .double($0)) })
    }

    private func valueText(_ c: GenUiNumberControl) -> String {
        GenUiTree.formatted(c.value, step: c.step, locale: locale) + (c.unit.isEmpty ? "" : " " + c.unit)
    }

    /// A native slider. Its tick marks only help while there are few stops:
    /// past `maxTickStops` they merge into a dotted rule under the track, so
    /// the value snaps to the step in the binding instead.
    @ViewBuilder
    private func slider(_ c: GenUiNumberControl) -> some View {
        if (c.max - c.min) / c.step <= GenUiLimits.maxTickStops {
            Slider(value: numberBinding(c), in: c.min...c.max, step: c.step) { Text(verbatim: c.label) }
        } else {
            Slider(value: Binding(
                get: { c.value },
                set: { write(c.binding, .double(GenUiTree.snapped($0, min: c.min, max: c.max, step: c.step))) }
            ), in: c.min...c.max) { Text(verbatim: c.label) }
        }
    }

    private func numberRow<Control: View>(_ c: GenUiNumberControl, @ViewBuilder control: () -> Control) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(verbatim: c.label).themedFont(.small)
                Spacer()
                Text(verbatim: valueText(c)).themedFont(.small, weight: .semibold).foregroundStyle(.appSecondary)
                    .monospacedDigit()
            }
            control()
        }
    }

    private func tableView(header: [String], rows: [[String]]) -> some View {
        Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 4) {
            if !header.isEmpty {
                GridRow {
                    ForEach(Array(header.enumerated()), id: \.offset) { _, title in
                        Text(verbatim: title).themedFont(.tiny, weight: .semibold).foregroundStyle(.appSecondary)
                    }
                }
                Divider()
            }
            ForEach(Array(rows.enumerated()), id: \.offset) { _, row in
                GridRow {
                    ForEach(Array(row.enumerated()), id: \.offset) { _, cell in
                        Text(verbatim: cell).themedFont(.small)
                    }
                }
            }
        }
    }

    private func barsView(title: String, items: [GenUiBar]) -> some View {
        let peak = max(items.map { abs($0.value) }.max() ?? 1, 0.000_001)
        return VStack(alignment: .leading, spacing: 4) {
            if !title.isEmpty {
                Text(verbatim: title).themedFont(.small, weight: .semibold)
            }
            ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                HStack(spacing: 8) {
                    Text(verbatim: item.label).themedFont(.tiny)
                        .frame(minWidth: 40, idealWidth: 80, maxWidth: 120, alignment: .leading)
                    GeometryReader { proxy in
                        ZStack(alignment: .leading) {
                            Capsule().fill(.appSurface)
                            Capsule().fill(.appAccent)
                                .frame(width: max(2, proxy.size.width * abs(item.value) / peak))
                        }
                    }
                    .frame(height: 8)
                    Text(verbatim: GenUiTree.formatted(item.value, step: 0.01, locale: locale, trimZeros: true))
                        .themedFont(.tiny)
                        .foregroundStyle(.appSecondary)
                        .monospacedDigit()
                }
                .accessibilityElement(children: .combine)
            }
        }
    }
}

/// The card's own surface, or none where the host already draws one.
private struct GenUiCardFrame: ViewModifier {
    let framed: Bool

    func body(content: Content) -> some View {
        if framed {
            content.appCardSurface(padding: 12)
        } else {
            content
        }
    }
}
