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

@MainActor
struct GenUiCardView: View {
    @Environment(\.genUiCardScope) private var scope
    let source: String
    var library = GenUiLibrary.legacy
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
            source: source, library: library, isFinal: isFinal, framed: framed, onCompose: onCompose,
            cardState: store.state(for: GenUiCardStateStore.key(scope: scope, source: source)))
    }
}

@MainActor
private struct GenUiCardContent: View {
    @Environment(\.appTheme) private var theme
    @Environment(\.locale) private var locale
    @Environment(\.genUiIsRepairing) private var isRepairing
    let source: String
    let library: GenUiLibrary
    let isFinal: Bool
    let framed: Bool
    let onCompose: (String) -> Void
    @ObservedObject var cardState: GenUiCardState

    private var userState: [String: JSONValue] {
        get { cardState.values }
        nonmutating set { cardState.values = newValue }
    }

    var body: some View {
        if let card = GenUiCardSource.card(source, library: library, isFinal: isFinal, state: userState) {
            VStack(alignment: .leading, spacing: 10) {
                if card.drawsTitle, !card.title.isEmpty {
                    Text(verbatim: card.title)
                        .themedFont(.small, weight: .semibold)
                        .accessibilityAddTraits(.isHeader)
                }
                nodes(card.children, title: card.title)
                notices(card)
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

    /// A card that lost part of its program can show a wrong number with no
    /// other sign of it, so the person is told.
    @ViewBuilder
    private func notices(_ card: GenUiCard) -> some View {
        if library == .cards, card.hasProblems {
            if isRepairing {
                notice(Text("Fixing a problem in this card...", bundle: .module), symbol: "wrench.and.screwdriver")
            } else {
                notice(
                    Text("Part of this card could not be read. A value may be wrong or missing.", bundle: .module),
                    symbol: "exclamationmark.triangle")
            }
        }
        if card.isTruncated {
            notice(Text("Part of this card was left out because it is too large.", bundle: .module), symbol: "scissors")
        }
    }

    private func notice(_ text: Text, symbol: String) -> some View {
        Label { text.fixedSize(horizontal: false, vertical: true) } icon: {
            Image(systemName: symbol).foregroundStyle(.appWarning).accessibilityHidden(true)
        }
        .themedFont(.small)
        .foregroundStyle(.appText)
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
                if !c.marks.isEmpty { GenUiMarksView(control: c) }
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
            AppPicker(selection: Binding(get: { selected }, set: { write(binding, .string($0)) })) {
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
        case .button(let label, let steps, let role, let look):
            button(label, steps: steps, role: role, look: look, title: title)
        case .chart, .scatter, .dataTable:
            dataRow(node, title: title)
        case .input, .choice, .checkbox:
            inputRow(node)
        case .list(let items, let marker, let isTimeline):
            GenUiListView(items: items, marker: marker, isTimeline: isTimeline) { flow($0, title: title) }
        case .title, .prose, .phrase, .badge, .markdown, .quote, .code, .divider, .spacer:
            wordsRow(node)
        case .column, .row, .grid, .panel:
            layoutRow(node, title: title)
        }
    }

    // MARK: The `ui` library. One builder per group keeps each small enough
    // for the type checker.

    @ViewBuilder
    private func layoutRow(_ node: GenUiNode, title: String) -> some View {
        switch node {
        case .column(let kids, let gap, let align):
            column(kids, gap: gap, align: align, title: title)
                .frame(maxWidth: .infinity, alignment: Alignment(horizontal: align.horizontal, vertical: .top))
        case .row(let kids, let row):
            GenUiRowLayout(gap: row.gap, align: row.align, justify: row.justify, wraps: row.wraps) {
                nodes(kids, title: title)
            }
        case .grid(let kids, let columns, let minWidth, let gap):
            GenUiGridLayout(columns: columns, minWidth: minWidth * textScale, gap: gap) { nodes(kids, title: title) }
        case .panel(let kids, let panel):
            Group {
                if panel.isRow {
                    GenUiRowLayout(
                        gap: panel.gap ?? 8, align: panel.align ?? .center, justify: panel.justify, wraps: panel.wraps
                    ) { nodes(kids, title: title) }
                } else {
                    column(kids, gap: panel.gap, align: panel.align ?? .start, title: title)
                }
            }
            .environment(\.genUiIsNested, true)
            .modifier(GenUiPanelSurface(panel: panel, textScale: textScale))
        default: EmptyView()
        }
    }

    @ViewBuilder
    private func column(_ kids: [GenUiNode], gap: Double?, align: GenUiAlign, title: String) -> some View {
        if let gap {
            VStack(alignment: align.horizontal, spacing: gap) { nodes(kids, title: title) }
        } else {
            GenUiFlowColumn(nodes: kids, align: align) { AnyView(row($0, title: title)) }
        }
    }

    private func flow(_ kids: [GenUiNode], title: String) -> AnyView {
        AnyView(GenUiFlowColumn(nodes: kids, align: .start) { AnyView(row($0, title: title)) })
    }

    /// Columns are sized for the default text, so they widen with it.
    private var textScale: CGFloat { max(1, theme.uiFontDescriptor.size / 16) }

    @ViewBuilder
    private func wordsRow(_ node: GenUiNode) -> some View {
        switch node {
        case .title(let text, let size, let tone):
            Text(verbatim: text)
                .themedFont(size.step, weight: .semibold)
                .foregroundStyle(tone.text)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityAddTraits(.isHeader)
        case .prose(let text, let style): GenUiProseView(text: text, style: style)
        case .phrase(let parts, let style): GenUiPhraseView(parts: parts, style: style)
        case .badge(let label, let tone): GenUiBadgeView(label: label, tone: tone)
        case .markdown(let text): GenUiMarkdownView(text: text)
        case .quote(let text, let cite): GenUiQuoteView(text: text, cite: cite)
        case .code(let code, let language): GenUiCodeView(code: code, language: language)
        case .divider: Divider()
        case .spacer: Color.clear.frame(minWidth: 0, maxWidth: .infinity).frame(height: 0).accessibilityHidden(true)
        default: EmptyView()
        }
    }

    @ViewBuilder
    private func inputRow(_ node: GenUiNode) -> some View {
        switch node {
        case .input(let input): GenUiInputView(input: input, write: write)
        case .choice(let choice): GenUiChoiceView(choice: choice, write: write)
        case .checkbox(let label, let binding, let value, let strikes):
            GenUiCheckboxView(label: label, binding: binding, value: value, strikes: strikes, write: write)
        default: EmptyView()
        }
    }

    @ViewBuilder
    private func dataRow(_ node: GenUiNode, title: String) -> some View {
        switch node {
        case .dataTable(let table): GenUiTableView(table: table) { AnyView(row($0, title: title)) }
        case .chart(let spec): ChatChartView(spec: spec, fillsHeight: true)
        case .scatter(let spec): GenUiScatterView(spec: spec)
        default: EmptyView()
        }
    }

    private func button(
        _ label: String, steps: [GenUiStep], role: GenUiButtonRole, look: GenUiButtonLook, title: String
    ) -> some View {
        let composes = steps.contains { if case .compose = $0 { return true } else { return false } }
        return Button(role: role == .destructive ? .destructive : nil) {
            run(steps, title: title)
        } label: {
            // The bezel recolors its label, so the danger color sits on the text.
            Group {
                if role == .destructive, !look.isDisabled {
                    Text(verbatim: label).foregroundStyle(.appDanger)
                } else {
                    Text(verbatim: label)
                }
            }
            .themedFont(look.isLarge ? .callout : .small)
            .frame(maxWidth: look.isBlock ? .infinity : nil)
        }
        .appAction(role.action, size: theme.genUiControlSize(look.isLarge ? .regular : .small))
        .disabled(look.isDisabled)
        .help(composes ? Text("Adds this to the message box. Nothing is sent until you send it.", bundle: .module) : Text(verbatim: label))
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
        let number = GenUiTree.formatted(c.value, step: c.step, locale: locale)
        switch c.unitStyle {
        // "$" goes before the number and the rest of "$/month" after it.
        case .prefix: return String(c.unit.prefix(1)) + number + c.unit.dropFirst()
        case .tight: return number + c.unit
        case .spaced: return number + (c.unit.isEmpty ? "" : " " + c.unit)
        }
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
