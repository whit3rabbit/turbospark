import SwiftUI
import TurboSpark

// The native renderer for an OpenUI Lang card. Every string the model
// supplied is drawn with `Text(verbatim:)`: no markdown, no links, no HTML.
// Controls are system controls, so keyboard and VoiceOver come free.
//
// The view owns the person's control values (`userState`) and re-renders the
// program through `GenUi.render` whenever one changes, so text, bars and
// button messages that read a `$variable` follow the controls.

/// Fills the message box with a card's draft. Set by the transcript; nil
/// elsewhere, where an `openui-lang` fence stays a code block.
struct GenUiComposeDraftKey: EnvironmentKey {
    static let defaultValue: (@MainActor (String) -> Void)? = nil
}

extension EnvironmentValues {
    var genUiComposeDraft: (@MainActor (String) -> Void)? {
        get { self[GenUiComposeDraftKey.self] }
        set { self[GenUiComposeDraftKey.self] = newValue }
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
    @Environment(\.appTheme) private var theme
    let source: String
    let isFinal: Bool
    /// Receives the labeled draft text. The caller fills the composer; this
    /// view never sends anything.
    let onCompose: (String) -> Void

    @State private var userState: [String: JSONValue] = [:]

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
            .appCardSurface(padding: 12)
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
                HStack(alignment: .top, spacing: 12) { nodes(kids, title: title) }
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
                Slider(value: numberBinding(c), in: c.min...c.max, step: c.step) {
                    Text(verbatim: c.label)
                }
                .labelsHidden()
                .disabled(c.binding == nil)
                .accessibilityValue(Text(verbatim: valueText(c)))
            }
        case .stepper(let c):
            numberRow(c) {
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
        GenUiTree.formatted(c.value, step: c.step) + (c.unit.isEmpty ? "" : " " + c.unit)
    }

    private func numberRow<Control: View>(_ c: GenUiNumberControl, @ViewBuilder control: () -> Control) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(verbatim: c.label).themedFont(.small)
                Spacer()
                Text(verbatim: valueText(c)).themedFont(.small, weight: .semibold).foregroundStyle(.appSecondary)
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
                    Text(verbatim: GenUiTree.formatted(item.value, step: 0.01)).themedFont(.tiny)
                        .foregroundStyle(.appSecondary)
                }
                .accessibilityElement(children: .combine)
            }
        }
    }
}
