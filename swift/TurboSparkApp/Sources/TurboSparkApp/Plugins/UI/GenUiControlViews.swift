import SwiftUI
import TurboSpark

// The input components of a `ui` card. Each is a system control: it draws the
// value the program reports and writes only its own `$variable`.

typealias GenUiWrite = (String?, JSONValue) -> Void

struct GenUiInputView: View {
    @Environment(\.locale) private var locale
    let input: GenUiInput
    let write: GenUiWrite

    /// What the field shows. A number field keeps the person's own text
    /// ("12." on the way to "12.5") while the program gets the number.
    @State private var draft: String
    @FocusState private var isFocused: Bool

    init(input: GenUiInput, write: @escaping GenUiWrite) {
        self.input = input
        self.write = write
        _draft = State(initialValue: input.text)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            if !input.label.isEmpty {
                Text(verbatim: input.label).themedFont(.small).accessibilityHidden(true)
            }
            TextField(text: $draft, prompt: input.placeholder.isEmpty ? nil : Text(verbatim: input.placeholder)) {
                Text(verbatim: input.label.isEmpty ? input.placeholder : input.label)
            }
            .labelsHidden()
            .textFieldStyle(.roundedBorder)
            .themedFont(.callout)
            .focused($isFocused)
            .disabled(input.binding == nil)
        }
        .frame(minWidth: 80, idealWidth: 180, maxWidth: .infinity)
        .onChange(of: draft) { _, typed in commit(typed) }
        // A button's @Set or @Reset changes the value from outside.
        .onChange(of: input.text) { _, value in
            if Self.value(of: draft, input: input, locale: locale) != Self.value(of: value, input: input, locale: locale) {
                draft = value
            }
        }
        .onChange(of: isFocused) { _, focused in
            if !focused, input.isNumber, draft != input.text { draft = input.text }
        }
    }

    private func commit(_ typed: String) {
        let kept = GenUiTree.clean(typed, limit: GenUiLimits.maxTextLength)
        if kept != typed { draft = kept }
        guard let value = Self.value(of: kept, input: input, locale: locale),
            value != Self.value(of: input.text, input: input, locale: locale)
        else { return }
        write(input.binding, value)
    }

    /// What `text` stores: null for an emptied number field, nil while a
    /// number is not readable yet ("-"), which leaves the last value.
    static func value(of text: String, input: GenUiInput, locale: Locale) -> JSONValue? {
        guard input.isNumber else { return .string(text) }
        let trimmed = text.trimmingCharacters(in: .whitespaces)
        if trimmed.isEmpty { return .null }
        if let plain = Double(trimmed), plain.isFinite { return .double(plain) }
        let formatter = NumberFormatter()
        formatter.locale = locale
        formatter.numberStyle = .decimal
        return formatter.number(from: trimmed).map { .double($0.doubleValue) }
    }
}

struct GenUiChoiceView: View {
    @Environment(\.appTheme) private var theme
    let choice: GenUiChoice
    let write: GenUiWrite

    private var selection: Binding<String?> {
        Binding(get: { choice.selected }, set: { if let value = $0 { write(choice.binding, .string(value)) } })
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            if !choice.label.isEmpty {
                Text(verbatim: choice.label).themedFont(.small).accessibilityHidden(true)
            }
            Group {
                if theme.genUiControlSize(.regular) == .regular { picker } else { largePicker }
            }
                .labelsHidden()
                .themedFont(.small)
                .disabled(choice.binding == nil)
        }
    }

    @ViewBuilder
    private var picker: some View {
        switch choice.style {
        case .menu:
            Picker(selection: selection) {
                if choice.selected == nil {
                    Text(verbatim: choice.placeholder).tag(String?.none)
                }
                options
            } label: { label }
                .pickerStyle(.menu)
                .fixedSize()
        case .segmented:
            Picker(selection: selection) { options } label: { label }
                .pickerStyle(.segmented)
                .fixedSize(horizontal: !choice.isBlock, vertical: true)
        case .radio:
            Picker(selection: selection) { options } label: { label }
                .pickerStyle(.radioGroup)
        }
    }

    /// AppKit draws a pop-up button's and a segment's text at one size,
    /// whatever the text setting. These are drawn by SwiftUI, which follows it.
    @ViewBuilder
    private var largePicker: some View {
        switch choice.style {
        case .menu:
            Menu {
                Picker(selection: selection) { options } label: { label }.pickerStyle(.inline).labelsHidden()
            } label: {
                Text(verbatim: choice.options.first { $0.value == choice.selected }?.label ?? choice.placeholder)
                    .themedFont(.small)
            }
            .appMenuAction(size: theme.genUiControlSize(.regular))
            .accessibilityLabel(label)
        case .segmented where choice.options.reduce(0, { $0 + $1.label.count + 3 }) <= 32:
            AppPillPicker(
                selection: selection,
                items: choice.options.map { AppPillItem(value: $0.value, label: Text(verbatim: $0.label)) },
                label: label)
        default:
            Picker(selection: selection) { options } label: { label }.pickerStyle(.radioGroup)
        }
    }

    private var label: Text { Text(verbatim: choice.label) }

    private var options: some View {
        ForEach(choice.options, id: \.value) { option in
            optionLabel(option).tag(String?.some(option.value))
        }
    }

    private func optionLabel(_ option: GenUiOption) -> Text {
        guard choice.style == .radio, !option.detail.isEmpty else { return Text(verbatim: option.label) }
        return Text(verbatim: option.label) + Text(verbatim: "\n" + option.detail).foregroundColor(theme.secondaryText)
    }
}

struct GenUiCheckboxView: View {
    let label: String
    let binding: String?
    let value: Bool
    let strikes: Bool
    let write: GenUiWrite

    var body: some View {
        Toggle(isOn: Binding(get: { value }, set: { write(binding, .bool($0)) })) {
            Text(verbatim: label)
                .strikethrough(strikes && value)
                .foregroundStyle(strikes && value ? AppThemeColor(role: .secondary) : AppThemeColor(role: .text))
        }
        .toggleStyle(.checkbox)
        .themedFont(.callout)
        .disabled(binding == nil)
    }
}

extension GenUiButtonRole {
    var action: AppActionRole {
        switch self {
        case .primary: return .primary
        case .secondary: return .secondary
        case .quiet: return .quiet
        case .destructive: return .destructive
        }
    }
}
