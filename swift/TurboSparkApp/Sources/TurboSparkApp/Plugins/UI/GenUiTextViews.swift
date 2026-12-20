import MarkdownUI
import SwiftUI

// The text and surface components of a `ui` card. Colours are the app's own
// roles, so a card follows the theme and high contrast like the rest.

extension GenUiTone {
    /// The role for text in this tone. `info` uses the darkened accent, which
    /// clears 4.5:1 in light mode.
    var text: AppThemeColor {
        switch self {
        case .ink: return .appText
        case .muted: return .appSecondary
        case .info: return .appAccentText
        case .success: return .appSuccess
        case .warning: return .appWarning
        case .danger: return .appDanger
        default: return .appCategoryText(slot)
        }
    }

    var fill: AppThemeColor {
        switch self {
        case .ink, .muted: return .appSurface
        case .info: return .appAccentTint
        case .success: return .appSuccessTint
        case .warning: return .appWarningTint
        case .danger: return .appDangerTint
        default: return .appCategory(slot).opacity(ResolvedAppTheme.statusTintOpacity)
        }
    }

    /// The place in `AppCategoricalPalette` of a tone that names a category.
    private var slot: Int {
        switch self {
        case .purple: return AppCategoricalPalette.purple
        case .pink: return AppCategoricalPalette.pink
        case .chart2: return 1
        case .chart3: return 2
        case .chart4: return 3
        case .chart5: return 4
        case .chart6: return 5
        default: return 0
        }
    }
}

extension GenUiTitleSize {
    var step: AppFontStep {
        switch self {
        case .sm: return .callout
        case .md: return .base
        case .lg: return .title3
        case .xl: return .title2
        case .xxl: return .title
        case .xxxl: return .hero
        }
    }
}

extension GenUiTextSize {
    var step: AppFontStep {
        switch self {
        case .xs: return .tiny
        case .sm: return .small
        case .md: return .callout
        case .lg: return .base
        }
    }
}

/// A string with `**bold**`, `*italic*` and `` `code` ``. Each styled run
/// gets its own font: the weight of `themedFont` would flatten the bold, and
/// the app's code font is a setting that SwiftUI knows nothing about.
struct GenUiInlineText: View {
    let text: String
    var step: AppFontStep
    var weight: Font.Weight = .regular
    var italic = false
    @Environment(\.appTheme) private var theme

    var body: some View {
        Text(Self.styled(text, step: step, weight: weight, italic: italic, theme: theme)).themedFont(step, weight: weight)
    }

    static func styled(
        _ text: String, step: AppFontStep, weight: Font.Weight, italic: Bool, theme: ResolvedAppTheme
    ) -> AttributedString {
        styled(GenUiCardsTree.inline(text), step: step, weight: weight, italic: italic, theme: theme)
    }

    static func styled(
        _ text: AttributedString, step: AppFontStep, weight: Font.Weight, italic: Bool, theme: ResolvedAppTheme
    ) -> AttributedString {
        var out = text
        for run in out.runs {
            let intent = run.inlinePresentationIntent ?? []
            let bold = intent.contains(.stronglyEmphasized)
            var font = intent.contains(.code)
                ? theme.code(step, weight: bold ? .bold : nil) : theme.ui(step, weight: bold ? .bold : weight)
            if italic || intent.contains(.emphasized) { font = font.italic() }
            out[run.range].font = font
        }
        return out
    }
}

struct GenUiProseView: View {
    let text: String
    let style: GenUiProse

    var body: some View {
        GenUiPhraseView(parts: [.words(text, nil)], style: style)
    }
}

/// Words in one or more styles, and badges, as a single paragraph: it wraps,
/// is selected and is read aloud as one sentence.
struct GenUiPhraseView: View {
    let parts: [GenUiPart]
    let style: GenUiProse
    @Environment(\.appTheme) private var theme
    @Environment(\.self) private var environment

    var body: some View {
        lines(Text(joined)
            .themedFont(style.size.step, weight: style.weight.font)
            .foregroundStyle(style.tone.text))
            .fixedSize(horizontal: false, vertical: true)
    }

    @ViewBuilder
    private func lines(_ text: some View) -> some View {
        if let most = style.maxLines {
            // The words cut here can still be read.
            text.lineLimit(most).help(Text(verbatim: String(joined.characters)))
        } else {
            text
        }
    }

    private var joined: AttributedString {
        parts.reduce(into: AttributedString()) { out, part in
            switch part {
            case .words(let words, let own): out += styled(words, own)
            case .badge(let label, let tone): out += badge(label, tone)
            }
        }
    }

    private func styled(_ words: String, _ own: GenUiProse?) -> AttributedString {
        let look = own ?? style
        var out = GenUiInlineText.styled(
            words, step: look.size.step, weight: look.weight.font, italic: look.italic, theme: theme)
        if look.isTabular {
            for run in out.runs { out[run.range].font = out[run.range].font?.monospacedDigit() }
        }
        if look.strikes { out.strikethroughStyle = .single }
        if let own { out.foregroundColor = own.tone.text.resolve(in: environment) }
        return out
    }

    /// A pill cannot sit inside a wrapping paragraph, so a tinted run does.
    /// The no-break spaces are its padding and keep it on one line.
    private func badge(_ label: String, _ tone: GenUiTone) -> AttributedString {
        let words = label.replacingOccurrences(of: " ", with: "\u{A0}")
        var out = AttributedString("\u{A0}" + words + "\u{A0}")
        out.font = theme.ui(style.size.step, weight: .medium)
        out.foregroundColor = tone.text.resolve(in: environment)
        out.backgroundColor = tone.badgeFill.resolve(in: environment)
        return out
    }
}

extension GenUiWeight {
    var font: Font.Weight {
        switch self {
        case .normal: return .regular
        case .medium: return .medium
        case .semibold: return .semibold
        }
    }
}

extension GenUiTone {
    /// The card surface itself would make a neutral badge disappear, so it
    /// is a light wash of the text color. No outline: that reads as a button.
    var badgeFill: AppThemeColor { self == .ink || self == .muted ? .appText.opacity(0.08) : fill }
}

struct GenUiBadgeView: View {
    let label: String
    let tone: GenUiTone

    var body: some View {
        Text(verbatim: label)
            .themedFont(.tiny, weight: .medium)
            .foregroundStyle(tone.text)
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(tone.badgeFill, in: Capsule())
            .fixedSize()
    }
}

struct GenUiQuoteView: View {
    let text: String
    let cite: String

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            GenUiInlineText(text: text, step: .callout).foregroundStyle(.appText)
            if !cite.isEmpty {
                Text(verbatim: cite).themedFont(.small).foregroundStyle(.appSecondary)
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .padding(.vertical, 10)
        .padding(.leading, 15)
        .padding(.trailing, 12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.appSurface)
        .overlay(alignment: .leading) {
            Rectangle().fill(.appText).frame(width: 3).accessibilityHidden(true)
        }
        .clipShape(RoundedRectangle(cornerRadius: 4, style: .continuous))
        .accessibilityElement(children: .combine)
    }
}

/// A reply's own Markdown view with everything that leaves the app removed:
/// no image loads, no link opens, and a fence inside stays code rather than
/// becoming a card within the card.
struct GenUiMarkdownView: View {
    let text: String

    var body: some View {
        ChatMessageMarkdownView(text)
            .markdownImageProvider(GenUiNoImages())
            .markdownInlineImageProvider(GenUiNoImages())
            .environment(\.openURL, OpenURLAction { _ in .discarded })
            .environment(\.genUiComposeDraft, nil)
            .fixedSize(horizontal: false, vertical: true)
    }
}

/// MarkdownUI's default providers fetch the model's URL.
struct GenUiNoImages: ImageProvider, InlineImageProvider {
    struct Blocked: Error {}

    func makeImage(url: URL?) -> some View { EmptyView() }

    func image(with url: URL, label: String) async throws -> Image { throw Blocked() }
}

/// A Code component: the transcript's code block, copy button included.
struct GenUiCodeView: View {
    let code: String
    let language: String

    var body: some View {
        CodeBlockContainer(language: language.isEmpty ? nil : language, code: code) {
            Text(verbatim: code).themedCode(.callout).textSelection(.enabled)
        }
        .environment(\.genUiComposeDraft, nil)
    }
}

/// The surface of a Card or Box. It fills the cell a Row or Grid gives it, so
/// panels side by side end at one line.
struct GenUiPanelSurface: ViewModifier {
    let panel: GenUiPanel
    /// Lengths are for the default text, so they grow with it.
    var textScale: CGFloat = 1

    func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: radius, style: .continuous)
        content
            .padding(panel.padding)
            .frame(
                idealWidth: panel.width.map { $0 * textScale },
                maxWidth: panel.width.map { $0 * textScale } ?? .infinity,
                minHeight: panel.height.map { $0 * textScale }, maxHeight: .infinity, alignment: .topLeading)
            .background(fill, in: shape)
            .overlay(shape.stroke(.appBorder, lineWidth: panel.hasBorder ? 1 : 0))
    }

    private var fill: AppThemeColor {
        if let tone = panel.background { return tone.fill }
        return panel.isSoft ? .appSurface : .appSurface.opacity(0)
    }

    private var radius: CGFloat {
        switch panel.radius {
        case .sm: return 4
        case .md: return AppMetrics.controlRadius
        case .lg: return AppMetrics.cardRadius
        case .xl: return 14
        case .full: return 20
        case .points(let points): return points
        }
    }
}
