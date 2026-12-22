import AppKit
import MarkdownUI
import SwiftUI

/// Renders markdown-formatted chat message content using MarkdownUI.
public struct ChatMessageMarkdownView: View {
    public let text: String
    /// Called when an ```html fence's Preview button is clicked. Nil (the
    /// default) hides the button, which is what every non-transcript usage
    /// wants: only the chat rows can open the panel.
    public var onPreviewHTML: ((String) -> Void)?
    @Environment(\.appTheme) private var theme

    public init(_ text: String, onPreviewHTML: ((String) -> Void)? = nil) {
        self.text = text
        self.onPreviewHTML = onPreviewHTML
    }

    public var body: some View {
        Markdown(text)
            .markdownTheme(.turboSpark(ui: theme.uiFontDescriptor, code: theme.codeFontDescriptor, palette: theme, onPreviewHTML: onPreviewHTML))
            .id("\(theme.uiFontDescriptor.family)-\(theme.uiFontDescriptor.size)-\(theme.uiFontDescriptor.weight)-\(theme.codeFontDescriptor.family)-\(theme.codeFontDescriptor.size)-\(theme.codeFontDescriptor.weight)")
            .foregroundStyle(theme.foreground)
            .textSelection(.enabled)
    }
}

extension Theme {
    /// Custom MarkdownUI theme tailored for TurboSpark chat transcripts.
    ///
    /// A FUNCTION rather than the `static let` this was, because a constant
    /// cannot read live settings: the transcript is the surface the font and
    /// foreground preferences most obviously describe, and it was the one
    /// place guaranteed not to follow them.
    ///
    /// The base theme carries no text style of its own, so it fell back to the
    /// ambient SwiftUI `.body` font (~13pt on macOS) regardless of the
    /// `dynamicTypeSize` scale set elsewhere in the app -- that scale moves the
    /// baseline by about a point, too small a shift to read as "bigger". The
    /// size now comes from the user's UI font setting. Everything under it
    /// (`.code`'s `.em(0.88)`, etc.) stays relative, so it scales along with
    /// the base rather than needing its own bump.
    public static func turboSpark(
        ui: AppFontDescriptor,
        code: AppFontDescriptor,
        palette: ResolvedAppTheme? = nil,
        onPreviewHTML: ((String) -> Void)? = nil
    ) -> Theme {
        let palette = palette ?? .fallback
        // Code a step under the prose, but not under the smallest legible size.
        let codeSize = FontSize(.em(max(0.88, min(1, AppFontCatalog.minimumTextSize / ui.size))))
        return Theme()
        .text {
            FontFamily(ui.markdownFamily)
            FontSize(ui.size)
            FontWeight(ui.weight)
        }
        .code {
            FontFamily(code.markdownFamily)
            codeSize
            BackgroundColor(palette.foreground.opacity(0.06))
        }
        .link {
            ForegroundColor(palette.accentText)
            UnderlineStyle(.single)
        }
        // MarkdownUI puts the larger of the two neighbouring margins between
        // blocks. One text line around prose and more around a code block or
        // table, in ems so the gaps grow with the text.
        .paragraph { configuration in
            configuration.label
                .relativeLineSpacing(.em(0.25))
                .markdownMargin(top: .zero, bottom: .em(1))
        }
        .listItem { configuration in
            configuration.label
                .markdownMargin(top: .em(0.45))
        }
        .heading1 { configuration in
            configuration.label
                .relativeLineSpacing(.em(0.2))
                .markdownMargin(top: .em(1.1), bottom: .em(0.55))
                .markdownTextStyle {
                    FontFamily(ui.markdownFamily)
                    FontSize(.em(1.5))
                    FontWeight(.bold)
                }
        }
        .heading2 { configuration in
            configuration.label
                .relativeLineSpacing(.em(0.2))
                .markdownMargin(top: .em(1.2), bottom: .em(0.55))
                .markdownTextStyle {
                    FontFamily(ui.markdownFamily)
                    FontSize(.em(1.3))
                    FontWeight(.bold)
                }
        }
        .heading3 { configuration in
            configuration.label
                .relativeLineSpacing(.em(0.2))
                .markdownMargin(top: .em(1.3), bottom: .em(0.5))
                .markdownTextStyle {
                    FontFamily(ui.markdownFamily)
                    FontSize(.em(1.15))
                    FontWeight(.semibold)
                }
        }
        .heading4 { configuration in
            configuration.label
                .relativeLineSpacing(.em(0.2))
                .markdownMargin(top: .em(1.3), bottom: .em(0.5))
                .markdownTextStyle {
                    FontFamily(ui.markdownFamily)
                    FontSize(.em(1.05))
                    FontWeight(.semibold)
                }
        }
        .codeBlock { configuration in
            // MarkdownUI's "language" is the whole fence info string; split
            // off a file title and marked lines when they parse cleanly.
            let info = CodeFenceInfo.parse(configuration.language)
            CodeBlockContainer(
                language: info.language,
                code: configuration.content,
                title: info.title,
                markedLines: info.markedLines,
                onPreviewHTML: onPreviewHTML
            ) {
                configuration.label
                    .relativeLineSpacing(.em(0.225))
                    .markdownTextStyle {
                        FontFamily(code.markdownFamily)
                        codeSize
                        FontWeight(code.weight)
                    }
            }
        }
        .blockquote { configuration in
            HStack(spacing: 0) {
                RoundedRectangle(cornerRadius: 2)
                    .fill(palette.accent.opacity(0.7))
                    .relativeFrame(width: .em(0.25))
                configuration.label
                    .markdownTextStyle {
                        ForegroundColor(palette.secondaryText)
                    }
                    .relativePadding(.horizontal, length: .em(0.8))
            }
            .fixedSize(horizontal: false, vertical: true)
            .markdownMargin(top: .em(1), bottom: .em(1))
        }
        .thematicBreak {
            Divider().markdownMargin(top: .em(1.6), bottom: .em(1.6))
        }
        .table { configuration in
            configuration.label
                .fixedSize(horizontal: false, vertical: true)
                .markdownTableBorderStyle(.init(color: palette.border))
                .markdownTableBackgroundStyle(
                    .alternatingRows(Color.clear, palette.surface)
                )
                .markdownMargin(top: .em(1.4), bottom: .em(1.4))
        }
        .tableCell { configuration in
            configuration.label
                .markdownTextStyle {
                    if configuration.row == 0 {
                        FontWeight(.semibold)
                    }
                    BackgroundColor(nil)
                }
                .fixedSize(horizontal: false, vertical: true)
                .padding(.vertical, 9)
                .padding(.horizontal, 12)
                .relativeLineSpacing(.em(0.2))
        }
    }
}

extension AppFontDescriptor {
    /// This descriptor as MarkdownUI's own family type.
    ///
    /// MarkdownUI cannot take a built `Font`, which is why `AppFontDescriptor`
    /// keeps the parts. `FontFamilyVariant(.monospaced)` is deliberately NOT
    /// used for code any more: it asks for a fixed-width face of whatever
    /// family is current, which silently ignores the user's code-font choice.
    var markdownFamily: FontProperties.Family {
        if let name = customFamilyName {
            return .custom(name)
        }
        return .system(fixedSystemDesign ?? (isCode ? .monospaced : .default))
    }
}

/// Container view for fenced code blocks featuring a language tag, copy and
/// (for html) a sandboxed-preview action.
struct CodeBlockContainer<Content: View>: View {
    let language: String?
    let code: String
    /// A file name from the fence info string (`title="Foo.swift"`).
    var title: String?
    /// One-based lines the fence asked to highlight (`{3,5-7}`).
    var markedLines: IndexSet?
    var onPreviewHTML: ((String) -> Void)?
    @ViewBuilder let content: () -> Content
    @Environment(\.appTheme) private var theme
    /// Set by the transcript only, so a fence elsewhere stays code.
    @Environment(\.genUiComposeDraft) private var genUiComposeDraft

    @State private var isCopied = false
    /// A natively drawn chart or card can flip back to its source.
    @State private var showsChartSource = false

    /// A `ui` fence, or an older `openui-lang` one, draws as a native card
    /// when it renders something drawable. Only committed replies get a draft
    /// handler, so a `ui` program is complete here and renders as final,
    /// which is what finds a problem in its last statement.
    private var genUiCardLibrary: GenUiLibrary? {
        guard genUiComposeDraft != nil, let library = GenUiLibrary(fence: language),
            GenUiCardSource.card(code, library: library, isFinal: library == .cards) != nil
        else { return nil }
        return library
    }

    /// A chart fence in the simple subset draws natively and offline; nil
    /// (anything richer, or a body still streaming) keeps the code view and
    /// the web Preview.
    private var nativeChart: ChatChartSpec? {
        ChatChartSpec.parse(language: language, code: code)
    }

    /// Which language tags the Preview button offers. Only a complete HTML
    /// document is worth a panel; a fragment renders, which is acceptable,
    /// but an svg fence is deliberately NOT here: it is inline artwork in
    /// the prose, not a page.
    private var isPreviewableHTML: Bool {
        guard onPreviewHTML != nil else { return false }
        let tag = language?.lowercased()
        return tag == "html" || tag == "htm"
    }

    /// The qwen-code MarkdownChartRenderer parity: an `echarts` (or
    /// `chartjs`) fence previews as a live chart. The fence body is a JSON
    /// option object, so the preview wraps it in a page that loads the
    /// library from CDN and hands it the option verbatim. Nil for anything
    /// that is not a chart fence.
    private var chartPreviewHTML: String? {
        guard onPreviewHTML != nil else { return nil }
        return Self.chartHTML(language: language, code: code)
    }

    /// The fence body is model-authored, so it is validated as JSON and
    /// embedded as DATA (an application/json script block read through
    /// JSON.parse) rather than interpolated into executable script. A body
    /// that is not JSON (including a script-injection attempt) yields nil and
    /// no preview. `<` is escaped so a literal closing script tag in a label
    /// cannot end the data block.
    static func chartHTML(language: String?, code: String) -> String? {
        let kind = language?.lowercased()
        guard ["echarts", "echarts-fulldata", "chartjs", "chart.js", "chart"].contains(kind ?? ""),
              let data = code.data(using: .utf8),
              (try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed])) != nil
        else { return nil }
        let option = code
            .replacingOccurrences(of: "<", with: "\\u003c")
            .replacingOccurrences(of: "\u{2028}", with: "\\u2028")
            .replacingOccurrences(of: "\u{2029}", with: "\\u2029")
        let optionBlock = "<script type=\"application/json\" id=\"opt\">\(option)</script>"
        switch kind {
        case "echarts", "echarts-fulldata":
            // The panel grants network per page, so the CDN fetch asks once;
            // until then the page shows its own loading notice instead of a
            // silent blank frame.
            return """
            <!doctype html><html><head><meta charset="utf-8">
            <style>html,body{margin:0;height:100%;background:#fff}
            #c{width:100%;height:100%}#n{font:13px -apple-system;padding:16px;color:#666}</style></head>
            <body><div id="n">Loading ECharts from cdn.jsdelivr.net (grant network access to render)...</div>
            <div id="c"></div>
            \(optionBlock)
            <script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"></script>
            <script>
            var el=document.getElementById('n');
            try{
              if(typeof echarts==='undefined'){el.textContent='ECharts failed to load. Grant network access and retry.';}
              else{el.remove();echarts.init(document.getElementById('c')).setOption(JSON.parse(document.getElementById('opt').textContent));}
            }catch(e){el.textContent='Chart error: '+e.message;}
            </script></body></html>
            """
        case "chartjs", "chart.js", "chart":
            return """
            <!doctype html><html><head><meta charset="utf-8">
            <style>html,body{margin:0;height:100%;background:#fff}
            #c{width:100%;height:100%;position:relative}#n{font:13px -apple-system;padding:16px;color:#666}</style></head>
            <body><div id="n">Loading Chart.js from cdn.jsdelivr.net (grant network access to render)...</div>
            <div id="c"><canvas id="cv"></canvas></div>
            \(optionBlock)
            <script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
            <script>
            var el=document.getElementById('n');
            try{
              if(typeof Chart==='undefined'){el.textContent='Chart.js failed to load. Grant network access and retry.';}
              else{el.remove();new Chart(document.getElementById('cv'),JSON.parse(document.getElementById('opt').textContent));}
            }catch(e){el.textContent='Chart error: '+e.message;}
            </script></body></html>
            """
        default:
            return nil
        }
    }

    var body: some View {
        let spec = nativeChart
        let cardLibrary = genUiCardLibrary
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                if let language, !language.isEmpty {
                    Text(language.lowercased())
                        .themedCode(.tiny, weight: .semibold)
                        .foregroundStyle(theme.secondaryText)
                } else {
                    Text("code", bundle: .module)
                        .themedCode(.tiny, weight: .semibold)
                        .foregroundStyle(theme.secondaryText)
                }
                if let title {
                    // Model-authored path, so verbatim; middle truncation
                    // keeps both the folder hint and the file name.
                    Text(verbatim: title)
                        .themedCode(.tiny)
                        .foregroundStyle(theme.foreground)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .help(Text(verbatim: title))
                }
                Spacer()
                if isPreviewableHTML {
                    Button {
                        onPreviewHTML?(code)
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "eye")
                                .accessibilityHidden(true)
                            Text("Preview", bundle: .module)
                        }
                        .themedFont(.tiny, weight: .medium)
                        .foregroundStyle(theme.secondaryText)
                    }
                    .buttonStyle(.plain)
                    .help(Text("Open this HTML in the sandboxed preview panel", bundle: .module))
                    .accessibilityLabel(Text("Preview \(language ?? "html") block", bundle: .module))
                    .accessibilityHint(Text("Opens the block in the sandboxed preview panel", bundle: .module))
                } else if let chart = chartPreviewHTML {
                    Button {
                        onPreviewHTML?(chart)
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "chart.xyaxis.line")
                                .accessibilityHidden(true)
                            Text("Preview", bundle: .module)
                        }
                        .themedFont(.tiny, weight: .medium)
                        .foregroundStyle(theme.secondaryText)
                    }
                    .buttonStyle(.plain)
                    .help(Text("Render this chart in the preview panel", bundle: .module))
                    .accessibilityLabel(Text("Preview \(language ?? "chart") block", bundle: .module))
                    .accessibilityHint(Text("Renders the block as a chart in the preview panel", bundle: .module))
                }
                if spec != nil {
                    Button {
                        showsChartSource.toggle()
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: showsChartSource ? "chart.bar" : "curlybraces")
                                .accessibilityHidden(true)
                            showsChartSource ? Text("Chart", bundle: .module) : Text("Code", bundle: .module)
                        }
                        .themedFont(.tiny, weight: .medium)
                        .foregroundStyle(theme.secondaryText)
                    }
                    .buttonStyle(.plain)
                    .help(Text("Switch between the chart and its source", bundle: .module))
                } else if cardLibrary != nil {
                    Button {
                        showsChartSource.toggle()
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: showsChartSource ? "rectangle.on.rectangle" : "curlybraces")
                                .accessibilityHidden(true)
                            showsChartSource ? Text("Card", bundle: .module) : Text("Code", bundle: .module)
                        }
                        .themedFont(.tiny, weight: .medium)
                        .foregroundStyle(theme.secondaryText)
                    }
                    .buttonStyle(.plain)
                    .help(Text("Switch between the card and its source", bundle: .module))
                }
                Button {
                    copyCode()
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: isCopied ? "checkmark" : "doc.on.doc")
                            .contentTransition(.symbolEffect(.replace))
                            .accessibilityHidden(true)
                        isCopied ? Text("Copied", bundle: .module) : Text("Copy", bundle: .module)
                    }
                    .themedFont(.tiny, weight: .medium)
                    .foregroundStyle(isCopied ? theme.accentText : theme.secondaryText)
                }
                .buttonStyle(.plain)
                .help(Text("Copy code block to clipboard", bundle: .module))
                .accessibilityLabel(isCopied ? "Copied \(language ?? "code")" : "Copy \(language ?? "code") block")
                .accessibilityHint(Text("Copies the code block to the clipboard", bundle: .module))
            }
            .padding(.horizontal, 16)
            .frame(minHeight: (36 * AppMetrics.textScale(theme)).rounded())
            .background(theme.surface)

            Divider()

            if let spec, !showsChartSource {
                ChatChartView(spec: spec)
                    .padding(16)
            } else if let cardLibrary, !showsChartSource, let compose = genUiComposeDraft {
                GenUiCardView(source: code, library: cardLibrary, isFinal: cardLibrary == .cards, framed: false) { compose($0) }
                    .padding(16)
            } else {
                codeBody
            }
        }
        .background(theme.elevatedSurface)
        .clipShape(RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous)
                .stroke(theme.border, lineWidth: 1)
        )
        .markdownMargin(top: .em(1.4), bottom: .em(1.4))
    }

    private var codeBody: some View {
        ScrollView(.horizontal, showsIndicators: true) {
            // Highlighted when the language is one the native scanner
            // knows and the block is small enough; the MarkdownUI
            // rendering otherwise (which is also the streaming path for
            // big fences, keeping per-token re-renders cheap).
            if let markedLines, !markedLines.isEmpty {
                markedCode(
                    CodeSyntaxHighlighter.highlight(code, language: language) ?? AttributedString(code),
                    marks: markedLines)
            } else if let highlighted = CodeSyntaxHighlighter.highlight(code, language: language) {
                Text(highlighted)
                    .font(theme.code(.base))
                    // MarkdownUI's code block uses .em(0.225); at the
                    // base code size that is about three points.
                    .lineSpacing(4)
                    .textSelection(.enabled)
            } else {
                content()
            }
        }
        .padding(EdgeInsets(top: 12, leading: 16, bottom: 16, trailing: 16))
    }

    /// One Text per line so a marked line can carry its own band. Only
    /// used when the fence asks for marks: per-line Texts lose selection
    /// across lines, which the plain path keeps. The leading bar marks the
    /// line by shape as well as tint, and VoiceOver hears it as a value.
    private func markedCode(_ text: AttributedString, marks: IndexSet) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            ForEach(Array(CodeFenceInfo.lines(of: text).enumerated()), id: \.offset) { index, line in
                let isMarked = marks.contains(index + 1)
                HStack(spacing: 6) {
                    Rectangle()
                        .fill(isMarked ? theme.accent : Color.clear)
                        .frame(width: 2)
                        .accessibilityHidden(true)
                    // An empty Text has no height; a space keeps blank lines.
                    Text(line.characters.isEmpty ? AttributedString(" ") : line)
                        .font(theme.code(.base))
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(isMarked ? theme.accentTint : Color.clear)
                .accessibilityElement(children: .combine)
                .accessibilityValue(isMarked ? Text("Highlighted line", bundle: .module) : Text(verbatim: ""))
            }
        }
        // Equal-width rows inside the horizontal scroll, so every band
        // spans the widest line rather than its own text.
        .fixedSize(horizontal: true, vertical: false)
        .textSelection(.enabled)
    }

    private func copyCode() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(code, forType: .string)
        _ = AccessibilityNotification.Announcement.post(
            .init("Copied \(language ?? "code") block to clipboard")
        )
        TSMotion.animate(TSMotion.select) {
            isCopied = true
        }
        Task {
            try? await Task.sleep(for: .seconds(1.5))
            TSMotion.animate(TSMotion.press) {
                isCopied = false
            }
        }
    }
}
