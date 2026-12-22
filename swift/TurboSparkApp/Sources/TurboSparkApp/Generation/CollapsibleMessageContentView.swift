import SwiftUI

/// Container view that clamps long text/markdown to a maximum height with a smooth bottom fade
/// and a "Show more" / "Show less" toggle, matching Claude-style message containment.
public struct CollapsibleMessageContentView: View {
    @Environment(\.appTheme) private var theme
    public let text: String
    public var isUser: Bool = false
    public var maxHeight: CGFloat = 220
    /// Forwarded to the markdown renderer's ```html fences. Nil hides the
    /// Preview buttons, which is right everywhere except the transcript.
    public var onPreviewHTML: ((String) -> Void)?

    @State private var isExpanded: Bool = false
    @State private var contentHeight: CGFloat = 0

    public init(
        text: String,
        isUser: Bool = false,
        maxHeight: CGFloat = 220,
        onPreviewHTML: ((String) -> Void)? = nil
    ) {
        self.text = text
        self.isUser = isUser
        self.maxHeight = maxHeight
        self.onPreviewHTML = onPreviewHTML
    }

    private var isClamped: Bool {
        contentHeight > maxHeight + 10
    }

    /// The string-level gate (see `MessageContentPreview`): when collapsed
    /// and the text is long enough, only a head+tail window is handed to
    /// the renderers below. This is what bounds the layout cost -- the
    /// frame clamp alone hides overflow AFTER the full string has been laid
    /// out, and transcript rows re-evaluate on every streamed token. User
    /// messages preview head+tail (the end of a paste is worth seeing);
    /// assistant messages preview head-only, matching what the frame clamp
    /// already showed. Expanding falls back to the full text, so content,
    /// copy, speak, and edit keep receiving `text` untouched.
    private var gatedPreview: MessageContentPreview.Preview? {
        guard !isExpanded else { return nil }
        return MessageContentPreview.make(text, includesTail: isUser)
    }

    public var body: some View {
        VStack(alignment: isUser ? .trailing : .leading, spacing: 6) {
            ZStack(alignment: .topLeading) {
                contentBody
                    .fixedSize(horizontal: false, vertical: true)
                    .background(
                        GeometryReader { geo in
                            Color.clear.preference(
                                key: ContentHeightPreferenceKey.self,
                                value: geo.size.height
                            )
                        }
                    )
                    .frame(maxHeight: isClamped && !isExpanded ? maxHeight : nil, alignment: .topLeading)
                    .clipped()
                    .mask(
                        VStack(spacing: 0) {
                            if isClamped && !isExpanded {
                                Rectangle()
                                    .fill(Color.black)
                                    .frame(maxHeight: max(0, maxHeight - 48))
                                LinearGradient(
                                    colors: [Color.black, Color.black.opacity(0)],
                                    startPoint: .top,
                                    endPoint: .bottom
                                )
                                .frame(height: 48)
                            } else {
                                Rectangle().fill(Color.black)
                            }
                        }
                    )
            }
            .onPreferenceChange(ContentHeightPreferenceKey.self) { measured in
                if measured > 0 {
                    contentHeight = measured
                }
            }

            if isClamped || gatedPreview != nil {
                Button {
                    TSMotion.animate(TSMotion.pane) {
                        isExpanded.toggle()
                    }
                } label: {
                    HStack(spacing: 4) {
                        if let gated = gatedPreview {
                            Text("View all (+\(gated.hiddenCharacterCount) characters)", bundle: .module)
                        } else if isExpanded { Text("Show less", bundle: .module) }
                        else { Text("View all", bundle: .module) }
                        Image(systemName: isExpanded ? "chevron.up" : "chevron.down")
                            .themedFont(.micro, weight: .bold)
                    }
                    .themedFont(.small, weight: .medium)
                    // The accent ink is held to 4.5:1 on surfaces, and the
                    // bubble's tint can take it just under that.
                    .foregroundStyle(isUser ? .appText : .appAccentText)
                    .frame(minHeight: 28)
                    .padding(.top, 4)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(isExpanded ? Text("Collapse message", bundle: .module) : Text("Expand full message", bundle: .module))
                .accessibilityLabel(isExpanded ? Text("Show less of message", bundle: .module) : Text("Show more of message", bundle: .module))
            }
        }
        .frame(maxWidth: isUser ? nil : .infinity, alignment: isUser ? .trailing : .leading)
        .onChange(of: text) { _, _ in isExpanded = false }
    }

    @ViewBuilder
    private var contentBody: some View {
        if isUser {
            Text(gatedPreview?.visible ?? text)
                .font(theme.uiFont)
                .textSelection(.enabled)
        } else {
            // Interactive tables (qwen-code parity): a message carrying a
            // pipe table renders that segment as a sortable, copyable grid;
            // everything else is the ordinary markdown renderer.
            MarkdownContentWithTablesView(
                text: gatedPreview?.visible ?? text, onPreviewHTML: onPreviewHTML)
        }
    }
}

private struct ContentHeightPreferenceKey: PreferenceKey {
    static var defaultValue: CGFloat = 0
    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = max(value, nextValue())
    }
}
