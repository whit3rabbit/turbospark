import SwiftUI

/// Transcript and composer share one measure so cards never drift from the text.
enum ConversationLayout {
    static let readingWidth: CGFloat = 760
    static let horizontalInset: CGFloat = 24
    /// Gaps in the transcript. Distance groups a conversation, so no divider
    /// has to: the parts of a reply sit closer than a message and its reply,
    /// and those sit closer than two turns.
    static let partSpacing: CGFloat = 12
    static let replySpacing: CGFloat = 16
    static let turnSpacing: CGFloat = 24

    /// Whether a message was sent just now, so its row may animate in. A row
    /// from an older conversation never does.
    static func isFresh(_ message: AppChatMessage?, now: Date = Date()) -> Bool {
        guard let message, message.role == .user else { return false }
        return abs(now.timeIntervalSince(message.createdAt)) < 1
    }

    static let activityHeight: CGFloat = 36
    static let activityIconWidth: CGFloat = 20
    static var cardRadius: CGFloat { AppMetrics.cardRadius }
}

private struct ConversationColumnModifier: ViewModifier {
    @Environment(\.appTheme) private var theme

    func body(content: Content) -> some View {
        content
            .frame(maxWidth: (ConversationLayout.readingWidth * AppMetrics.textScale(theme)).rounded())
            .padding(.horizontal, ConversationLayout.horizontalInset)
            .frame(maxWidth: .infinity)
    }
}

extension View {
    func conversationColumn() -> some View {
        modifier(ConversationColumnModifier())
    }
}

struct ConversationDivider: View {
    var body: some View {
        Rectangle().fill(.appBorder).frame(height: 1)
            .accessibilityHidden(true)
    }
}
