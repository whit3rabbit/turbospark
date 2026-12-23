import AppKit
import SwiftUI

extension MessageTimestampFormatter {
    /// "Sent 4 minutes ago, 22 December 2026 at 15:30", the one sentence the
    /// badge speaks and the More menu shows.
    static func sentText(for date: Date, locale: Locale) -> Text {
        Text("Sent \(relativeString(for: date, locale: locale)), \(exactString(for: date, locale: locale))",
             bundle: .module)
    }
}

/// Hover actions of a message: icon-only copy, share, read out loud and the
/// editing actions, then the timestamp. Under a reply it is the whole row;
/// beside a bubble it folds to copy, edit and a More menu (`foldsExtras`).
///
/// The optional actions are the message-editing affordances (`AppModel+
/// MessageEditing.swift`): variant navigation, in-place edit, branch, and
/// retry. Each is nil where it does not apply -- the row decides, so this
/// view stays a dumb icon strip.
struct MessageActionBarView: View {
    let text: String
    let messageID: UUID
    let date: Date
    let isVisible: Bool
    /// Keeps copy and edit, and moves the rest and the sent time into a menu.
    /// Beside a bubble there is no room for eight buttons.
    var foldsExtras = false
    /// Steps to a neighbouring version of this message. Rendered with the
    /// position/count when the message has more than one version.
    var variantStep: ((Int) -> Void)? = nil
    var variantPosition: Int = 1
    var variantCount: Int = 1
    /// Opens the in-place editor (the last real user prompt).
    var editAction: (() -> Void)? = nil
    /// Opens the branch editor (an earlier user prompt).
    var branchAction: (() -> Void)? = nil
    /// Regenerates this response (the last prose reply).
    var retryAction: (() -> Void)? = nil
    /// Pins an eligible user message as a standing instruction.
    var standingInstructionAction: (() -> Void)? = nil
    var isStandingInstruction: Bool = false
    /// Appends the message to the composer as a blockquote. Not greyed by
    /// `actionsDisabled`: it only edits the draft, which stays editable
    /// while a turn runs.
    var quoteAction: (() -> Void)? = nil
    /// Greyed while a turn runs; the model-side guards refuse anyway, this
    /// is the affordance half.
    var actionsDisabled: Bool = false
    @Environment(\.locale) private var locale

    var body: some View {
        HStack(spacing: 2) {
            if variantCount > 1, let variantStep {
                MessageVariantSwitcherView(
                    position: variantPosition, count: variantCount, step: variantStep)
            }

            if foldsExtras {
                if hasText { MessageStopSpeechButton(messageID: messageID) }
                moreMenu
            } else if let standingInstructionAction {
                AppIconButton(
                    isStandingInstruction ? "pin.fill" : "pin",
                    label: standingInstructionTitle,
                    action: standingInstructionAction)
                    .buttonStyle(MessageIconActionStyle(isActive: isStandingInstruction))
                    .disabled(actionsDisabled)
                    .accessibilityIdentifier("message-standing-instruction-toggle")
            }

            MessageCopyButton(text: text)

            if hasText && !foldsExtras {
                MessageShareButton(text: text)
                MessageSpeechButton(text: text, messageID: messageID)
            }

            if let quoteAction, !foldsExtras {
                MessageIconActionButton(
                    icon: "text.quote",
                    name: "Quote in reply",
                    hint: "Add this message to your reply as a quote",
                    disabled: false, action: quoteAction)
                    .accessibilityIdentifier("message-quote-in-reply")
            }

            if let editAction {
                MessageIconActionButton(
                    icon: "pencil",
                    name: "Edit message",
                    hint: "Edit this message and regenerate the reply",
                    disabled: actionsDisabled, action: editAction)
            }

            if let branchAction, !foldsExtras {
                MessageIconActionButton(
                    icon: "arrow.triangle.branch",
                    name: "Branch message",
                    hint: "Edit this message in a branched copy of the conversation",
                    disabled: actionsDisabled, action: branchAction)
            }

            if let retryAction {
                MessageIconActionButton(
                    icon: "arrow.clockwise",
                    name: "Retry message",
                    hint: "Generate a new reply to the same prompt",
                    disabled: actionsDisabled, action: retryAction)
            }

            if !foldsExtras {
                MessageTimestampBadge(date: date)
                    .padding(.leading, 4)
            }
        }
        // Keep the row height stable when revealing actions. Otherwise a
        // legacy scrollbar can appear on hover and change the wrapping width.
        .opacity(isVisible ? 1 : 0)
        .allowsHitTesting(isVisible)
        .disabled(!isVisible)
        .accessibilityHidden(!isVisible)
        .tsAnimation(TSMotion.hover, value: isVisible)
    }

    private var hasText: Bool {
        !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private var moreMenu: some View {
        Menu {
            if let standingInstructionAction {
                Button(action: standingInstructionAction) {
                    Label { standingInstructionTitle } icon: {
                        Image(systemName: isStandingInstruction ? "pin.slash" : "pin")
                    }
                }
                .disabled(actionsDisabled)
                .accessibilityIdentifier("message-standing-instruction-toggle")
            }
            if let quoteAction {
                Button(action: quoteAction) {
                    Label { Text("Quote in reply", bundle: .module) } icon: { Image(systemName: "text.quote") }
                }
                .accessibilityIdentifier("message-quote-in-reply")
            }
            if let branchAction {
                Button(action: branchAction) {
                    Label { Text("Branch message", bundle: .module) } icon: {
                        Image(systemName: "arrow.triangle.branch")
                    }
                }
                .disabled(actionsDisabled)
            }
            if hasText {
                ShareLink(item: text) {
                    Label { Text("Share message", bundle: .module) } icon: {
                        Image(systemName: "square.and.arrow.up")
                    }
                }
                Button {
                    AppSpeechSynthesizer.shared.toggleSpeech(text: text, messageID: messageID)
                } label: {
                    Label { Text("Read message out loud", bundle: .module) } icon: {
                        Image(systemName: "speaker.wave.2")
                    }
                }
            }
            Divider()
            MessageTimestampFormatter.sentText(for: date, locale: locale)
        } label: {
            Label { Text("More", bundle: .module) } icon: { Image(systemName: "ellipsis") }
        }
        // `.button`, so the label keeps the look of the icons beside it.
        .menuStyle(.button)
        .buttonStyle(MessageIconActionStyle())
        .menuIndicator(.hidden)
        .fixedSize()
        .help(Text("More", bundle: .module))
    }

    private var standingInstructionTitle: Text {
        Text(LocalizedStringKey(Self.standingInstructionName(isPinned: isStandingInstruction)), bundle: .module)
    }

    /// The pin action's name, which is its VoiceOver label and tooltip: the
    /// action is icon-only, so this is the only place the state is spelled
    /// out. Both values are catalog keys
    /// (`testEnumBackedDisplayStringsAreCatalogKeys`).
    nonisolated static func standingInstructionName(isPinned: Bool) -> String {
        isPinned ? "Unpin instruction" : "Pin instruction"
    }
}

/// An icon-only message action. `name` is the tooltip and the VoiceOver
/// name (through `AppIconButton`, so the two cannot drift); `hint` keeps the
/// longer explanation the old text pill showed as its tooltip.
///
/// `name` and `hint` are catalog keys; the name is its own key rather than
/// "label + message" so each language words it whole.
struct MessageIconActionButton: View {
    let icon: String
    let name: LocalizedStringKey
    let hint: LocalizedStringKey
    let disabled: Bool
    let action: () -> Void

    var body: some View {
        AppIconButton(icon, label: Text(name, bundle: .module), action: action)
            .buttonStyle(MessageIconActionStyle())
            .disabled(disabled)
            .accessibilityHint(Text(hint, bundle: .module))
    }
}

/// The shared look of the message actions: a 24 pt quiet glyph with a hover
/// fill. Icon-only replaced text pills ("Pin instruction", "Copy", "Share",
/// "Read") that made one row of a short message wider than the message.
/// The frame grows with the text size so Extra Large keeps a real target.
struct MessageIconActionStyle: ButtonStyle {
    /// Accent ink for a state that is on: pinned, just copied, speaking.
    var isActive = false

    func makeBody(configuration: Configuration) -> some View {
        MessageIconActionBody(configuration: configuration, isActive: isActive)
    }
}

private struct MessageIconActionBody: View {
    let configuration: ButtonStyleConfiguration
    let isActive: Bool
    @Environment(\.appTheme) private var theme
    @Environment(\.isEnabled) private var isEnabled
    @State private var isHovered = false

    var body: some View {
        let side = 24 * AppMetrics.textScale(theme)
        configuration.label
            .labelStyle(.iconOnly)
            .themedFont(.small, weight: .medium)
            .foregroundStyle(isActive ? AnyShapeStyle(.appAccent) : AnyShapeStyle(.appSecondary))
            .frame(width: side, height: side)
            .background(
                theme.foreground.opacity(isHovered || configuration.isPressed ? 0.07 : 0),
                in: RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous))
            .contentShape(Rectangle())
            .opacity(isEnabled ? 1 : 0.4)
            .onHover { isHovered = $0 }
            .tsAnimation(TSMotion.hover, value: isHovered)
    }
}

/// Share button opening the native macOS share picker.
struct MessageShareButton: View {
    let text: String

    var body: some View {
        ShareLink(item: text) {
            Label {
                Text("Share message", bundle: .module)
            } icon: {
                Image(systemName: "square.and.arrow.up")
            }
        }
        .buttonStyle(MessageIconActionStyle())
        .help(Text("Share message", bundle: .module))
    }
}

/// Speech synthesis button triggering Apple's native AVSpeechSynthesizer.
struct MessageSpeechButton: View {
    let text: String
    let messageID: UUID
    @ObservedObject private var speechManager = AppSpeechSynthesizer.shared

    private var isSpeakingThis: Bool {
        speechManager.isSpeaking && speechManager.speakingMessageID == messageID
    }

    var body: some View {
        AppIconButton(
            isSpeakingThis ? "stop.fill" : "speaker.wave.2",
            label: isSpeakingThis
                ? Text("Stop reading message out loud", bundle: .module)
                : Text("Read message out loud", bundle: .module)
        ) {
            speechManager.toggleSpeech(text: text, messageID: messageID)
        }
        .buttonStyle(MessageIconActionStyle(isActive: isSpeakingThis))
    }
}

/// The way out while a message is being read, for a bar that keeps Read in its
/// menu. Draws nothing otherwise.
struct MessageStopSpeechButton: View {
    let messageID: UUID
    @ObservedObject private var speechManager = AppSpeechSynthesizer.shared

    var body: some View {
        if speechManager.isSpeaking && speechManager.speakingMessageID == messageID {
            AppIconButton("stop.fill", label: Text("Stop reading message out loud", bundle: .module)) {
                speechManager.stop()
            }
            .buttonStyle(MessageIconActionStyle(isActive: true))
        }
    }
}

/// Timestamp badge showing human-readable relative time and exact time on hover.
struct MessageTimestampBadge: View {
    let date: Date
    @State private var isHovered = false
    @Environment(\.locale) private var locale

    var body: some View {
        Text(isHovered ? MessageTimestampFormatter.standardString(for: date, locale: locale) : MessageTimestampFormatter.relativeString(for: date, locale: locale))
            .themedFont(.tiny)
            .foregroundStyle(.appSecondary)
            .lineLimit(1)
            .onHover { hovering in
                TSMotion.animate(TSMotion.hover) {
                    isHovered = hovering
                }
            }
            .help(MessageTimestampFormatter.exactString(for: date, locale: locale))
            .accessibilityLabel(MessageTimestampFormatter.sentText(for: date, locale: locale))
    }
}

/// Small copy button displayed beneath message results.
struct MessageCopyButton: View {
    let text: String
    @State private var isCopied = false

    var body: some View {
        AppIconButton(
            isCopied ? "checkmark" : "doc.on.doc",
            label: isCopied ? Text("Copied", bundle: .module) : Text("Copy message", bundle: .module)
        ) {
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(text, forType: .string)
            TSMotion.animate(TSMotion.select) {
                isCopied = true
            }
        }
        .contentTransition(.symbolEffect(.replace))
        .buttonStyle(MessageIconActionStyle(isActive: isCopied))
        .accessibilityHint(Text("Copies this message to the clipboard", bundle: .module))
        .task(id: isCopied) {
            guard isCopied else { return }
            try? await Task.sleep(for: .seconds(1.5))
            guard !Task.isCancelled else { return }
            TSMotion.animate(TSMotion.press) {
                isCopied = false
            }
        }
    }
}
