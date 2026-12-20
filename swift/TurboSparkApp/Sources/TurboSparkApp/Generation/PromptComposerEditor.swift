import AppKit
import SwiftUI

/// The prompt text field itself, kept separate from the composer's footer
/// controls so the two can be reasoned about (and restyled) independently.
///
/// The editor grows with its text between a one-line floor and a scroll
/// ceiling.
///
/// `TextEditor` is greedy vertically and has no intrinsic height, so a
/// plain `maxHeight` frame makes an empty composer as tall as a full one.
/// So the height is MEASURED: a hidden `Text` with the same font and
/// insets, sized with `fixedSize(vertical:)` at the editor's own width,
/// reports its ideal height through a preference and the editor gets that
/// height clamped into range.
struct PromptComposerEditor: View {
    @ObservedObject var model: AppModel
    var promptFocused: FocusState<Bool>.Binding
    /// The shared `/` and `@` autocomplete state. While its popup is
    /// visible, the arrow keys, Tab, Return and Escape are the popup's
    /// before they are the editor's.
    var autocomplete: ComposerAutocompleteController? = nil
    @Environment(\.appTheme) private var theme

    @ScaledMetric private var editorMinHeight: CGFloat = 34
    @ScaledMetric private var editorMaxHeight: CGFloat = 200
    @ScaledMetric private var expandedMaxHeight: CGFloat = 420
    @State private var measuredTextHeight: CGFloat = 0
    @State private var isExpanded: Bool = false
    /// True while the underlying `NSTextView` holds uncommitted marked text
    /// (for example during macOS speech-to-text dictation) before SwiftUI
    /// commits it to `model.promptText`.
    @State private var hasUncommittedEditorText: Bool = false
    /// Up/Down recall through `model.promptHistory` (qwen-code input
    /// history). Nil while the editor is not browsing. The text each step
    /// writes is remembered so an unrelated edit (typing, pasting) ends the
    /// walk instead of leaving it armed under a draft that moved.
    @State private var historyBrowser: ComposerHistoryBrowser? = nil
    @State private var lastHistoryAppliedText: String? = nil

    private var currentMaxHeight: CGFloat {
        isExpanded ? expandedMaxHeight : editorMaxHeight
    }

    var body: some View {
        Color.clear
            .frame(height: min(max(measuredTextHeight, editorMinHeight), currentMaxHeight))
            .tsAnimation(TSMotion.hover, value: measuredTextHeight)
            // The strips above and below the text view still place the caret.
            .contentShape(Rectangle())
            .onTapGesture { promptFocused.wrappedValue = true }
            .tsAnimation(TSMotion.select, value: isExpanded)
            .background(alignment: .topLeading) {
                Text(model.promptText.isEmpty ? " " : model.promptText)
                    .font(theme.uiFont)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .fixedSize(horizontal: false, vertical: true)
                    .background {
                        GeometryReader { geometry in
                            Color.clear.preference(
                                key: PromptTextHeightKey.self,
                                value: geometry.size.height)
                        }
                    }
                    .hidden()
                    .accessibilityHidden(true)
            }
            .onPreferenceChange(PromptTextHeightKey.self) { height in
                measuredTextHeight = height
            }
            .onChange(of: model.promptText) { _, newValue in
                // A sent (or cleared) prompt starts the next message fresh --
                // an expand toggled for one long message must not carry its
                // taller ceiling and "collapse" affordance into an unrelated
                // new one.
                if newValue.isEmpty {
                    isExpanded = false
                    syncUncommittedEditorText()
                } else {
                    hasUncommittedEditorText = false
                }
                // A text change that was not a history step ends the walk.
                if historyBrowser != nil, newValue != lastHistoryAppliedText {
                    historyBrowser?.noteExternalEdit()
                    if historyBrowser?.isActive != true { historyBrowser = nil }
                }
            }
            .overlay(alignment: .topLeading) {
                TextEditor(text: $model.promptText)
                    .accessibilityLabel(Text("Prompt", bundle: .module))
                    .accessibilityHint(Text("Type your message here. Press Return to send, Shift-Return for a new line.", bundle: .module))
                    .font(theme.uiFont)
                    .scrollContentBackground(.hidden)
                    .scrollIndicators(measuredTextHeight > currentMaxHeight ? .automatic : .never)
                    .focused(promptFocused)
                    // The text view has no top inset of its own, so without this the
                    // caret sits above the placeholder.
                    .padding(.vertical, 8)
                    .overlay(alignment: .topLeading) {
                        if model.promptText.isEmpty && !hasUncommittedEditorText {
                            Text("Ask anything", bundle: .module)
                                .font(theme.uiFont)
                                .foregroundStyle(.appSecondary)
                                .padding(.leading, 5)
                                .padding(.vertical, 8)
                                .allowsHitTesting(false)
                                .accessibilityHidden(true)
                        }
                    }
                    .onReceive(NotificationCenter.default.publisher(for: NSTextStorage.didProcessEditingNotification)) { _ in
                        syncUncommittedEditorText()
                    }
                    .onReceive(NotificationCenter.default.publisher(for: NSText.didChangeNotification)) { _ in
                        syncUncommittedEditorText()
                    }
                    .onKeyPress(phases: .down) { press in
                        if let autocomplete, autocomplete.isVisible {
                            switch press.key {
                            case .upArrow:
                                // Arms with a hint but no rows (a scan in
                                // flight, the no-project hint) have nothing
                                // to move; falling through lets the keys
                                // reach the editor instead of dying here.
                                if !autocomplete.suggestions.isEmpty {
                                    autocomplete.moveSelection(-1)
                                    return .handled
                                }
                            case .downArrow:
                                if !autocomplete.suggestions.isEmpty {
                                    autocomplete.moveSelection(1)
                                    return .handled
                                }
                            case .tab:
                                if acceptAutocomplete() { return .handled }
                            case .escape:
                                // The popup consumes the first Escape;
                                // canceling a running turn stays on the
                                // second.
                                autocomplete.dismiss()
                                return .handled
                            case .return where !press.modifiers.contains(.shift):
                                // Only consumed when something was actually
                                // inserted. A hint-only popup used to eat
                                // Return here and make the message
                                // unsendable from the keyboard.
                                if acceptAutocomplete() { return .handled }
                            default:
                                break
                            }
                        }
                        if press.key == .escape {
                            if model.isRunningInSelectedChat && model.canCancel
                                && model.handleEscCancelIntent() {
                                // Two-stage cancel (qwen-code parity): the
                                // first press ARMS ("Press Esc again to
                                // stop" in the footer), the second stops.
                                return .handled
                            }
                            promptFocused.wrappedValue = false
                            return .handled
                        }
                        // History recall (qwen-code parity): Up from an
                        // empty draft starts a walk back through submitted
                        // prompts; Down reverses it and past the newest
                        // restores the parked draft. Only from an EMPTY
                        // draft or an active walk, so it never steals the
                        // caret move inside a half-written multi-line
                        // message; the autocomplete popup outranks it.
                        if press.key == .upArrow, press.modifiers.isEmpty,
                            (historyBrowser ?? ComposerHistoryBrowser()).canStepBack(draftText: model.promptText) {
                            applyHistoryStep(backward: true)
                            return .handled
                        }
                        if press.key == .downArrow, press.modifiers.isEmpty,
                            historyBrowser?.isActive == true {
                            applyHistoryStep(backward: false)
                            return .handled
                        }
                        if press.key == .return {
                            if press.modifiers.contains(.shift) {
                                return .ignored
                            }
                            // Return while an input method is composing (Japanese,
                            // Chinese, Korean) commits the conversion; it must
                            // reach the text view, not send the draft.
                            if (NSApp.keyWindow?.firstResponder as? NSTextView)?.hasMarkedText() == true {
                                return .ignored
                            }
                            // CanRunOrQueue, not canRun: a Return during a
                            // running turn QUEUES the draft (Claude Code's
                            // message queue) instead of dying here.
                            if model.canRunOrQueue {
                                model.run()
                                return .handled
                            }
                            return .handled
                        }
                        return .ignored
                    }
            }
            .overlay(alignment: .topTrailing) {
                if measuredTextHeight > editorMinHeight + 6 || isExpanded {
                    Button {
                        TSMotion.animate(TSMotion.select) {
                            isExpanded.toggle()
                        }
                    } label: {
                        Image(systemName: isExpanded ? "arrow.down.right.and.arrow.up.left" : "arrow.up.left.and.arrow.down.right")
                            .themedFont(.tiny, weight: .medium)
                            .foregroundStyle(.appSecondary)
                            .padding(4)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .padding(.top, 2)
                    .padding(.trailing, 2)
                    .help(isExpanded ? Text("Collapse editor", bundle: .module) : Text("Expand editor", bundle: .module))
                    .accessibilityLabel(isExpanded
                                        ? Text("Collapse editor", bundle: .module)
                                        : Text("Expand editor", bundle: .module))
                    .transition(.opacity)
                }
            }
    }

    private func syncUncommittedEditorText() {
        guard promptFocused.wrappedValue,
              let textView = NSApp.keyWindow?.firstResponder as? NSTextView else {
            hasUncommittedEditorText = false
            return
        }
        hasUncommittedEditorText = textView.hasMarkedText() || !textView.string.isEmpty
    }

    /// Applies the highlighted suggestion; true when text was inserted, so
    /// the key handler knows whether the key was consumed.
    @discardableResult
    private func acceptAutocomplete() -> Bool {
        guard let autocomplete,
            let newText = autocomplete.accept(in: model.promptText)
        else { return false }
        model.writePromptTextDirectly(newText)
        return true
    }

    /// One step of the history walk, shared by both arrows. The applied
    /// text is recorded so the `onChange` above can tell a history step
    /// from a keystroke.
    private func applyHistoryStep(backward: Bool) {
        if historyBrowser == nil { historyBrowser = ComposerHistoryBrowser() }
        var browser = historyBrowser!
        let applied: String?
        if backward {
            applied = browser.stepBack(
                store: model.promptHistory, currentDraft: model.promptText)
        } else {
            applied = browser.stepForward(store: model.promptHistory)
        }
        guard let applied else { return }
        lastHistoryAppliedText = applied
        model.writePromptTextDirectly(applied)
        if browser.isActive {
            historyBrowser = browser
        } else {
            historyBrowser = nil
            lastHistoryAppliedText = nil
        }
    }
}

/// Ideal height of the composer's text, measured off a hidden sizer.
private struct PromptTextHeightKey: PreferenceKey {
    static let defaultValue: CGFloat = 0

    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = max(value, nextValue())
    }
}
