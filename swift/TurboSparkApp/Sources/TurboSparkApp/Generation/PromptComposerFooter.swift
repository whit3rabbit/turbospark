import SwiftUI

/// The composer's control row: mode toggle and attachments on the leading
/// edge, compact model/reasoning/steering status and the send action on the
/// trailing edge.
///
/// One `HStack` with a real `Spacer` between a leading `FlowLayout` and a
/// trailing cluster, exactly the shape `FlowLayout` documents itself for
/// ("so this can sit beside a Spacer without claiming the row"). The
/// leading side keeps the wrap-on-overflow safety `FlowLayout` exists for
/// (`FlowLayout.swift`'s own comment: an `HStack` compresses a capsule pill
/// with no floor); the trailing side is now flat text rather than boxed
/// pills, so it reads as one slim row in the common case, matching the
/// Claude / Claude Code composer footer.
struct PromptComposerFooter: View {
    @ObservedObject var model: AppModel
    @Binding var showingPromptTips: Bool
    let isExtractingDocuments: Bool
    let onAttachFiles: () -> Void
    let onAttachFolder: () -> Void
    let onNewProject: () -> Void
    let onAddMcpServer: () -> Void
    let onCreateSkill: () -> Void
    let onInsertPromptText: (String) -> Void
    var promptFocused: FocusState<Bool>.Binding

    @ScaledMetric private var iconButtonSize = AppMetrics.composerControlSize
    @Environment(\.appTheme) private var theme

    var body: some View {
        HStack(alignment: .center, spacing: 8) {
            leading
            Spacer(minLength: 8)
            trailing
        }
    }

    private var leading: some View {
        // Wraps instead of compressing: six pills (plus, approvals, Tools,
        // cards, remote model, project) do not fit a narrow window or Extra
        // Large text on one line.
        FlowLayout(spacing: 6, lineSpacing: 6) {
            PromptComposerPlusMenu(
                model: model,
                iconButtonSize: iconButtonSize,
                isRunning: model.isRunning,
                isExtracting: isExtractingDocuments,
                onAttachFiles: onAttachFiles,
                onAttachFolder: onAttachFolder,
                onNewProject: onNewProject,
                onAddMcpServer: onAddMcpServer,
                onCreateSkill: onCreateSkill,
                onInsertPromptText: onInsertPromptText
            )

            ToolApprovalDropdown(model: model)

            ToolsStatusChip(model: model)

            GenUiCardsChip(model: model)

            RemoteModelPill(model: model, store: model.remoteProviders)

            if model.selectedProject != nil {
                PromptProjectContextPill(model: model)
            }
        }
    }

    private var trailing: some View {
        HStack(spacing: 4) {
            // First, not last: `clearAction` below is conditional on the
            // draft, and the ring should not change position with it.
            ContextUsageRingView(model: model)

            clearAction

            if model.voiceCallEnabled { VoiceCallButton(model: model) }

            PromptAudioInputButton(promptFocused: promptFocused)

            GenerateControl(model: model)
        }
    }

    @ViewBuilder
    private var clearAction: some View {
        if !model.isRunningInSelectedChat && !model.promptText.isEmpty {
            AppIconButton("xmark.circle.fill", label: Text("Clear prompt", bundle: .module)) {
                model.promptText = ""
                promptFocused.wrappedValue = true
            }
            .buttonStyle(.plain)
            .themedFont(.callout, weight: .medium)
            .foregroundStyle(.appSecondary)
            .frame(width: iconButtonSize, height: iconButtonSize)
            .accessibilityHint(Text("Empties the prompt editor", bundle: .module))
        }
    }
}
