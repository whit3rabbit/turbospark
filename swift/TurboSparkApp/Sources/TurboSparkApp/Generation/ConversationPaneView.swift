import SwiftUI

@MainActor
struct ConversationPaneView: View {
    @ObservedObject var model: AppModel
    /// Held here, not in the strip: the strip's body is empty while hidden,
    /// and a modifier on an empty view never runs, so it could not notice a
    /// resource recovering (which is what clears a dismissal).
    @State private var resourceDismissals: [ResourceWarning.Kind: ResourceWarning.Level] = [:]

    var body: some View {
        paneContent
            // OC-08: the call panel floats over the conversation. Built only
            // while voice call mode is on, so a launch with it off creates
            // no audio objects.
            .overlay {
                if model.voiceCallEnabled {
                    VoiceCallHostView(model: model, call: model.voiceCall)
                }
            }
    }

    @ViewBuilder private var paneContent: some View {
        if model.hasOutputTranscript {
            VStack(spacing: 0) {
                OutputPaneView(model: model)
                    .frame(maxHeight: .infinity)
                conversationChrome
                    .fixedSize(horizontal: false, vertical: true)
            }
        } else {
            OutputPaneView(model: model)
        }
    }

    private var conversationChrome: some View {
        VStack(spacing: 8) {
            StallRecoveryBannerView(model: model)
            ModelLoadFailureBannerView(model: model)
            ErrorBanner(model: model)
            // Last of the strips and hidden while any above is up
            // (`ResourceWarning.notice`), so at most one asks for attention.
            ResourceWarningStripView(model: model, dismissed: $resourceDismissals)
            if model.showsNoModelInstalledBanner {
                NoModelInstalledBanner(model: model)
            }
            PromptComposerView(model: model)
            ModelLoaderControl(model: model, density: .compact)
        }
        .conversationColumn()
        .padding(.top, 8)
        .padding(.bottom, 12)
        .background(.appPage)
        .onChange(of: ResourceWarningStripView.levels(for: model)) { _, fresh in
            resourceDismissals = ResourceWarning.prunedDismissals(resourceDismissals, levels: fresh)
        }
    }
}

// Isolated explicitly: only `body` is isolated by the protocol on the
// macOS 14 SDK (swift/CLAUDE.md Gotcha 45).
/// Sits above the composer while no model is installed, so a saved chat
/// stays readable and the disabled Send has a stated reason and a way out.
/// Not dismissible: it describes a state, not an event, and disappears on
/// its own once a model is installed or an install starts.
@MainActor
private struct NoModelInstalledBanner: View {
    @Environment(\.appTheme) private var theme
    @ObservedObject var model: AppModel

    var body: some View {
        // The buttons move under the message when they would squeeze it.
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 12) {
                message
                Spacer(minLength: 8)
                actions
            }
            VStack(alignment: .leading, spacing: 10) {
                message
                FlowLayout(spacing: AppMetrics.actionSpacing, lineSpacing: AppMetrics.actionSpacing) { actions }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .controlSize(.small)
        .padding(12)
        .background(AppAttention.color.opacity(0.08), in: RoundedRectangle(cornerRadius: ConversationLayout.cardRadius, style: .continuous))
        .overlay {
            RoundedRectangle(cornerRadius: ConversationLayout.cardRadius, style: .continuous)
                .stroke(AppAttention.color.opacity(0.35), lineWidth: 1)
        }
        .transition(.opacity)
    }

    private var message: some View {
        HStack(spacing: 12) {
            Image(systemName: "exclamationmark.triangle.fill")
                .themedFont(.title3)
                .foregroundStyle(AppAttention.color)
                .accessibilityHidden(true)

            VStack(alignment: .leading, spacing: 2) {
                Text("No model installed", bundle: .module)
                    .themedFont(.small, weight: .semibold)
                Text("Install a model or open an existing model folder to continue this chat.", bundle: .module)
                    .themedFont(.small)
                    .foregroundStyle(.appSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .accessibilityElement(children: .combine)
            // The ideal width is what `ViewThatFits` measures. Without it the
            // message asks for one long line and always takes the stacked row.
            .frame(minWidth: 0, idealWidth: (240 * AppMetrics.textScale(theme)).rounded(), maxWidth: .infinity, alignment: .leading)
        }
    }

    @ViewBuilder
    private var actions: some View {
        Button {
            ModelLocationPicker.choose(for: model)
        } label: {
            Text("Open model folder\u{2026}", bundle: .module)
        }
        .appAction(.secondary, size: .small)

        // Discover ranks the catalog by the same hardware-fit probe as
        // the first-run setup screen, so it is the primary path here.
        Button {
            model.openModelHub()
        } label: {
            Text("Discover Models", bundle: .module)
        }
        .appAction(.primary, size: .small)
    }
}
