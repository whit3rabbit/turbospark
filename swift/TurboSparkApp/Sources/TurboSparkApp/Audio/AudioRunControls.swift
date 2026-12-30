import SwiftUI

/// Keeps the reason beside the disabled action when setup or input is missing.
@MainActor
struct AudioRunControls<Actions: View>: View {
    @ObservedObject var model: AppModel
    @ObservedObject var controller: AudioWorkspaceController
    @ViewBuilder let actions: () -> Actions
    // The run button turns into Stop while the system voice reads the script.
    @ObservedObject private var systemVoice = AppSpeechSynthesizer.shared

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if controller.page == .music, let notice = controller.musicRunNotice {
                Label { Text(verbatim: notice).fixedSize(horizontal: false, vertical: true) }
                    icon: { Image(systemName: "exclamationmark.triangle.fill").accessibilityHidden(true) }
                    .themedFont(.small).foregroundStyle(AppAttention.color)
            }
            if let reason = runBlockedReason {
                reason.themedFont(.small).foregroundStyle(.appSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            actionButtons
        }
    }

    private var actionButtons: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 12) { actions(); Spacer(minLength: 16); primaryButton }
            VStack(alignment: .leading, spacing: 12) {
                actions()
                primaryButton
            }
        }
        .padding(.top, 4)
    }

    private var runBlockedReason: Text? {
        guard !controller.canRun else { return nil }
        if controller.hasRecordingActivity { return Text("Recording", bundle: .module) }
        if controller.isBusy || (controller.isModelLoading && !controller.usesSystemVoice) { return Text("Wait for the current generation or model load to finish.", bundle: .module) }
        if controller.importTask != nil { return Text("Importing audio", bundle: .module) }
        // The system voice needs no model, so only the script can be missing.
        if controller.usesSystemVoice { return Text("Write a script to generate speech.", bundle: .module) }
        if controller.pendingMusicRun != nil {
            return Text("Your song generates when the download finishes. Later edits apply to the next take.", bundle: .module)
        }
        if controller.isInstalling { return Text("Downloading audio model", bundle: .module) }
        // The button downloads what is missing, so only the input can block it.
        if controller.musicDownloadParts != nil { return musicBlockedReason(controller.musicSettingsValidationMessage) }
        if controller.selectedProfile == nil { return Text("Choose a model", bundle: .module) }
        if controller.page == .music && controller.modelGate != nil { return Text("Download a music model", bundle: .module) }
        if !controller.modelInstalled { return Text("Download this model or choose its checkpoint folder.", bundle: .module) }
        if !controller.selectedProfileIsRunnable { return Text("Runtime unavailable", bundle: .module) }
        if controller.task == .textToSpeech {
            if controller.recipe.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                return Text("Write a script to generate speech.", bundle: .module)
            }
            if let message = controller.speechValidationMessage { return Text(verbatim: message) }
        } else if controller.task == .music {
            return musicBlockedReason(controller.musicValidationMessage)
        } else if controller.selectedItem?.clips.isEmpty != false {
            return Text("Import or select an audio source first.", bundle: .module)
        }
        return nil
    }

    private func musicBlockedReason(_ message: String?) -> Text? {
        if controller.isRestyling && controller.recipe.restyle?.source == nil {
            return controller.isRepainting
                ? Text("Choose a song to repaint.", bundle: .module)
                : Text("Choose a song to restyle.", bundle: .module)
        }
        if let message { return Text(verbatim: message) }
        if controller.recipe.caption.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return Text("Describe a soundtrack and keep each take for comparison.", bundle: .module)
        }
        return nil
    }

    @ViewBuilder private var primaryButton: some View {
        if let parts = controller.musicDownloadParts {
            MusicDownloadAndRunButton(model: model, controller: controller, parts: parts, blockedReason: runBlockedReason)
        } else {
            runButton
        }
    }

    private var runButton: some View {
        Button { controller.run() } label: {
            if controller.isSpeakingWithSystemVoice {
                Label { Text("Stop reading out loud", bundle: .module) } icon: { Image(systemName: "stop.fill") }
            } else {
                Label { Text(LocalizedStringKey(controller.runTitle), bundle: .module) }
                    icon: { Image(systemName: controller.page.symbol) }
            }
        }
        .appAction(.primary)
        // Stop works even when the script was cleared while it was being read.
        .disabled(!controller.canRun && !controller.isSpeakingWithSystemVoice)
        .help(runBlockedReason ?? Text(LocalizedStringKey(controller.runTitle), bundle: .module))
        .keyboardShortcut(.return, modifiers: .command)
    }
}
