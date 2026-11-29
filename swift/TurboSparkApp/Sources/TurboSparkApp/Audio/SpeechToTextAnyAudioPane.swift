import SwiftUI

/// Any Audio: bring audio in (import a file, or capture another app), list
/// it, and transcribe it. A capture streams live text like the other modes;
/// an imported file gets a transcript of its own.
@MainActor
struct SpeechToTextAnyAudioPane: View {
    @Environment(\.appTheme) private var theme
    @ObservedObject var model: AppModel
    @ObservedObject var controller: AudioWorkspaceController
    @ObservedObject private var permissions = RecordingPermissions.shared

    private var items: [AudioLibraryItem] {
        SpeechToTextLibrary.items(for: .anyAudio, in: controller.items, collections: controller.preferences.presetCollections)
    }

    var body: some View {
        let items = self.items
        let selection = SpeechToTextLibrary.listSelection(controller.selectedID, in: controller.items)
        let live = controller.liveItem(for: .anyAudio)
        VStack(spacing: 0) {
            intake(items).padding(.horizontal, 24).padding(.vertical, 12)
            Divider()
            if items.isEmpty && live == nil {
                GeometryReader { geometry in
                    ScrollView {
                        emptyState(title: Text("No audio yet", bundle: .module),
                                   message: Text("Import a file or capture audio from another app, then transcribe it.", bundle: .module))
                            .frame(maxWidth: .infinity, minHeight: geometry.size.height)
                    }
                }
            } else {
                SpeechToTextSplit(selectionID: live?.id ?? items.first { $0.id == selection }?.id) {
                    AudioLibraryList(controller: controller, items: items, selectedID: selection)
                } detail: {
                    detail(items)
                }
            }
            if controller.hasRecordingActivity {
                AudioRecordBar(controller: controller, layout: .capsule)
                    .frame(maxWidth: 980 * AppMetrics.textScale(theme))
                    .padding(.horizontal, 24).padding(.vertical, 12)
                    .frame(maxWidth: .infinity)
            }
        }
    }

    // A menu, not a chip per app: ScreenCaptureKit lists every running app
    // (Dock, Spotlight, agents), which flooded the row as chips.
    private func intake(_ items: [AudioLibraryItem]) -> some View {
        VStack(spacing: 8) {
            importButton.frame(maxWidth: .infinity, alignment: .leading)
            if !controller.hasRecordingActivity {
                AudioRecordBar(controller: controller, layout: .intake,
                               startRole: showsTranscribeCard(items) ? .secondary : .primary,
                               afterStart: AnyView(SpeechToTextModelButton(model: model, controller: controller, mode: .anyAudio))) {
                    AudioCaptureSourcePickers(controller: controller, style: .menus)
                }
            }
            Text("TurboSpark playback is excluded. Only audio is saved.", bundle: .module)
                .themedFont(.small).foregroundStyle(.appSecondary)
        }
        .frame(maxWidth: .infinity)
    }

    /// An empty area with the system audio note under it. It lives in the
    /// scrolling content, not the intake, so the picture never squeezes the
    /// list or clips on a short window.
    private func emptyState(title: Text, message: Text) -> some View {
        VStack(spacing: 0) {
            AppEmptyState(systemImage: SpeechToTextMode.anyAudio.symbol, title: title, message: message)
                .fixedSize(horizontal: false, vertical: true)
            if permissions.usesProcessTap && !controller.hasRecordingActivity {
                SystemAudioAccessNote(permissions: permissions)
                    .padding(.horizontal, 24).padding(.bottom, 24)
            }
        }
    }

    /// Whether the detail pane shows Transcribe, which is then the one primary
    /// action. Mirrors the branch order of `detail`.
    private func showsTranscribeCard(_ items: [AudioLibraryItem]) -> Bool {
        guard controller.liveItem(for: .anyAudio) == nil, let source = controller.selectedItem,
              source.kind != .transcription, items.contains(where: { $0.id == source.id }) else { return false }
        return SpeechToTextLibrary.transcriptItem(for: source, in: controller.items) == nil
    }

    private var importButton: some View {
        Button { controller.importAudio() } label: {
            Label { Text("Import audio", bundle: .module) } icon: { Image(systemName: "square.and.arrow.down") }
        }
        .appAction(.quiet, size: .small)
        .disabled(controller.isBusy || controller.hasRecordingActivity)
        .help(
            (controller.isBusy || controller.hasRecordingActivity)
                ? Text("Recording can start when the current audio job finishes.", bundle: .module)
                : Text("Import audio", bundle: .module)
        )
    }

    @ViewBuilder private func detail(_ items: [AudioLibraryItem]) -> some View {
        if let live = controller.liveItem(for: .anyAudio) {
            SpeechToTextLiveTranscript(model: model, controller: controller, item: live)
        } else if let selected = controller.selectedItem, selected.kind == .transcription {
            AudioItemDetailView(controller: controller, item: selected)
        } else if let source = controller.selectedItem, items.contains(where: { $0.id == source.id }) {
            if let transcript = SpeechToTextLibrary.transcriptItem(for: source, in: controller.items) {
                AudioItemDetailView(controller: controller, item: transcript)
            } else {
                VStack(alignment: .leading, spacing: 20) {
                    transcribeCard(source)
                    AudioItemDetailView(controller: controller, item: source)
                }
            }
        } else {
            emptyState(title: Text("Choose a recording or take", bundle: .module),
                       message: Text("Audio and edits are saved in your encrypted profile.", bundle: .module))
        }
    }

    private var transcribeBlockedReason: Text? {
        controller.modelInstalled ? nil : Text("Download the audio model to transcribe.", bundle: .module)
    }

    private func transcribeCard(_ source: AudioLibraryItem) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                Image(systemName: "waveform").accessibilityHidden(true)
                Text(verbatim: source.title).lineLimit(2)
                Spacer(minLength: 8)
                Text(verbatim: audioTime(source.duration)).monospacedDigit()
            }
            .foregroundStyle(.appSecondary)
            AudioLanguagePicker(controller: controller)
            HStack(spacing: 12) {
                if let reason = transcribeBlockedReason {
                    reason.themedFont(.small).foregroundStyle(.appSecondary).fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 8)
                Button { controller.run() } label: {
                    Label { Text("Transcribe", bundle: .module) } icon: { Image(systemName: "text.bubble") }
                }
                .appAction(.primary)
                .appPrimaryGlow(controller.canRun)
                .disabled(!controller.canRun)
                .help(transcribeBlockedReason ?? Text("Transcribe", bundle: .module))
                .keyboardShortcut(.return, modifiers: .command)
            }
        }
        .appCardSurface()
    }
}
