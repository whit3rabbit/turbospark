import SwiftUI

/// The View menu's twins of the toolbar's pane buttons. The toolbar can be
/// hidden, customized or overflowed, so it must never be the only way to a
/// command, and the menu bar is where the keyboard and VoiceOver find it.
struct ToolbarPaneCommands: View {
    @ObservedObject var model: AppModel

    var body: some View {
        Group {
            if model.browserSettings.enabled {
                Toggle(isOn: Binding(get: { model.browserPaneIsOpen }, set: { model.setBrowserPaneOpen($0) })) {
                    Text("Browser", bundle: .module)
                }
            }
            Toggle(isOn: Binding(get: { model.whiteboardPaneIsOpen }, set: { model.setWhiteboardPaneOpen($0) })) {
                Text("Whiteboard", bundle: .module)
            }
        }
        .disabled(model.activeSection.hidesChatPanes)

        Button {
            NotificationCenter.default.post(name: .toggleChatSummary, object: nil)
        } label: {
            Text("Chat summary", bundle: .module)
        }
        .disabled(!model.offersChatSummary)

        Toggle(isOn: Binding(
            get: { model.isDownloadManagerExpanded },
            set: { value in TSMotion.animate(TSMotion.pane) { model.isDownloadManagerExpanded = value } })) {
            Text("Downloads", bundle: .module)
        }
    }
}

/// Its own view so the menu follows the audio workspace, which the app's
/// commands do not observe.
struct UnloadAudioModelCommand: View {
    @ObservedObject var audio: AudioWorkspaceController

    var body: some View {
        if audio.canUnloadModel {
            Button { audio.unloadModel() } label: { Text("Unload Audio Model", bundle: .module) }
        }
    }
}

extension AppModel {
    /// Whether the open chat has a summary to show, for the toolbar button
    /// and its menu command.
    var offersChatSummary: Bool {
        activeSection == .chat && ProjectChatSummary.isAvailable(
            projectID: selectedChat.projectID, isChat: true, hasTranscript: hasOutputTranscript)
    }
}
