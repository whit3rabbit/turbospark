import SwiftUI

/// The window's toolbar: the system's own, so macOS 26 draws it in Liquid
/// Glass, overflows it in a narrow window and places it around the traffic
/// lights in either layout direction. It replaced a hand-drawn bar that had
/// to imitate all of that.
///
/// Every item here is also a menu command (`ToolbarCommands.swift`).
///
/// Machine load and generation progress are status, not actions, so they live
/// in `StatusBarView`. Nothing here changes per token.
struct MainToolbar: ToolbarContent {
    @ObservedObject var model: AppModel
    @ObservedObject var audio: AudioWorkspaceController
    let isInspectorVisible: Bool
    let toggleInspector: () -> Void
    let canPinSummary: Bool
    let isSummaryVisible: Bool
    let toggleSummary: () -> Void
    /// The live chord map, so tooltips show what is bound now, not the
    /// shipped default a rebinding left behind.
    @ObservedObject private var keybinds = KeybindOverrideStore.shared

    var body: some ToolbarContent {
        // A capture must stay visible from every section.
        if audio.hasRecordingActivity {
            ToolbarItem(placement: .principal) {
                AudioRecordingBadge(controller: audio) { model.activeSection = .audio }
            }
        }
        if let worktree = model.worktree, worktree.isGitRepository, !model.activeSection.hidesChatPanes {
            ToolbarItem(placement: .primaryAction) { GitBranchButton(worktree: worktree) }
            ToolbarGap()
        }
        if model.activeSection == .chat {
            ToolbarItemGroup(placement: .primaryAction) {
                ChatShareButton(model: model)
                if model.offersChatSummary {
                    ChatSummaryButton(
                        model: model, canPin: canPinSummary, isPinned: isSummaryVisible, togglePinned: toggleSummary)
                }
            }
            ToolbarGap()
        }
        ToolbarItemGroup(placement: .primaryAction) {
            DownloadsToolbarButton(model: model)
            if model.canUnloadAnyModel { UnloadModelButton(model: model, audio: audio) }
        }
        if !model.activeSection.hidesChatPanes {
            ToolbarGap()
            ToolbarItemGroup(placement: .primaryAction) {
                if model.browserSettings.enabled {
                    Toggle(isOn: Binding(get: { model.browserPaneIsOpen }, set: { model.setBrowserPaneOpen($0) })) {
                        Label { Text("Browser", bundle: .module) } icon: { Image(systemName: "globe") }
                    }
                    .help(Text("Browser", bundle: .module))
                }
                Toggle(isOn: Binding(get: { model.whiteboardPaneIsOpen }, set: { model.setWhiteboardPaneOpen($0) })) {
                    Label { Text("Whiteboard", bundle: .module) } icon: { Image(systemName: "scribble") }
                }
                .help(Text("Whiteboard", bundle: .module))
                inspectorToggle
            }
        }
    }

    private var inspectorToggle: some View {
        let presentation = AppSidebarControlPresentation(sidebar: .inspector, isVisible: isInspectorVisible)
        let title = Text(LocalizedStringKey(presentation.title), bundle: .module)
        let chord = keybinds.chord(for: .toggleInspector)
        // No `.keyboardShortcut` here (U7): the View menu's command claims it.
        return Toggle(isOn: Binding(get: { isInspectorVisible }, set: { _ in toggleInspector() })) {
            Label { title } icon: { Image(systemName: presentation.systemImage) }
        }
        .help(title + (chord.map { Text(verbatim: " (\($0.display))") } ?? Text(verbatim: "")))
    }
}

/// Separates two groups into their own glass capsules on macOS 26. Earlier
/// systems space toolbar groups on their own.
struct ToolbarGap: ToolbarContent {
    var body: some ToolbarContent {
        #if compiler(>=6.2)
        if #available(macOS 26, *) {
            ToolbarSpacer(.fixed, placement: .primaryAction)
        }
        #else
        ToolbarItem(placement: .primaryAction) { EmptyView() }
        #endif
    }
}

/// The project's branch and its uncommitted line counts. Opens the changes pane.
private struct GitBranchButton: View {
    @ObservedObject var worktree: WorktreeModel

    var body: some View {
        Button {
            NotificationCenter.default.post(name: .toggleInspector, object: nil)
        } label: {
            HStack(spacing: 4) {
                Image(systemName: "arrow.triangle.branch").accessibilityHidden(true)
                Text(verbatim: worktree.currentBranch).lineLimit(1).truncationMode(.middle)
                if worktree.totalAdditions > 0 {
                    Text(verbatim: "+\(worktree.totalAdditions)").foregroundStyle(.appSuccess)
                }
                if worktree.totalDeletions > 0 {
                    Text(verbatim: "-\(worktree.totalDeletions)").foregroundStyle(.appDanger)
                }
            }
            .themedFont(.small, weight: .medium)
            .monospacedDigit()
            .frame(maxWidth: 220)
        }
        .help(Text("Git: \(worktree.currentBranch) (click to open changes pane)", bundle: .module))
        .accessibilityLabel(Text("Git branch \(worktree.currentBranch)", bundle: .module))
    }
}

/// Pins the project summary beside a wide transcript, or pops it over a
/// narrow one.
private struct ChatSummaryButton: View {
    @ObservedObject var model: AppModel
    let canPin: Bool
    let isPinned: Bool
    let togglePinned: () -> Void
    @Environment(\.appTheme) private var theme
    @State private var showsPopover = false

    var body: some View {
        Toggle(isOn: Binding(
            get: { canPin ? isPinned : showsPopover },
            set: { value in if canPin { togglePinned() } else { showsPopover = value } })) {
            Label { Text("Chat summary", bundle: .module) } icon: { Image(systemName: "list.bullet.rectangle") }
        }
        .help(Text("Chat summary", bundle: .module))
        .onReceive(NotificationCenter.default.publisher(for: .toggleChatSummary)) { _ in
            if canPin { togglePinned() } else { showsPopover.toggle() }
        }
        .popover(isPresented: $showsPopover) {
            ProjectChatSummaryView(model: model)
                .id(model.selectedChatID)
                // The summary holds translatable prose, so it grows at Extra
                // Large instead of clipping.
                .frame(width: (ProjectChatSummary.width * AppMetrics.textScale(theme)).rounded(),
                       height: (480 * AppMetrics.textScale(theme)).rounded())
                .appThemed()
        }
        .onChange(of: model.openArtifactID) { _, value in if value != nil { showsPopover = false } }
        .onChange(of: canPin) { _, value in if value { showsPopover = false } }
    }
}

/// Frees a loaded model. Absent while nothing is loaded; a menu when more
/// than one kind is.
private struct UnloadModelButton: View {
    @ObservedObject var model: AppModel
    @ObservedObject var audio: AudioWorkspaceController

    var body: some View {
        let loaded = [model.canUnloadModel, model.canUnloadImageModel, audio.canUnloadModel].filter { $0 }.count
        if loaded > 1 {
            Menu {
                if model.canUnloadModel {
                    Button { model.unloadModel() } label: {
                        Label { Text("Unload Chat Model", bundle: .module) } icon: { Image(systemName: "text.bubble") }
                    }
                }
                if model.canUnloadImageModel {
                    Button { model.unloadImageModel() } label: {
                        Label { Text("Unload Image Model", bundle: .module) } icon: { Image(systemName: "photo") }
                    }
                }
                if audio.canUnloadModel {
                    Button { audio.unloadModel() } label: {
                        Label { Text("Unload Audio Model", bundle: .module) } icon: { Image(systemName: "waveform") }
                    }
                }
            } label: {
                label
            }
            .help(Text("Unload Model", bundle: .module))
        } else {
            Button { model.unloadActiveOrAnyModel() } label: { label }
                .help(Text("Unload Model", bundle: .module))
        }
    }

    private var label: some View {
        Label { Text("Unload Model", bundle: .module) } icon: { Image(systemName: "eject") }
    }
}
