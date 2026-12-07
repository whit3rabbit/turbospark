import AppKit
import SwiftUI

// Isolated explicitly: only `body` is isolated by the protocol on the
// macOS 14 SDK (swift/CLAUDE.md Gotcha 45).
/// The window shell: icon rail, top bar, working panes, status strip.
///
/// The chrome is banded rather than floating. Sections live in the rail so a
/// section's panel can be hidden without stranding navigation, and every live
/// metric lives in the bottom strip so nothing next to the model loader
/// updates once per token.
@MainActor
struct RootView: View {
    @ObservedObject var model: AppModel
    // The storage KEY is unchanged so an existing preference carries over.
    // The flag is the user's WISH for the panel beside the rail; whether one
    // is on screen also depends on the section (`isPanelVisible`). True is
    // still the roomy state.
    @AppStorage("TurboSpark.chatSidebarVisible")
    private var isSidebarExpanded = true
    @AppStorage("TurboSpark.inspectorVisible")
    private var isInspectorVisible = false
    @ObservedObject private var appearanceManager = AppearanceManager.shared
    @Environment(\.accessibilityReduceMotion) private var systemReduceMotion
    @State private var isChatSearchPresented = false
    /// OC-06: the collapsed sidebar's hover peek. Never touches
    /// `isSidebarExpanded`.
    @StateObject private var sidebarPeek = SidebarPeekController()
    /// What the command center's field starts with: empty from Cmd+K, `>`
    /// from Cmd+Shift+P. `paletteSeedToken` bumps when a seeded open
    /// arrives while the palette is already showing.
    @State private var paletteInitialQuery = ""
    @State private var paletteSeedToken = 0
    @State private var isSummaryVisible = true
    @State private var workingWidth: CGFloat = 0

    private var canPinSummary: Bool { ProjectChatSummary.canPin(availableWidth: workingWidth) }
    private var hasProjectSummary: Bool {
        ProjectChatSummary.isAvailable(
            projectID: model.selectedChat.projectID, isChat: model.activeSection == .chat,
            hasTranscript: model.hasOutputTranscript)
    }

    /// The one predicate for whether the expanded sidebar is on screen.
    /// Every section uses the unified sidebar when expanded and collapses to
    /// the icon rail when collapsed, so switching sections never shifts the
    /// window floor.
    private var isPanelVisible: Bool {
        isSidebarExpanded
    }

    /// Cmd+B, Ctrl+Cmd+S and the top-bar button.
    private func toggleSidebarPanel() {
        // A toggle during a peek cancels it and then applies the normal
        // toggle: the toggle is the deliberate path.
        sidebarPeek.cancel()
        isSidebarExpanded.toggle()
    }

    /// Peek applies while the sidebar is collapsed to the icon rail.
    private var isPeekEligible: Bool {
        !isSidebarExpanded
    }

    /// The edge trigger strip and, while peeking, the live panel over the
    /// content. Both are hidden from accessibility: the toggle stays the
    /// keyboard and VoiceOver path, and the peek is pointer-only.
    @ViewBuilder
    private var sidebarPeekLayer: some View {
        if isPeekEligible {
            ZStack(alignment: .topLeading) {
                // Below the top bar so a pointer arriving from the toggle
                // never starts a dwell. Inside the rail's trailing edge,
                // where no rail control sits.
                Color.clear
                    .frame(width: SidebarPeekController.triggerStripWidth)
                    .frame(maxHeight: .infinity)
                    .padding(.top, AppChromeLayout.topBarHeight)
                    .contentShape(Rectangle())
                    .onHover { inside in
                        if inside { sidebarPeek.pointerEntered() } else { sidebarPeek.pointerExited() }
                    }
                    .offset(x: AppChromeLayout.navigationRailWidth - SidebarPeekController.triggerStripWidth)

                if sidebarPeek.isPeeking {
                    HStack(spacing: 0) {
                        SidebarPanelSurface(model: model, clearsTopBar: false)
                            .overlay(alignment: .trailing) {
                                Rectangle().fill(.appBorder).frame(width: AppChromeLayout.dividerWidth)
                            }
                            .shadow(color: .black.opacity(0.18), radius: 12, x: 4, y: 0)
                        // Grace band: still corridor, but transparent.
                        Color.clear
                            .frame(width: SidebarPeekController.corridorGrace)
                            .frame(maxHeight: .infinity)
                            .contentShape(Rectangle())
                    }
                    .onHover { inside in
                        if inside { sidebarPeek.pointerEntered() } else { sidebarPeek.pointerExited() }
                    }
                    .padding(.leading, AppChromeLayout.navigationRailWidth)
                    .padding(.top, AppChromeLayout.topBarHeight)
                    .transition(.move(edge: .leading))
                }
            }
            .accessibilityHidden(true)
        }
    }

    private var effectiveReduceMotion: Bool {
        appearanceManager.shouldReduceMotion(systemReduceMotion: systemReduceMotion)
    }

    private var minimumWindowSize: CGSize {
        CGSize(
            width: AppChromeLayout.minimumWindowWidth(
                isPanelVisible: isPanelVisible,
                rightColumn: rightColumnClaimant == .projectSummary ? .none : rightColumnClaimant,
                isExpandedWorktree: model.interactionMode == .projects
                    && model.worktree?.isExpandedSplitMode == true),
            height: AppChromeLayout.minimumHeight)
    }

    var body: some View {
        HStack(spacing: 0) {
            AppSidebarView(
                model: model, isPanelVisible: isPanelVisible, isPanelPreferred: isSidebarExpanded)
                .zIndex(10)

            Rectangle()
                .fill(.appBorder)
                .frame(width: AppChromeLayout.dividerWidth)

            VStack(spacing: 0) {
                TopBarView(
                    model: model,
                    isChatSidebarVisible: isPanelVisible,
                    isInspectorVisible: isInspectorVisible,
                    toggleChatSidebar: toggleSidebarPanel,
                    showsSidebarToggle: true,
                    toggleInspector: toggleModelSettings,
                    canPinSummary: canPinSummary,
                    isSummaryVisible: rightColumnClaimant == .projectSummary,
                    toggleSummary: {
                        if rightColumnClaimant == .projectSummary {
                            isSummaryVisible = false
                        } else {
                            isSummaryVisible = true
                            isInspectorVisible = false
                            model.dismissArtifact()
                            model.dismissHTMLPreview()
                            model.dismissPreview()
                        }
                    })

                // ZP-21: a row of the top-bar band, drawn only with two or
                // more tabs open and only where a project is in play.
                if model.workspaceTabsActive, model.interactionMode == .projects,
                    !model.activeSection.hidesChatPanes
                {
                    WorkspaceTabStripView(model: model)
                }

                // OC-04: the session tab row, under the workspace row.
                if model.sessionTabsActive, !model.activeSection.hidesChatPanes {
                    SessionTabStripView(model: model)
                }

                workingArea

                StatusBarView(model: model)
            }
        }
        .overlay(alignment: .topLeading) { sidebarPeekLayer }
        .frame(
            minWidth: minimumWindowSize.width,
            minHeight: minimumWindowSize.height)
        .background { MainWindowMinimumSize(size: minimumWindowSize).allowsHitTesting(false) }
        .clipped()
        .background(.appPage)
        .tsAnimation(TSMotion.pane, value: isSidebarExpanded)
        .tsAnimation(TSMotion.pane, value: sidebarPeek.isPeeking)
        .onChange(of: isPeekEligible, initial: true) { _, eligible in
            sidebarPeek.setEligible(eligible)
        }
        .onChange(of: isChatSearchPresented, initial: true) { _, open in
            sidebarPeek.paletteOpen = open
            if open { sidebarPeek.cancel() }
        }
        // A chat or section switch ends the peek: the click that caused it
        // was the peek's job, and the panel should not linger over the pane.
        .onChange(of: model.selectedChatID) { _, _ in sidebarPeek.cancel() }
        .onChange(of: model.activeSection) { _, _ in
            sidebarPeek.cancel()
            // OC-08: a call belongs to the chat pane; leaving it ends the call.
            if model.voiceCallBuilt { model.voiceCall.end() }
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didResignActiveNotification)) { _ in
            sidebarPeek.cancel()
        }
        .tsAnimation(TSMotion.pane, value: isInspectorVisible)
        .tsAnimation(TSMotion.pane, value: model.previewAttachmentID)
        .tsAnimation(TSMotion.pane, value: model.openArtifactID)
        .tsAnimation(TSMotion.pane, value: model.htmlPreviewID)
        .tsAnimation(TSMotion.pane, value: model.openPluginPageID)
        // Plugin pages belong to the chat they were opened from: switching
        // chats tears them down and clears their widget state.
        .onChange(of: model.selectedChatID) { _, newID in
            model.pluginUiHost.closePages(exceptSession: newID.uuidString)
        }
        .overlay(alignment: .trailing) {
            // The downloads panel opens under its top-bar button, with toasts
            // beneath it. They share the available height so neither can
            // cover the other when the window is short or text is enlarged.
            AppGlassContainer(spacing: 12) {
                VStack(alignment: .trailing, spacing: 12) {
                    DownloadManagerView(model: model)
                    ToastOverlayView(model: model)
                    Spacer(minLength: 0)
                }
            }
            .frame(maxWidth: 420)
            .padding(.horizontal, 16)
            .padding(.top, AppChromeLayout.topBarHeight + 8)
            .padding(.bottom, AppChromeLayout.statusBarHeight + 12)
        }
        .overlay {
            // The command center (commands, chats, files). Sits above every
            // pane so Cmd+K works from any section.
            if isChatSearchPresented {
                CommandPaletteView(
                    model: model, isPresented: $isChatSearchPresented,
                    initialQuery: paletteInitialQuery, seedToken: paletteSeedToken)
            }
        }
        .overlay {
            // The unsloth-compatible alternate chords (Cmd+Shift+O, Cmd+B,
            // Ctrl+1..8). Mounted at the window root like the palette above
            // so they work from any section, including while the prompt
            // editor is first responder.
            AlternateShortcutBridge(model: model, toggleSidebar: toggleSidebarPanel)
        }
        .sheet(isPresented: Binding(
            get: { !model.pendingMcpApprovals.isEmpty },
            // Dismissing the sheet DEFERS rather than rejects: undecided
            // names are simply absent from the registries, so the next
            // project selection detects them again. Only an explicit
            // Reject records the decision.
            set: { presented in
                if !presented { model.pendingMcpApprovals.removeAll() }
            })) {
                ProjectMcpApprovalSheet(model: model)
        }
        // Presented only once the MCP sheet is done: two sheets requested at
        // the same time on one view would drop one of them. Dismissing
        // defers (the tools stay off and re-prompt on the next selection);
        // only an explicit per-tool Reject is remembered, for the session.
        .sheet(isPresented: Binding(
            get: { model.pendingMcpApprovals.isEmpty && !model.pendingProjectToolApprovals.isEmpty },
            set: { presented in
                if !presented { model.pendingProjectToolApprovals.removeAll() }
            })) {
                ProjectToolApprovalSheet(model: model)
        }
        // The one "Load anyway" question: every interactive load reaches it
        // through `AppModel.requestLoad`, and no picker carries a dialog.
        .modifier(LoadAnywayConfirmation(model: model))
        // OC-07: the first-run welcome flow, present only on a new install.
        .modifier(FirstRunHost(model: model))
        .onReceive(NotificationCenter.default.publisher(for: .toggleChatSidebar)) { _ in
            toggleSidebarPanel()
        }
        .onReceive(NotificationCenter.default.publisher(for: .showChatSearch)) { note in
            // No payload (Cmd+K, `/resume`): toggle, as before. A seeded
            // post (Cmd+Shift+P sends `>`) opens the palette pre-filtered,
            // and re-seeds it when it is already open instead of closing it.
            let seed = note.userInfo?[PaletteQuery.seedUserInfoKey] as? String
            if let seed {
                paletteInitialQuery = seed
                if isChatSearchPresented {
                    paletteSeedToken += 1
                } else {
                    isChatSearchPresented = true
                }
            } else {
                paletteInitialQuery = ""
                isChatSearchPresented.toggle()
            }
        }
        .onReceive(NotificationCenter.default.publisher(for: .toggleInspector)) { _ in
            guard !model.activeSection.hidesChatPanes else { return }
            // A preview pane owns the right column while it is open, so the
            // same key has to be able to close it: otherwise the shortcut
            // silently toggles a pane the user cannot see. All three
            // preview claimants close; the inspector is only reached when
            // none of them does.
            if rightColumnClaimant.isBrowserPane {
                model.setBrowserPaneOpen(false)
            } else if rightColumnClaimant.isWhiteboardPane {
                model.setWhiteboardPaneOpen(false)
            } else if rightColumnClaimant.isPreviewPane {
                model.dismissArtifact()
                model.dismissHTMLPreview()
                model.dismissPreview()
            } else {
                isInspectorVisible.toggle()
            }
        }
        .onReceive(NSWorkspace.shared.notificationCenter.publisher(
            for: NSWorkspace.sessionDidResignActiveNotification)
        ) { _ in
            ProfileVaultCoordinator.shared.lockNow()
        }
        .onReceive(NSWorkspace.shared.notificationCenter.publisher(
            for: NSWorkspace.screensDidSleepNotification)
        ) { _ in
            ProfileVaultCoordinator.shared.lockNow()
        }
        .onAppear { [weak model] in
            // The delegate cannot reach the `@StateObject`, and it is the one
            // quit hook that survives the window closing first.
            AppShutdownCoordinator.shared.onTerminate = { [weak model] in
                model?.shutdown()
            }
            // Not in `AppModel.init`: a model built in a test must not
            // register with the workspace.
            model?.startLibraryMonitoring()
            // After the vault gate: RootView only exists once a profile is
            // open. Idempotent per process, so a vault lock and unlock does
            // not read this run's own marker as a crash.
            if case .previousEndedAbnormally = CrashRecoveryStore.shared.beginSession() {
                model?.showToast(
                    AppStrings.localized(
                        "TurboSpark did not quit cleanly last time. A reply that was in progress may be incomplete."),
                    style: .warning,
                    duration: 12)
            }
        }
        .onChange(of: model.hasOutputTranscript, initial: true) { _, hasTranscript in
            if hasTranscript, model.activeSection == .chat { isInspectorVisible = false }
        }
        .onChange(of: model.selectedChatID) { _, _ in
            if model.hasOutputTranscript, model.activeSection == .chat { isInspectorVisible = false }
        }
        .onChange(of: model.isModelAvailable) { wasAvailable, isAvailable in
            // Loading during a conversation must not steal its reading space.
            if !wasAvailable, isAvailable, !model.hasOutputTranscript, !model.activeSection.hidesChatPanes {
                isInspectorVisible = true
            }
        }
        .onChange(of: model.browserSettings.enabled) { _, enabled in
            if !enabled { model.setBrowserPaneOpen(false) }
        }
        .onChange(of: model.activeSection) { _, section in
            if section.hidesChatPanes {
                model.setBrowserPaneOpen(false)
                model.setWhiteboardPaneOpen(false)
            }
        }
        // Theme the complete scene once. Applying this to an overlay also
        // paints its empty space, hiding every pane underneath it.
        .appThemed()
    }

    private func toggleModelSettings() {
        guard !model.activeSection.hidesChatPanes else { return }
        if rightColumnClaimant.isBrowserPane {
            model.setBrowserPaneOpen(false)
            isInspectorVisible = true
            return
        }
        if rightColumnClaimant.isWhiteboardPane {
            model.setWhiteboardPaneOpen(false)
            isInspectorVisible = true
            return
        }
        // Preview panes have priority, so dismiss them before opening settings.
        if !isInspectorVisible || rightColumnClaimant.isPreviewPane {
            model.dismissArtifact()
            model.dismissHTMLPreview()
            model.dismissPreview()
            isInspectorVisible = true
        } else {
            isInspectorVisible = false
        }
    }

    private var workingArea: some View {
        HStack(spacing: 0) {
            primaryContent
                .frame(
                    minWidth: AppChromeLayout.primaryMinimumWidth,
                    maxWidth: .infinity,
                    maxHeight: .infinity)
                .clipped()
                .layoutPriority(0)

            rightColumn
        }
        .frame(maxHeight: .infinity)
        .background {
            GeometryReader { geometry in
                Color.clear
                    .onAppear { workingWidth = geometry.size.width }
                    .onChange(of: geometry.size.width) { _, width in workingWidth = width }
            }
        }
    }

    /// Who owns the right column right now, resolved in ONE place.
    ///
    /// This used to be an `if/else if` chain reading two AppModel properties
    /// directly; the third claimant (`htmlPreview`) is what made the chain a
    /// decision worth naming (`AppRightColumnClaimant`).
    private var rightColumnClaimant: AppRightColumnClaimant {
        guard !model.activeSection.hidesChatPanes else { return .none }
        return AppRightColumnClaimant.resolve(
            openArtifactID: model.openArtifactID,
            htmlPreviewID: model.htmlPreviewID,
            previewAttachmentID: model.previewAttachmentID,
            isInspectorVisible: isInspectorVisible,
            showProjectSummary: hasProjectSummary && canPinSummary && isSummaryVisible,
            showBrowserPane: model.browserSettings.enabled && model.browserPaneIsOpen,
            showWhiteboardPane: model.whiteboardPaneIsOpen,
            pluginPageID: model.openPluginPageID)
    }

    @ViewBuilder
    private var rightColumn: some View {
        if model.activeSection.hidesChatPanes {
            EmptyView()
        } else {
            switch rightColumnClaimant {
            case .none:
                EmptyView()
            case .projectSummary:
                rightPane(width: ProjectChatSummary.width) {
                    ProjectChatSummaryView(model: model).id(model.selectedChatID)
                }
            case .artifact(let id):
                verticalHairline
                rightPane(width: AppChromeLayout.artifactPanelWidth) {
                    ArtifactPanelView(model: model, source: .artifact(id))
                }
            case .htmlPreview:
                verticalHairline
                rightPane(width: AppChromeLayout.artifactPanelWidth) {
                    ArtifactPanelView(model: model, source: .inlinePreview)
                }
            case .pluginPage(let id):
                if let session = model.pluginUiHost.session(id: id) {
                    verticalHairline
                    rightPane(width: AppChromeLayout.artifactPanelWidth) {
                        PluginPagePanelView(model: model, session: session).id(id)
                    }
                }
            case .filePreview:
                // The claimant is keyed on the id; the attachment lookup can
                // still miss (a detached draft). Missing falls through to the
                // inspector exactly as the old `if let` chain did.
                if let attachment = model.previewAttachment {
                    verticalHairline
                    rightPane(width: AppChromeLayout.inspectorWidth) {
                        FilePreviewView(model: model, attachment: attachment)
                    }
                } else if isInspectorVisible {
                    verticalHairline
                    inspectorColumn
                }
            case .browser:
                verticalHairline
                rightPane(width: AppChromeLayout.browserPanelWidth) {
                    BrowserPaneView(engine: model.browserAutomationCoordinator.engine, appModel: model)
                }
            case .whiteboard:
                verticalHairline
                rightPane(width: AppChromeLayout.whiteboardPanelWidth) {
                    WhiteboardPaneView(model: model)
                }
            case .inspector:
                verticalHairline
                inspectorColumn
            }
        }
    }

    /// Shared chrome for every right-column pane: hairline-adjacent, fixed
    /// width, trailing slide-in.
    private func rightPane<W: View>(
        width: CGFloat,
        @ViewBuilder content: () -> W
    ) -> some View {
        content()
            .frame(width: width)
            .frame(maxHeight: .infinity)
            .clipped()
            .layoutPriority(1)
            .zIndex(1)
            .transition(effectiveReduceMotion ? .opacity : .move(edge: .trailing).combined(with: .opacity))
    }

    private var inspectorColumn: some View {
        let isExpandedWorktree = (model.interactionMode == .projects && model.worktree?.isExpandedSplitMode == true)
        let currentWidth = AppChromeLayout.inspectorWidth(isExpanded: isExpandedWorktree)

        return Group {
            if model.activeSection == .server {
                ServerInspectorView(model: model)
            } else if model.interactionMode == .projects, let worktree = model.worktree {
                WorktreeView(model: model, worktree: worktree)
            } else {
                InspectorView(model: model)
            }
        }
        .frame(width: currentWidth)
        .frame(maxHeight: .infinity)
        .background(.appPage)
        .clipped()
        .layoutPriority(1)
        .zIndex(1)
        .transition(effectiveReduceMotion ? .opacity : .move(edge: .trailing).combined(with: .opacity))
    }

    private var verticalHairline: some View {
        Rectangle()
            .fill(.appBorder)
            .frame(width: AppChromeLayout.dividerWidth)
            .zIndex(1)
    }

    @ViewBuilder
    private var primaryContent: some View {
        // The sidebar row animates its own highlight inside withAnimation, and
        // that transaction also reached this switch: the old pane cross-faded
        // and ghosted through for about half a second. A section change swaps
        // panes at once; animations inside a pane are untouched.
        primaryContentSwitch
            .transaction(value: model.activeSection) { $0.animation = nil }
    }

    @ViewBuilder
    private var primaryContentSwitch: some View {
        switch model.activeSection {
        case .images:
            // SVG is a mode of Image Generation with its own model and
            // session, so it swaps the pane rather than living inside it.
            if model.imagesMode == .svg {
                VectorizeView(model: model, controller: model.vectorizeWorkspace)
            } else {
                ImagesSectionView(model: model)
            }
        case .audio:
            AudioWorkspaceView(model: model, controller: model.audioWorkspace)
        case .humanize:
            HumanizeView(model: model, controller: model.humanizeWorkspace)
        case .modelManager:
            ModelManagerView(model: model)
        case .modelHub:
            ModelHubView(model: model)
        case .server:
            ServerPaneView(model: model)
        case .files:
            FilesSectionView(model: model)
        case .chat:
            if model.showsModelSetupScreen {
                ModelInstallView(model: model)
            } else if model.splitPaneChats.isEmpty {
                conversationView
            } else {
                // The qwen-code split view: secondary chats beside the main
                // conversation, each pane independently resizable.
                HSplitView {
                    conversationView
                        .frame(minWidth: 360)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                    SplitChatPanesView(model: model)
                }
            }
        }
    }

    private var conversationView: some View {
        ConversationPaneView(model: model)
    }
}
