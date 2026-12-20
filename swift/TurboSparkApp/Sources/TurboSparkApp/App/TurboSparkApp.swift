import AppKit
import Combine
import SwiftUI

private final class ForegroundAppDelegate: NSObject, NSApplicationDelegate {
    func applicationDidFinishLaunching(_ notification: Notification) {
        EngineImageTranscoder.purgeLegacyPersistentCaches()
        // Before the first view builds: the font pickers narrow their options
        // to what `NSFontManager` reports, so a bundled family that is not yet
        // registered would be filtered out of its own menu.
        AppFontRegistrar.registerBundledFonts()
        // OC-01. Loaded before the chat archive so a quarantined override file
        // latches its read error ahead of the first storage-issue toast.
        _ = KeybindOverrideStore.shared
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
        Self.adoptMaximizedFrameAtLaunch()
    }

    /// Every launch: open the window filling the screen's visible frame.
    ///
    /// The app takes up all available screen real estate without entering
    /// macOS Spaces full-screen mode, keeping the top menu bar visible.
    /// A saved autosave frame restores first (AppKit applies it at window
    /// creation, before this runs), so whatever it holds -- a stale default
    /// from an older build, a half-screen resize -- is replaced by the
    /// visible frame on every launch. Resizing, tiling, or moving the window
    /// still works for the rest of the session.
    ///
    /// It runs async because at `applicationDidFinishLaunching` the SwiftUI
    /// scene has not built its window yet, so `NSApp.windows` is empty.
    private static func adoptMaximizedFrameAtLaunch() {
        DispatchQueue.main.async {
            guard let window = NSApp.windows.first(where: { $0.canBecomeMain }),
                  let screen = window.screen ?? NSScreen.main
            else { return }

            let visible = screen.visibleFrame
            window.setFrame(visible, display: true, animate: false)
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        let settings = MacAppSettingsFileStore.load()
        if settings.keepServerRunningInBackground || settings.showMenuBarItem {
            return false
        }
        return true
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            for window in sender.windows {
                if window.canBecomeMain {
                    window.makeKeyAndOrderFront(self)
                    return true
                }
            }
        }
        return true
    }

    /// The authoritative quit hook. `RootView`'s own
    /// `willTerminateNotification` observer fired only while the view tree
    /// existed, which -- with the policy above -- is not guaranteed at quit.
    func applicationWillTerminate(_ notification: Notification) {
        MainActor.assumeIsolated {
            // Before the coordinator: the fan restore must not depend on the
            // view tree having set `onTerminate`, and a hold left pinned
            // outlives the process (FanController's header).
            FanController.shared.restoreOnQuitIfNeeded()
            AppShutdownCoordinator.shared.onTerminate?()
            // The only place the volume monitor stops: removing its
            // workspace observers earlier makes the next unmount of any
            // volume on the machine wait about ten seconds.
            LibraryVolumeMonitor.stopAtTermination()
            // A protected profile's decrypted attachment cache lives under
            // ~/Library/Caches; without this it survives Cmd-Q (and is only
            // purged at the next launch's vault open). No-op when the vault
            // has no live session.
            ManagedAssetStore.shared.purgeDecryptedCache()
            // Last: everything above can still hang or crash, and a marker
            // that survives such a quit is the signal this exists to give.
            CrashRecoveryStore.shared.endSession()
        }
    }
}

@main
enum TurboSparkAppMain {
    static func main() {
        guard !REPLWorkerMain.runIfRequested() else { return }
        // Before AppKit reads it, so a language picked by a build that did
        // not mirror it (or `-TurboSpark.language`) reaches the menu bar.
        AppLanguage.writeProcessLanguages(for: AppStrings.currentLanguage)
        TurboSparkApp.main()
    }
}

struct TurboSparkApp: App {
    @NSApplicationDelegateAdaptor private var appDelegate: ForegroundAppDelegate
    @StateObject private var vaultCoordinator = ProfileVaultCoordinator.shared
    @ObservedObject private var appearanceManager = AppearanceManager.shared
    // Shared with the General settings pane; the App struct only needs it so
    // the menu item's disabled state re-renders on updater session changes.
    @ObservedObject private var updateController = SparkleUpdateController.shared
    @AppStorage(AppLanguage.storageKey)
    private var languageRawValue = AppLanguage.system.rawValue
    // The MenuBarExtra's icon and insertion depend on model state this struct
    // does not otherwise observe; the bridge republishes only those two bits.
    @StateObject private var menuBarState = MenuBarStateBridge()
    @State private var splashPresented = true

    init() {
        AppFontRegistrar.registerBundledFonts()
        // No-op in `swift run` builds (the controller guards on a real .app).
        SparkleUpdateController.shared.start()
    }

    /// The default window size for a window with no frame yet: the whole
    /// visible screen (`AppWindowDefaultSize`).
    static var defaultWindowSize: CGSize {
        AppWindowDefaultSize.size()
    }

    /// Window content follows the picker at once through `\.locale`. The menu
    /// bar and system panels follow `AppleLanguages`, which AppKit reads only
    /// at launch, so the change is mirrored there and the user is told.
    private func languageDidChange(to language: AppLanguage) {
        AppLanguage.writeProcessLanguages(for: language)
        guard AppLanguage.needsRelaunch(for: language) else { return }
        vaultCoordinator.model?.showToast(
            AppStrings.localized("The menu bar and system dialogs switch language after TurboSpark relaunches."),
            style: .info,
            duration: 6)
    }

    var body: some Scene {
        let currentLanguage = AppLanguage.resolve(languageRawValue)
        Window("TurboSpark", id: "main") {
            Group {
                if let model = vaultCoordinator.model {
                    RootView(model: model)
                } else {
                    ProfileUnlockView(coordinator: vaultCoordinator)
                }
            }
                // OC-07: the launch splash, inside the theme so it draws in
                // the user's palette. Once per process: a later vault relock
                // does not bring it back.
                .overlay {
                    SplashOverlayView(
                        isPresented: $splashPresented,
                        stateReady: vaultCoordinator.state != .unlocking)
                }
                .appThemed()
                .preferredColorScheme(appearanceManager.appearance.preferredColorScheme)
                .environment(\.locale, currentLanguage.locale)
                .environment(\.layoutDirection, currentLanguage.layoutDirection)
        }
        .windowToolbarStyle(.unified)
        .defaultSize(Self.defaultWindowSize)
        .defaultPosition(.center)
        .windowResizability(.contentMinSize)
        // Every writer of the picker key (Appearance menu, General settings,
        // the profile menu, `/language`) lands here through `@AppStorage`.
        .onChange(of: languageRawValue) { _, newValue in
            languageDidChange(to: AppLanguage.resolve(newValue))
        }
        .commands {
            // Update check lives OUTSIDE the vault gate on purpose: it reads
            // no user data, and staying available while the vault is locked is
            // what lets a stuck release be fixed without unlocking first.
            // SwiftUI has no `.updates` placement; `.appInfo` puts the item
            // right under "About TurboSpark", the conventional spot.
            CommandGroup(replacing: .appInfo) {
                // The stock item, plus the credit a music model's license
                // requires on this panel.
                Button {
                    NSApplication.shared.orderFrontStandardAboutPanel(
                        options: [.credits: ACEMusicAttribution.aboutCredits()])
                } label: {
                    Text("About TurboSpark", bundle: .module)
                }
                Button {
                    updateController.checkForUpdates()
                } label: {
                    Text("Check for Updates…", bundle: .module)
                }
                .disabled(!updateController.canCheckForUpdates)
            }
            // Replaces the stock "TurboSpark Help" item, which only reported
            // that no help book exists. Outside the vault gate like the update
            // check: documentation and the issue tracker read no user data.
            CommandGroup(replacing: .help) {
                Button {
                    NSWorkspace.shared.open(AppSupportLinks.documentation)
                } label: {
                    Text("TurboSpark Help", bundle: .module)
                }
                if let model = vaultCoordinator.model {
                    // "Keyboard Shortcuts..." lives only in the View group,
                    // where it carries its chord; a second, chord-less copy
                    // here read as a different command with the same name.
                    // OC-07: replays the first-run flow for any user. No
                    // chord: it is a rare action, and the catalog needs a
                    // default chord per command (see the OC-07 record).
                    Button {
                        model.showMainWindow()
                        NotificationCenter.default.post(name: .showWelcomeTour, object: nil)
                    } label: {
                        Text("Show Welcome Tour", bundle: .module)
                    }
                }
                Divider()
                Button {
                    NSWorkspace.shared.open(AppSupportLinks.reportIssue)
                } label: {
                    Text("Report an Issue\u{2026}", bundle: .module)
                }
            }
            if let model = vaultCoordinator.model {
                // Own Commands type so the menus OBSERVE the model: a Scene's
                // body only re-evaluates for the App's own observed objects, which
                // left disabled states and labels frozen at their first values.
                TurboSparkModelCommands(
                    model: model,
                    appearanceManager: appearanceManager,
                    keybinds: KeybindOverrideStore.shared,
                    languageRawValue: $languageRawValue)
            }
        }

        Settings {
            // A SEPARATE SCENE, so nothing `RootView` injects reaches it. The
            // theme has to be injected again here or every view in this window
            // reads `ResolvedAppTheme.fallback` -- the light defaults -- while
            // the window itself renders dark.
            Group {
                if let model = vaultCoordinator.model {
                    AppSettingsView(model: model)
                } else {
                    ProfileUnlockView(coordinator: vaultCoordinator)
                }
            }
            .appThemed()
            .preferredColorScheme(appearanceManager.appearance.preferredColorScheme)
            .environment(\.locale, currentLanguage.locale)
            .environment(\.layoutDirection, currentLanguage.layoutDirection)
        }
        .windowToolbarStyle(.unified)
        // Resizable above the content's minimum; `SettingsWindowFrame` gives
        // the first open its default size and autosaves the user's frame.
        .windowResizability(.contentMinSize)

        MenuBarExtra(
            "TurboSpark",
            systemImage: menuBarState.isServerRunning ? "bolt.fill" : "bolt",
            // Guard writes to prevent an infinite re-render loop: MenuBarExtra
            // on macOS writes back its insertion state on each scene graph evaluation.
            // Directly passing $model.showMenuBarItem fires objectWillChange on
            // unchanged values and spins the main thread at 100% CPU.
            isInserted: Binding(
                get: { menuBarState.showItem },
                set: { newValue in
                    if let model = vaultCoordinator.model,
                       model.showMenuBarItem != newValue {
                        model.showMenuBarItem = newValue
                    }
                }
            )
        ) {
            // A THIRD scene: the same reason the Settings scene above injects
            // its own theme applies here, and the menu bar's own text and
            // icons were reading `ResolvedAppTheme.fallback` for the life of
            // the feature (swift/docs/SWIFT_SETTINGS_AUDIT.md item 7). It
            // also injects locale and layout direction like every other
            // scene: without them the dashboard followed the system language
            // instead of the in-app picker.
            if let model = vaultCoordinator.model {
                ServerMenuDashboardView(model: model)
                    .appThemed()
                    .environment(\.locale, currentLanguage.locale)
                    .environment(\.layoutDirection, currentLanguage.layoutDirection)
            }
        }
        .menuBarExtraStyle(.window)
    }
}


/// Where the Help menu sends a reader. The project's public repository is
/// the documentation home and its tracker the support route.
enum AppSupportLinks {
    static let documentation = URL(string: "https://github.com/whit3rabbit/turbospark#readme")!
    static let reportIssue = URL(string: "https://github.com/whit3rabbit/turbospark/issues/new")!
}

/// Republishes just the two AppModel facts the MenuBarExtra scene needs, so a
/// server start/stop or the menu-bar toggle refreshes the scene.
@MainActor
final class MenuBarStateBridge: ObservableObject {
    @Published private(set) var isServerRunning = false
    @Published private(set) var showItem = false
    private var cancellable: AnyCancellable?

    init() {
        cancellable = ProfileVaultCoordinator.shared.$model
            .map { model -> AnyPublisher<(Bool, Bool), Never> in
                guard let model else { return Just((false, false)).eraseToAnyPublisher() }
                return Publishers.CombineLatest(
                    model.$server.map { $0 != nil }, model.$showMenuBarItem
                ).eraseToAnyPublisher()
            }
            .switchToLatest()
            .sink { [weak self] running, show in
                guard let self else { return }
                if self.isServerRunning != running { self.isServerRunning = running }
                if self.showItem != show { self.showItem = show }
            }
    }
}

/// The model-dependent menu commands. A `Commands` value with an
/// `@ObservedObject` model re-evaluates on every model publish, which the App
/// struct's own `body` does not.
struct TurboSparkModelCommands: Commands {
    @ObservedObject var model: AppModel
    @ObservedObject var appearanceManager: AppearanceManager
    // OC-01. Observed here so a rebinding reaches the menu items live.
    @ObservedObject var keybinds: KeybindOverrideStore
    @Binding var languageRawValue: String

    var body: some Commands {
            // Menu-bar chrome takes its text from `Text(_:bundle:)` labels
            // rather than bare `LocalizedStringKey`s: the string catalog lives
            // in `Bundle.module`, and the key-only initializers (a `Button`
            // or `CommandMenu` given a bare literal) resolve against
            // `Bundle.main`, which carries no strings in a SwiftPM build --
            // they would render English under every language.
            //
            // App navigation joins the SYSTEM View menu rather than declaring
            // a second menu titled "View" beside it: two View menus is what
            // the 2026-10-11 UI audit found in the menu bar. The destinations
            // are derived from `AppNavigationSection`, the same source as the
            // sidebar and the Keyboard Shortcuts pane, so the three cannot
            // disagree on a name or a chord.
            CommandGroup(before: .toolbar) {
                ForEach(AppModel.AppNavigationSection.allCases) { section in
                    Button {
                        model.activeSection = section
                    } label: {
                        Text(LocalizedStringKey(section.title), bundle: .module)
                    }
                    .keyboardChord(.navigation(section), keybinds)
                }
                Menu {
                    AudioDestinationMenu(model: model)
                } label: {
                    Text("Audio tasks", bundle: .module)
                }

                Divider()

                // OC-05. Cmd+[ and Cmd+] are the Previous/Next Chat chords, so
                // history takes Cmd+Option+Left/Right (Safari's tab chords,
                // unused here). Disabled at either end of the stack and
                // while a turn runs, as the chat cycle is.
                Button {
                    model.goBackInHistory()
                } label: {
                    Text("Go Back", bundle: .module)
                }
                .keyboardChord(.goBack, keybinds)
                .disabled(!model.canGoBackInHistory)

                Button {
                    model.goForwardInHistory()
                } label: {
                    Text("Go Forward", bundle: .module)
                }
                .keyboardChord(.goForward, keybinds)
                .disabled(!model.canGoForwardInHistory)

                Divider()

                // The chat sidebar owns the Chats and Projects rows, and
                // Ctrl+Cmd+S can hide that sidebar -- which would strand the only way to
                // switch modes. This is the reachable one.
                Picker(selection: Binding(
                    get: { model.interactionMode },
                    set: { model.setInteractionMode($0) }
                )) {
                    ForEach(AppModel.AppInteractionMode.allCases) { mode in
                        Text(LocalizedStringKey(mode.title), bundle: .module).tag(mode)
                    }
                } label: {
                    Text("Interaction Mode", bundle: .module)
                }

                Divider()

                // Expands the unified sidebar or collapses it to the icon rail.
                Button {
                    NotificationCenter.default.post(name: .toggleChatSidebar, object: nil)
                } label: {
                    Text("Toggle Sidebar", bundle: .module)
                }
                .keyboardChord(.toggleSidebar, keybinds)

                Button {
                    NotificationCenter.default.post(name: .toggleInspector, object: nil)
                } label: {
                    Text("Toggle Inspector", bundle: .module)
                }
                .keyboardChord(.toggleInspector, keybinds)

                ToolbarPaneCommands(model: model)

                // The Keyboard Shortcuts pane's own entry point, matching
                // unsloth studio's Cmd+/ for its shortcuts tab.
                Button {
                    model.openSettings(tab: .shortcuts)
                } label: {
                    Text("Keyboard Shortcuts\u{2026}", bundle: .module)
                }
                .keyboardChord(.keyboardShortcuts, keybinds)

                Divider()

                Picker(selection: $appearanceManager.statusBarViewMode) {
                    ForEach(StatusBarViewMode.allCases) { mode in
                        Label { Text(LocalizedStringKey(mode.label), bundle: .module) } icon: {
                            Image(systemName: mode.systemImage)
                        }
                        .tag(mode)
                    }
                } label: {
                    Text("Status Bar Benchmarks", bundle: .module)
                }

                Divider()

                Button {
                    appearanceManager.makeTextBigger()
                } label: {
                    Text("Make Text Bigger", bundle: .module)
                }
                .keyboardChord(.textBigger, keybinds)

                Button {
                    appearanceManager.makeTextSmaller()
                } label: {
                    Text("Make Text Smaller", bundle: .module)
                }
                .keyboardChord(.textSmaller, keybinds)

                Button {
                    appearanceManager.resetTextSize()
                } label: {
                    Text("Default Text Size", bundle: .module)
                }
                .keyboardChord(.textDefault, keybinds)
            }


            CommandMenu(Text("Chat", bundle: .module)) {
                Button {
                    model.createChat()
                } label: {
                    Text("New Chat", bundle: .module)
                }
                .keyboardChord(.newChat, keybinds)
                .disabled(model.isRunning)

                Button {
                    model.enterGhostChat()
                } label: {
                    Text("New Temporary Chat", bundle: .module)
                }
                .keyboardChord(.newTemporaryChat, keybinds)
                .disabled(model.isRunning)

                Button {
                    model.selectPreviousChat()
                } label: {
                    Text("Previous Chat", bundle: .module)
                }
                .keyboardChord(.previousChat, keybinds)
                .disabled(model.isRunning || model.orderedChats.isEmpty)

                Button {
                    model.selectNextChat()
                } label: {
                    Text("Next Chat", bundle: .module)
                }
                .keyboardChord(.nextChat, keybinds)
                .disabled(model.isRunning || model.orderedChats.isEmpty)

                // ZP-21. Ctrl+Tab, as in a browser: Cmd+W stays the window's
                // close, and Cmd+[ / Cmd+] stay the chat cycle above.
                Button {
                    model.cycleWorkspaceTab(delta: 1)
                } label: {
                    Text("Next Workspace Tab", bundle: .module)
                }
                .keyboardChord(.nextWorkspaceTab, keybinds)
                .disabled(!model.workspaceTabsActive || model.interactionMode != .projects)

                Button {
                    model.cycleWorkspaceTab(delta: -1)
                } label: {
                    Text("Previous Workspace Tab", bundle: .module)
                }
                .keyboardChord(.previousWorkspaceTab, keybinds)
                .disabled(!model.workspaceTabsActive || model.interactionMode != .projects)

                Divider()

                // OC-04: session tabs. Close Tab is Cmd+Shift+W because Cmd+W
                // stays the window's close.
                Button {
                    model.openNewSessionTab()
                } label: {
                    Text("New Tab", bundle: .module)
                }
                .keyboardChord(.newSessionTab, keybinds)

                Button {
                    if let id = model.sessionTabs.selectedChatID {
                        model.closeSessionTab(chatID: id)
                    }
                } label: {
                    Text("Close Tab", bundle: .module)
                }
                .keyboardChord(.closeSessionTab, keybinds)
                .disabled(!model.sessionTabsActive || model.sessionTabs.selectedChatID == nil)

                Button {
                    model.reopenClosedSessionTab()
                } label: {
                    Text("Reopen Closed Tab", bundle: .module)
                }
                .keyboardChord(.reopenSessionTab, keybinds)
                .disabled(model.sessionTabs.closed.isEmpty)

                Menu {
                    ForEach(model.sessionTabs.closed.reversed(), id: \.chatID) { entry in
                        Button {
                            model.reopenClosedSessionTab(chatID: entry.chatID)
                        } label: {
                            Text(verbatim: model.sessionTabTitle(for: entry.chatID))
                        }
                    }
                } label: {
                    Text("Recently Closed", bundle: .module)
                }
                .disabled(model.sessionTabs.closed.isEmpty)

                Button {
                    model.cycleSessionTab(delta: 1)
                } label: {
                    Text("Next Session Tab", bundle: .module)
                }
                .keyboardChord(.nextSessionTab, keybinds)
                .disabled(!model.sessionTabsActive)

                Button {
                    model.cycleSessionTab(delta: -1)
                } label: {
                    Text("Previous Session Tab", bundle: .module)
                }
                .keyboardChord(.previousSessionTab, keybinds)
                .disabled(!model.sessionTabsActive)

                // OC-08. Posts the request the Call button posts, so the
                // conversation pane's access gate is the one start path.
                Button {
                    NotificationCenter.default.post(name: .toggleVoiceCall, object: nil)
                } label: {
                    model.voiceCallActive
                        ? Text("End Voice Call", bundle: .module)
                        : Text("Start Voice Call", bundle: .module)
                }
                .keyboardChord(.toggleVoiceCall, keybinds)
                .disabled(
                    !model.voiceCallActive
                        && !(model.voiceCallEnabled && model.activeSection.runsChatGenerationCommand))

                // OC-08 push to talk: only meaningful in a live call with
                // auto-send on. The panel owns the switch.
                Button {
                    NotificationCenter.default.post(name: .toggleVoiceTalk, object: nil)
                } label: {
                    Text("Toggle Talk", bundle: .module)
                }
                .keyboardChord(.toggleVoiceTalk, keybinds)
                .disabled(!(model.voiceCallActive && model.voiceCallAutoSendEnabled))

                Divider()

                Button {
                    NotificationCenter.default.post(name: .showChatSearch, object: nil)
                } label: {
                    Text("Command Center\u{2026}", bundle: .module)
                }
                .keyboardChord(.commandCenter, keybinds)
                .accessibilityHint(Text("Searches commands, chats, and files", bundle: .module))

                // Cmd+Shift+P: the same palette, opened on the commands
                // scope (the seed is the visible `>` prefix).
                Button {
                    NotificationCenter.default.post(
                        name: .showChatSearch, object: nil,
                        userInfo: [PaletteQuery.seedUserInfoKey: ">"])
                } label: {
                    Text("Run Command\u{2026}", bundle: .module)
                }
                .keyboardChord(.runCommand, keybinds)
                .accessibilityHint(Text("Searches commands, chats, and files", bundle: .module))

                Button {
                    NotificationCenter.default.post(name: .focusPrompt, object: nil)
                } label: {
                    Text("Focus Prompt", bundle: .module)
                }
                .keyboardChord(.focusPrompt, keybinds)
                .accessibilityHint(Text("Moves keyboard focus to the prompt editor", bundle: .module))

                Button {
                    model.clearOutput()
                } label: {
                    Text("Clear Chat History", bundle: .module)
                }
                .keyboardChord(.clearHistory, keybinds)
                .disabled(model.isRunning || !model.hasOutputTranscript)

                ChatShareButton(model: model).labelStyle(.titleOnly)

                Divider()

                Button {
                    model.jumpTurn(delta: -1)
                } label: {
                    Text("Previous Turn", bundle: .module)
                }
                .keyboardChord(.previousTurn, keybinds)
                .disabled(model.isRunning)

                Button {
                    model.jumpTurn(delta: 1)
                } label: {
                    Text("Next Turn", bundle: .module)
                }
                .keyboardChord(.nextTurn, keybinds)
                .disabled(model.isRunning)
            }

            CommandMenu(Text("Generation", bundle: .module)) {
                // CanRunOrQueue gates, canQueue labels: mid-turn the item
                // QUEUES the draft, so the label says which one it will do.
                // Keyed on canRun, an idle chat with an empty draft read
                // "Queue Message" (disabled) although nothing could queue.
                Button {
                    model.run()
                } label: {
                    model.canQueue
                        ? Text("Queue Message", bundle: .module)
                        : Text("Generate Response", bundle: .module)
                }
                // Fixed, not `keyboardChord` (OC-01): Images, Audio and Humanize
                // bind this chord on their own run buttons, so a rebound menu
                // item would leave those buttons on the old chord.
                .keyboardShortcut(.return, modifiers: .command)
                // Chat-scoped: Images, Audio and Humanize own this chord with
                // their own run buttons, and an enabled menu item takes it
                // from a disabled one and sends the hidden chat draft.
                .disabled(!model.canRunOrQueue || !model.activeSection.runsChatGenerationCommand)

                Button {
                    model.cancel()
                } label: {
                    Text("Cancel Generation", bundle: .module)
                }
                // Fixed for the same reason as Generate Response above.
                .keyboardShortcut(".", modifiers: .command)
                // Audio and Humanize bind Cmd+. to their own stop buttons;
                // Stop All below remains the global stop.
                .disabled(!model.canCancel || model.activeSection.ownsGenerationShortcuts)

                Button {
                    model.stopAll()
                } label: {
                    Text("Stop All", bundle: .module)
                }
                .keyboardChord(.stopAll, keybinds)
                .disabled(!model.canCancel && !model.hasActiveModelDownload
                    && model.backgroundAgentRuns.values.allSatisfy { $0.status != "running" }
                    && model.backgroundShellSummaries.isEmpty)

                Button {
                    model.cancelActiveModelDownload()
                } label: {
                    Text("Cancel Model Installation", bundle: .module)
                }
                .disabled(!model.canCancelInstall)
            }

            CommandMenu(Text("Model", bundle: .module)) {
                Button {
                    ModelLocationPicker.choose(for: model)
                } label: {
                    Text("Choose Model Folder\u{2026}", bundle: .module)
                }
                .disabled(model.isRunning || model.isInstallingModel)

                Button {
                    model.loadModel()
                } label: {
                    Text("Load Chat Model", bundle: .module)
                }
                .disabled(!model.canLoadModel)

                Button {
                    model.reloadModel()
                } label: {
                    Text("Reload Chat Model", bundle: .module)
                }
                .disabled(!model.canReloadModel)

                Button {
                    model.unloadModel()
                } label: {
                    Text("Unload Chat Model", bundle: .module)
                }
                .disabled(!model.canUnloadModel)

                if model.imageSession != nil {
                    Divider()
                    Button {
                        model.unloadImageModel()
                    } label: {
                        Text("Unload Image Model", bundle: .module)
                    }
                    .disabled(!model.canUnloadImageModel)
                }
                UnloadAudioModelCommand(audio: model.audioWorkspace)
            }

            CommandMenu(Text("Profile", bundle: .module)) {
                // Switching is a save-and-relaunch, so every entry here ends
                // the process once `switchToProfile` has flushed and saved.
                ForEach([UserProfileStore.defaultProfile] + model.profiles) { profile in
                    Button {
                        model.switchToProfile(profile)
                    } label: {
                        profile.id == model.currentProfile.id
                            ? Text("\(profile.name) (current)", bundle: .module)
                            : Text("Switch to \(profile.name)", bundle: .module)
                    }
                    .disabled(profile.id == model.currentProfile.id || !model.canSwitchProfile)
                }

                Divider()

                Button {
                    model.openSettings(tab: .profiles)
                } label: {
                    Text("New Profile\u{2026}", bundle: .module)
                }
            }

            CommandMenu(Text("Appearance", bundle: .module)) {
                // "Mode", not "Appearance": the menu is already Appearance,
                // and Appearance > Appearance named neither thing.
                Picker(selection: $appearanceManager.appearance) {
                    AppearanceModeOptions()
                } label: {
                    Text("Mode", bundle: .module)
                }

                Divider()

                Picker(selection: $appearanceManager.textSize) {
                    TextSizeOptions()
                } label: {
                    Text("Text Size", bundle: .module)
                }

                Divider()

                Picker(selection: $languageRawValue) {
                    LanguageOptions()
                } label: {
                    Text("Language", bundle: .module)
                }
            }
    }
}

extension Notification.Name {
    /// Posted by the Cmd+L command; PromptComposerView listens to it and
    /// moves first-responder focus to its TextEditor.
    static let focusPrompt = Notification.Name("TurboSpark.focusPrompt")

    /// Posted to toggle the visibility of the conversation sidebar.
    static let toggleChatSidebar = Notification.Name("TurboSpark.toggleChatSidebar")

    /// Posted to toggle the visibility of the right-hand inspector.
    static let toggleInspector = Notification.Name("TurboSpark.toggleInspector")
    /// Posted by the View menu. The toolbar's summary button answers it,
    /// because only it can anchor the popover a narrow window shows.
    static let toggleChatSummary = Notification.Name("TurboSpark.toggleChatSummary")

    /// Posted to request opening the settings window on a specific tab.
    public static let openSettingsTab = Notification.Name("TurboSpark.openSettingsTab")

    /// Posted by the Cmd+K command; RootView listens to it and toggles the
    /// "Search Chats" overlay.
    static let showChatSearch = Notification.Name("TurboSpark.showChatSearch")
}
