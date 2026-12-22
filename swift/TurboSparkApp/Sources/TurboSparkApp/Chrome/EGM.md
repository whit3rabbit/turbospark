# Chrome

## Overview
The persistent window chrome of the macOS app: the sidebar and the icon rail that stands in for it when collapsed, the window toolbar and title, the bottom status strip (memory, CPU, GPU wait, generation phase, context fill, throughput, tokens, thermal), the chat model loader pill, the fan control popover and the profile/appearance menu. Everything here is SwiftUI reading `AppModel`; it owns almost no state of its own beyond hover, popover and polled-sample `@State`. Section panels themselves (`ChatSidebarView`, `AudioSidebarPanel`, `InstalledSidebarPanel`, `APISidebarPanel`, `ImagesSidebarPanel`) live in other directories and are hosted by `SidebarPanelSurface`.

## Interface
- Left chrome
  - `SidebarPanelSurface(model:)`: mode selector, the section's panel, the tools, the profile footer [AppSidebarView.swift:SidebarPanelSurface]
  - `SidebarBackground`: bare system material on a neutral theme, a wash on a tinted one, solid under Reduce Transparency and Increase Contrast [SidebarBackground.swift:SidebarBackground]
  - `LayoutDirection.window`: the title bar's direction, which the split view's columns follow [WindowLayoutDirection.swift]
  - `NavigationRailView`: icon rail, `hasDestinationMenu(_:)`, settings link, hosts `ProfileMenuButton` [NavigationRailView.swift:NavigationRailView]
  - `ProfileMenuButton`: avatar menu for active profile, Mode, Text Size, Language [ProfileMenuButton.swift:ProfileMenuButton]
  - `SidebarModeSelector` (Chat, Image, Audio), `SidebarToolStrip` (Models, API, Files), `SidebarFooterView` [SidebarNavigation.swift:SidebarModeSelector]
  - `SidebarLayout` (hidden sections, tool order), `SidebarLayoutStore`, `SidebarCustomizationMenu`, `CustomizableNavigationItem` [SidebarLayout.swift:SidebarLayout]
  - `SidebarMetrics` (`gutter`, `rowInset`, `glyphWidth`: the sidebar's one text edge), the `sidebarScale`, `sidebarRowHeight`, `sidebarActionSize` theme extensions, `SidebarDivider`, `SidebarActionButtonStyle` [SidebarPresentation.swift]
  - Shared panel building blocks: protocol `SidebarPanelMode`, `SidebarPanelList`, `SidebarPanelRow`, `SidebarModePanel`, `SidebarModeMenu` [SidebarPanelList.swift:SidebarPanelMode]
- Top and bottom bars
  - `MainToolbar`, `ToolbarGap` [MainToolbar.swift:MainToolbar]; `WindowTitle` (title and subtitle per section) [WindowTitle.swift:WindowTitle]
  - `ToolbarPaneCommands`, `UnloadAudioModelCommand`: the toolbar's menu twins; `AppModel.offersChatSummary` [ToolbarCommands.swift:ToolbarPaneCommands]
  - `ChromeTelemetryView` (memory, CPU, GPU wait) [ChromeTelemetryView.swift:ChromeTelemetryView]
  - `GenerationPhaseIndicator` [GenerationPhaseIndicator.swift:GenerationPhaseIndicator]
  - `StatusBarView` and `SampleRateGate` (internal, rate limits sparkline samples) [StatusBarView.swift:StatusBarView]
  - `FanReadoutView` (ThermalForge fan readout and popover) [FanReadoutView.swift:FanReadoutView]
- Model loader
  - `ModelLoaderControl` with `Density` (`regular`, `compact`) and `LoaderState` (`noneInstalled`, `notConnected`, `noneSelected`, `notLoaded`, `installing`, `opening`, `ready`) [ModelLoaderControl.swift:ModelLoaderControl]
  - `ModelStatusDot`, `ModelLoadProgressBar` [ModelLoaderIndicators.swift:ModelStatusDot]
- Private helpers: `MiniSparklineView`, `MeterBar` [StatusBarView.swift], `TSMeterBar` [ChromeTelemetryView.swift], `PulsingIndicatorDot` [GenerationPhaseIndicator.swift].
- Subdirectories: none.

## Invariants
- Navigation never hides: with the sidebar collapsed, the rail is in the detail column in every section [RootView.swift, NavigationRailView.swift:NavigationRailView].
- `SidebarPanelRow` is the one row for sections' modes and Settings tabs: neutral selected fill, accent glyph [SidebarPanelList.swift:SidebarPanelRow].
- The expanded sidebar draws `SidebarModeSelector` first and `SidebarToolStrip` last in every section, with the section's panel between them, so neither moves when the section changes. A tool selects no segment [AppSidebarView.swift:SidebarPanelSurface].
- The panel never repeats the selector. Chat's panel lists its pages (Chats, Projects, Humanize) over the conversation list, and Humanize shows the same panel; every other panel lists the section's modes. A section added to `hasSidebarPanel` needs its own case in `SidebarPanelSurface.sectionPanel` and in `NavigationRailView.railMenu`, otherwise it falls to the unreachable `EmptyView` [AppSidebarView.swift:sectionPanel, NavigationRailView.swift:railMenu].
- When the panel is not preferred, a section with a destination menu (all panel sections except Chat and Humanize, which has its own icon) renders as a `Menu` listing the same modes, so hiding the panel never strands them. Menu selection sets the mode on `AppModel` and then `activeSection` [NavigationRailView.swift:railMenu, SidebarPanelList.swift:SidebarModeMenu].
- Both presentations take their sections from `SidebarLayout`, so hiding or reordering reaches the sidebar and the rail together [SidebarLayout.swift:railGroups].
- Layout scales with the resolved UI font via `ResolvedAppTheme.sidebarScale` (min 1), not a fixed pixel size [SidebarPresentation.swift].
- Menu styles with a custom label must use `.menuStyle(.button)` plus `.buttonStyle(.plain)`, not `.borderlessButton`, which flattens the label on the macOS 14 SDK. Views using `body` isolation carry the explicit `@MainActor` annotation (Gotcha 45 cited in comments) [ModelLoaderControl.swift, NavigationRailView.swift, ProfileMenuButton.swift].
- `MainToolbar` has no `.keyboardShortcut`; the View menu commands own Cmd+Ctrl+S and Cmd+Shift+I, and duplicate shortcuts are undefined in SwiftUI [MainToolbar.swift:inspectorToggle].
- Every toolbar item has a menu command, which `UIAuditFixesTests.testEveryToolbarCommandIsInTheMenuBar` holds. The summary command posts `.toggleChatSummary`, because only the toolbar button can anchor its popover [ToolbarCommands.swift, MainToolbar.swift:ChatSummaryButton].
- Rail buttons and menus draw one `railIcon` [NavigationRailView.swift:railIcon].
- Nothing in the toolbar changes per token or on a timer. Live numbers go in the status strip [MainToolbar.swift, StatusBarView.swift].
- `WindowTitle` passes `String`s: the title bar resolves a `Text` in the launch language [WindowTitle.swift].
- The browser toggle appears only when `browserSettings.enabled` and the section does not hide chat panes; the inspector toggle follows `hidesChatPanes` [MainToolbar.swift:body].
- Telemetry and status polling use a `.task` loop with `Task.sleep(2s)`, not a `Timer` stored on the struct, because struct re-creation (about every 25 ms while generating) restarted the timer and the poll never fired [StatusBarView.swift:body, ChromeTelemetryView.swift:body]. Per-token updates only feed the throughput sparkline through `SampleRateGate` (default 0.5 s interval; `refreshMetrics` passes `minInterval: 0`). The telemetry round trip stays on the 2 s timer [StatusBarView.swift:body].
- Telemetry honesty: no GPU percentage is invented; GPU wait comes from `diagnostics.phases.gpuWaitMs` and shows an em dash unless `phases.calls > 0`. Fan readout shows nothing (and no divider) when `FanController.isAvailable` is false [ChromeTelemetryView.swift:gpuWaitText, FanReadoutView.swift:body].
- Model loader: a borderless bar. Eject lives in the toolbar (`UnloadModelButton`), because beside the chooser a slip discarded the warm session. "ctx" shows `model.resolvedContextTokens.formatted()` unabbreviated (matching `ContextLadderPicker`), not `info.maxContext`. `loaderState` priority: installing (only if no session), opening, empty loadable list (`notConnected` vs `noneInstalled`), no selection, then session state. The reasoning picker appears only when `model.reasoningPickerEnabled`; load shows only when `model.canLoadModel` and no session [ModelLoaderControl.swift:loaderState].
- Only the loadable model list is offered in the chooser; a model on an absent drive shows `notConnectedStatement` instead [ModelLoaderControl.swift:installedModelsSection].
- Auto-compact readout mirrors `AppChatCompaction.triggerNumerator/Denominator` over the usable window (context minus `maxNewTokens`), shown only within 40 percent of the trigger, urgent at 15 percent or less [StatusBarView.swift:compactionHint].
- Motion honours `AppearanceManager.shouldReduceMotion(systemReduceMotion:)` over the system value in the dot, progress bar and phase indicator. The pulse is a modifier so its `phaseAnimator` is torn down when the state changes [ModelLoaderIndicators.swift, GenerationPhaseIndicator.swift].
- Phase indicator renders nothing while idle (`statusText` nil) [GenerationPhaseIndicator.swift:statusText].
- Fan pin toggle writes both `FanController.keepFansPinnedOnQuit` (read by the quit path) and `AppModel.keepFansPinnedOnQuit` (persisted), then `persistSettingsDebounced()`; both must stay in sync [FanReadoutView.swift:controls].
- User-facing strings use `Text(..., bundle: .module)` or `AppStrings.localized`; identifiers (aliases, family, units) use `verbatim` [ModelLoaderControl.swift, StatusBarView.swift].

## Side Effects
- Posts `Notification.Name.toggleInspector` via `NotificationCenter.default` from the branch button [MainToolbar.swift:GitBranchButton].
- Mutates `AppModel`: `activeSection`, `imagesMode`, `installedModelKind`, `apiWorkspaceTab`, `setBrowserPaneOpen`, `unloadModel`, `unloadImageModel`, `unloadActiveOrAnyModel`, `loadModel`, `reloadModel`, `openChatWithModel`, `setReasoning`, `persistSettingsDebounced` [MainToolbar.swift, ModelLoaderControl.swift, NavigationRailView.swift, FanReadoutView.swift].
- Calls `audio.unloadModel()` [MainToolbar.swift:UnloadModelButton].
- Opens a model folder chooser through `ModelLocationPicker.choose(for:)` [ModelLoaderControl.swift:chooser].
- Process and system reads: `model.currentProcessMemoryBytes`, `currentProcessCPUUsage`, `refreshTelemetry()` on a 2 s `Task` loop [ChromeTelemetryView.swift:refresh, StatusBarView.swift:refreshMetrics].
- Spawns tasks to drive `FanController.shared.pinMax()` and `restoreAuto()`, which bridge to the `thermalforge` CLI (process spawn lives in `FanController`, outside this directory) [FanReadoutView.swift:controls].
- Writes appearance state: `AppearanceManager.shared.appearance`, `textSize`, `statusBarViewMode`, and `@AppStorage(AppLanguage.storageKey)` (UserDefaults) from the profile menu and status bar toggle [ProfileMenuButton.swift, StatusBarView.swift:viewModeToggleButton].
- Reads `UserProfileStore.active`, `NSFullUserName()` for the avatar [ProfileMenuButton.swift:profileDisplayName].
- No network, Keychain or direct disk access.

## Verification
- Run: `swift test --package-path swift/TurboSparkApp`
