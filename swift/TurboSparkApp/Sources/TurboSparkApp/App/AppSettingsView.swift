import AppKit
import SwiftUI
import TurboSpark

/// Spacing shared by the settings window and every pane, so pane content
/// starts on the same edge as the header title instead of each pane picking
/// its own 16, 20 or 24pt inset.
enum SettingsLayout {
    /// Leading and trailing inset of the header title and of pane content.
    static let horizontalInset: CGFloat = 36
    /// Around a scrolling, non-Form pane's content.
    static let contentInsets = EdgeInsets(
        top: 28, leading: horizontalInset, bottom: 36, trailing: horizontalInset)
    /// Around a `.grouped` Form. The Form adds its own section margin inside
    /// its scroll view, so it takes a smaller outer inset than a ScrollView
    /// pane. 16pt is what these panes already used.
    static let formInsets = EdgeInsets(top: 16, leading: 16, bottom: 16, trailing: 16)
    /// Vertical padding of the full-width header bar on list/detail panes
    /// (Skills, Plugins, Agents).
    static let headerBarVerticalPadding: CGFloat = 14
    /// Inset of a list/detail pane's detail column.
    static let detailInset: CGFloat = 28
}

public struct AppSettingsView: View {
    /// The Settings scene ignores `idealWidth`/`idealHeight` and opens at the
    /// content's minimum, so a min/ideal frame alone left every display at the
    /// floor. `SettingsWindowFrame` applies this size to the AppKit window
    /// each time it opens; the content itself only declares `minimumSize`, so
    /// the user can resize the window to recover a crowded pane. The rule is
    /// the main window's own (`AppWindowDefaultSize`): the whole visible
    /// screen, so Settings opens about the same size as the app.
    static var defaultWindowSize: CGSize {
        AppWindowDefaultSize.size()
    }

    /// The smallest window the panes still lay out in: the 252pt sidebar plus
    /// a content column the adaptive headers fold into two rows within.
    static let minimumSize = CGSize(width: 820, height: 560)

    /// Settings search matches the title the user actually SEES, which
    /// follows the in-app language, as well as the English source and the
    /// tab's keywords. The query is trimmed: an untrimmed lone space hid
    /// every tab whose title has no space (Appearance, General) while the
    /// control results, which already trimmed, showed nothing.
    static func matches(_ title: String, keywords: [String] = [], query rawQuery: String) -> Bool {
        let query = rawQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        return query.isEmpty
            || title.localizedCaseInsensitiveContains(query)
            || AppStrings.localized(String.LocalizationValue(title)).localizedCaseInsensitiveContains(query)
            || keywords.contains { $0.localizedCaseInsensitiveContains(query) }
    }

    @Environment(\.appTheme) private var theme
    @Environment(\.layoutDirection) private var layoutDirection
    @ObservedObject var model: AppModel
    @ObservedObject private var appearanceManager = AppearanceManager.shared

    @State private var selectedTab: SettingsTab = .appearance
    @State private var highlightedControl: String?
    @State private var searchText: String = ""
    /// Captured once: `body` re-evaluates on every model publish, and
    /// re-reading `NSScreen.main` there would resize the open window whenever
    /// the key window moved to another display.
    @State private var windowSize = AppSettingsView.defaultWindowSize

    public init(model: AppModel) {
        self.model = model
    }

    public var body: some View {
        NavigationSplitView(columnVisibility: .constant(.all)) {
            settingsSidebar
                .environment(\.layoutDirection, layoutDirection)
                .modifier(SidebarBackground())
                // Settings has nothing to show without its list.
                .toolbar(removing: .sidebarToggle)
                // Outermost, or the split view does not read it.
                .navigationSplitViewColumnWidth(min: 220, ideal: 252, max: 320)
        } detail: {
            ScrollViewReader { proxy in
                tabContent
                    .environment(\.settingsTarget, highlightedControl)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .task(id: highlightedControl) {
                        guard let id = highlightedControl else { return }
                        // The target pane must mount before its scroll view knows the anchor.
                        try? await Task.sleep(for: .milliseconds(150))
                        guard !Task.isCancelled else { return }
                        proxy.scrollTo(id, anchor: .center)
                    }
            }
            .environment(\.layoutDirection, layoutDirection)
            .background(.appPage)
            // A String: see `WindowTitle`.
            .navigationTitle(AppStrings.localized(String.LocalizationValue(selectedTab.title)))
        }
        .searchable(
            text: $searchText, placement: .sidebar,
            prompt: Text("Search settings...", bundle: .module))
        .environment(\.layoutDirection, .window)
        .font(theme.ui(.base))
        .frame(
            minWidth: Self.minimumSize.width, maxWidth: .infinity,
            minHeight: Self.minimumSize.height, maxHeight: .infinity)
        .background(SettingsWindowFrame(minimumSize: Self.minimumSize, defaultSize: windowSize))
        .onReceive(NotificationCenter.default.publisher(for: .openSettingsTab)) { notification in
            if let tab = notification.object as? SettingsTab {
                selectedTab = tab
            }
        }
        .onAppear { consumeRequestedTab() }
        .onChange(of: model.requestedSettingsTab) { _, _ in consumeRequestedTab() }
    }

    private func consumeRequestedTab() {
        guard let tab = model.requestedSettingsTab else { return }
        selectedTab = tab
        model.requestedSettingsTab = nil
    }

    // MARK: - Sidebar
    private var settingsSidebar: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                if !searchText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    controlSearchResults
                }
                sidebarCategory(
                    title: "Personal",
                    tabs: SettingsTab.allCases.filter { $0.category == "Personal" }
                )
                sidebarCategory(
                    title: "Engine & Coding",
                    tabs: SettingsTab.allCases.filter { $0.category == "Engine & Coding" }
                )
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 10)
        }
    }

    @ViewBuilder
    private func sidebarCategory(title: String, tabs: [SettingsTab]) -> some View {
        let filtered = tabs.filter { tab in
            Self.matches(tab.title, keywords: tab.keywords, query: searchText)
        }
        if !filtered.isEmpty {
            VStack(alignment: .leading, spacing: 2) {
                Text(LocalizedStringKey(title), bundle: .module)
                    .font(theme.ui(.tiny, weight: .semibold))
                    .foregroundStyle(.appSecondary)
                    .padding(.horizontal, 8)
                    .padding(.bottom, 4)
                    .accessibilityAddTraits(.isHeader)

                ForEach(filtered) { tab in
                    SidebarPanelRow(
                        title: Text(LocalizedStringKey(tab.title), bundle: .module),
                        systemImage: tab.systemImage,
                        isSelected: selectedTab == tab
                    ) { selectedTab = tab }
                }
            }
        }
    }

    private var controlSearchResults: some View {
        let query = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
        let results = SettingsControlCatalog.entries.filter {
            Self.matches($0.title, query: query)
        }
        return VStack(alignment: .leading, spacing: 8) {
            if results.isEmpty {
                Text("No matching controls", bundle: .module).themedFont(.small)
            }
            ForEach(results) { result in
                Button {
                    selectedTab = result.pane
                    highlightedControl = result.navigationID
                    searchText = ""
                } label: {
                    VStack(alignment: .leading, spacing: 3) {
                        Text(LocalizedStringKey(result.title), bundle: .module).themedFont(.small, weight: .medium)
                        Text(LocalizedStringKey(result.pane.title), bundle: .module)
                            .themedFont(.tiny).foregroundStyle(.appSecondary)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                .buttonStyle(.plain)
                .padding(.horizontal, 10)
                .help(Text(LocalizedStringKey(result.timing.rawValue), bundle: .module))
            }
        }
    }

    // MARK: - Tab Content
    @ViewBuilder
    private var tabContent: some View {
        switch selectedTab {
        case .appearance:
            AppearanceSettingsPaneView()
        case .general:
            GeneralSettingsPaneView(model: model)
        case .profiles:
            ProfilesSettingsPaneView(model: model)
        case .shortcuts:
            KeyboardShortcutsSettingsPaneView()
        case .permissions:
            PermissionsSettingsPaneView(model: model)
        case .models:
            ModelsSettingsPaneView(model: model)
        case .engine:
            EngineSettingsPaneView(model: model)
        case .safety:
            SafetySettingsPaneView(model: model)
        case .mcp:
            McpManagementView(model: model)
        case .tools:
            ToolsSettingsPaneView(model: model)
        case .skills:
            SkillsSettingsPaneView(model: model)
        case .memory:
            MemorySettingsPaneView(model: model)
        case .soul:
            SoulSettingsPaneView(model: model)
        case .agents:
            AgentsSettingsPaneView(model: model)
        case .plugins:
            PluginSettingsPaneView(model: model)
        case .automation:
            CronJobsSettingsPaneView(model: model)
        case .hooks:
            HooksSettingsPaneView(model: model)
        case .browser:
            BrowserSettingsPaneView(model: model)
        case .computerUse:
            ComputerUseSettingsPaneView(model: model)
        case .network:
            NetworkSettingsPaneView(model: model)
        }
    }
}
