import SwiftUI

/// Marketplace browser for plugins: add and refresh marketplace sources,
/// browse their entries, install at user or project scope. Modeled on the
/// skills and MCP import sheets; the manifest format it reads is Claude
/// Code's `.claude-plugin/marketplace.json`.
@MainActor
struct PluginMarketplaceSheet: View {
    @ObservedObject var model: AppModel
    @Environment(\.dismiss) private var dismiss
    @Environment(\.appTheme) private var theme

    @State private var showsSources = false
    @State var projectID: UUID? = nil
    @State private var marketplaces: [String: MarketplaceSource] = [:]
    @State private var selectedMarketplaceName: String? = nil
    @State private var entries: [PluginManifestParser.MarketplaceEntry] = []
    @State private var checkoutDirectory: URL? = nil
    @State private var isLoading = false
    @State private var loadError: String? = nil
    @State private var installedIDs: Set<String> = []

    // Add-marketplace form
    @State private var newMarketplaceName = ""
    @State private var newSourceKind = "github"
    @State private var newGitHubRepo = ""
    @State private var newGitURL = ""
    @State private var newDirectoryPath = ""

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("Plugin Marketplaces", bundle: .module)
                    .font(theme.ui(.title3, weight: .semibold))
                Spacer()
                Button { dismiss() } label: { Text("Done", bundle: .module) }
                    .appAction(.secondary)
                    .keyboardShortcut(.cancelAction)
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 14)

            // One row for where installs go and which sources are listed;
            // these used to stack unpadded under the title.
            HStack(spacing: AppMetrics.actionSpacing) {
                ExtensionScopePicker(model: model, projectID: $projectID)
                Spacer()
                Text("Removing a source keeps installed items.", bundle: .module)
                    .themedFont(.small)
                    .foregroundStyle(.appSecondary)
                Button { showsSources = true } label: { Text("Manage sources", bundle: .module) }
                    .appAction(.secondary, size: .small)
            }
            .padding(.horizontal, 20)
            .padding(.bottom, 10)
            Rectangle().fill(.appBorder).frame(height: 1)

            HStack(spacing: 0) {
                marketplaceList
                    .frame(minWidth: 200, idealWidth: 250, maxWidth: 350)

                Rectangle().fill(.appBorder).frame(width: 1)

                entryList
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .frame(minWidth: 760, minHeight: 520)
        .sheet(isPresented: $showsSources, onDismiss: { marketplaces = model.marketplaceSources(kind: .plugins, projectID: projectID) }) {
            MarketplaceSourcesView(model: model, kind: .plugins, projectID: projectID) { source in
                if let match = model.marketplaceSources(kind: .plugins, projectID: projectID).first(where: { $0.value == source }) {
                    marketplaces = model.marketplaceSources(kind: .plugins, projectID: projectID)
                    selectedMarketplaceName = match.key
                    Task { await loadSelected() }
                }
            }
        }
        .onChange(of: projectID) { _, _ in
            refreshInstalledIDs()
            marketplaces = model.marketplaceSources(kind: .plugins, projectID: projectID)
            selectedMarketplaceName = nil; entries = []; checkoutDirectory = nil
        }
        .task {
            marketplaces = model.marketplaceSources(kind: .plugins, projectID: projectID)
            refreshInstalledIDs()
            if selectedMarketplaceName == nil {
                selectedMarketplaceName = marketplaces.keys.sorted().first
                await loadSelected()
            }
        }
    }

    private var scopedProject: AppProject? { model.projects.first { $0.id == projectID } }
    private var installScope: PluginInstallScope { scopedProject.map(PluginInstallScope.project) ?? .user }

    // MARK: - Marketplace list

    private var marketplaceList: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text("Sources", bundle: .module)
                .font(theme.ui(.small, weight: .semibold))
                .foregroundStyle(.appSecondary)
                .accessibilityAddTraits(.isHeader)
                .padding([.horizontal, .top], 14)

            ForEach(marketplaces.keys.sorted(), id: \.self) { name in
                Button {
                    selectedMarketplaceName = name
                    Task { await loadSelected() }
                } label: {
                    HStack {
                        Text(name)
                            .font(theme.ui(.base))
                            .foregroundStyle(
                                name == selectedMarketplaceName ? AnyShapeStyle(.appAccentText) : AnyShapeStyle(.appText))
                        Spacer()
                        if isLoading && name == selectedMarketplaceName {
                            AppProgressBar(value: nil, label: Text("Loading", bundle: .module), size: .compact)
                        }
                    }
                    .padding(.horizontal, 14)
                    .padding(.vertical, 8)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(name == selectedMarketplaceName ? [.isButton, .isSelected] : .isButton)
            }

            Spacer()
            Divider()
            addMarketplaceForm
                .padding(14)
        }
    }

    private var addMarketplaceForm: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Add marketplace", bundle: .module)
                .font(theme.ui(.small, weight: .semibold))
                .accessibilityAddTraits(.isHeader)
            TextField(text: $newMarketplaceName, prompt: Text("Name (e.g. my-plugins)", bundle: .module)) {
                Text("Name", bundle: .module)
            }
            .labelsHidden()
            .textFieldStyle(.roundedBorder)
            AppSegmentedPicker(selection: $newSourceKind, label: Text("Source type", bundle: .module), overflow: .menu) {
                [
                    AppSegment(AppStrings.localized("GitHub"), value: "github"),
                    AppSegment(AppStrings.localized("Git URL"), value: "git"),
                    AppSegment(AppStrings.localized("Directory"), value: "directory"),
                ]
            }
            .labelsHidden()
            switch newSourceKind {
            case "github":
                TextField(text: $newGitHubRepo, prompt: Text(verbatim: "owner/repo")) {
                    Text("GitHub", bundle: .module)
                }
                .labelsHidden()
                .textFieldStyle(.roundedBorder)
            case "git":
                TextField(text: $newGitURL, prompt: Text(verbatim: "https://... .git")) {
                    Text("Git URL", bundle: .module)
                }
                .labelsHidden()
                .textFieldStyle(.roundedBorder)
            default:
                TextField(text: $newDirectoryPath, prompt: Text(verbatim: "/path/to/marketplace")) {
                    Text("Directory", bundle: .module)
                }
                .labelsHidden()
                .textFieldStyle(.roundedBorder)
            }
            Button { addMarketplace() } label: { Text("Add", bundle: .module) }
                .appAction(.primary, size: .small)
                .disabled(newMarketplaceName.trimmingCharacters(in: .whitespaces).isEmpty)
        }
    }

    private func addMarketplace() {
        let name = newMarketplaceName.trimmingCharacters(in: .whitespaces)
        let source: MarketplaceSource
        switch newSourceKind {
        case "github":
            let repo = newGitHubRepo.trimmingCharacters(in: .whitespaces)
            guard repo.contains("/") else {
                loadError = AppStrings.localized("A GitHub source is owner/repo, e.g. anthropics/claude-plugins-official.")
                return
            }
            // nil ref = the repo default branch (master/trunk repos have no "main").
            source = .github(repo: repo, ref: nil, path: nil, sparsePaths: nil)
        case "git":
            let url = newGitURL.trimmingCharacters(in: .whitespaces)
            guard url.hasPrefix("https://") || url.hasPrefix("http://") || url.hasPrefix("ssh://") else {
                loadError = AppStrings.localized("A git source needs an https:// or ssh:// URL.")
                return
            }
            source = .git(url: url, ref: nil, path: nil, sparsePaths: nil)
        default:
            let path = newDirectoryPath.trimmingCharacters(in: .whitespaces)
            guard FileManager.default.fileExists(atPath: path) else {
                loadError = AppStrings.localized("Directory not found: \(path)")
                return
            }
            source = .directory(path: path)
        }
        do {
            try model.addMarketplaceSource(name: name, source: source, kind: .plugins, projectID: projectID)
            marketplaces = model.marketplaceSources(kind: .plugins, projectID: projectID)
            newMarketplaceName = ""
            newGitHubRepo = ""
            newGitURL = ""
            newDirectoryPath = ""
            selectedMarketplaceName = name
            Task { await loadSelected() }
        } catch {
            loadError = error.localizedDescription
        }
    }

    // MARK: - Entries

    private var entryList: some View {
        VStack(spacing: 0) {
            HStack {
                Group {
                    if let selectedMarketplaceName {
                        Text(selectedMarketplaceName)
                    } else {
                        Text("Select a marketplace", bundle: .module)
                    }
                }
                .font(theme.ui(.base, weight: .semibold))
                .accessibilityAddTraits(.isHeader)
                Spacer()
                if let name = selectedMarketplaceName {
                    Button {
                        Task { await loadSelected(force: true) }
                    } label: { Text("Refresh", bundle: .module) }
                    .appAction(.secondary, size: .small)
                    Button {
                        do { try model.removeMarketplace(name: name, kind: .plugins, projectID: projectID) }
                        catch {
                            model.showToast(error.localizedDescription, style: .error)
                            return
                        }
                        marketplaces = model.marketplaceSources(kind: .plugins, projectID: projectID)
                        selectedMarketplaceName = marketplaces.keys.sorted().first
                        entries = []
                        Task { await loadSelected() }
                    } label: { Text("Remove", bundle: .module) }
                    .appAction(.secondary, size: .small)
                }
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 10)

            Rectangle().fill(.appBorder).frame(height: 1)

            if let loadError {
                Label { Text(loadError) } icon: { Image(systemName: "exclamationmark.triangle") }
                    .foregroundStyle(AppAttention.color)
                    .font(theme.ui(.small))
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(12)
            }

            ScrollView {
                VStack(spacing: 8) {
                    ForEach(entries, id: \.name) { entry in
                        entryRow(entry)
                    }
                    if entries.isEmpty && !isLoading {
                        AppEmptyState(
                            systemImage: "shippingbox",
                            title: Text("No plugin entries loaded.", bundle: .module)
                        ) {
                            if selectedMarketplaceName != nil {
                                Button {
                                    Task { await loadSelected(force: true) }
                                } label: { Text("Refresh", bundle: .module) }
                                .appAction(.secondary, size: .small)
                            }
                        }
                        .padding(.top, 30)
                    }
                }
                .padding(14)
            }
        }
    }

    private func entryRow(_ entry: PluginManifestParser.MarketplaceEntry) -> some View {
        let installed = installedIDs.contains("\(entry.name)@\(selectedMarketplaceName ?? "")")
        return HStack(alignment: .top, spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(entry.name)
                        .font(theme.ui(.base, weight: .medium))
                    if let version = entry.version {
                        Text(version)
                            .font(theme.ui(.small))
                            .foregroundStyle(.appSecondary)
                    }
                    if !entry.strict {
                        Text("non-strict", bundle: .module)
                            .themedFont(.tiny, weight: .medium)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1)
                            .background(Capsule().fill(AppAttention.color.opacity(0.15)))
                            .foregroundStyle(AppAttention.color)
                    }
                }
                if let description = entry.descriptionText, !description.isEmpty {
                    Text(description)
                        .font(theme.ui(.small))
                        .foregroundStyle(.appSecondary)
                        .lineLimit(2)
                }
            }
            Spacer()
            if installed {
                Label { Text("Installed", bundle: .module) } icon: { Image(systemName: "checkmark.circle.fill") }
                    .foregroundStyle(.appAccentText)
                    .font(theme.ui(.small))
                Button {
                    uninstall(entry: entry, scope: installScope)
                } label: { Text("Uninstall", bundle: .module) }
                .appAction(.secondary, size: .small)
                .help(Text("Removes only the installation in the selected scope.", bundle: .module))
            } else {
                Button { install(entry: entry, scope: installScope) } label: {
                    Text("Install", bundle: .module)
                }
                .appAction(.primary, size: .small)
                .disabled(isLoading)
            }
        }
        .appCardSurface(padding: 10)
    }

    // MARK: - Actions

    private func loadSelected(force: Bool = false) async {
        guard let name = selectedMarketplaceName,
            let source = marketplaces[name]
        else { return }
        let targetProjectID = projectID
        isLoading = true
        loadError = nil
        // Drop the previous marketplace's entries and checkout so Install cannot
        // pair them with this marketplace's name and source during the fetch.
        entries = []
        checkoutDirectory = nil
        defer { if targetProjectID == projectID && name == selectedMarketplaceName { isLoading = false } }
        do {
            // Refresh re-clones/pulls; a plain selection reuses the cache
            // when the source is already checked out.
            let checkout = try await PluginMarketplaceManager.shared.fetchMarketplace(
                name: name, source: source)
            guard targetProjectID == projectID && name == selectedMarketplaceName else { return }
            entries = checkout.manifest.entries
            checkoutDirectory = checkout.directory
        } catch {
            guard targetProjectID == projectID && name == selectedMarketplaceName else { return }
            loadError = error.localizedDescription
            entries = []
        }
    }

    private func refreshInstalledIDs() {
        let records = PluginLedgerStore(root: nil).load().plugins
        let scope = installScope
        installedIDs = Set(records.keys.filter { id in
            records[id]?.contains { $0.scope == scope.ledgerValue && $0.projectPath == scope.projectRootURL?.standardizedFileURL.path } == true
        })
    }

    private func install(entry: PluginManifestParser.MarketplaceEntry, scope: PluginInstallScope) {
        guard projectID == nil || scopedProject != nil else {
            model.showToast(AppStrings.localized("The target project no longer exists."), style: .error)
            return
        }
        guard let marketplaceName = selectedMarketplaceName else { return }
        let targetCheckout = checkoutDirectory
        guard let marketplaceSource = marketplaces[marketplaceName] else { return }
        isLoading = true
        Task {
            defer { isLoading = false }
            let outcome = await model.installPlugin(
                entry: entry,
                marketplaceName: marketplaceName,
                checkoutDirectory: targetCheckout,
                marketplaceSource: marketplaceSource,
                scope: scope)
            if outcome != nil {
                refreshInstalledIDs()
                model.reloadPlugins()
            }
        }
    }

    private func uninstall(entry: PluginManifestParser.MarketplaceEntry, scope: PluginInstallScope) {
        guard let name = selectedMarketplaceName else { return }
        model.uninstallPluginID("\(entry.name)@\(name)", scope: scope)
        refreshInstalledIDs()
    }
}
