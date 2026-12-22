import AppKit
import SwiftUI

// Isolated explicitly: only `body` is isolated by the protocol on the
// macOS 14 SDK (swift/CLAUDE.md Gotcha 45).
/// Browses an MCP server catalog and installs entries from it.
@MainActor
public struct McpImportSheet: View {
    @Environment(\.appTheme) private var theme
    @ObservedObject var model: AppModel

    /// Where a catalog is read from. The user picks this explicitly rather than
    /// having it guessed from the text, which is what `SkillImportSheet` does:
    /// its heuristic routes anything containing a colon to `.git`, so
    /// `git@github.com:owner/repo.git` and a bare `owner/repo` land in
    /// different cases for a reason the user cannot see.
    public enum SourceKind: String, CaseIterable, Identifiable {
        case github = "GitHub Repo"
        case git = "Git URL"
        case directory = "Local Folder"

        public var id: String { rawValue }

        /// The segment label. The raw value is the identity, never shown.
        var title: String {
            switch self {
            case .github: return AppStrings.localized("GitHub Repo")
            case .git: return AppStrings.localized("Git URL")
            case .directory: return AppStrings.localized("Local Folder")
            }
        }
    }

    let onDismiss: () -> Void
    private let capturedProjectID: UUID?

    @State private var showsSources = false
    @State private var sourceKind: SourceKind = .github
    @State private var sourceText: String = ""
    @State private var gitRef: String = "main"
    @State private var sparsePathsText: String = ""
    @State private var installToProjectScope: Bool = false

    @State private var isFetching: Bool = false
    @State private var manifest: McpMarketplaceManifest?
    @State private var fetchedSource: MarketplaceSource?
    @State private var fetchError: String?
    @State private var installedNames: Set<String> = []
    @State private var entryErrors: [String: String] = [:]

    public init(model: AppModel, projectID: UUID? = nil, onDismiss: @escaping () -> Void) {
        self.model = model
        self.capturedProjectID = projectID ?? model.selectedProject?.id
        self._installToProjectScope = State(initialValue: projectID != nil)
        self.onDismiss = onDismiss
    }

    private var project: AppProject? { model.projects.first { $0.id == capturedProjectID } }

    public var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            scopeBar
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 18) {
                    Button { showsSources = true } label: { Text("Manage sources", bundle: .module) }
                        .appAction(.secondary)
                    sourceForm
                    if let fetchError {
                        errorRow(fetchError)
                    }
                    if let manifest {
                        manifestSection(manifest)
                    }
                }
                .padding(20)
            }
            Divider()
            footer
        }
        .sheet(isPresented: $showsSources) {
            MarketplaceSourcesView(model: model, kind: .mcp, projectID: installToProjectScope ? capturedProjectID : nil) { source in
                Task { await fetchCatalog(source: source) }
            }
        }
        // The sheet holds translatable rows and labels: it grows with Text
        // Size instead of clipping under Extra Large.
        .frame(width: (620 * AppMetrics.textScale(theme)).rounded(),
               height: (660 * AppMetrics.textScale(theme)).rounded())
        .onChange(of: installToProjectScope) { _, _ in installedNames = []; entryErrors = [:] }
    }

    // MARK: - Chrome

    private var header: some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text("Add MCP Marketplace", bundle: .module)
                    .themedFont(.base, weight: .semibold)
                Text("Install servers from a catalog published in a Git repository or a local folder.", bundle: .module)
                    .themedFont(.small)
                    .foregroundStyle(.appSecondary)
            }
            Spacer()
            Button { onDismiss() } label: { Text("Close", bundle: .module) }
                .appAction(.quiet)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
    }

    private var scopeBar: some View {
        HStack(spacing: 10) {
            Text("Install Into:", bundle: .module)
                .themedFont(.small, weight: .semibold)
            AppSegmentedPicker(selection: $installToProjectScope, label: Text("Scope", bundle: .module), overflow: .stacked) {
                [
                    AppSegment(AppStrings.localized("All Projects (Global)"), value: false),
                    AppSegment(AppStrings.localized("This Project Only"), value: true),
                ]
            }
            .disabled(project == nil)
            Spacer()
            if project == nil {
                Text("Open a project to install into one.", bundle: .module)
                    .themedFont(.tiny)
                    .foregroundStyle(.appSecondary)
            }
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 8)
        .background(.appSurface.opacity(0.4))
    }

    private var footer: some View {
        HStack {
            Button { onDismiss() } label: { Text("Done", bundle: .module) }
                .appAction(.secondary)
                .keyboardShortcut(.cancelAction)
            Spacer()
            if isFetching {
                AppProgressBar(value: nil, label: Text("Loading...", bundle: .module), size: .compact)
                    .frame(minWidth: 32, idealWidth: 48, maxWidth: 64)
            }
            Button {
                Task { await fetchCatalog() }
            } label: {
                Label { Text("Fetch Catalog", bundle: .module) } icon: { Image(systemName: "arrow.down.circle") }
            }
            .appAction(.primary)
            .disabled(isFetching || sourceText.trimmingCharacters(in: .whitespaces).isEmpty)
            .keyboardShortcut(.defaultAction)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 14)
    }

    // MARK: - Source form

    private var sourceForm: some View {
        McpCatalogSourceFormView(
            sourceKind: $sourceKind,
            sourceText: $sourceText,
            gitRef: $gitRef,
            sparsePathsText: $sparsePathsText)
    }

    // MARK: - Results

    private func manifestSection(_ manifest: McpMarketplaceManifest) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 6) {
                Text(manifest.name)
                    .themedFont(.small, weight: .semibold)
                if let owner = manifest.owner {
                    Text(owner)
                        .themedFont(.tiny)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(.appSecondary.opacity(0.12))
                        .clipShape(Capsule())
                }
                Spacer()
                Text("Servers: \(manifest.servers.count)", bundle: .module)
                    .themedFont(.small)
                    .foregroundStyle(.appSecondary)
            }

            if let description = manifest.manifestDescription {
                Text(description)
                    .themedFont(.small)
                    .foregroundStyle(.appSecondary)
            }

            if let fetchedSource {
                FetchedSourceSaveBar(
                    model: model, source: fetchedSource, kind: .mcp,
                    projectID: installToProjectScope ? capturedProjectID : nil,
                    suggestedName: manifest.name)
                    .id("\(manifest.name)|\(String(describing: fetchedSource))")
            }

            if manifest.servers.isEmpty {
                Text("This catalog lists no servers.", bundle: .module)
                    .themedFont(.small)
                    .foregroundStyle(.appSecondary)
            } else {
                ForEach(manifest.servers) { entry in
                    entryRow(entry, marketplaceName: manifest.name)
                }
            }
        }
    }

    private func entryRow(_ entry: McpMarketplaceEntry, marketplaceName: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .top, spacing: 8) {
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 6) {
                        Text(entry.name)
                            .themedFont(.base, weight: .semibold)
                        if let version = entry.version {
                            Text(version)
                                .themedCode(.tiny)
                                .foregroundStyle(.appSecondary)
                        }
                        if let category = entry.category {
                            Text(category)
                                .themedFont(.tiny)
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(.appAccent.opacity(0.12))
                                .clipShape(Capsule())
                        }
                    }
                    if !entry.entryDescription.isEmpty {
                        Text(entry.entryDescription)
                            .themedFont(.small)
                            .foregroundStyle(.appSecondary)
                    }
                    // **THE COMMAND IS SHOWN BEFORE THE BUTTON, ON PURPOSE.**
                    // A catalog entry names a binary this app will spawn. What
                    // the user is approving is that command line, not a name in
                    // somebody else's repository.
                    Text(verbatim: McpServerConfig(name: entry.name, transport: entry.transport).approvalSummary.text)
                        .themedCode(.tiny)
                        .foregroundStyle(.appSecondary)
                        .textSelection(.enabled)
                        .padding(6)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(.appSurface.opacity(0.7))
                        .clipShape(RoundedRectangle(cornerRadius: 5))
                }
                Spacer(minLength: 8)
                installButton(entry, marketplaceName: marketplaceName)
            }

            if let message = entryErrors[entry.id] {
                Text(message)
                    .themedFont(.tiny)
                    .foregroundStyle(AppAttention.color)
            }
        }
        .appCardSurface(padding: 10)
    }

    private func installButton(
        _ entry: McpMarketplaceEntry, marketplaceName: String
    ) -> some View {
        Group {
            if installedNames.contains(entry.id) {
                Label { Text("Added", bundle: .module) } icon: { Image(systemName: "checkmark.circle.fill") }
                    .themedFont(.small)
                    .foregroundStyle(.appAccentText)
            } else {
                Button {
                    install(entry, marketplaceName: marketplaceName)
                } label: { Text("Install", bundle: .module) }
                .appAction(.secondary, size: .small)
            }
        }
    }

    private func errorRow(_ message: String) -> some View {
        HStack(alignment: .top, spacing: 6) {
            Image(systemName: "exclamationmark.triangle.fill")
                .themedFont(.small)
                .foregroundStyle(AppAttention.color)
            Text(message)
                .themedFont(.small)
                .foregroundStyle(.appSecondary)
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(AppAttention.color.opacity(0.12))
        .clipShape(RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous))
    }

    // MARK: - Actions

    /// The source the form describes. Built from the segment the user picked,
    /// never inferred from the text.
    private var resolvedSource: MarketplaceSource {
        let trimmed = sourceText.trimmingCharacters(in: .whitespacesAndNewlines)
        let ref = gitRef.trimmingCharacters(in: .whitespaces)
        let sparse = sparsePathsText.components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        switch sourceKind {
        case .github:
            return .github(
                repo: trimmed,
                ref: ref.isEmpty ? nil : ref,
                path: nil,
                sparsePaths: sparse.isEmpty ? nil : sparse)
        case .git:
            return .git(
                url: trimmed,
                ref: ref.isEmpty ? nil : ref,
                path: nil,
                sparsePaths: sparse.isEmpty ? nil : sparse)
        case .directory:
            return .directory(path: trimmed)
        }
    }

    private func fetchCatalog(source explicitSource: MarketplaceSource? = nil) async {
        isFetching = true
        fetchError = nil
        manifest = nil
        fetchedSource = nil
        entryErrors = [:]
        installedNames = []

        let source = explicitSource ?? resolvedSource
        do {
            let fetched = try await McpMarketplaceManager.shared.fetchMarketplace(source: source)
            manifest = fetched
            // Fetching never saves the source (the manifest name is remote-
            // controlled); the user adds it explicitly from the save bar.
            fetchedSource = source
        } catch {
            fetchError = error.localizedDescription
        }
        isFetching = false
    }

    private func install(_ entry: McpMarketplaceEntry, marketplaceName: String) {
        entryErrors[entry.id] = nil
        let project = self.project
        guard !installToProjectScope || project != nil else {
            entryErrors[entry.id] = AppStrings.localized("The target project no longer exists.")
            return
        }
        let useProjectScope = installToProjectScope && project != nil

        // A project server collides with the GLOBAL names too: `executeMcpCall`
        // resolves over `global + project` and a global wins (state#61), so a
        // project entry taking a global name could never be dialled.
        let existingNames: [String] = useProjectScope
            ? (project?.mcpServers.map(\.name) ?? []) + model.globalMcpServers.map(\.name)
            : model.globalMcpServers.map(\.name)

        do {
            let config = try McpMarketplaceManager.shared.makeServerConfig(
                from: entry, marketplaceName: marketplaceName, existingNames: existingNames)
            if useProjectScope, let projectID = project?.id {
                model.addProjectMcpServer(projectID: projectID, config: config)
            } else {
                model.addGlobalMcpServer(config)
            }
            installedNames.insert(entry.id)
            model.showToast(
                AppStrings.localized("Added '\(config.name)'. It is disabled until you enable it."), style: .success)
        } catch {
            entryErrors[entry.id] = error.localizedDescription
        }
    }
}
