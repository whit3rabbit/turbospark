import AppKit
import SwiftUI

/// Modal sheet for installing skills from remote Git/HTTPS marketplaces.
///
/// Local cross-agent import used to live here; it moved to
/// `AgentContentImportSheet`, the unified wizard that covers skills,
/// agents, and MCP servers from other agent tools.
public struct SkillImportSheet: View {
    @ObservedObject var model: AppModel
    @Environment(\.dismiss) private var dismiss

    @State private var showsSources = false
    @State private var importToProjectScope: Bool = false

    // Remote marketplace state
    @State private var remoteInput: String = "whit3rabbit/agent-skills"
    @State private var isFetchingRemote: Bool = false
    @State private var remoteManifest: MarketplaceManifest? = nil
    @State private var remoteSource: MarketplaceSource? = nil
    @State private var remoteError: String? = nil
    @State private var installingSkillNames: Set<String> = []
    @FocusState private var isInputFocused: Bool

    private let capturedProjectID: UUID?
    public init(model: AppModel, projectID: UUID? = nil) {
        self.model = model
        self.capturedProjectID = projectID ?? model.selectedProject?.id
        self._importToProjectScope = State(initialValue: projectID != nil)
    }
    private var project: AppProject? { model.projects.first { $0.id == capturedProjectID } }

    public var body: some View {
        VStack(spacing: 0) {
            headerBar

            Rectangle()
                .fill(.appBorder)
                .frame(height: 1)

            scopeBar

            Rectangle()
                .fill(.appBorder)
                .frame(height: 1)

            remoteMarketplaceContent
        }
        .frame(minWidth: 640, minHeight: 480)
        .onAppear { isInputFocused = true }
        .sheet(isPresented: $showsSources) {
            MarketplaceSourcesView(model: model, kind: .skills, projectID: importToProjectScope ? capturedProjectID : nil) { source in
                fetchRemoteMarketplace(source: source)
            }
        }
    }

    // MARK: - Header & Scope Bars

    private var headerBar: some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text("Skill Marketplace", bundle: .module)
                    .themedFont(.base, weight: .semibold)
                Text("Install skills from remote Git/HTTPS marketplaces. Skills from other agent tools on this Mac are imported through Settings > General > Import from Other Agents.", bundle: .module)
                    .themedFont(.small)
                    .foregroundStyle(.appSecondary)
            }
            Spacer()
            Button {
                dismiss()
            } label: { Text("Close", bundle: .module) }
                .appAction(.quiet, size: .small)
                .keyboardShortcut(.cancelAction)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 12)
        .background(.appPage)
    }

    private var scopeBar: some View {
        HStack {
            // Was a bare button floating between the header and this bar.
            Button { showsSources = true } label: { Text("Manage sources", bundle: .module) }
                .appAction(.secondary, size: .small)
            Spacer()

            Text("Target Scope:", bundle: .module)
                .themedFont(.small, weight: .semibold)
            AppSegmentedPicker(selection: $importToProjectScope, label: Text("Scope", bundle: .module), overflow: .stacked) {
                [
                    AppSegment(AppStrings.localized("User Scope (~/.turbospark/skills)"), value: false),
                    AppSegment(AppStrings.localized("Project Scope (.turbospark/skills)"), value: true),
                ]
            }
            .disabled(project == nil && !importToProjectScope)
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 8)
        .background(.appSurface)
    }

    // MARK: - Remote Marketplace Content

    private var remoteMarketplaceContent: some View {
        VStack(spacing: 0) {
            // Search / fetch bar
            HStack(spacing: 10) {
                TextField(text: $remoteInput, prompt: Text("GitHub repo (owner/name), Git URL, or HTTPS marketplace.json", bundle: .module)) {
                    Text("GitHub repo (owner/name), Git URL, or HTTPS marketplace.json", bundle: .module)
                }
                .focused($isInputFocused)
                .labelsHidden()
                .textFieldStyle(.roundedBorder)
                    .themedFont(.base)

                // The title stays put so the button keeps its size; the bar
                // sits beside it while the fetch runs.
                if isFetchingRemote {
                    AppProgressBar(value: nil, label: Text("Loading...", bundle: .module), size: .compact)
                        .frame(minWidth: 32, idealWidth: 48, maxWidth: 64)
                }
                Button(action: { fetchRemoteMarketplace() }) {
                    Text("Fetch", bundle: .module)
                }
                .appAction(.primary)
                .disabled(remoteInput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || isFetchingRemote)
                .keyboardShortcut(.defaultAction)
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 12)
            .background(.appSurface)

            Rectangle()
                .fill(.appBorder)
                .frame(height: 1)

            if let error = remoteError {
                VStack(spacing: 8) {
                    Image(systemName: "exclamationmark.triangle")
                        .themedFont(.title2)
                        .foregroundStyle(AppAttention.color)
                    Text(error)
                        .themedFont(.base)
                        .foregroundStyle(.appSecondary)
                        .multilineTextAlignment(.center)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .padding(20)
            } else if let manifest = remoteManifest {
                VStack(alignment: .leading, spacing: 0) {
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(manifest.name)
                                .themedFont(.base, weight: .semibold)
                            if let desc = manifest.description {
                                Text(desc)
                                    .themedFont(.small)
                                    .foregroundStyle(.appSecondary)
                            }
                        }
                        Spacer()
                        Text("Skills available: \(manifest.skills.count)", bundle: .module)
                            .themedFont(.tiny)
                            .foregroundStyle(.appSecondary)
                    }
                    .padding(.horizontal, 20)
                    .padding(.vertical, 10)
                    .background(.appPage)

                    if let remoteSource {
                        FetchedSourceSaveBar(
                            model: model, source: remoteSource, kind: .skills,
                            projectID: importToProjectScope ? capturedProjectID : nil,
                            suggestedName: manifest.name)
                            .id("\(manifest.name)|\(String(describing: remoteSource))")
                    }

                    Rectangle()
                        .fill(.appBorder)
                        .frame(height: 1)

                    if manifest.skills.isEmpty {
                        AppEmptyState(
                            systemImage: "wand.and.stars",
                            title: Text("No Skills Installed", bundle: .module)
                        )
                        .padding(.top, 40)
                    } else {
                        List(manifest.skills) { entry in
                            HStack(spacing: 12) {
                                VStack(alignment: .leading, spacing: 2) {
                                    HStack {
                                        Text(entry.name)
                                            .themedFont(.small, weight: .semibold)
                                        if let v = entry.version {
                                            Text(v)
                                                .themedFont(.tiny)
                                                .foregroundStyle(.appSecondary)
                                        }
                                        if let cat = entry.category {
                                            Text(cat)
                                                .themedFont(.tiny)
                                                .padding(.horizontal, 6)
                                                .padding(.vertical, 1)
                                                .background(.appAccent.opacity(0.12))
                                                .clipShape(Capsule())
                                        }
                                    }
                                    Text(entry.description)
                                        .themedFont(.small)
                                        .foregroundStyle(.appSecondary)
                                }

                                Spacer()

                                let isInstalling = installingSkillNames.contains(entry.name)
                                if isInstalling {
                                    AppProgressBar(value: nil, label: Text("Loading...", bundle: .module), size: .compact)
                                        .frame(minWidth: 32, idealWidth: 48, maxWidth: 64)
                                }
                                Button(action: { installRemoteEntry(entry) }) {
                                    Text("Install", bundle: .module)
                                }
                                .appAction(.secondary, size: .small)
                                .disabled(isInstalling)
                            }
                            .padding(.vertical, 4)
                        }
                    }
                }
            } else {
                AppEmptyState(
                    systemImage: "globe.badge.chevron.backward",
                    title: Text("Skill Marketplace", bundle: .module),
                    message: Text("Enter a GitHub repository (e.g. 'whit3rabbit/agent-skills') or direct HTTPS URL to browse and install remote skills.", bundle: .module)
                )
            }
        }
    }

    // MARK: - Actions

    private func fetchRemoteMarketplace(source explicitSource: MarketplaceSource? = nil) {
        let input = remoteInput.trimmingCharacters(in: .whitespacesAndNewlines)
        guard explicitSource != nil || !input.isEmpty else { return }

        isFetchingRemote = true
        remoteError = nil
        remoteManifest = nil
        remoteSource = nil

        let source: MarketplaceSource
        if let explicitSource { source = explicitSource }
        else if input.hasPrefix("http://") || input.hasPrefix("https://") {
            source = .url(url: input, headers: nil)
        } else if input.contains("/") && !input.contains(":") {
            source = .github(repo: input, ref: "main", path: "marketplace.json", sparsePaths: nil)
        } else {
            source = .git(url: input, ref: nil, path: nil, sparsePaths: nil)
        }

        Task {
            do {
                let manifest = try await SkillMarketplaceManager.shared.fetchMarketplace(source: source)
                await MainActor.run {
                    // Fetching never saves the source: the manifest's name is
                    // remote-controlled. The user adds it explicitly below.
                    self.remoteSource = source
                    self.remoteManifest = manifest
                    self.isFetchingRemote = false
                }
            } catch {
                await MainActor.run {
                    self.remoteError = AppStrings.localized("Failed to load marketplace: \(error.localizedDescription)")
                    self.isFetchingRemote = false
                }
            }
        }
    }

    private func installRemoteEntry(_ entry: MarketplaceSkillEntry) {
        guard !importToProjectScope || project?.rootDirectoryURL != nil else {
            model.showToast(AppStrings.localized("The target project no longer exists."), style: .error)
            return
        }
        let targetScope: SkillScope
        let projectURL = importToProjectScope ? project?.rootDirectoryURL : nil
        if importToProjectScope, let path = project?.rootDirectoryPath {
            targetScope = .projectLocal(projectPath: path)
        } else {
            targetScope = .userGlobal
        }

        installingSkillNames.insert(entry.name)
        Task {
            do {
                let skill = try await SkillMarketplaceManager.shared.installSkill(
                    entry: entry,
                    targetScope: targetScope,
                    projectRootURL: projectURL
                )
                await MainActor.run {
                    self.installingSkillNames.remove(entry.name)
                    self.model.reloadSkills()
                    // `SkillScope.label` is fixed English from the model
                    // layer; each value it takes is a catalog key.
                    let scopeName = AppStrings.localized(String.LocalizationValue(targetScope.label))
                    self.model.showToast(
                        AppStrings.localized("Installed '\(skill.name)' to \(scopeName)."), style: .info)
                }
            } catch {
                await MainActor.run {
                    self.installingSkillNames.remove(entry.name)
                    self.model.showToast(
                        AppStrings.localized("Installation failed: \(error.localizedDescription)"), style: .error)
                }
            }
        }
    }
}
