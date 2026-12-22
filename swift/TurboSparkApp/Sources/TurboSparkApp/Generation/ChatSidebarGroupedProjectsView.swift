import AppKit
import SwiftUI

// Isolated explicitly: only body is isolated by the protocol on the
// macOS 14 SDK (swift/CLAUDE.md Gotcha 45).
/// Hierarchical view grouping projects and their child tasks matching the sidebar reference design.
@MainActor
struct ChatSidebarGroupedProjectsView: View {
    @Environment(\.appTheme) private var theme
    @Environment(\.locale) private var locale
    @ObservedObject var model: AppModel
    let searchText: String
    @Binding var showingProjectSettingsSheet: Bool
    @Binding var projectBeingEdited: AppProject?
    @Binding var projectForMcpSettings: AppProject?
    @Binding var chatBeingRenamed: AppChat?
    @Binding var renameText: String
    @Binding var chatPendingDeletion: AppChat?
    @Binding var chatForSystemPrompt: AppChat?

    @State private var expandedProjectIDs: Set<UUID> = []
    @State private var collapsedProjectIDs: Set<UUID> = []
    @State private var isUnorganizedCollapsed = false
    @State private var hoveredProjectID: UUID?
    @State private var projectPendingDeletion: AppProject?
    @State private var hoveredChatID: UUID?

    private var actionButtonSize: CGFloat { theme.sidebarActionSize }
    private let defaultTaskLimit = 5

    var body: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 10) {
                if model.projects.isEmpty {
                    Button {
                        projectBeingEdited = nil
                        showingProjectSettingsSheet = true
                    } label: {
                        Label { Text("Add Project", bundle: .module) } icon: { Image(systemName: "folder.badge.plus") }
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .buttonStyle(SidebarActionButtonStyle())
                    .disabled(model.isRunning || model.submitting || model.pendingToolCall != nil)
                    .help(model.isRunning || model.submitting || model.pendingToolCall != nil
                        ? Text("Cannot save project while generation or tool execution is active", bundle: .module)
                        : Text("Add Project", bundle: .module))
                }
                if filteredProjects.isEmpty && unorganizedChats.isEmpty && !trimmedSearch.isEmpty {
                    emptyState
                } else {
                    ForEach(filteredProjects) { project in
                        projectSection(project)
                    }

                    if !unorganizedChats.isEmpty {
                        unorganizedSection
                    }
                }
            }
            .padding(.horizontal, SidebarMetrics.gutter)
            .padding(.top, 8)
            .padding(.bottom, 12)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        // Deleting a project drops its configuration with no way back, and
        // the menu item sits directly under Reveal in Finder.
        .alert(
            Text("Delete Project", bundle: .module),
            isPresented: Binding(
                get: { projectPendingDeletion != nil },
                set: { if !$0 { projectPendingDeletion = nil } }),
            presenting: projectPendingDeletion
        ) { project in
            Button(role: .destructive) {
                model.deleteProject(id: project.id)
            } label: {
                Text("Delete Project", bundle: .module)
            }
            Button(role: .cancel) {} label: {
                Text("Cancel", bundle: .module)
            }
        } message: { project in
            Text(verbatim: project.name)
        }
    }

    // MARK: - Filtered Data

    private var trimmedSearch: String {
        searchText.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private var filteredProjects: [AppProject] {
        if trimmedSearch.isEmpty {
            return model.projects
        }
        return model.projects.filter { project in
            if project.name.localizedCaseInsensitiveContains(trimmedSearch) {
                return true
            }
            // Check if any chat in this project matches the query. Ghost
            // and archived rows are excluded for the same reason `tasks`
            // excludes them: a match only counts if the chat is one the
            // list would actually show.
            return model.chats.contains { chat in
                chat.projectID == project.id && !chat.isGhost && !chat.isArchived &&
                    (chat.title.localizedCaseInsensitiveContains(trimmedSearch) ||
                     chat.preview.localizedCaseInsensitiveContains(trimmedSearch))
            }
        }
    }

    private func tasks(for projectID: UUID) -> [AppChat] {
        // Ghost and archived rows are NOT ordinary tasks: a ghost's row
        // must be reachable only through `enterGhostChat`, and archived
        // chats live behind the archive disclosure, not the project lists.
        // The Chat tab reads `filteredChats` for the same reason.
        let allTasks = AppChat.sortedForSidebar(
            model.chats.filter {
                $0.projectID == projectID && !$0.isGhost && !$0.isArchived
            })

        if trimmedSearch.isEmpty {
            return allTasks
        }

        // If project name matched, show all or matching tasks
        let project = model.projects.first { $0.id == projectID }
        if let project, project.name.localizedCaseInsensitiveContains(trimmedSearch) {
            return allTasks
        }

        return allTasks.filter {
            $0.title.localizedCaseInsensitiveContains(trimmedSearch) ||
            $0.preview.localizedCaseInsensitiveContains(trimmedSearch)
        }
    }

    private var unorganizedChats: [AppChat] {
        let chats = AppChat.sortedForSidebar(
            model.chats.filter { $0.projectID == nil && !$0.isGhost && !$0.isArchived })

        if trimmedSearch.isEmpty {
            return chats
        }

        return chats.filter {
            $0.title.localizedCaseInsensitiveContains(trimmedSearch) ||
            $0.preview.localizedCaseInsensitiveContains(trimmedSearch)
        }
    }

    // MARK: - Project Section

    private func projectSection(_ project: AppProject) -> some View {
        let isProjectSelected = model.selectedProjectID == project.id
        let projectTasks = tasks(for: project.id)
        let isCollapsed = collapsedProjectIDs.contains(project.id) && trimmedSearch.isEmpty
        let isExpanded = expandedProjectIDs.contains(project.id) || !trimmedSearch.isEmpty
        let visibleTasks = isExpanded ? projectTasks : Array(projectTasks.prefix(defaultTaskLimit))
        let hasMore = projectTasks.count > defaultTaskLimit && trimmedSearch.isEmpty

        return VStack(alignment: .leading, spacing: 2) {
            projectHeaderRow(project, isSelected: isProjectSelected, isCollapsed: isCollapsed)

            if !isCollapsed {
                if projectTasks.isEmpty {
                    Text("No tasks yet", bundle: .module)
                        .font(theme.ui(.small))
                        .foregroundStyle(.appSecondary)
                        .padding(.leading, SidebarMetrics.rowInset + 18)
                        .padding(.vertical, 4)
                } else {
                    VStack(alignment: .leading, spacing: 1) {
                        ForEach(visibleTasks) { chat in
                            taskRow(chat, project: project)
                        }

                        if hasMore {
                            Button {
                                toggleExpansion(for: project.id)
                            } label: {
                                (isExpanded ? Text("Show less", bundle: .module) : Text("Show more", bundle: .module))
                                    .font(theme.ui(.small, weight: .medium))
                                    .foregroundStyle(.appSecondary)
                                    .padding(.leading, SidebarMetrics.rowInset + 18)
                                    .padding(.vertical, 4)
                                    .contentShape(.rect)
                            }
                            .buttonStyle(.plain)
                            .help((isExpanded ? Text("Show less", bundle: .module) : Text("Show more", bundle: .module)))
                        }
                    }
                }
            }
        }
    }

    private func projectHeaderRow(_ project: AppProject, isSelected: Bool, isCollapsed: Bool) -> some View {
        let isHovered = hoveredProjectID == project.id
        let showsActions = isHovered || isSelected

        return HStack(spacing: 4) {
            Button {
                TSMotion.animate(TSMotion.select) {
                    if collapsedProjectIDs.contains(project.id) {
                        collapsedProjectIDs.remove(project.id)
                    } else {
                        collapsedProjectIDs.insert(project.id)
                    }
                }
            } label: {
                Image(systemName: isCollapsed ? "chevron.right" : "chevron.down")
                    .font(theme.ui(.micro, weight: .semibold))
                    .foregroundStyle(.appSecondary)
                    .frame(width: 14, height: 18)
                    .contentShape(.rect)
            }
            .buttonStyle(.plain)
            .accessibilityLabel(Text("Project: \(project.name)", bundle: .module))

            Button {
                model.selectProject(id: project.id)
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: isSelected ? "folder.fill" : "folder")
                        .font(theme.ui(.small))
                        .foregroundStyle(isSelected ? theme.accentText : theme.secondaryText)
                        .accessibilityHidden(true)

                    Text(project.name)
                        .font(theme.ui(.label, weight: isSelected ? .semibold : .medium))
                        .foregroundStyle(isSelected ? theme.foreground : theme.secondaryText)
                        .lineLimit(1)

                    Spacer(minLength: 0)
                }
                .contentShape(.rect)
            }
            .buttonStyle(.plain)
            .help(Text("Switch to \(project.name)", bundle: .module))
            .accessibilityLabel(Text("Project: \(project.name)", bundle: .module))
            .accessibilityAddTraits(isSelected ? [.isButton, .isSelected] : .isButton)

            if showsActions {
                Button {
                    model.createChat(projectID: project.id)
                } label: {
                    Image(systemName: "plus")
                        .font(theme.ui(.small, weight: .medium))
                        .foregroundStyle(.appSecondary)
                        .frame(width: actionButtonSize, height: actionButtonSize)
                        .contentShape(Circle())
                }
                .buttonStyle(.plain)
                .help(Text("New Task", bundle: .module))
                .accessibilityLabel(Text("New Task", bundle: .module))

                Menu {
                    Button {
                        model.createChat(projectID: project.id)
                    } label: {
                        Label { Text("New Task", bundle: .module) } icon: { Image(systemName: "plus") }
                    }
                    Button {
                        model.openWorkspaceTab(projectID: project.id)
                    } label: {
                        Label { Text("Open in New Tab", bundle: .module) } icon: { Image(systemName: "rectangle.on.rectangle") }
                    }
                    Divider()
                    Button {
                        projectBeingEdited = project
                        showingProjectSettingsSheet = true
                    } label: {
                        Label { Text("Project Settings", bundle: .module) } icon: { Image(systemName: "gearshape") }
                    }
                    Button {
                        projectForMcpSettings = project
                    } label: {
                        Label { Text("Manage MCP Servers...", bundle: .module) } icon: { Image(systemName: "server.rack") }
                    }
                    if let path = project.rootDirectoryPath {
                        Button {
                            let url = URL(fileURLWithPath: path)
                            NSWorkspace.shared.activateFileViewerSelecting([url])
                        } label: {
                            Label { Text("Reveal in Finder", bundle: .module) } icon: { Image(systemName: "folder") }
                        }
                    }
                    Divider()
                    Button(role: .destructive) {
                        projectPendingDeletion = project
                    } label: {
                        Label { Text("Delete Project", bundle: .module) } icon: { Image(systemName: "trash") }
                    }
                } label: {
                    Label { Text("Project actions", bundle: .module) } icon: { Image(systemName: "ellipsis") }
                        .labelStyle(.iconOnly)
                        .frame(width: actionButtonSize, height: actionButtonSize)
                        .contentShape(Circle())
                }
                .menuStyle(.borderlessButton)
                .menuIndicator(.hidden)
                .fixedSize()
                .help(Text("Project actions for \(project.name)", bundle: .module))
                .accessibilityLabel(Text("Project actions for \(project.name)", bundle: .module))
            }
        }
        .padding(.leading, SidebarMetrics.rowInset)
        .padding(.trailing, 4)
        .frame(minHeight: theme.sidebarRowHeight)
        .background(
            theme.sidebarRowFill(isSelected: isSelected, isHovered: isHovered),
            in: RoundedRectangle(cornerRadius: 6, style: .continuous)
        )
        .contentShape(.rect(cornerRadius: 6))
        .onHover { hovering in
            hoveredProjectID = hovering ? project.id : nil
        }
    }

    // MARK: - Task Row

    private func taskRow(_ chat: AppChat, project: AppProject?) -> some View {
        // Humanize shows this list too, and there no chat is the open page.
        let isSelected = chat.id == model.selectedChatID && model.activeSection == .chat
        let isHovered = hoveredChatID == chat.id
        let showsActions = isHovered || isSelected
        let isRecent = isRecentTask(chat.updatedAt)

        return HStack(spacing: 5) {
            Button {
                model.openChat(id: chat.id)
            } label: {
                HStack(spacing: 6) {
                    taskIcon(chat: chat, isSelected: isSelected, isRecent: isRecent)
                        // One width for all three icons, so the titles line up.
                        .frame(width: 14)

                    Text(chat.title)
                        .font(theme.ui(.label, weight: isSelected ? .medium : nil))
                        .foregroundStyle(isSelected ? theme.foreground : theme.secondaryText)
                        .lineLimit(1)

                    Spacer(minLength: 4)

                    Text(MessageTimestampFormatter.compactRelativeString(for: chat.updatedAt, locale: locale))
                        .font(theme.ui(.small))
                        .foregroundStyle(.appSecondary)
                        .lineLimit(1)
                }
                .contentShape(.rect)
            }
            .buttonStyle(.plain)
            .disabled(!model.canOpenChat(id: chat.id))
            // Data only (the chat's own title and a locale-formatted date).
            .help(!model.canOpenChat(id: chat.id)
                ? Text("Cannot start a new chat while generation is running", bundle: .module)
                : Text(verbatim: "\(chat.title) - \(MessageTimestampFormatter.relativeString(for: chat.updatedAt, locale: locale))"))
            .accessibilityLabel(chat.title)
            .accessibilityAddTraits(isSelected ? [.isButton, .isSelected] : .isButton)

            if showsActions {
                Menu {
                    Button {
                        renameText = chat.title
                        chatBeingRenamed = chat
                    } label: {
                        Label { Text("Rename", bundle: .module) } icon: { Image(systemName: "pencil") }
                    }
                    Divider()
                    Button(role: .destructive) {
                        chatPendingDeletion = chat
                    } label: {
                        Label { Text("Delete", bundle: .module) } icon: { Image(systemName: "trash") }
                    }
                } label: {
                    Label { Text("Task actions", bundle: .module) } icon: { Image(systemName: "ellipsis") }
                        .labelStyle(.iconOnly)
                        .frame(width: actionButtonSize, height: actionButtonSize)
                        .contentShape(Circle())
                }
                .menuStyle(.borderlessButton)
                .menuIndicator(.hidden)
                .fixedSize()
                .disabled(model.isRunning)
                .help(model.isRunning
                    ? Text("Cannot start a new chat while generation is running", bundle: .module)
                    : Text("Task actions", bundle: .module))
                .accessibilityLabel(Text("Task actions", bundle: .module))
            }
        }
        // Under the project's folder, past its chevron.
        .padding(.leading, SidebarMetrics.rowInset + 18)
        .padding(.trailing, 4)
        .frame(minHeight: theme.sidebarRowHeight)
        .background(
            theme.sidebarRowFill(isSelected: isSelected, isHovered: isHovered),
            in: RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous)
        )
        .contentShape(.rect(cornerRadius: AppMetrics.controlRadius))
        .onHover { hovering in
            hoveredChatID = hovering ? chat.id : nil
        }
        .contextMenu {
            Button {
                renameText = chat.title
                chatBeingRenamed = chat
            } label: { Text("Rename", bundle: .module) }
            .disabled(model.isRunning)
            Button {
                chatForSystemPrompt = chat
            } label: { Text("Chat System Prompt", bundle: .module) }
            .disabled(model.isRunning)
            Button(role: .destructive) {
                chatPendingDeletion = chat
            } label: { Text("Delete", bundle: .module) }
            .disabled(model.isRunning)
        }
    }

    @ViewBuilder
    private func taskIcon(chat: AppChat, isSelected: Bool, isRecent: Bool) -> some View {
        if model.chatTurnState(for: chat.id) == .generating {
            TaskProgressFlameIcon(size: 11)
        } else if isRecent {
            Image(systemName: "sparkle")
                .font(theme.ui(.small, weight: .medium))
                .foregroundStyle(isSelected ? theme.accent : theme.secondaryText)
                .accessibilityHidden(true)
        } else {
            Circle()
                .fill(theme.secondaryText)
                .frame(width: 4, height: 4)
                .padding(.horizontal, 3)
                .accessibilityHidden(true)
        }
    }

    private func isRecentTask(_ date: Date) -> Bool {
        Date().timeIntervalSince(date) < 86400 // Last 24 hours
    }

    private func toggleExpansion(for projectID: UUID) {
        if expandedProjectIDs.contains(projectID) {
            expandedProjectIDs.remove(projectID)
        } else {
            expandedProjectIDs.insert(projectID)
        }
    }

    // MARK: - Unorganized Section

    private var unorganizedSection: some View {
        let isCollapsed = isUnorganizedCollapsed && trimmedSearch.isEmpty
        return VStack(alignment: .leading, spacing: 2) {
            Button {
                TSMotion.animate(TSMotion.select) {
                    isUnorganizedCollapsed.toggle()
                }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: isCollapsed ? "chevron.right" : "chevron.down")
                        .font(theme.ui(.micro, weight: .semibold))
                        .foregroundStyle(.appSecondary)
                        .frame(width: 14, height: 18)
                        .accessibilityHidden(true)
                    Text("Other Tasks", bundle: .module)
                        .font(theme.ui(.small, weight: .semibold))
                        .foregroundStyle(.appSecondary)
                    Spacer()
                }
                .padding(.horizontal, SidebarMetrics.rowInset)
                .padding(.vertical, 4)
                .contentShape(.rect)
            }
            .buttonStyle(.plain)
            .accessibilityAddTraits(.isHeader)

            if !isCollapsed {
                VStack(alignment: .leading, spacing: 1) {
                    ForEach(unorganizedChats) { chat in
                        taskRow(chat, project: nil)
                    }
                }
            }
        }
    }

    // MARK: - Empty State

    private var emptyState: some View {
        AppEmptyState(
            systemImage: "folder.badge.plus",
            title: Text("No projects match filter", bundle: .module)
        ) {
            Button {
                projectBeingEdited = nil
                showingProjectSettingsSheet = true
            } label: { Text("Add Project", bundle: .module) }
            .buttonStyle(SidebarActionButtonStyle())
            .help(Text("Add Project", bundle: .module))
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 16)
    }
}
