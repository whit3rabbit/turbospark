import AppKit
import SwiftUI

// Isolated explicitly: only `body` is isolated by the protocol on the
// macOS 14 SDK (swift/CLAUDE.md Gotcha 45).
/// Projects section in the chat sidebar showing all-chats selector and active projects.
@MainActor
struct ChatSidebarProjectsSectionView: View {
    @Environment(\.appTheme) private var theme
    @ObservedObject var model: AppModel
    @Binding var showingProjectSettingsSheet: Bool
    @Binding var projectBeingEdited: AppProject?
    @Binding var projectForMcpSettings: AppProject?
    @State private var hoveredProjectID: UUID?
    @State private var projectPendingDeletion: AppProject?

    private var projectActionSize: CGFloat { theme.sidebarActionSize }

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            AppAdaptiveHeader {
                Text("Projects", bundle: .module)
                    .font(theme.ui(.small, weight: .semibold))
                    .foregroundStyle(.appSecondary)
                    .accessibilityAddTraits(.isHeader)
            } actions: {
                Button {
                    projectBeingEdited = nil
                    showingProjectSettingsSheet = true
                } label: {
                    Label { Text("Add Project", bundle: .module) } icon: { Image(systemName: "plus") }
                        .labelStyle(.iconOnly)
                        .font(theme.ui(.small))
                        .foregroundStyle(.appSecondary)
                }
                .buttonStyle(.borderless)
                .help(Text("Add Project", bundle: .module))
                .accessibilityLabel(Text("Add Project", bundle: .module))
            }
            .padding(.horizontal, 10)
            .padding(.top, 8)
            .padding(.bottom, 2)

            allChatsRow

            ForEach(model.projects) { project in
                projectRow(project)
            }
        }
        .padding(.horizontal, 8)
        .padding(.bottom, 6)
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
            Text("The project '\(project.name)' will be removed. This cannot be undone.", bundle: .module)
        }
    }

    private var allChatsRow: some View {
        let isSelected = model.selectedProjectID == nil
        return Button {
            model.selectProject(id: nil)
        } label: {
            HStack(spacing: 8) {
                Image(systemName: isSelected ? "folder.fill" : "folder")
                    .font(theme.ui(.small))
                    .foregroundStyle(isSelected ? theme.accent : theme.secondaryText)
                    .accessibilityHidden(true)
                Text("All Chats", bundle: .module)
                    .font(theme.ui(.label, weight: isSelected ? .semibold : nil))
                    .foregroundStyle(.appText)
                Spacer()
                Text(verbatim: "\(model.chats.count)")
                    .font(theme.ui(.small))
                    .foregroundStyle(.appSecondary)
                    .accessibilityLabel(Text("\(model.chats.count) local chats", bundle: .module))
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 6)
            .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .background(
            theme.sidebarRowFill(isSelected: isSelected, isHovered: false),
            in: RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous)
        )
        .help(Text("All Chats", bundle: .module))
        .accessibilityLabel(Text("All Chats", bundle: .module))
        .accessibilityValue(Text("\(model.chats.count) local chats", bundle: .module))
        .accessibilityAddTraits(isSelected ? [.isButton, .isSelected] : .isButton)
    }

    private func projectRow(_ project: AppProject) -> some View {
        let isSelected = model.selectedProjectID == project.id
        let showsActions = hoveredProjectID == project.id || isSelected

        return HStack(spacing: 4) {
            Button {
                model.chooseProjectForTask(id: project.id)
            } label: {
                HStack(spacing: 8) {
                    Image(systemName: isSelected ? "folder.fill.badge.gearshape" : "folder.badge.gearshape")
                        .font(theme.ui(.small))
                        .foregroundStyle(isSelected ? theme.accent : theme.secondaryText)
                        .accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(project.name)
                            .font(theme.ui(.label, weight: isSelected ? .semibold : nil))
                            .foregroundStyle(.appText)
                            .lineLimit(1)
                        Text(LocalizedStringKey(project.agentType.label), bundle: .module)
                            .font(theme.ui(.small))
                            .foregroundStyle(.appSecondary)
                    }
                    Spacer(minLength: 0)
                }
                .padding(.leading, 9)
                .padding(.vertical, 6)
                .contentShape(.rect)
            }
            .buttonStyle(.plain)
            .help(Text("Switch to \(project.name)", bundle: .module))
            .accessibilityLabel(Text("Project: \(project.name)", bundle: .module))
            .accessibilityValue(Text(LocalizedStringKey(project.agentType.label), bundle: .module))
            .accessibilityAddTraits(isSelected ? [.isButton, .isSelected] : .isButton)

            if showsActions {
                Button {
                    model.createChat(projectID: project.id)
                } label: {
                    Image(systemName: "plus")
                        .font(theme.ui(.small, weight: .semibold))
                        .foregroundStyle(.appSecondary)
                        .frame(width: projectActionSize, height: projectActionSize)
                        .contentShape(Circle())
                }
                .buttonStyle(.plain)
                .help(Text("New chat", bundle: .module))
                .accessibilityLabel(Text("New chat", bundle: .module))
            }

            Menu {
                Button {
                    model.createChat(projectID: project.id)
                } label: {
                    Label { Text("New Chat", bundle: .module) } icon: { Image(systemName: "plus") }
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
                    .frame(width: projectActionSize, height: projectActionSize)
                    .contentShape(Circle())
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .fixedSize()
            .help(Text("Project actions for \(project.name)", bundle: .module))
            // Always reachable from VoiceOver, even though sighted users
            // only see the button when hovering or when the row is selected.
            .accessibilityLabel(Text("Project actions for \(project.name)", bundle: .module))
            .opacity(showsActions ? 1 : 0)
            .padding(.trailing, 4)
        }
        .background(
            theme.sidebarRowFill(isSelected: isSelected, isHovered: hoveredProjectID == project.id),
            in: RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous)
        )
        .onHover { isHovering in
            hoveredProjectID = isHovering ? project.id : nil
        }
    }
}
