import SwiftUI

/// The expanded sidebar: the mode selector, the active section's content
/// (chats, projects, or sub-modes), the tools, and the profile footer. Both the split view's sidebar and the OC-06 hover peek render this
/// view. Collapsing the sidebar leaves `NavigationRailView` in the detail
/// column, so top-level navigation is never stranded.
@MainActor
struct SidebarPanelSurface: View {
    @Environment(\.appTheme) private var theme
    @ObservedObject var model: AppModel

    var body: some View {
        VStack(spacing: 0) {
            // The selector above and the tools below hold their place in every
            // section, so nothing moves under the pointer when it changes.
            // Section content goes between them.
            SidebarModeSelector(model: model)
            if model.activeSection.hasSidebarPanel {
                sectionPanel
            } else {
                Spacer(minLength: 0)
            }

            SidebarDivider()
            SidebarToolStrip(model: model)
            SidebarFooterView(model: model)
        }
        .font(theme.ui(.label))
        .foregroundStyle(.appText)
        .frame(maxHeight: .infinity)
    }

    @ViewBuilder
    private var sectionPanel: some View {
        switch model.activeSection {
        case .chat, .humanize:
            ChatSidebarView(model: model)
        case .audio:
            AudioSidebarPanel(model: model, controller: model.audioWorkspace)
        case .images:
            ImagesSidebarPanel(model: model)
        case .modelManager, .modelHub:
            InstalledSidebarPanel(model: model)
        case .server:
            APISidebarPanel(model: model)
        default:
            EmptyView()
        }
    }
}
