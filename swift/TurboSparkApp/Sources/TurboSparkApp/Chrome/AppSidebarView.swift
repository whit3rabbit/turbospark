import SwiftUI

/// The unified expanded sidebar: labeled workspace navigation, the active
/// section's content (chats, projects, or sub-modes), and the profile/settings
/// footer. Both the split view's sidebar and the OC-06 hover peek render this
/// view. Collapsing the sidebar leaves `NavigationRailView` in the detail
/// column, so top-level navigation is never stranded.
@MainActor
struct SidebarPanelSurface: View {
    @Environment(\.appTheme) private var theme
    @ObservedObject var model: AppModel

    var body: some View {
        VStack(spacing: 0) {
            // First in every section, so a row never moves under the pointer
            // when the section changes. Section content goes below it.
            SidebarNavigationList(model: model)
            if model.activeSection.hasSidebarPanel {
                SidebarDivider()
                sectionPanel
            } else {
                Spacer(minLength: 0)
            }

            SidebarFooterView(model: model)
        }
        .font(theme.ui(.small))
        .foregroundStyle(.appText)
        .frame(maxHeight: .infinity)
    }

    @ViewBuilder
    private var sectionPanel: some View {
        switch model.activeSection {
        case .chat:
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
