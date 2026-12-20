import Foundation

public enum AppSidebarKind: CaseIterable, Equatable, Sendable {
    case chats
    case inspector
}

public struct AppSidebarControlPresentation: Equatable, Sendable {
    public let systemImage: String
    public let title: String
    public let help: String
    public let accessibilityValue: String

    public init(
        sidebar: AppSidebarKind,
        isVisible: Bool
    ) {
        accessibilityValue = isVisible ? "Visible" : "Hidden"
        switch sidebar {
        case .chats:
            systemImage = "sidebar.left"
            // Collapse/expand, not show/hide: the column is always present,
            // because the sections live in it and navigation must never be
            // hideable. See `AppSidebarView`.
            title = isVisible ? "Collapse sidebar" : "Expand sidebar"
            help = title
        case .inspector:
            systemImage = "sidebar.right"
            // The View menu's command is "Toggle Inspector"; the button uses
            // the same word. "Settings" named the real Settings window here.
            title = isVisible ? "Hide Inspector" : "Show Inspector"
            help = title
        }
    }
}

public enum AppChromeLayout {
    public static let primaryMinimumWidth: CGFloat = 640
    /// The sidebar's opening width, and how far its divider can be dragged.
    public static let sidebarPanelWidth: CGFloat = 260
    public static let sidebarPanelMinimumWidth: CGFloat = 220
    public static let sidebarPanelMaximumWidth: CGFloat = 360
    public static let inspectorWidth: CGFloat = 320
    public static let expandedInspectorWidth: CGFloat = 720
    public static let dividerWidth: CGFloat = 1
    public static let minimumHeight: CGFloat = 640

    public static func inspectorWidth(isExpanded: Bool) -> CGFloat {
        isExpanded ? expandedInspectorWidth : inspectorWidth
    }

    /// Width of the icon rail that stands in for a collapsed sidebar.
    public static let navigationRailWidth: CGFloat = 52

    /// Total width of the left chrome: the unified sidebar when expanded, or
    /// the compact icon rail when collapsed.
    public static func leftChromeWidth(isPanelVisible: Bool) -> CGFloat {
        isPanelVisible ? sidebarPanelWidth : navigationRailWidth
    }
    /// Height of a right-hand pane's own header row.
    public static let paneHeaderHeight: CGFloat = 40
    /// Height of the bottom status strip carrying memory and throughput.
    public static let statusBarHeight: CGFloat = 26
}
