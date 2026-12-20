import AppKit
import SwiftUI

extension LayoutDirection {
    /// The direction the title bar is drawn in, fixed when the process
    /// launches. A language of the other direction picked since then mirrors
    /// what is in each column, but the columns stay with the title bar:
    /// otherwise the title sits over the sidebar and the toolbar overflows.
    /// A relaunch, which the app suggests, mirrors both.
    @MainActor static var window: LayoutDirection {
        NSApp?.userInterfaceLayoutDirection == .rightToLeft ? .rightToLeft : .leftToRight
    }
}
