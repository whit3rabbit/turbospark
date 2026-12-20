import SwiftUI

/// What the sidebar draws over the system's material.
///
/// Nothing, for a neutral theme: the split view's own sidebar (Liquid Glass
/// from macOS 26, vibrancy before) is the native look. A theme with a tinted
/// page lays a wash of its color over that, so the sidebar still belongs to
/// it. Turning off the translucent sidebar, Reduce Transparency and Increase
/// Contrast all make it solid.
struct SidebarBackground: ViewModifier {
    @Environment(\.appTheme) private var theme

    func body(content: Content) -> some View {
        content.background {
            TurboSparkTheme.sidebarBackgroundColor(
                isDark: theme.isDark, reduceTransparency: theme.reduceTransparency || theme.isHighContrast)
                .ignoresSafeArea()
        }
    }
}
