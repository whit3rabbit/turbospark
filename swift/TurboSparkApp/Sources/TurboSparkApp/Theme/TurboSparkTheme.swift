import AppKit
import SwiftUI

/// Chrome colors, resolved for a mode.
///
/// **Every accessor here used to branch on `NSApp.effectiveAppearance`**, which
/// is an APPLICATION-level property and is not moved by SwiftUI's
/// `.preferredColorScheme`. Setting the app to Light on a dark system therefore
/// drew light chrome out of `darkConfig`: dark accent, dark background, dark
/// contrast. `AppearanceSettingsPaneView` had always derived the same question
/// correctly from `manager.appearance` plus `\.colorScheme`, so the two
/// disagreed and only the settings pane was right.
///
/// The `isDark`-taking methods are the real ones. The static properties are
/// kept as wrappers so the ~47 files already calling them did not all have to
/// move at once, and they resolve through `AppearanceManager.appearance`
/// rather than through `NSApp`, which fixes the forced-Light and forced-Dark
/// cases. They cannot see the SYSTEM scheme, so the `.system` case still falls
/// back to reading the effective appearance: prefer `\.appTheme` in any view
/// that can, and reach for these only from a non-view context.
@MainActor
public enum TurboSparkTheme {
    /// The mode to draw in, for a caller with no `\.colorScheme` in scope.
    private static var resolvedIsDark: Bool {
        switch AppearanceManager.shared.appearance {
        case .light: return false
        case .dark: return true
        case .system: return NSApp.effectiveAppearance.name.rawValue.lowercased().contains("dark")
        }
    }

    // MARK: - Mode-explicit accessors

    public static func accentColor(isDark: Bool) -> Color {
        AppearanceManager.shared.activeAccentColor(isDark: isDark)
    }

    /// The theme's own background, unmodified. Every "elevated" accessor
    /// below is a step OFF this value rather than off a system material, so
    /// a card, a bar or a hairline always reads as belonging to the same
    /// palette instead of falling back to whatever `.controlBackgroundColor`
    /// happens to render as -- which does not move when the theme's
    /// background hex changes, and is why a themed dark-navy install still
    /// drew system-neutral-gray boxes with no visible separation between
    /// them (2026-09-08).
    public static func pageBackgroundColor(isDark: Bool) -> Color {
        AppearanceManager.shared.activeBackgroundColor(isDark: isDark)
    }

    /// Blends `base` toward white (dark mode: lighter, "raised") or black
    /// (light mode: darker, "raised") by `fraction`. `NSColor.blended` is
    /// AppKit's own and predates `Color.mix(with:by:)`, which the macOS 14
    /// SDK this app still targets does not have at all -- `#available` gates
    /// execution, not symbol resolution, so a guarded call to it fails to
    /// compile on that SDK rather than merely failing at runtime.
    nonisolated private static func elevate(_ base: Color, isDark: Bool, by fraction: CGFloat) -> Color {
        guard let baseSRGB = NSColor(base).usingColorSpace(.sRGB) else { return base }
        let mixColor = isDark ? NSColor.white : NSColor.black
        guard let mixSRGB = mixColor.usingColorSpace(.sRGB),
            let blended = baseSRGB.blended(withFraction: fraction, of: mixSRGB)
        else {
            return base
        }
        return Color(nsColor: blended)
    }

    public static func sidebarBackgroundColor(isDark: Bool, reduceTransparency: Bool = false) -> Color {
        let config = AppearanceManager.shared.activeConfig(isDark: isDark)
        let page = pageBackgroundColor(isDark: isDark)
        let elevated = elevate(page, isDark: isDark, by: isDark ? 0.025 : 0.06)
        guard config.translucentSidebar, !reduceTransparency else { return elevated }
        return page.isNeutral ? .clear : elevated.opacity(0.55)
    }

    // MARK: - Ambient accessors

    /// Adaptive brand accent color resolved dynamically from active appearance settings.
    public static var accentColor: Color { accentColor(isDark: resolvedIsDark) }

    public static var accentNSColor: NSColor { NSColor(accentColor) }

    public static var pageBackgroundColor: Color { pageBackgroundColor(isDark: resolvedIsDark) }

    public static var sidebarBackgroundColor: Color { sidebarBackgroundColor(isDark: resolvedIsDark) }
}
