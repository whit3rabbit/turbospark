import AppKit
import SwiftUI

extension ResolvedAppTheme {
    private func blendedSurface(_ fraction: Double) -> Color {
        let base = NSColor(background).usingColorSpace(.sRGB) ?? .windowBackgroundColor
        let ink = NSColor(foreground).usingColorSpace(.sRGB) ?? .textColor
        return Color(nsColor: base.blended(withFraction: fraction, of: ink) ?? base)
    }
    /// One ladder: page, surface, elevated. The fill carries the structure and
    /// the border only finishes its edge, the way AppKit draws a group box.
    public var surface: Color { blendedSurface(0.04) }
    public var elevatedSurface: Color { blendedSurface(0.07) }
    /// The user's own message. A wash of the accent over the page: strong
    /// enough to tell whose words these are, light enough that body text on it
    /// keeps the contrast it has on a card. Increase Contrast drops the tint
    /// for the plain surface, and the bubble draws a border instead.
    public var bubble: Color {
        guard !isHighContrast else { return surface }
        return Color(hex: AppContrast.blend(backgroundHex, toward: accentHex, isDark ? 0.18 : 0.10)) ?? surface
    }
    /// 0.66 in light mode failed AA on the Sandstone and Forest presets.
    public var secondaryText: Color {
        foreground.opacity(isHighContrast ? 0.96 : (contrast > 70 ? 0.9 : (isDark ? 0.62 : 0.70)))
    }
    public var border: Color { foreground.opacity(isHighContrast ? 0.75 : (isDark ? 0.11 : 0.10)) }
    /// The fill of a sidebar row, in the navigation list and in every section
    /// panel under it. Neutral like Finder's: the accent marks the symbol.
    public func sidebarRowFill(isSelected: Bool, isHovered: Bool) -> Color {
        if isSelected { return foreground.opacity(isHighContrast ? 0.24 : 0.11) }
        return foreground.opacity(isHovered ? 0.05 : 0)
    }
    /// The one accent wash, behind a selected or live item. `selection` is
    /// the stronger fill for the item that has the focus.
    public var accentTint: Color { accent.opacity(isHighContrast ? 0.28 : 0.14) }
    public var selection: Color { accent.opacity(isHighContrast ? (isDark ? 0.45 : 0.30) : (isDark ? 0.25 : 0.12)) }
}

/// Environment-aware styles work even in leaves without an explicit theme property.
public struct AppThemeColor: ShapeStyle {
    enum Role {
        case page, surface, elevated, bubble, text, secondary, border, accent, accentText, accentTint
        case success, warning, danger, successTint, warningTint, dangerTint
        case category(Int), categoryText(Int)
    }
    var role: Role
    var alpha: Double = 1
    public func opacity(_ value: Double) -> AppThemeColor { var copy = self; copy.alpha *= value; return copy }
    public func resolve(in environment: EnvironmentValues) -> Color {
        let theme = environment.appTheme
        let color: Color
        switch role {
        case .page: color = theme.background
        case .surface: color = theme.surface
        case .elevated: color = theme.elevatedSurface
        case .bubble: color = theme.bubble
        case .text: color = theme.foreground
        case .secondary: color = theme.secondaryText
        case .border: color = theme.border
        case .accent: color = theme.accent
        case .accentText: color = theme.accentText
        case .accentTint: color = theme.accentTint
        case .success: color = theme.success
        case .warning: color = theme.warning
        case .danger: color = theme.danger
        case .successTint: color = theme.successTint
        case .warningTint: color = theme.warningTint
        case .dangerTint: color = theme.dangerTint
        case .category(let slot): color = theme.category(slot)
        case .categoryText(let slot): color = theme.categoryText(slot)
        }
        switch role {
        case .page, .surface, .elevated, .bubble:
            return color.opacity(theme.surfaceOpacity(alpha))
        case .text, .secondary, .border, .accent, .accentText, .accentTint, .success, .warning, .danger,
             .successTint, .warningTint, .dangerTint, .category, .categoryText:
            return color.opacity(alpha)
        }
    }
}

public extension ShapeStyle where Self == AppThemeColor {
    static var appPage: AppThemeColor { .init(role: .page) }
    static var appSurface: AppThemeColor { .init(role: .surface) }
    static var appElevated: AppThemeColor { .init(role: .elevated) }
    /// The user's message bubble (`ResolvedAppTheme.bubble`).
    static var appBubble: AppThemeColor { .init(role: .bubble) }
    static var appText: AppThemeColor { .init(role: .text) }
    static var appSecondary: AppThemeColor { .init(role: .secondary) }
    static var appBorder: AppThemeColor { .init(role: .border) }
    static var appAccent: AppThemeColor { .init(role: .accent) }
    /// The accent where it is text or a glyph, moved far enough to clear 4.5:1.
    static var appAccentText: AppThemeColor { .init(role: .accentText) }
    /// The one accent wash behind a selected, live or informational item.
    static var appAccentTint: AppThemeColor { .init(role: .accentTint) }
    static var appSuccess: AppThemeColor { .init(role: .success) }
    static var appWarning: AppThemeColor { .init(role: .warning) }
    static var appDanger: AppThemeColor { .init(role: .danger) }
    /// 14% washes for a status badge or row background.
    static var appSuccessTint: AppThemeColor { .init(role: .successTint) }
    static var appWarningTint: AppThemeColor { .init(role: .warningTint) }
    static var appDangerTint: AppThemeColor { .init(role: .dangerTint) }
    /// A hue that names a category (`AppCategoricalPalette`), never a state.
    static func appCategory(_ slot: Int) -> AppThemeColor { .init(role: .category(slot)) }
    static func appCategoryText(_ slot: Int) -> AppThemeColor { .init(role: .categoryText(slot)) }
}
