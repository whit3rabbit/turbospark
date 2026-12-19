import AppKit
import SwiftUI

extension ResolvedAppTheme {
    private func blendedSurface(_ fraction: Double) -> Color {
        let base = NSColor(background).usingColorSpace(.sRGB) ?? .windowBackgroundColor
        let ink = NSColor(foreground).usingColorSpace(.sRGB) ?? .textColor
        return Color(nsColor: base.blended(withFraction: fraction, of: ink) ?? base)
    }
    public var surface: Color { blendedSurface(isDark ? 0.055 : 0.025) }
    public var elevatedSurface: Color { blendedSurface(isDark ? 0.09 : 0.05) }
    public var secondaryText: Color { foreground.opacity(isHighContrast ? 0.96 : (contrast > 70 ? 0.9 : 0.75)) }
    public var border: Color { foreground.opacity(isHighContrast ? 0.75 : (0.12 + contrast / 500)) }
    public var selection: Color { accent.opacity(isHighContrast ? (isDark ? 0.45 : 0.30) : (isDark ? 0.25 : 0.12)) }
}

/// Environment-aware styles work even in leaves without an explicit theme property.
public struct AppThemeColor: ShapeStyle {
    enum Role {
        case page, surface, elevated, text, secondary, border, accent, accentText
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
        case .text: color = theme.foreground
        case .secondary: color = theme.secondaryText
        case .border: color = theme.border
        case .accent: color = theme.accent
        case .accentText: color = theme.accentText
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
        case .page, .surface, .elevated:
            return color.opacity(theme.surfaceOpacity(alpha))
        case .text, .secondary, .border, .accent, .accentText, .success, .warning, .danger,
             .successTint, .warningTint, .dangerTint, .category, .categoryText:
            return color.opacity(alpha)
        }
    }
}

public extension ShapeStyle where Self == AppThemeColor {
    static var appPage: AppThemeColor { .init(role: .page) }
    static var appSurface: AppThemeColor { .init(role: .surface) }
    static var appElevated: AppThemeColor { .init(role: .elevated) }
    static var appText: AppThemeColor { .init(role: .text) }
    static var appSecondary: AppThemeColor { .init(role: .secondary) }
    static var appBorder: AppThemeColor { .init(role: .border) }
    static var appAccent: AppThemeColor { .init(role: .accent) }
    /// The accent where it is text or a glyph. Light mode darkens it to clear 4.5:1.
    static var appAccentText: AppThemeColor { .init(role: .accentText) }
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
