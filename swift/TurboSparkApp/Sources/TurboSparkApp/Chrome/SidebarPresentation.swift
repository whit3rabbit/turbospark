import SwiftUI

/// The sidebar's one text edge: every row, heading and tool starts its content
/// at `gutter` + `rowInset`.
enum SidebarMetrics {
    /// Gap between the sidebar's edge and a row's selected fill.
    static let gutter: CGFloat = 8
    /// Gap between that fill's edge and the row's content.
    static let rowInset: CGFloat = 8
    /// Width a row's glyph is centered in, so titles line up under it.
    static let glyphWidth: CGFloat = 18
}

extension ResolvedAppTheme {
    /// Layout follows the same resolved size as text, including the user's
    /// font size, Text Size preference, and accessibility scaling.
    var sidebarScale: CGFloat { max(1, uiFontDescriptor.size / AppFontCatalog.defaultUISize) }
    var sidebarRowHeight: CGFloat { 28 * sidebarScale }
    var sidebarActionSize: CGFloat { 24 * sidebarScale }
}

struct SidebarDivider: View {
    var body: some View {
        Rectangle()
            .fill(.appBorder)
            .frame(height: 0.5)
            .accessibilityHidden(true)
    }
}

/// Shared by primary sidebar actions so platform button defaults cannot
/// make an empty-state action larger than the rows beside it.
struct SidebarActionButtonStyle: ButtonStyle {
    @Environment(\.appTheme) private var theme
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(theme.ui(.label, weight: .medium))
            .foregroundStyle(.appText)
            .padding(.horizontal, SidebarMetrics.rowInset)
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, minHeight: theme.sidebarRowHeight, alignment: .leading)
            .background(theme.foreground.opacity(configuration.isPressed ? 0.16 : 0.07),
                        in: RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous))
            .contentShape(RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous))
            .opacity(isEnabled ? 1 : 0.5)
    }
}

