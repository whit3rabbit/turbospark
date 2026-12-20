import SwiftUI

/// The glyph of an empty drop target in the SVG mode, on a quiet tile.
struct HumanizeGlyphTile: View {
    let systemImage: String
    let size: CGFloat
    @Environment(\.appTheme) private var theme

    var body: some View {
        let side = (size * HumanizeMetrics.textScale(theme)).rounded()
        Image(systemName: systemImage)
            .font(theme.ui(.callout, weight: .semibold))
            .foregroundStyle(.appSecondary)
            .frame(width: side, height: side)
            .background(.appElevated,
                        in: RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous))
            .accessibilityHidden(true)
    }
}
