import SwiftUI

/// The hues that tell categories apart: chart series, pie slices, and the
/// purple and pink tags of an interactive card.
///
/// They are not the status colors. A chart drawn in success, warning and
/// danger says that one series is good and another bad. Like the status
/// colors they are fixed per mode, so a custom accent cannot make two series
/// look the same.
///
/// The ORDER is what keeps neighbours apart for a color-blind reader, so use
/// slots from the first and never shuffle them. Worst neighbouring pair under
/// simulated protanopia and deuteranopia: OKLab distance 11.8 light, 10.1
/// dark (8 is the target). Orange, teal, yellow and pink are under 3:1 on a
/// light surface, so a chart must also name its series in text; under
/// Increase Contrast every hue moves to 4.5:1.
enum AppCategoricalPalette {
    private static let light = [
        "#257DE0", "#F47230", "#00B894", "#F2A600", "#EE7FAC", "#008A17", "#6A4CE2", "#EC4647",
    ]
    private static let dark = [
        "#338CED", "#E76624", "#00A888", "#D28E05", "#E24D8B", "#0AAC23", "#9887EF", "#EB6263",
    ]

    static let count = 8
    static let purple = 6
    static let pink = 4
    static let textFloor = 4.5

    static func hex(_ slot: Int, isDark: Bool) -> String {
        (isDark ? dark : light)[min(max(slot, 0), count - 1)]
    }

    /// The hue as text: moved toward black (white in dark mode) until it
    /// clears `textFloor` on `surface` and on its own 14% wash over it.
    ///
    /// Kept once computed: a chart asks for all eight each time the pointer
    /// moves under Increase Contrast.
    static func textHex(_ slot: Int, surface: String, isDark: Bool) -> String {
        let key = "\(slot)|\(surface)|\(isDark)"
        lock.lock()
        defer { lock.unlock() }
        if let known = texts[key] { return known }
        // A custom theme being dragged through colors adds entries for ever.
        if texts.count > 256 { texts.removeAll() }
        let out = solveTextHex(slot, surface: surface, isDark: isDark)
        texts[key] = out
        return out
    }

    private static let lock = NSLock()
    nonisolated(unsafe) private static var texts: [String: String] = [:]

    private static func solveTextHex(_ slot: Int, surface: String, isDark: Bool) -> String {
        let base = hex(slot, isDark: isDark)
        let wash = AppContrast.blend(surface, toward: base, ResolvedAppTheme.statusTintOpacity)
        var candidate = base
        var step = 0.0
        while min(AppContrast.ratio(candidate, surface), AppContrast.ratio(candidate, wash)) < textFloor, step < 1 {
            step += 0.04
            candidate = AppContrast.blend(base, toward: isDark ? "#FFFFFF" : "#000000", step)
        }
        return candidate
    }
}

extension ResolvedAppTheme {
    /// A mark's fill: a bar, a line, a slice.
    func category(_ slot: Int) -> Color {
        if isHighContrast { return categoryText(slot) }
        return Color(hex: AppCategoricalPalette.hex(slot, isDark: isDark)) ?? accent
    }

    /// The same hue for words, measured on the composer fill like `accentText`.
    func categoryText(_ slot: Int) -> Color {
        Color(hex: AppCategoricalPalette.textHex(slot, surface: composerBackgroundHex, isDark: isDark)) ?? foreground
    }

    /// `count` mark colors. A ninth and tenth category get neutrals: a new
    /// hue would sit too close to one already in use.
    func categories(_ count: Int) -> [Color] {
        let hues = (0..<AppCategoricalPalette.count).map(category)
        return Array((hues + [foreground.opacity(0.6), foreground.opacity(0.3)]).prefix(count))
    }
}
