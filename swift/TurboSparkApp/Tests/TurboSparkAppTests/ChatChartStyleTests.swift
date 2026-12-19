import SwiftUI
import XCTest

@testable import TurboSparkApp

/// The category palette's contrast and what a chart shows under the pointer.
@MainActor
final class ChatChartStyleTests: XCTestCase {
    private func theme(_ config: ThemeModeConfig, isDark: Bool, highContrast: Bool = false) -> ResolvedAppTheme {
        var theme = ResolvedAppTheme.fallback
        theme.isDark = isDark
        theme.accent = Color(hex: config.accentHex) ?? .black
        theme.background = Color(hex: config.backgroundHex) ?? .white
        theme.foreground = Color(hex: config.foregroundHex) ?? .black
        theme.isHighContrast = highContrast
        return theme
    }

    private var themes: [(name: String, config: ThemeModeConfig, isDark: Bool)] {
        (ThemePreset.presets + ThemePreset.additionalPresets).flatMap { preset in
            [("\(preset.name) light", preset.light, false), ("\(preset.name) dark", preset.dark, true)]
        }
    }

    func testCategoryTextReadsOnTheSurfaceAndItsOwnWashInEveryPreset() {
        for (name, config, isDark) in themes {
            let t = theme(config, isDark: isDark)
            let surface = t.composerBackgroundHex
            for slot in 0..<AppCategoricalPalette.count {
                let text = AppContrast.hex(of: t.categoryText(slot))
                let wash = AppContrast.blend(surface, toward: AppCategoricalPalette.hex(slot, isDark: isDark), 0.14)
                XCTAssertGreaterThanOrEqual(AppContrast.ratio(text, surface), 4.5, "\(name) \(slot)")
                XCTAssertGreaterThanOrEqual(AppContrast.ratio(text, wash), 4.5, "\(name) \(slot) on its wash")
            }
        }
    }

    func testIncreaseContrastDarkensEveryMark() {
        for (name, config, isDark) in themes {
            let t = theme(config, isDark: isDark, highContrast: true)
            for slot in 0..<AppCategoricalPalette.count {
                XCTAssertGreaterThanOrEqual(
                    AppContrast.ratio(AppContrast.hex(of: t.category(slot)), t.composerBackgroundHex), 4.5, "\(name) \(slot)")
            }
        }
    }

    func testTenCategoriesGetTenColorsAndNoneIsAStatus() {
        for isDark in [false, true] {
            let t = theme(isDark ? .defaultDark : .defaultLight, isDark: isDark)
            let colors = t.categories(ChatChartSpec.maxCategoricalColors)
            XCTAssertEqual(Set(colors).count, 10)
            XCTAssertTrue(Set(colors).isDisjoint(with: [t.success, t.warning, t.danger]))
            XCTAssertEqual(ChatChartStyle.symbols.count, ChatChartSpec.maxCategoricalColors)
        }
    }

    func testThePointerReadsEverySeries() {
        let spec = ChatChartSpec(
            kind: .bar, title: nil, labels: ["Mon", "Tue"],
            series: [.init(name: "Walk", values: [4, 6]), .init(name: "Train", values: [2, 1])], isStacked: false)
        let view = ChatChartView(spec: spec)
        XCTAssertEqual(view.readout("Tue").map(\.name), ["Walk", "Train"])
        XCTAssertEqual(view.readout("Tue").map(\.value), ["6", "1"])
        XCTAssertEqual(view.readout("Wed"), [])
    }

    /// The list of slices stands beside a pie with room and under one without.
    func testAPiesListMovesBesideIt() {
        func height(_ width: CGFloat) -> CGFloat {
            let layout = ChatChartPieLayout(height: 200, beside: 400) {
                Color.red
                Color.blue.frame(height: 60)
            }
            return NSHostingView(rootView: layout.frame(width: width)).fittingSize.height
        }
        XCTAssertEqual(height(500), 200)
        XCTAssertEqual(height(300), 268)
    }
}
