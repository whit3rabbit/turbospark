import Charts
import SwiftUI

struct GenUiTableView: View {
    @Environment(\.locale) private var locale
    let table: GenUiTable
    let content: (GenUiNode) -> AnyView

    var body: some View {
        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 6) {
            if table.columns.contains(where: { !$0.isEmpty }) {
                GridRow {
                    ForEach(Array(table.columns.enumerated()), id: \.offset) { index, title in
                        Text(verbatim: title)
                            .themedFont(.small, weight: .semibold)
                            .foregroundStyle(.appSecondary)
                            .gridColumnAlignment(table.numeric.contains(index) ? .trailing : .leading)
                            .accessibilityAddTraits(.isHeader)
                    }
                }
            }
            ForEach(Array(table.rows.enumerated()), id: \.offset) { _, row in
                Divider()
                GridRow {
                    ForEach(Array(row.enumerated()), id: \.offset) { index, cell in
                        self.cell(cell, index).gridColumnAlignment(table.numeric.contains(index) ? .trailing : .leading)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func cell(_ cell: GenUiCell, _ index: Int) -> some View {
        switch cell {
        case .text(let text): words(text, index)
        case .number(let number, let isYear): words(Self.written(number, isYear: isYear, locale: locale), index)
        case .node(let node): content(node)
        }
    }

    private func words(_ text: String, _ index: Int) -> some View {
        GenUiInlineText(text: text, step: .small)
            .monospacedDigit()
            .multilineTextAlignment(table.numeric.contains(index) ? .trailing : .leading)
            .fixedSize(horizontal: false, vertical: true)
            // A lone "310" says nothing without its column.
            .accessibilityLabel(Text(verbatim: spoken(index, text)))
    }

    /// Grouped, with the decimals it has up to four, so 0.1 + 0.2 is not
    /// drawn as 0.30000000000000004. A number too small for that is written
    /// out rather than rounded to zero.
    static func written(_ number: Double, isYear: Bool, locale: Locale) -> String {
        if number != 0, abs(number) < 0.001 { return number.formatted(.number.precision(.significantDigits(1...3)).locale(locale)) }
        return GenUiTree.formatted(number, step: 0.0001, locale: locale, trimZeros: true, grouping: !isYear)
    }

    private func spoken(_ index: Int, _ cell: String) -> String {
        let title = table.columns[index]
        return title.isEmpty ? cell : "\(title), \(cell)"
    }
}

/// Numeric x against numeric y. `ChatChartView` draws every categorical kind.
struct GenUiScatterView: View {
    let spec: GenUiScatter
    @Environment(\.appTheme) private var theme
    @Environment(\.locale) private var locale

    /// The point nearest the pointer.
    @State private var hovered: Hit?

    private struct Hit: Equatable {
        let series: Int
        let point: GenUiScatter.Point
    }

    private var palette: [Color] { theme.categories(spec.series.count) }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            plot
            if spec.series.count > 1 {
                ChatChartLegend(names: spec.series.map(\.name), colors: palette, hasSymbols: true)
            }
        }
        .padding(.vertical, 4)
    }

    private var plot: some View {
        Chart {
            ForEach(Array(spec.series.enumerated()), id: \.offset) { _, series in
                ForEach(Array(series.points.enumerated()), id: \.offset) { _, point in
                    PointMark(x: .value(spec.xName, point.x), y: .value(series.name, point.y))
                        .foregroundStyle(by: .value("Series", series.name))
                        .symbol(by: .value("Series", series.name))
                        .accessibilityLabel(Text(verbatim: series.name))
                        .accessibilityValue(Text(verbatim: spoken(point)))
                }
            }
            if let hovered {
                PointMark(x: .value(spec.xName, hovered.point.x), y: .value("Value", hovered.point.y))
                    .symbolSize(0)
                    .annotation(
                        position: .top, spacing: 6, overflowResolution: .init(x: .fit(to: .chart), y: .fit(to: .chart))
                    ) {
                        ChatChartReadout(
                            title: "", rows: [.init(
                                index: hovered.series, name: spec.series[hovered.series].name, value: spoken(hovered.point))],
                            colors: palette)
                    }
                    .accessibilityHidden(true)
            }
        }
        .chartForegroundStyleScale(domain: spec.series.map(\.name), range: palette)
        .chartSymbolScale(domain: spec.series.map(\.name), range: Array(ChatChartStyle.symbols.prefix(spec.series.count)))
        .chartLegend(.hidden)
        // Zero is not a natural origin here, and a point on the edge of the
        // plot would be cut in half.
        .chartXScale(domain: .automatic(includesZero: false), range: .plotDimension(padding: 12))
        .chartYScale(domain: .automatic(includesZero: false), range: .plotDimension(padding: 12))
        .chartXAxisLabel { Text(verbatim: spec.xName).themedFont(.tiny).foregroundStyle(.appSecondary) }
        .chartYAxisLabel {
            if spec.series.count == 1 {
                Text(verbatim: spec.series[0].name).themedFont(.tiny).foregroundStyle(.appSecondary)
            }
        }
        .chatChartAxes(theme, gridsX: true)
        .chatChartHover { proxy, place in
            let hit = place.flatMap { nearest(to: $0, proxy) }
            if hit != hovered { hovered = hit }
        }
        .chatChartHeight(spec.height ?? ChatChartStyle.height, fills: true)
        .accessibilityLabel(Text("Scatter chart", bundle: .module))
        .accessibilityValue(Text(verbatim: summary))
    }

    /// Within 30 points of the pointer, as OpenUI's own chart picks one.
    private func nearest(to place: CGPoint, _ proxy: ChartProxy) -> Hit? {
        var best: (hit: Hit, distance: CGFloat)?
        for (index, series) in spec.series.enumerated() {
            for point in series.points {
                guard let x = proxy.position(forX: point.x), let y = proxy.position(forY: point.y) else { continue }
                let distance = hypot(x - place.x, y - place.y)
                if distance <= 30, distance < best?.distance ?? .infinity { best = (Hit(series: index, point: point), distance) }
            }
        }
        return best?.hit
    }

    private func spoken(_ point: GenUiScatter.Point) -> String {
        "\(point.x.formatted(.number.locale(locale))), \(point.y.formatted(.number.locale(locale)))"
    }

    private var summary: String {
        spec.series.map { "\($0.name): " + $0.points.map(spoken).joined(separator: "; ") }.joined(separator: ". ")
    }
}
