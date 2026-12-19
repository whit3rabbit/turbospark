import Charts
import SwiftUI

/// Native, offline rendering of a simple chart fence (`ChatChartSpec`).
///
/// Replaces the CDN-loaded web page for the common case: no network grant,
/// theme colors, and VoiceOver access to every value through per-mark labels,
/// a text summary and an audio-graph chart descriptor.
struct ChatChartView: View {
    let spec: ChatChartSpec
    /// Grows to the height of its row. Off where nothing bounds the height.
    var fillsHeight: Bool
    @Environment(\.appTheme) private var theme
    @Environment(\.locale) private var locale
    /// The category under the pointer.
    @State private var hovered: String?

    init(spec: ChatChartSpec, fillsHeight: Bool = false, hovered: String? = nil) {
        self.spec = spec
        self.fillsHeight = fillsHeight
        _hovered = State(initialValue: hovered)
    }

    /// Color is never the only cue: bars and lines carry a legend (lines also
    /// a symbol per series) and slices a labelled value list.
    private var palette: [Color] { theme.categories(ChatChartSpec.maxCategoricalColors) }

    private var height: Double { spec.height ?? ChatChartStyle.height }

    private var isSector: Bool { spec.kind == .pie || spec.kind == .donut }

    /// The color domain: slices for a pie, series otherwise.
    private var domain: [String] {
        isSector ? spec.labels : spec.series.indices.map(seriesKey)
    }

    private func seriesKey(_ index: Int) -> String {
        spec.series[index].name ?? ""
    }

    private var kindTitle: String {
        switch spec.kind {
        case .bar: return AppStrings.localized("Bar chart")
        case .line: return AppStrings.localized("Line chart")
        case .area: return AppStrings.localized("Area chart")
        case .pie: return AppStrings.localized("Pie chart")
        case .donut: return AppStrings.localized("Donut chart")
        }
    }

    private var accessibilityTitle: String {
        guard let title = spec.title, !title.isEmpty else { return kindTitle }
        return "\(kindTitle), \(title)"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let title = spec.title, !title.isEmpty {
                Text(verbatim: title)
                    .themedFont(.callout, weight: .semibold)
                    .foregroundStyle(theme.foreground)
                    .accessibilityHidden(true)
            }
            if isSector {
                ChatChartPieLayout(height: height, beside: 400 * max(1, theme.uiFontDescriptor.size / 16)) {
                    plot
                    sliceLegend
                }
            } else {
                plot.chatChartHeight(height, fills: fillsHeight)
                if spec.series.count > 1 {
                    ChatChartLegend(names: domain, colors: palette, hasSymbols: hasSymbols)
                }
            }
        }
        .padding(.vertical, 4)
    }

    private var hasSymbols: Bool { spec.kind == .line || (spec.kind == .area && !spec.isStacked) }

    private var plot: some View {
        chart
            .chartForegroundStyleScale(domain: domain, range: Array(palette.prefix(domain.count)))
            .chartLegend(.hidden)
            .accessibilityLabel(Text(verbatim: accessibilityTitle))
            .accessibilityValue(Text(verbatim: spec.summary(locale: locale)))
            .accessibilityChartDescriptor(
                ChatChartDescriptor(
                    spec: spec, title: accessibilityTitle,
                    categoryTitle: AppStrings.localized("Category"),
                    valueTitle: AppStrings.localized("Value"),
                    locale: locale))
    }

    @ViewBuilder private var chart: some View {
        if isSector {
            Chart {
                ForEach(Array(spec.labels.enumerated()), id: \.offset) { index, label in
                    let value = spec.series[0].values[index]
                    SectorMark(
                        angle: .value("Value", value),
                        innerRadius: .ratio(spec.kind == .donut ? 0.6 : 0),
                        angularInset: 1)
                        .foregroundStyle(by: .value("Category", label))
                        .accessibilityLabel(Text(verbatim: label))
                        .accessibilityValue(Text(verbatim: value.formatted(.number.locale(locale))))
                }
            }
        } else {
            Chart {
                ForEach(Array(spec.series.enumerated()), id: \.offset) { seriesIndex, series in
                    ForEach(Array(spec.labels.enumerated()), id: \.offset) { index, label in
                        mark(series: seriesIndex, label: label, value: series.values[index])
                    }
                }
                if let hovered {
                    RuleMark(x: .value("Category", hovered))
                        .foregroundStyle(theme.secondaryText.opacity(0.5))
                        .lineStyle(StrokeStyle(lineWidth: 1))
                        .zIndex(-1)
                        .accessibilityHidden(true)
                    // The line goes behind the marks and its values in front.
                    RuleMark(x: .value("Category", hovered))
                        .opacity(0)
                        .zIndex(1)
                        .annotation(
                            position: .top, spacing: 0,
                            overflowResolution: .init(x: .fit(to: .chart), y: .fit(to: .chart))
                        ) {
                            ChatChartReadout(title: hovered, rows: readout(hovered), colors: palette)
                        }
                        .accessibilityHidden(true)
                }
            }
            .chartSymbolScale(domain: domain, range: Array(ChatChartStyle.symbols.prefix(domain.count)))
            .chatChartAxes(theme, gridsX: false)
            .chatChartHover { proxy, point in
                let category = point.flatMap { proxy.value(atX: $0.x, as: String.self) }
                if category != hovered { hovered = category }
            }
        }
    }

    /// Every series' value at `label`, in the legend's order.
    func readout(_ label: String) -> [ChatChartReadout.Row] {
        guard let place = spec.labels.firstIndex(of: label) else { return [] }
        return spec.series.enumerated().map { index, series in
            ChatChartReadout.Row(
                index: index, name: series.name ?? "", value: series.values[place].formatted(.number.locale(locale)))
        }
    }

    @ChartContentBuilder
    private func mark(series index: Int, label: String, value: Double) -> some ChartContent {
        let key = seriesKey(index)
        let axLabel = key.isEmpty ? label : "\(key), \(label)"
        let axValue = value.formatted(.number.locale(locale))
        switch spec.kind {
        case .line:
            LineMark(x: .value("Category", label), y: .value("Value", value))
                .foregroundStyle(by: .value("Series", key))
                .symbol(by: .value("Series", key))
                .accessibilityLabel(Text(verbatim: axLabel))
                .accessibilityValue(Text(verbatim: axValue))
        case .area:
            // Overlapping areas hide each other, so unless they stack they
            // are washes under a solid line.
            AreaMark(
                x: .value("Category", label), y: .value("Value", value),
                stacking: spec.isStacked ? .standard : .unstacked)
                .foregroundStyle(by: .value("Series", key))
                .opacity(spec.isStacked ? 0.8 : 0.25)
                .accessibilityLabel(Text(verbatim: axLabel))
                .accessibilityValue(Text(verbatim: axValue))
            if !spec.isStacked {
                LineMark(x: .value("Category", label), y: .value("Value", value))
                    .foregroundStyle(by: .value("Series", key))
                    .symbol(by: .value("Series", key))
                    .accessibilityHidden(true)
            }
        default:
            if spec.isStacked || spec.series.count == 1 {
                BarMark(x: .value("Category", label), y: .value("Value", value))
                    .foregroundStyle(by: .value("Series", key))
                    .accessibilityLabel(Text(verbatim: axLabel))
                    .accessibilityValue(Text(verbatim: axValue))
            } else {
                // Side by side, Chart.js and ECharts' default for several
                // bar series; Swift Charts would stack them otherwise.
                BarMark(x: .value("Category", label), y: .value("Value", value))
                    .foregroundStyle(by: .value("Series", key))
                    .position(by: .value("Series", key))
                    .accessibilityLabel(Text(verbatim: axLabel))
                    .accessibilityValue(Text(verbatim: axValue))
            }
        }
    }

    /// Each slice's color beside its name, value and share, so a slice is
    /// identified by text and not by hue alone.
    private var sliceLegend: some View {
        let values = spec.series[0].values
        let total = values.reduce(0, +)
        return VStack(alignment: .leading, spacing: 3) {
            ForEach(Array(spec.labels.enumerated()), id: \.offset) { index, label in
                HStack(spacing: 6) {
                    RoundedRectangle(cornerRadius: 2)
                        .fill(palette[index])
                        .frame(width: 10, height: 10)
                    Text(verbatim: label)
                        .foregroundStyle(theme.foreground)
                    Spacer(minLength: 8)
                    Text(verbatim: values[index].formatted(.number.locale(locale)))
                        .foregroundStyle(theme.secondaryText)
                        .monospacedDigit()
                    Text(verbatim: (values[index] / total).formatted(
                        .percent.precision(.fractionLength(0)).locale(locale)))
                        .foregroundStyle(theme.secondaryText)
                        .monospacedDigit()
                        .frame(minWidth: 36, alignment: .trailing)
                }
                .themedFont(.small)
            }
        }
        // The chart's own summary already reads every slice.
        .accessibilityHidden(true)
    }
}

/// The audio graph and data table VoiceOver offers for a chart.
struct ChatChartDescriptor: AXChartDescriptorRepresentable {
    let spec: ChatChartSpec
    let title: String
    let categoryTitle: String
    let valueTitle: String
    let locale: Locale

    func makeChartDescriptor() -> AXChartDescriptor {
        let all = spec.series.flatMap(\.values)
        // Bars and slices grow from zero; a flat series still needs a span.
        var low = min(all.min() ?? 0, 0)
        var high = max(all.max() ?? 1, 0)
        if low == high { low -= 1; high += 1 }
        let format = locale
        let xAxis = AXCategoricalDataAxisDescriptor(title: categoryTitle, categoryOrder: spec.labels)
        let yAxis = AXNumericDataAxisDescriptor(
            title: valueTitle, range: low...high, gridlinePositions: []
        ) { $0.formatted(.number.locale(format)) }
        let series = spec.series.map { series in
            AXDataSeriesDescriptor(
                name: series.name ?? title,
                isContinuous: spec.kind == .line || spec.kind == .area,
                dataPoints: zip(spec.labels, series.values).map { AXDataPoint(x: $0, y: $1) })
        }
        return AXChartDescriptor(
            title: title, summary: spec.summary(locale: locale),
            xAxis: xAxis, yAxis: yAxis, additionalAxes: [], series: series)
    }
}
