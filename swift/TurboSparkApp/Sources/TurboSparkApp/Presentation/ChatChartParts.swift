import Charts
import SwiftUI

// The parts `ChatChartView` and a card's scatter plot share: the legend, the
// value under the pointer, the axes, and where a pie's legend goes.

enum ChatChartStyle {
    static let height: Double = 220
    /// One shape per series, so a line or point is not told by hue alone. The
    /// last two repeat, beside the two neutral colors.
    static let symbols: [BasicChartSymbolShape] = [
        .circle, .square, .triangle, .diamond, .pentagon, .plus, .cross, .asterisk, .circle, .square,
    ]
}

extension View {
    /// Axis labels in the app's font, which Swift Charts does not take from
    /// the environment: they stayed small at Extra Large text.
    func chatChartAxes(_ theme: ResolvedAppTheme, gridsX: Bool) -> some View {
        let font = theme.ui(.tiny)
        return chartXAxis {
            // `.aligned` centers a label under its gridline. The default puts it
            // beside the line, which pushed the last one out of the plot.
            AxisMarks(preset: gridsX ? .aligned : .automatic) { _ in
                if gridsX { AxisGridLine().foregroundStyle(theme.border) }
                AxisValueLabel().font(font).foregroundStyle(theme.secondaryText)
            }
        }
        .chartYAxis {
            AxisMarks { _ in
                AxisGridLine().foregroundStyle(theme.border)
                AxisValueLabel().font(font).foregroundStyle(theme.secondaryText)
            }
        }
    }

    /// Reports the pointer's place in the plot, or nil when it leaves.
    func chatChartHover(_ moved: @escaping (ChartProxy, CGPoint?) -> Void) -> some View {
        chartOverlay { proxy in
            GeometryReader { geometry in
                Color.clear.contentShape(Rectangle()).onContinuousHover { phase in
                    guard case .active(let point) = phase, let plot = proxy.plotFrame.map({ geometry[$0] }),
                        plot.contains(point)
                    else { return moved(proxy, nil) }
                    moved(proxy, CGPoint(x: point.x - plot.minX, y: point.y - plot.minY))
                }
            }
        }
    }

    /// At least `height`, and as tall as its row when `fills`, so charts side
    /// by side end at one line.
    func chatChartHeight(_ height: Double, fills: Bool) -> some View {
        frame(minHeight: height, idealHeight: height, maxHeight: fills ? .infinity : height)
    }
}

struct ChatChartLegend: View {
    @Environment(\.appTheme) private var theme
    let names: [String]
    let colors: [Color]
    var hasSymbols = false

    var body: some View {
        FlowLayout(spacing: 12, lineSpacing: 4) {
            ForEach(Array(names.enumerated()), id: \.offset) { index, name in
                HStack(spacing: 5) {
                    ChatChartSwatch(index: index, color: colors[index], isSymbol: hasSymbols)
                    Text(verbatim: name).themedFont(.tiny).foregroundStyle(theme.foreground).lineLimit(1)
                }
                .frame(maxWidth: 240, alignment: .leading)
            }
        }
        // The chart's own summary already names every series.
        .accessibilityHidden(true)
    }
}

struct ChatChartSwatch: View {
    let index: Int
    let color: Color
    var isSymbol = false

    var body: some View {
        if isSymbol {
            ChatChartStyle.symbols[index].fill(color).frame(width: 9, height: 9)
        } else {
            RoundedRectangle(cornerRadius: 2).fill(color).frame(width: 10, height: 10)
        }
    }
}

/// The values under the pointer.
struct ChatChartReadout: View {
    struct Row: Equatable {
        let index: Int
        let name: String
        let value: String
    }

    @Environment(\.appTheme) private var theme
    let title: String
    let rows: [Row]
    let colors: [Color]

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            if !title.isEmpty {
                Text(verbatim: title).themedFont(.tiny, weight: .semibold).foregroundStyle(theme.foreground)
            }
            ForEach(rows, id: \.index) { row in
                HStack(spacing: 5) {
                    ChatChartSwatch(index: row.index, color: colors[row.index])
                    if !row.name.isEmpty { Text(verbatim: row.name).foregroundStyle(theme.secondaryText) }
                    Text(verbatim: row.value).foregroundStyle(theme.foreground).monospacedDigit()
                }
                .themedFont(.tiny)
            }
        }
        .lineLimit(1)
        .padding(.horizontal, 8)
        .padding(.vertical, 6)
        .background(theme.elevatedSurface, in: RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous).stroke(theme.border))
        .accessibilityHidden(true)
    }
}

/// A pie and its list of slices: side by side when there is room, else the
/// list below. The first child is the pie, the second the list.
struct ChatChartPieLayout: Layout {
    var height: CGFloat
    /// The width from which the two stand side by side.
    var beside: CGFloat
    static let gap: CGFloat = 16

    private func plan(_ width: CGFloat, _ subviews: Subviews) -> (isBeside: Bool, list: CGSize) {
        guard width >= beside else {
            return (false, subviews[1].sizeThatFits(ProposedViewSize(width: width, height: nil)))
        }
        let list = (width - Self.gap) * 0.55
        return (true, CGSize(width: list, height: subviews[1].sizeThatFits(ProposedViewSize(width: list, height: nil)).height))
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        guard subviews.count == 2 else { return .zero }
        let width = proposal.width.flatMap { $0.isFinite ? $0 : nil } ?? 300
        let plan = plan(width, subviews)
        let least = plan.isBeside ? max(height, plan.list.height) : height + Self.gap / 2 + plan.list.height
        let offered = proposal.height.flatMap { $0.isFinite ? $0 : nil } ?? least
        return CGSize(width: width, height: max(least, offered))
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        guard subviews.count == 2 else { return }
        let plan = plan(bounds.width, subviews)
        if plan.isBeside {
            let pie = CGSize(width: bounds.width - Self.gap - plan.list.width, height: height)
            subviews[0].place(
                at: CGPoint(x: bounds.minX, y: bounds.midY - height / 2), proposal: ProposedViewSize(pie))
            subviews[1].place(
                at: CGPoint(x: bounds.maxX - plan.list.width, y: bounds.midY - plan.list.height / 2),
                proposal: ProposedViewSize(plan.list))
        } else {
            let pie = max(height, bounds.height - plan.list.height - Self.gap / 2)
            subviews[0].place(at: bounds.origin, proposal: ProposedViewSize(width: bounds.width, height: pie))
            subviews[1].place(
                at: CGPoint(x: bounds.minX, y: bounds.maxY - plan.list.height), proposal: ProposedViewSize(plan.list))
        }
    }
}
