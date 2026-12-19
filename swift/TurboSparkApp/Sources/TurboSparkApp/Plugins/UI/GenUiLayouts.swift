import SwiftUI

// The two layouts a `ui` card needs beyond stacks. Both are custom `Layout`s
// rather than `ViewThatFits`, which measures every alternative: with a menu
// picker inside, that once kept a window re-measuring every frame (see
// `AppPillPicker`).

/// A row that shares its width. When its children no longer fit it turns into
/// a column, or with `wraps` fills line after line, so a narrow window or
/// large text never truncates a control.
struct GenUiRowLayout: Layout {
    var gap: CGFloat
    var align: GenUiAlign
    var justify: GenUiJustify
    var wraps = false

    /// The least width a child is squeezed to before the row stacks. Text
    /// that is naturally narrower needs only its own width.
    static let squeeze: CGFloat = 140

    private struct Plan {
        var isStacked = false
        /// The children on each line. One line unless the row wrapped.
        var lines: [Range<Int>] = []
        var widths: [CGFloat] = []
        var heights: [CGFloat] = []
        var height: CGFloat = 0
        var used: CGFloat = 0
    }

    /// A child's natural width, and whether it can use more.
    private func measure(_ view: LayoutSubview) -> (ideal: CGFloat, least: CGFloat, grows: Bool) {
        let ideal = view.sizeThatFits(.unspecified).width
        let most = view.sizeThatFits(ProposedViewSize(width: .infinity, height: nil)).width
        var least = min(ideal, Self.squeeze)
        if ideal > Self.squeeze {
            // A menu or a badge answers with its own width, whatever it is
            // offered. Squeezed, it would be drawn over its neighbour.
            let squeezed = view.sizeThatFits(ProposedViewSize(width: Self.squeeze, height: nil)).width
            least = min(max(least, squeezed), ideal)
        }
        return (ideal, least, most > ideal + 1)
    }

    private func plan(_ subviews: Subviews, width: CGFloat?) -> Plan {
        guard !subviews.isEmpty else { return Plan() }
        let sizes = subviews.map(measure)
        let gaps = gap * CGFloat(subviews.count - 1)
        var plan = Plan()
        guard let width, width.isFinite else {
            plan.widths = sizes.map(\.ideal)
            return finish(plan, subviews, gaps: gaps)
        }
        let room = width - gaps
        if wraps, sizes.reduce(0, { $0 + $1.ideal }) > room {
            return wrapped(subviews, ideals: sizes.map(\.ideal), width: width)
        }
        let needs = sizes.map(\.least)
        guard needs.reduce(0, +) <= room else {
            plan.isStacked = true
            plan.widths = subviews.map { _ in width }
            plan.heights = subviews.map { $0.sizeThatFits(ProposedViewSize(width: width, height: nil)).height }
            plan.height = plan.heights.reduce(0, +) + gaps
            plan.used = width
            return plan
        }
        // Children that cannot grow keep their width where there is room for
        // it; the rest is shared equally by the others, none below its need.
        var widths = needs
        let fixed = sizes.indices.filter { !sizes[$0].grows }
        let growing = sizes.indices.filter { sizes[$0].grows }
        var spare = room - needs.reduce(0, +)
        let wanted = fixed.reduce(0) { $0 + sizes[$1].ideal - needs[$1] }
        if wanted > 0 {
            let part = min(1, spare / wanted)
            for i in fixed { widths[i] += (sizes[i].ideal - needs[i]) * part }
            spare -= wanted * part
        }
        var open = growing
        var pool = growing.reduce(spare) { $0 + needs[$1] }
        while !open.isEmpty {
            let share = pool / CGFloat(open.count)
            let over = open.filter { needs[$0] > share }
            if over.isEmpty {
                for i in open { widths[i] = share }
                break
            }
            pool -= over.reduce(0) { $0 + needs[$1] }
            open.removeAll(where: over.contains)
        }
        plan.widths = widths
        return finish(plan, subviews, gaps: gaps)
    }

    /// As many children on each line as fit at their natural width.
    private func wrapped(_ subviews: Subviews, ideals: [CGFloat], width: CGFloat) -> Plan {
        var plan = Plan()
        plan.widths = ideals.map { min($0, width) }
        plan.heights = zip(subviews, plan.widths).map {
            $0.sizeThatFits(ProposedViewSize(width: $1, height: nil)).height
        }
        var start = 0
        var used: CGFloat = 0
        for index in plan.widths.indices {
            let needed = used == 0 ? plan.widths[index] : used + gap + plan.widths[index]
            if needed > width + 0.5, index > start {
                plan.lines.append(start..<index)
                start = index
                used = plan.widths[index]
            } else {
                used = needed
            }
        }
        plan.lines.append(start..<plan.widths.count)
        plan.height = plan.lines.reduce(0) { $0 + (plan.heights[$1].max() ?? 0) } + gap * CGFloat(plan.lines.count - 1)
        plan.used = width
        return plan
    }

    private func finish(_ plan: Plan, _ subviews: Subviews, gaps: CGFloat) -> Plan {
        var plan = plan
        plan.lines = [0..<plan.widths.count]
        plan.heights = zip(subviews, plan.widths).map {
            $0.sizeThatFits(ProposedViewSize(width: $1, height: nil)).height
        }
        plan.height = plan.heights.max() ?? 0
        plan.used = plan.widths.reduce(0, +) + gaps
        return plan
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let plan = plan(subviews, width: proposal.width)
        guard let width = proposal.width, width.isFinite else { return CGSize(width: plan.used, height: plan.height) }
        return CGSize(width: justify == .start ? min(plan.used, width) : width, height: plan.height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let plan = plan(subviews, width: bounds.width)
        if plan.isStacked {
            var y = bounds.minY
            for (view, height) in zip(subviews, plan.heights) {
                view.place(at: CGPoint(x: bounds.minX, y: y), proposal: ProposedViewSize(width: bounds.width, height: height))
                y += height + gap
            }
            return
        }
        var top = bounds.minY
        for line in plan.lines {
            let height = plan.heights[line].max() ?? 0
            place(subviews, line, of: plan, in: CGRect(x: bounds.minX, y: top, width: bounds.width, height: height))
            top += height + gap
        }
    }

    private func place(_ subviews: Subviews, _ line: Range<Int>, of plan: Plan, in bounds: CGRect) {
        let used = plan.widths[line].reduce(0, +) + gap * CGFloat(line.count - 1)
        let spare = max(0, bounds.width - used)
        var x = bounds.minX
        var between = gap
        switch justify {
        case .start: break
        case .center: x += spare / 2
        case .end: x += spare
        case .between: between += line.count > 1 ? spare / CGFloat(line.count - 1) : 0
        }
        for index in line {
            let height = align == .stretch ? bounds.height : plan.heights[index]
            let free = bounds.height - height
            let y: CGFloat
            switch align {
            case .start, .stretch: y = 0
            case .center: y = free / 2
            case .end: y = free
            }
            subviews[index].place(
                at: CGPoint(x: x, y: bounds.minY + y),
                proposal: ProposedViewSize(width: plan.widths[index], height: height))
            x += plan.widths[index] + between
        }
    }
}

/// Equal columns and rows as tall as their tallest cell. Columns drop until
/// each is at least `minWidth` wide.
struct GenUiGridLayout: Layout {
    var columns: Int?
    var minWidth: CGFloat
    var gap: CGFloat

    private func columnCount(_ width: CGFloat, _ count: Int) -> Int {
        let fits = Int(((width + gap) / (minWidth + gap)).rounded(.down))
        return max(1, min(columns ?? count, fits, count))
    }

    private func rowHeights(_ subviews: Subviews, columns: Int, cell: CGFloat) -> [CGFloat] {
        stride(from: 0, to: subviews.count, by: columns).map { start in
            subviews[start..<min(start + columns, subviews.count)]
                .map { $0.sizeThatFits(ProposedViewSize(width: cell, height: nil)).height }.max() ?? 0
        }
    }

    private func cellWidth(_ width: CGFloat, _ columns: Int) -> CGFloat {
        (width - gap * CGFloat(columns - 1)) / CGFloat(columns)
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        guard !subviews.isEmpty else { return .zero }
        let width: CGFloat
        if let proposed = proposal.width, proposed.isFinite {
            width = proposed
        } else {
            let count = CGFloat(columns ?? subviews.count)
            width = minWidth * count + gap * (count - 1)
        }
        let count = columnCount(width, subviews.count)
        let heights = rowHeights(subviews, columns: count, cell: cellWidth(width, count))
        return CGSize(width: width, height: heights.reduce(0, +) + gap * CGFloat(heights.count - 1))
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        guard !subviews.isEmpty else { return }
        let count = columnCount(bounds.width, subviews.count)
        let cell = cellWidth(bounds.width, count)
        let heights = rowHeights(subviews, columns: count, cell: cell)
        var y = bounds.minY
        for (row, height) in heights.enumerated() {
            for index in (row * count)..<min((row + 1) * count, subviews.count) {
                subviews[index].place(
                    at: CGPoint(x: bounds.minX + CGFloat(index % count) * (cell + gap), y: y),
                    proposal: ProposedViewSize(width: cell, height: height))
            }
            y += height + gap
        }
    }
}

/// Words under a slider, each centered on its value and kept inside the track.
/// One that would touch its neighbour drops to the next line.
struct GenUiMarksLayout: Layout {
    /// Where each word sits, 0 at the track's start and 1 at its end.
    var fractions: [Double]
    /// The thumb's center never reaches the track's ends.
    static let inset: CGFloat = 10
    static let gap: CGFloat = 8

    static func frames(_ sizes: [CGSize], fractions: [Double], width: CGFloat) -> [CGRect] {
        var lines: [[CGRect]] = []
        var out: [CGRect] = []
        let height = sizes.map(\.height).max() ?? 0
        for (size, fraction) in zip(sizes, fractions) {
            let center = inset + (width - 2 * inset) * fraction
            let x = max(0, min(center - size.width / 2, width - size.width))
            func isFree(_ line: [CGRect]) -> Bool {
                line.allSatisfy { x >= $0.maxX + gap || x + size.width + gap <= $0.minX }
            }
            let line = lines.firstIndex(where: isFree) ?? lines.count
            if line == lines.count { lines.append([]) }
            let frame = CGRect(x: x, y: CGFloat(line) * height, width: min(size.width, width), height: height)
            lines[line].append(frame)
            out.append(frame)
        }
        return out
    }

    private func frames(_ subviews: Subviews, width: CGFloat) -> [CGRect] {
        Self.frames(subviews.map { $0.sizeThatFits(.unspecified) }, fractions: fractions, width: width)
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let width = proposal.width.flatMap { $0.isFinite ? $0 : nil } ?? 200
        return CGSize(width: width, height: frames(subviews, width: width).map(\.maxY).max() ?? 0)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        for (view, frame) in zip(subviews, frames(subviews, width: bounds.width)) {
            view.place(at: CGPoint(x: bounds.minX + frame.minX, y: bounds.minY + frame.minY), proposal: ProposedViewSize(frame.size))
        }
    }
}

extension GenUiAlign {
    var horizontal: HorizontalAlignment {
        switch self {
        case .start, .stretch: return .leading
        case .center: return .center
        case .end: return .trailing
        }
    }
}
