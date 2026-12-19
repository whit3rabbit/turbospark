import SwiftUI

// Columns that space their blocks, and the lists that hold them.

extension EnvironmentValues {
    /// Inside a card, box, list item or column, which is one section already.
    @Entry var genUiIsNested = false
}

extension ResolvedAppTheme {
    /// A button's bezel follows its control size and not its label, so a card
    /// steps the size up with the text.
    /// `base` is right for the shipped 14-point text; Large is 16, Extra Large 18.
    func genUiControlSize(_ base: ControlSize) -> ControlSize {
        let order: [ControlSize] = [.small, .regular, .large, .extraLarge]
        let points = uiFontDescriptor.size
        let up = points >= 18 ? 2 : (points >= 16 ? 1 : 0)
        guard let start = order.firstIndex(of: base) else { return base }
        return order[min(start + up, order.count - 1)]
    }
}

/// A column with no `gap` of its own (`GenUiFlow.space`).
struct GenUiFlowColumn: View {
    @Environment(\.genUiIsNested) private var isNested
    let nodes: [GenUiNode]
    let align: GenUiAlign
    let content: (GenUiNode) -> AnyView

    var body: some View {
        VStack(alignment: align.horizontal, spacing: 0) {
            ForEach(Array(nodes.enumerated()), id: \.offset) { index, node in
                content(node)
                    .padding(.top, index == 0 ? 0 : GenUiFlow.space(after: nodes[index - 1], before: node, isNested: isNested))
            }
        }
        .environment(\.genUiIsNested, true)
    }
}

struct GenUiListView: View {
    @Environment(\.appTheme) private var theme
    let items: [GenUiListItem]
    let marker: GenUiListMarker
    var isTimeline = false
    let children: ([GenUiNode]) -> AnyView

    var body: some View {
        // One grid, so every title starts at the same edge whatever the
        // width of the markers ("1.", "10.", "09:30"). Aligned by the tops,
        // which one font puts on one baseline: with selectable text, as in
        // the transcript, a grid aligned by baselines overlaps its rows.
        Grid(alignment: .topLeading, horizontalSpacing: 8, verticalSpacing: isTimeline ? 0 : 6) {
            ForEach(Array(items.enumerated()), id: \.offset) { index, item in
                GridRow {
                    if hasMarkers {
                        Text(verbatim: symbol(index, item))
                            .themedFont(.callout)
                            .foregroundStyle(.appSecondary)
                            .monospacedDigit()
                            .fixedSize()
                    }
                    if isTimeline { dot }
                    body(of: item)
                        .padding(.bottom, isTimeline && index < items.count - 1 ? 12 : 0)
                        .background(alignment: .topLeading) {
                            if isTimeline, index < items.count - 1 { rail }
                        }
                }
            }
        }
    }

    private func body(of item: GenUiListItem) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            if !item.title.isEmpty {
                GenUiInlineText(text: item.title, step: .callout).foregroundStyle(.appText)
            }
            if !item.detail.isEmpty {
                GenUiInlineText(text: item.detail, step: .small).foregroundStyle(.appSecondary)
            }
            if !item.children.isEmpty {
                children(item.children).environment(\.genUiIsNested, true).padding(.top, 4)
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxWidth: .infinity, alignment: .leading)
        // Controls inside an item must stay reachable one by one.
        .accessibilityElement(children: item.children.isEmpty ? .combine : .contain)
    }

    /// A title's size, and the width of the dot beside it.
    private var em: CGFloat { theme.uiFontDescriptor.size * AppFontStep.callout.factor }
    private var dotWidth: CGFloat { (em * 0.5).rounded() }
    /// From the top of a title to the middle of its capitals.
    private var middle: CGFloat { em * 0.6 }

    private var dot: some View {
        Circle().fill(.appSecondary)
            .frame(width: dotWidth, height: dotWidth)
            .padding(.top, middle - dotWidth / 2)
            .accessibilityHidden(true)
    }

    /// The line from this item's dot to the next one's. It hangs off the
    /// item, whose height is the distance between the two.
    private var rail: some View {
        Rectangle().fill(.appBorder)
            .frame(width: 1)
            .padding(.top, middle)
            .padding(.bottom, -middle)
            .offset(x: -8 - (dotWidth + 1) / 2)
            .accessibilityHidden(true)
    }

    /// A timeline's dot stands for the bullet, so only times are written.
    private var hasMarkers: Bool {
        (marker != .none && !isTimeline) || items.contains { !$0.marker.isEmpty }
    }

    private func symbol(_ index: Int, _ item: GenUiListItem) -> String {
        if !item.marker.isEmpty { return item.marker }
        if isTimeline { return "" }
        switch marker {
        case .bullet: return "\u{2022}"
        case .number: return "\(index + 1)."
        case .none: return ""
        }
    }
}

/// The words under a slider's track. VoiceOver reads the value itself.
struct GenUiMarksView: View {
    let control: GenUiNumberControl

    var body: some View {
        GenUiMarksLayout(fractions: control.marks.map { ($0.value - control.min) / (control.max - control.min) }) {
            ForEach(Array(control.marks.enumerated()), id: \.offset) { _, mark in
                Text(verbatim: mark.label).themedFont(.tiny).foregroundStyle(.appSecondary).fixedSize()
            }
        }
        .accessibilityHidden(true)
    }
}
