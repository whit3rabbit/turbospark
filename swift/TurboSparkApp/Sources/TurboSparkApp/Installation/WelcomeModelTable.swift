import SwiftUI
import TurboSpark

/// The welcome screen's comparable list: one row per model that runs here,
/// with Released, Memory, Disk, Speed and Context as sortable columns and
/// four preset orders in a pill picker.
///
/// Below a scaled width the columns give way to stacked rows
/// (`ModelRecommendationRow`), so Extra Large text and a narrow window
/// change layout instead of clipping (DESIGN.md, Headers and rows).
struct WelcomeModelTable: View {
    let picks: [WelcomeModelPick]
    @Binding var sort: WelcomeSort
    @ObservedObject var model: AppModel
    var library: String?
    /// Header probing still running in the background, if any.
    var probing: ModelRecommendationProbeProgress?

    @Environment(\.appTheme) private var theme
    @State private var showsAll = false
    @State private var width: CGFloat = 0

    /// Enough to choose from without a wall of rows; the rest is one click.
    static let collapsedCount = 6

    private var scale: CGFloat { AppMetrics.textScale(theme) }
    private var usesColumns: Bool { width >= (760 * scale).rounded() }

    private var ordered: [WelcomeModelPick] { WelcomeModelPicks.sorted(picks, by: sort) }
    private var visible: [WelcomeModelPick] {
        showsAll ? ordered : Array(ordered.prefix(Self.collapsedCount))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            AppAdaptiveHeader {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Compare models that run on this Mac", bundle: .module)
                        .themedFont(.base, weight: .semibold)
                        .accessibilityAddTraits(.isHeader)
                    Text("One row per model. Click a column to sort by it.", bundle: .module)
                        .themedFont(.small)
                        .foregroundStyle(.appSecondary)
                }
            } actions: {
                lensPicker
            } compactActions: {
                lensPicker
            }

            if let probing {
                AppProgressBar(
                    value: probing.total > 0 ? probing.fraction : nil,
                    label: Text("Checking more models against this Mac's memory", bundle: .module),
                    size: .compact)
                Text("Checking more models against this Mac's memory", bundle: .module)
                    .themedFont(.tiny)
                    .foregroundStyle(.appSecondary)
            }

            VStack(alignment: .leading, spacing: 0) {
                if usesColumns { columns } else { stacked }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .appCardSurface(padding: 12)
            .background(
                GeometryReader { proxy in
                    Color.clear.preference(key: WelcomeTableWidthKey.self, value: proxy.size.width)
                })
            .onPreferenceChange(WelcomeTableWidthKey.self) { measured in
                if measured > 0 { width = measured }
            }

            if ordered.count > Self.collapsedCount {
                Button {
                    TSMotion.animate(TSMotion.pane) { showsAll.toggle() }
                } label: {
                    if showsAll {
                        Text("Show fewer", bundle: .module)
                    } else {
                        Text("Show all (\(ordered.count))", bundle: .module)
                    }
                }
                .appAction(.quiet, size: .small)
            }
        }
    }

    // MARK: - Lenses

    private var lensBinding: Binding<WelcomeLens?> {
        Binding(
            get: { WelcomeLens.matching(sort) },
            set: { if let lens = $0 { sort = lens.sort } })
    }

    private var lensPicker: some View {
        AppPillPicker(
            selection: lensBinding,
            items: [
                AppPillItem(value: WelcomeLens?.some(.latest), label: Text("Latest", bundle: .module), systemImage: "sparkles"),
                AppPillItem(value: WelcomeLens?.some(.fastest), label: Text("Fastest", bundle: .module), systemImage: "hare"),
                AppPillItem(value: WelcomeLens?.some(.lightest), label: Text("Lightest", bundle: .module), systemImage: "memorychip"),
                AppPillItem(value: WelcomeLens?.some(.mostContext), label: Text("Most context", bundle: .module), systemImage: "text.alignleft"),
            ],
            label: Text("Sort models by", bundle: .module))
    }

    // MARK: - Columns

    private var columns: some View {
        Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 0) {
            GridRow {
                Text("Model", bundle: .module)
                    .themedFont(.tiny, weight: .medium)
                    .foregroundStyle(.appSecondary)
                    .frame(minWidth: (220 * scale).rounded(), maxWidth: .infinity, alignment: .leading)
                header(.released, Text("Released", bundle: .module))
                header(.memory, Text("Memory", bundle: .module))
                header(.disk, Text("Disk", bundle: .module))
                header(.speed, Text("Speed", bundle: .module))
                header(.context, Text("Context", bundle: .module))
                Color.clear.gridCellUnsizedAxes([.horizontal, .vertical])
            }
            .padding(.bottom, 6)

            ForEach(visible) { pick in
                Divider().gridCellColumns(7)
                row(pick)
            }
        }
    }

    private func header(_ key: WelcomeSortKey, _ title: Text) -> some View {
        let active = sort.key == key
        return Button {
            TSMotion.animate(TSMotion.select) { sort = sort.selecting(key) }
        } label: {
            HStack(spacing: 2) {
                title
                if active {
                    Image(systemName: sort.ascending ? "chevron.up" : "chevron.down")
                        .accessibilityHidden(true)
                }
            }
            .themedFont(.tiny, weight: active ? .semibold : .medium)
            .foregroundStyle(active ? AnyShapeStyle(.appAccentText) : AnyShapeStyle(.appSecondary))
            .lineLimit(1)
        }
        .buttonStyle(.borderless)
        .gridColumnAlignment(.trailing)
        .help(Text("Sort by this column. Click again to reverse.", bundle: .module))
        .accessibilityLabel(Text("Sort by \(title)", bundle: .module))
        .accessibilityValue(active
            ? (sort.ascending ? Text("Ascending", bundle: .module) : Text("Descending", bundle: .module))
            : Text(verbatim: ""))
        .accessibilityAddTraits(active ? [.isButton, .isSelected] : .isButton)
    }

    private func row(_ pick: WelcomeModelPick) -> some View {
        let facts = WelcomePickFacts(pick: pick)
        return GridRow(alignment: .center) {
            WelcomeModelIdentity(pick: pick)
            cell(facts.released, facts.releasedHelp, known: pick.released != nil)
            cell(facts.memory, facts.memoryHelp, known: pick.memoryBytes != nil)
            cell(facts.disk, facts.diskHelp, known: true)
            cell(facts.speed, facts.speedHelp, known: pick.speedMin != nil)
            cell(facts.context, facts.contextHelp, known: pick.context != nil)
            WelcomeInstallButton(pick: pick, model: model, library: library, prominent: false)
        }
        .padding(.vertical, 8)
        .accessibilityElement(children: .combine)
    }

    /// A value cell. An unknown reads as a quieter word, not a dash, so it is
    /// never mistaken for a zero.
    private func cell(_ value: Text, _ help: Text, known: Bool) -> some View {
        value
            .themedFont(.small, weight: known ? .medium : .regular)
            .monospacedDigit()
            .foregroundStyle(known ? AnyShapeStyle(.appText) : AnyShapeStyle(.appSecondary))
            .lineLimit(1)
            .help(help)
    }

    // MARK: - Stacked

    private var stacked: some View {
        ForEach(Array(visible.enumerated()), id: \.element.id) { index, pick in
            if index > 0 { Divider() }
            ModelRecommendationRow(pick: pick, model: model, library: library)
        }
    }
}

private struct WelcomeTableWidthKey: PreferenceKey {
    static let defaultValue: CGFloat = 0
    // Max, as `ContentHeightPreferenceKey` does: a last-value reduce let a
    // zero reading win, so the table never left its stacked fallback.
    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) { value = max(value, nextValue()) }
}
