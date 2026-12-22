import AppKit
import SwiftUI

/// Assistant-message markdown that renders each pipe table as an
/// interactive grid when the message carries any. Prose segments go to the
/// ordinary markdown renderer, so a table is an upgrade of ONE segment, not
/// a second code path for the whole message (the qwen-code
/// `EnhancedMarkdownTable` subset: sorting, row selection, copy, export).
///
/// The parse runs once per body text; a message without interactive-grade
/// tables takes the plain markdown path untouched.
struct MarkdownContentWithTablesView: View {
    @Environment(\.appTheme) private var theme
    let text: String
    var onPreviewHTML: ((String) -> Void)?

    private var segments: [MarkdownTableGrid.Segment] {
        MarkdownTableGrid.segments(in: text)
    }

    private func isInteractive(_ segment: MarkdownTableGrid.Segment) -> Bool {
        if case .table(let grid) = segment { return grid.isInteractiveCandidate }
        return false
    }

    var body: some View {
        let segments = segments
        if segments.contains(where: isInteractive) {
            // The gap the Markdown theme puts around a plain table.
            VStack(alignment: .leading, spacing: theme.uiFontDescriptor.size * 1.4) {
                ForEach(Array(segments.enumerated()), id: \.offset) { _, segment in
                    switch segment {
                    case .markdown(let prose):
                        if !prose.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                            ChatMessageMarkdownView(prose, onPreviewHTML: onPreviewHTML)
                        }
                    case .table(let grid):
                        if grid.isInteractiveCandidate {
                            InteractiveMarkdownTableView(grid: grid)
                                // Fresh sort/selection state for a different table
                                // (e.g. after a reply-variant switch at the same position).
                                .id(grid.markdown)
                        } else {
                            ChatMessageMarkdownView(grid.markdown, onPreviewHTML: onPreviewHTML)
                        }
                    }
                }
            }
        } else {
            ChatMessageMarkdownView(text, onPreviewHTML: onPreviewHTML)
        }
    }
}

/// One interactive table: sortable header, click-to-select rows, copy as
/// TSV/CSV/markdown, and CSV export. Sort and selection are view state on
/// purpose -- a table row has no identity the message model knows about.
struct InteractiveMarkdownTableView: View {
    @Environment(\.appTheme) private var theme
    let grid: MarkdownTableGrid

    @State private var sortedColumn: Int?
    @State private var sortDirection: MarkdownTableGrid.SortDirection = .ascending
    @State private var selectedRowIndices: Set<Int> = []
    @State private var isCopied = false
    @State private var copyResetTask: Task<Void, Never>? = nil

    /// The rows as displayed, paired with each row's ORIGINAL index, so
    /// selection survives sorting positionally. The old recovery by value
    /// (`grid.rows.firstIndex(of: row)`) mapped duplicate rows to whichever
    /// copy sorted first: clicking the second of two identical rows
    /// highlighted (and toggled) the first, and "copy selection" carried
    /// one extra row.
    private var displayRows: [(index: Int, row: [String])] {
        let order: [Int]
        if let sortedColumn {
            order = grid.sortedRowIndices(byColumn: sortedColumn, direction: sortDirection)
        } else {
            order = Array(grid.rows.indices)
        }
        return order.map { ($0, grid.rows[$0]) }
    }

    private var displayGrid: MarkdownTableGrid {
        MarkdownTableGrid(header: grid.header, rows: displayRows.map(\.row))
    }

    var body: some View {
        // displayRows sorts the whole table; evaluate it once per render, not
        // once per row (it was read in the ForEach and again in each divider
        // check, giving O(n^2 log n) per render).
        let rows = displayRows
        return VStack(alignment: .leading, spacing: 0) {
            toolbar
            // The grid: a header row of sort buttons over the data rows.
            // LazyVStack is unnecessary by design -- a table worth
            // interacting with is a table small enough to lay out whole.
            VStack(alignment: .leading, spacing: 0) {
                HStack(spacing: 0) {
                    ForEach(Array(grid.header.enumerated()), id: \.offset) { column, cell in
                        headerCell(column: column, cell: cell)
                    }
                }
                Divider()
                ForEach(Array(rows.enumerated()), id: \.offset) { displayIndex, entry in
                    let isSelected = selectedRowIndices.contains(entry.index)
                    rowView(
                        row: entry.row,
                        isSelected: isSelected)
                        .contentShape(Rectangle())
                        .onTapGesture { toggleSelection(entry.index) }
                        .accessibilityElement(children: .combine)
                        .accessibilityAddTraits(isSelected ? [.isSelected] : [])
                    if displayIndex < rows.count - 1 {
                        Divider()
                    }
                }
            }
            .background(.appElevated)
            .clipShape(RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous)
                    .stroke(.appBorder, lineWidth: 0.5)
            )
        }
    }

    private var toolbar: some View {
        HStack(spacing: 8) {
            // A small table is counted at a glance, so only a long one says it.
            if grid.rowCount > 10 {
                Text("Table", bundle: .module)
                    .themedCode(.tiny, weight: .semibold)
                    .foregroundStyle(.appSecondary)
                // Labeled counts rather than "N rows": the fragment format has
                // no plural variants, and a label reads right for any count.
                Text("Rows: \(grid.rowCount), columns: \(grid.columnCount)", bundle: .module)
                    .themedFont(.tiny)
                    .foregroundStyle(.appSecondary)
            }
            Spacer()
            if !selectedRowIndices.isEmpty {
                Text("Selected rows: \(selectedRowIndices.count)", bundle: .module)
                    .themedFont(.tiny)
                    .foregroundStyle(.appSecondary)
                Button { selectedRowIndices.removeAll() } label: { Text("Clear", bundle: .module) }
                    .buttonStyle(.plain)
                    .themedFont(.tiny)
            }
            Menu {
                Button {
                    copyTSV(selectedOnly: true)
                } label: { Text("Copy selection as TSV", bundle: .module) }
                .disabled(selectedRowIndices.isEmpty)
                Button { copyTSV(selectedOnly: false) } label: { Text("Copy table as TSV", bundle: .module) }
                Button { copyCSV() } label: { Text("Copy table as CSV", bundle: .module) }
                Button { copyMarkdown() } label: { Text("Copy table as Markdown", bundle: .module) }
                Divider()
                Button { exportCSV() } label: { Text("Export as CSV...", bundle: .module) }
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: isCopied ? "checkmark" : "doc.on.doc")
                        .accessibilityHidden(true)
                    isCopied ? Text("Copied", bundle: .module) : Text("Copy", bundle: .module)
                }
                    .themedFont(.tiny, weight: .medium)
                    .foregroundStyle(isCopied ? AnyShapeStyle(theme.accentText) : AnyShapeStyle(.appSecondary))
            }
            // Keeps the label's own size, to match a code block's Copy.
            .menuStyle(.button)
            .buttonStyle(.plain)
            .fixedSize()
            .help(Text("Copy or export table", bundle: .module))
            .accessibilityLabel(Text("Copy or export table", bundle: .module))
        }
        .padding(.bottom, 4)
    }

    /// A cell with the inline formatting a reply has outside tables: bold,
    /// italic, code and links, in the app's fonts and the transcript's colors.
    static func styledCell(_ cell: String, weight: Font.Weight, theme: ResolvedAppTheme) -> AttributedString {
        var out = GenUiInlineText.styled(
            GenUiCardsTree.inline(cell, keepsLinks: true), step: .label, weight: weight, italic: false, theme: theme)
        for run in out.runs {
            if run.inlinePresentationIntent?.contains(.code) == true {
                // The code base is already smaller than the prose base.
                out[run.range].font = theme.code(.base, weight: weight)
                out[run.range].backgroundColor = theme.foreground.opacity(0.06)
            }
            if run.link != nil {
                out[run.range].foregroundColor = theme.accentText
                out[run.range].underlineStyle = .single
            }
        }
        return out
    }

    private func headerCell(column: Int, cell: String) -> some View {
        let title = Self.styledCell(cell, weight: .semibold, theme: theme)
        let spokenTitle = String(title.characters)
        return Button {
            if sortedColumn == column {
                sortDirection = sortDirection.toggled
            } else {
                sortedColumn = column
                sortDirection = .ascending
            }
        } label: {
            HStack(spacing: 3) {
                Text(title)
                    .themedFont(.label, weight: .semibold)
                    .lineLimit(2)
                Image(
                    systemName: sortedColumn == column
                        ? (sortDirection == .ascending ? "chevron.up" : "chevron.down")
                        : "arrow.up.arrow.down")
                    .themedFont(.micro, weight: .bold)
                    .foregroundStyle(
                        sortedColumn == column ? AnyShapeStyle(theme.accent) : AnyShapeStyle(theme.secondaryText.opacity(0.5)))
                    .accessibilityHidden(true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, 12)
            .padding(.vertical, 9)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(Text("Sort by \(spokenTitle)", bundle: .module))
        .accessibilityLabel(Text("Sort table by column \(spokenTitle)", bundle: .module))
    }

    private func rowView(row: [String], isSelected: Bool) -> some View {
        HStack(spacing: 0) {
            ForEach(Array(row.prefix(grid.columnCount).enumerated()), id: \.offset) { _, cell in
                Text(Self.styledCell(cell, weight: .regular, theme: theme))
                    .themedFont(.label)
                    .lineSpacing(2)
                    .lineLimit(3)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 9)
            }
        }
        .background(isSelected ? theme.selection : Color.clear)
    }

    private func toggleSelection(_ originalIndex: Int) {
        if selectedRowIndices.contains(originalIndex) {
            selectedRowIndices.remove(originalIndex)
        } else {
            selectedRowIndices.insert(originalIndex)
        }
    }

    private func flashCopied() {
        copyResetTask?.cancel()
        isCopied = true
        copyResetTask = Task {
            try? await Task.sleep(for: .seconds(1.5))
            guard !Task.isCancelled else { return }
            isCopied = false
        }
    }

    private func copyTSV(selectedOnly: Bool) {
        let payload = selectedOnly
            ? gridSelectionTSV()
            : displayGrid.tsv()
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(payload, forType: .string)
        flashCopied()
    }

    private func copyCSV() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(displayGrid.csv(), forType: .string)
        flashCopied()
    }

    private func copyMarkdown() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(displayGrid.markdown, forType: .string)
        flashCopied()
    }

    /// TSV of just the selected rows (header included), what the
    /// "selection" copy arm exists for.
    private func gridSelectionTSV() -> String {
        let selected = displayRows
            .filter { selectedRowIndices.contains($0.index) }
            .map(\.row)
        return MarkdownTableGrid(header: grid.header, rows: selected).tsv()
    }

    private func exportCSV() {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.commaSeparatedText]
        panel.nameFieldStringValue = "table.csv"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try displayGrid.csv().write(to: url, atomically: true, encoding: .utf8)
        } catch {
            // Never flash the success state for a file that was not written.
            NSAlert(error: error).runModal()
            return
        }
        flashCopied()
    }
}
