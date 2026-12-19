import Foundation
import TurboSpark

extension GenUiCardsTree {
    static let currencies: Set<Character> = ["$", "\u{20AC}", "\u{A3}", "\u{A5}", "\u{20B9}"]

    /// "12", "$1,200.50", "\u{2212}6.5%", "1.2M": OpenUI's rule, plus a currency
    /// after the number, as much of Europe writes it. "1e5" and "12 34" are text.
    private static let numberPattern = try? NSRegularExpression(
        pattern: "^[-+\\u2212]?[$\\u20AC\\u00A3\\u00A5\\u20B9]?\\s?[0-9][0-9,]*(\\.[0-9]+)?"
            + "\\s?(%|[kKmMbB]|bn|[$\\u20AC\\u00A3\\u00A5\\u20B9])?$")

    static func isNumeric(_ text: String) -> Bool {
        let range = NSRange(text.startIndex..., in: text)
        return numberPattern?.firstMatch(in: text, range: range) != nil
    }

    /// No value here, so it says nothing about what the column holds.
    static func isBlank(_ text: String) -> Bool {
        ["", "-", "\u{2013}", "\u{2014}", "n/a"].contains(text.trimmingCharacters(in: .whitespaces).lowercased())
    }

    /// Every cell with a value is a number. A badge or button has no vote.
    static func isNumberColumn(_ cells: [GenUiCell]) -> Bool {
        var hasNumber = false
        for cell in cells {
            let words: String
            switch cell {
            // A column of years is a list of names: 2024 is not more than 2023.
            case .number(_, let isYear): if isYear { return false }; hasNumber = true; continue
            case .text(let text), .node(.prose(let text, _)): words = text
            case .node: continue
            }
            if isBlank(words) { continue }
            guard isNumeric(words) else { return false }
            hasNumber = true
        }
        return hasNumber
    }

    /// 2024 and 2025 in one column are years, which no one writes as 2,024.
    static func areYears(_ numbers: [Double]) -> Bool {
        !numbers.isEmpty && numbers.allSatisfy { $0.rounded() == $0 && (1_900...2_100).contains($0) }
    }
}

/// Tables and charts.
extension CardsReader {
    mutating func data(_ type: String, _ p: Props, depth: Int) -> GenUiNode? {
        switch type {
        case "Table":
            return table(columns: array(p["columns"]), rows: array(p["rows"]).map { array($0) }, depth: depth)
        case "Chart":
            return chart(p, depth: depth)
        default: return nil
        }
    }

    mutating func table(columns rawColumns: [JSONValue], rows rawRows: [[JSONValue]], depth: Int) -> GenUiNode? {
        let width = max(rawColumns.count, rawRows.map(\.count).max() ?? 0)
        guard width > 0, !rawRows.isEmpty else { return nil }
        if width > GenUiLimits.maxTableColumns { isTruncated = true }
        let count = min(width, GenUiLimits.maxTableColumns)
        let columns = (0..<count).map { $0 < rawColumns.count ? text(rawColumns[$0]) : "" }
        let kept = Array(capped(rawRows, Limits.rows))
        let years = Set((0..<count).filter { column in
            GenUiCardsTree.areYears(kept.compactMap { $0.count > column ? GenUiTree.number($0[column]) : nil })
        })
        var rows: [[GenUiCell]] = []
        for raw in kept {
            rows.append((0..<count).map { $0 < raw.count ? cell(raw[$0], isYear: years.contains($0), depth: depth) : .text("") })
        }
        let numeric = (0..<count).filter { column in GenUiCardsTree.isNumberColumn(rows.map { $0[column] }) }
        return .dataTable(GenUiTable(columns: columns, rows: rows, numeric: Set(numeric)))
    }

    mutating func cell(_ value: JSONValue, isYear: Bool, depth: Int) -> GenUiCell {
        if GenUiTree.node(value) != nil { return node(value, depth: depth + 1).map { .node($0) } ?? .text("") }
        if let number = GenUiTree.number(value) { return .number(number, isYear: isYear) }
        return .text(text(value))
    }

    /// Data a chart cannot show faithfully (repeated categories, gaps, a
    /// negative slice, more series than colours) is drawn as a table.
    mutating func chart(_ p: Props, depth: Int) -> GenUiNode? {
        let rows: [Props] = array(p["data"]).compactMap {
            if case .object(let row) = $0 { return row }
            return nil
        }
        let names = array(p["series"]).compactMap { GenUiTree.string($0) }
        guard !rows.isEmpty, !names.isEmpty else { return nil }
        let x = GenUiTree.string(p["x"])
        let kind = GenUiTree.string(p["type"]) ?? "bar"
        let height = points(p["height"], 120...480)
        if kind == "scatter" {
            if let x, var spec = scatter(rows, x: x, names: names) {
                spec.height = height
                return .scatter(spec)
            }
        } else if var spec = categorical(rows, kind: kind, x: x, names: names, stacked: flag(p["stacked"])) {
            spec.height = height
            return .chart(spec)
        }
        let keys = (x.map { [$0] } ?? []) + names
        return table(columns: keys.map { .string($0) }, rows: rows.map { row in keys.map { row[$0] ?? .null } }, depth: depth)
    }

    mutating func categorical(_ rows: [Props], kind: String, x: String?, names: [String], stacked: Bool) -> ChatChartSpec? {
        let kinds: [String: ChatChartSpec.Kind] = ["bar": .bar, "line": .line, "area": .area, "pie": .pie, "donut": .donut]
        guard let kind = kinds[kind] else { return nil }
        var labels: [String] = []
        for (index, row) in rows.enumerated() {
            labels.append(x.map { text(row[$0]) } ?? String(index + 1))
        }
        var series: [ChatChartSpec.Series] = []
        for name in names {
            let values = rows.compactMap { GenUiTree.number($0[name]) }
            guard values.count == rows.count else { return nil }
            series.append(ChatChartSpec.Series(name: text(.string(name)), values: values))
        }
        return ChatChartSpec(kind: kind, title: nil, labels: labels, series: series, isStacked: stacked).validated()
    }

    mutating func scatter(_ rows: [Props], x: String, names: [String]) -> GenUiScatter? {
        guard names.count <= ChatChartSpec.maxCategoricalColors, Set(names).count == names.count,
            rows.count <= ChatChartSpec.maxCategories
        else { return nil }
        var series: [GenUiScatter.Series] = []
        for name in names {
            let points = rows.compactMap { row -> GenUiScatter.Point? in
                guard let a = GenUiTree.number(row[x]), let b = GenUiTree.number(row[name]) else { return nil }
                return GenUiScatter.Point(x: a, y: b)
            }
            guard points.count == rows.count else { return nil }
            series.append(GenUiScatter.Series(name: text(.string(name)), points: points))
        }
        return GenUiScatter(xName: text(.string(x)), series: series)
    }
}
