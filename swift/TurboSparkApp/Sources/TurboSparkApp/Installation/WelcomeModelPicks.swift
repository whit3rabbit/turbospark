import Foundation
import TurboSpark

/// One model on the welcome screen: the engine's fit for this Mac joined with
/// its catalog row, standing in for every quantization of the same upstream.
struct WelcomeModelPick: Identifiable, Equatable {
    let recommendation: ModelRecommendation
    let entry: CatalogEntry
    /// Runnable rows of the same upstream model this one stands for, itself
    /// included. The rest stay in the Model Hub.
    let variantCount: Int

    var id: String { recommendation.alias }

    /// `YYYY-MM-DD`, or nil when the catalog has no confirmed date.
    var released: String? { entry.released }

    /// What the engine allocates, or nil when nothing has sized the row.
    /// **A zero from an unread header is not a measurement** (`CountedSource`).
    var memoryBytes: UInt64? {
        recommendation.countedSource == .unknown ? nil : recommendation.countedBytes
    }

    var diskBytes: UInt64 { recommendation.installBytes }

    /// Decode floor measured on THIS chip. Another chip's band is not used to
    /// sort: tok/s does not transfer across silicon.
    var speedMin: Double? { recommendation.toksPerSecondMin }

    /// The largest context this Mac affords, or nil when unsized.
    var context: UInt32? {
        guard recommendation.countedSource != .unknown, recommendation.largestContext > 0 else {
            return nil
        }
        return recommendation.largestContext
    }

    /// `verified`, `runs` or `caveat`. An older engine sends no evidence, so
    /// the catalog's own status answers instead.
    var evidence: String { recommendation.evidence ?? entry.status }

    /// Installed and generated coherent text here, with no frozen quality or
    /// memory row. Shown with a label rather than hidden (user decision).
    var isUngated: Bool { evidence == "runs" }
}

/// A column the welcome list can sort by.
enum WelcomeSortKey: String, CaseIterable, Identifiable {
    case released, memory, disk, speed, context

    var id: String { rawValue }

    /// The direction a reader means by clicking the column: smaller is better
    /// for what it costs, larger is better for what it gives.
    var ascendingByDefault: Bool {
        switch self {
        case .memory, .disk: return true
        case .released, .speed, .context: return false
        }
    }
}

struct WelcomeSort: Equatable {
    var key: WelcomeSortKey
    var ascending: Bool

    init(_ key: WelcomeSortKey, ascending: Bool? = nil) {
        self.key = key
        self.ascending = ascending ?? key.ascendingByDefault
    }

    /// A header click: the same column flips, another column starts in its
    /// natural direction.
    func selecting(_ key: WelcomeSortKey) -> WelcomeSort {
        key == self.key ? WelcomeSort(key, ascending: !ascending) : WelcomeSort(key)
    }
}

/// The preset orders the pill picker offers. Four, the most `AppPillPicker`
/// takes (DESIGN.md); Disk is a column header only.
enum WelcomeLens: String, CaseIterable, Identifiable {
    case latest, fastest, lightest, mostContext

    var id: String { rawValue }

    var sort: WelcomeSort {
        switch self {
        case .latest: return WelcomeSort(.released)
        case .fastest: return WelcomeSort(.speed)
        case .lightest: return WelcomeSort(.memory)
        case .mostContext: return WelcomeSort(.context)
        }
    }

    /// The lens a sort state corresponds to, if any (Disk has none, and so
    /// does a flipped direction).
    static func matching(_ sort: WelcomeSort) -> WelcomeLens? {
        allCases.first { $0.sort == sort }
    }
}

/// Builds and orders the welcome screen's list. SwiftUI-free so it is tested
/// directly, like `ModelHubFilter`.
@MainActor
enum WelcomeModelPicks {
    /// Rows another workspace opens for one task, which a new user looking
    /// for a chat model should not be offered first. The aliases come from
    /// the workspaces that own them; the two OCR rows have no workspace
    /// constant. All of them stay in the Model Hub.
    static let taskModelAliases: Set<String> = [
        VectorizeController.modelAlias,
        HumanizeController.modelAlias,
        "dsocr",
        "unlimited-ocr-2-4bit",
    ]

    /// One pick per upstream model that runs here, in the engine's order.
    ///
    /// `recommendations` must be in the engine's ranked order: the first row
    /// of a group in that order is its representative unless the group has a
    /// featured row, because a curator's choice outranks a measured rate.
    static func picks(
        recommendations: [ModelRecommendation],
        catalog: [CatalogEntry]
    ) -> [WelcomeModelPick] {
        let entries = Dictionary(catalog.map { ($0.alias, $0) }, uniquingKeysWith: { a, _ in a })
        var order: [String] = []
        var groups: [String: [(ModelRecommendation, CatalogEntry)]] = [:]
        for rec in recommendations {
            guard rec.runs, !rec.isSuspicious,
                  let entry = entries[rec.alias], !entry.isVisionTower,
                  !taskModelAliases.contains(rec.alias)
            else { continue }
            let group = entry.upstream ?? entry.alias
            if groups[group] == nil { order.append(group) }
            groups[group, default: []].append((rec, entry))
        }
        return order.compactMap { group in
            guard let rows = groups[group], let first = rows.first else { return nil }
            let featured = rows
                .filter { $0.1.featuredRank != nil }
                .min { ($0.1.featuredRank ?? .max) < ($1.1.featuredRank ?? .max) }
            let pick = featured ?? first
            return WelcomeModelPick(recommendation: pick.0, entry: pick.1, variantCount: rows.count)
        }
    }

    /// `picks` in `sort` order. **A row with no value for the key sorts last
    /// in BOTH directions**: an unmeasured speed is not the slowest, and an
    /// undated model is not the oldest. Ties keep the engine's order.
    static func sorted(_ picks: [WelcomeModelPick], by sort: WelcomeSort) -> [WelcomeModelPick] {
        let indexed = Array(picks.enumerated())
        return indexed.sorted { lhs, rhs in
            switch (value(lhs.element, sort.key), value(rhs.element, sort.key)) {
            case let (l?, r?) where l != r:
                return sort.ascending ? l < r : l > r
            case (.some, nil): return true
            case (nil, .some): return false
            default: return lhs.offset < rhs.offset
            }
        }.map(\.element)
    }

    /// The single model the screen leads with: the newest that runs here,
    /// never a `caveat` row. Undated rows can still lead when nothing is dated.
    static func topPick(_ picks: [WelcomeModelPick]) -> WelcomeModelPick? {
        sorted(picks, by: WelcomeSort(.released)).first { $0.evidence != "caveat" }
    }

    /// Models newer than `date` that the engine has not sized yet, one name
    /// per upstream, newest first. While the first header check runs, these
    /// are why the top pick is not final: on a fresh install Qwen4 and
    /// Inkling stay unsized for minutes, and naming an older model "newest"
    /// in the meantime is wrong. `date` nil means no pick yet.
    static func uncheckedNewer(
        recommendations: [ModelRecommendation],
        catalog: [CatalogEntry],
        than date: String?,
        limit: Int = 3
    ) -> [String] {
        let entries = Dictionary(catalog.map { ($0.alias, $0) }, uniquingKeysWith: { a, _ in a })
        var seen = Set<String>()
        var found: [(released: String, name: String)] = []
        for rec in recommendations where rec.verdict == .unknown && !rec.isSuspicious {
            guard let entry = entries[rec.alias], !entry.isVisionTower,
                  !taskModelAliases.contains(rec.alias),
                  let released = entry.released
            else { continue }
            if let date, released <= date { continue }
            let group = entry.upstream ?? entry.alias
            guard seen.insert(group).inserted else { continue }
            found.append((released, displayName(entry)))
        }
        return found.sorted { $0.released > $1.released }.prefix(limit).map(\.name)
    }

    /// The upstream repo's name ("Qwen4-35B-A3B"), else the catalog name
    /// without its format note in parentheses.
    static func displayName(_ entry: CatalogEntry) -> String {
        if let upstream = entry.upstream, let name = upstream.split(separator: "/").last {
            return String(name)
        }
        let head = entry.name.split(separator: "(", maxSplits: 1).first.map(String.init) ?? entry.name
        let trimmed = head.trimmingCharacters(in: .whitespaces)
        return trimmed.isEmpty ? entry.name : trimmed
    }

    /// A sortable value for one key; nil means unknown. Dates compare as
    /// `YYYY-MM-DD` strings, mapped into a number so one comparison serves.
    static func value(_ pick: WelcomeModelPick, _ key: WelcomeSortKey) -> Double? {
        switch key {
        case .released:
            guard let released = pick.released else { return nil }
            let digits = released.filter(\.isNumber)
            return digits.count == 8 ? Double(digits) : nil
        case .memory: return pick.memoryBytes.map(Double.init)
        case .disk: return Double(pick.diskBytes)
        case .speed: return pick.speedMin
        case .context: return pick.context.map(Double.init)
        }
    }
}
