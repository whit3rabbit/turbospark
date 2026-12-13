import XCTest
import TurboSpark
@testable import TurboSparkApp

/// Covers the welcome screen's grouping and ordering. Fixtures decode the
/// wire shape, as `ModelHubFilterTests` does, because the memberwise inits
/// are internal to the binding.
@MainActor
final class WelcomeModelPicksTests: XCTestCase {
    private func entry(
        _ alias: String,
        status: String = "verified",
        kind: String = "model",
        released: String? = nil,
        upstream: String? = nil,
        featuredRank: Int? = nil
    ) throws -> CatalogEntry {
        var fields = [
            "\"alias\": \"\(alias)\"", "\"name\": \"\(alias)\"", "\"family\": \"qwen4exp\"",
            "\"kind\": \"\(kind)\"", "\"download_bytes\": 1", "\"install_bytes\": 1",
            "\"status\": \"\(status)\"", "\"installed\": false",
        ]
        if let released { fields.append("\"released\": \"\(released)\"") }
        if let upstream { fields.append("\"upstream\": \"\(upstream)\"") }
        if let featuredRank { fields.append("\"featured_rank\": \(featuredRank)") }
        let json = "{" + fields.joined(separator: ",") + "}"
        return try JSONDecoder().decode(CatalogEntry.self, from: Data(json.utf8))
    }

    private func rec(
        _ alias: String,
        runs: Bool = true,
        verdict: String = "resident",
        memory: UInt64 = 1_000,
        counted: String = "estimated",
        disk: UInt64 = 1_000,
        context: UInt32 = 4096,
        speed: Double? = nil,
        evidence: String? = "verified",
        suspicious: Bool = false
    ) throws -> ModelRecommendation {
        let speedJSON = speed.map { "\($0)" } ?? "null"
        let evidenceJSON = evidence.map { "\"\($0)\"" } ?? "null"
        let json = """
        {"alias": "\(alias)", "name": "\(alias)", "family": null,
         "verdict": "\(verdict)", "verdictSummary": "", "runs": \(runs),
         "countedBytes": \(memory), "countedSource": "\(counted)",
         "installBytes": \(disk), "slotCacheSlots": 16, "largestContext": \(context),
         "notes": [], "toksPerSecondMin": \(speedJSON), "toksPerSecondMax": \(speedJSON),
         "evidence": \(evidenceJSON), "suspicious": \(suspicious)}
        """
        return try JSONDecoder().decode(ModelRecommendation.self, from: Data(json.utf8))
    }

    /// Thirty quants of one upstream model are one row, and it says how many
    /// it stands for.
    func testQuantsOfOneUpstreamCollapseToOneRow() throws {
        let aliases = (0..<30).map { "qwen4-q\($0)" }
        let catalog = try aliases.map {
            try entry($0, status: "runs", released: "2026-12-03", upstream: "Qwen/Qwen4-35B-A3B")
        }
        let recs = try aliases.map { try rec($0, evidence: "runs") }
        let picks = WelcomeModelPicks.picks(recommendations: recs, catalog: catalog)
        XCTAssertEqual(picks.map(\.id), ["qwen4-q0"])
        XCTAssertEqual(picks.first?.variantCount, 30)
    }

    /// The curator's featured row wins its group over the engine's first row.
    func testAFeaturedRowRepresentsItsGroup() throws {
        let catalog = [
            try entry("plain", upstream: "o/m"),
            try entry("mtp", upstream: "o/m", featuredRank: 4),
            try entry("vision", upstream: "o/m", featuredRank: 7),
        ]
        let recs = try ["plain", "vision", "mtp"].map { try rec($0) }
        let picks = WelcomeModelPicks.picks(recommendations: recs, catalog: catalog)
        XCTAssertEqual(picks.map(\.id), ["mtp"])
    }

    /// Only what runs here is offered: refused, unsized, suspicious, vision
    /// towers and rows another workspace owns all stay out.
    func testOnlyRunnableChatModelsAreOffered() throws {
        let aliases = ["ok", "refused", "unknown", "suspicious", "tower", VectorizeController.modelAlias]
        let catalog = try aliases.map {
            try entry($0, kind: $0 == "tower" ? "vision-tower" : "model")
        }
        let recs = [
            try rec("ok"),
            try rec("refused", runs: false, verdict: "refused"),
            try rec("unknown", runs: false, verdict: "unknown"),
            try rec("suspicious", suspicious: true),
            try rec("tower"),
            try rec(VectorizeController.modelAlias),
        ]
        let picks = WelcomeModelPicks.picks(recommendations: recs, catalog: catalog)
        XCTAssertEqual(picks.map(\.id), ["ok"])
    }

    private func picks(_ rows: [(String, String?, ModelRecommendation)]) throws -> [WelcomeModelPick] {
        let catalog = try rows.map { try entry($0.0, released: $0.1) }
        return WelcomeModelPicks.picks(recommendations: rows.map(\.2), catalog: catalog)
    }

    /// Latest is newest first, and an undated row sorts after every dated one
    /// in both directions rather than reading as the oldest.
    func testLatestPutsUndatedRowsLastInBothDirections() throws {
        let rows = try picks([
            ("undated", nil, rec("undated")),
            ("old", "2024-09-16", rec("old")),
            ("new", "2026-12-03", rec("new")),
        ])
        XCTAssertEqual(
            WelcomeModelPicks.sorted(rows, by: WelcomeLens.latest.sort).map(\.id),
            ["new", "old", "undated"])
        XCTAssertEqual(
            WelcomeModelPicks.sorted(rows, by: WelcomeSort(.released).selecting(.released)).map(\.id),
            ["old", "new", "undated"])
    }

    /// Fastest uses this chip's measured rate, and an unmeasured row is last,
    /// not slowest.
    func testFastestPutsUnmeasuredLast() throws {
        let rows = try picks([
            ("unmeasured", nil, rec("unmeasured")),
            ("slow", nil, rec("slow", speed: 12)),
            ("fast", nil, rec("fast", speed: 80)),
        ])
        XCTAssertEqual(WelcomeModelPicks.sorted(rows, by: WelcomeLens.fastest.sort).map(\.id),
                       ["fast", "slow", "unmeasured"])
        XCTAssertEqual(WelcomeModelPicks.sorted(rows, by: WelcomeSort(.speed, ascending: true)).map(\.id),
                       ["slow", "fast", "unmeasured"])
    }

    /// Lightest sorts by what the engine allocates; an unsized footprint (a
    /// zero from an unread header) is unknown, never the lightest.
    func testLightestTreatsAnUnsizedFootprintAsUnknown() throws {
        let rows = try picks([
            ("unsized", nil, rec("unsized", memory: 0, counted: "unknown")),
            ("big", nil, rec("big", memory: 9_000)),
            ("small", nil, rec("small", memory: 2_000)),
        ])
        XCTAssertEqual(WelcomeModelPicks.sorted(rows, by: WelcomeLens.lightest.sort).map(\.id),
                       ["small", "big", "unsized"])
    }

    func testMostContextAndDiskOrders() throws {
        let rows = try picks([
            ("short", nil, rec("short", disk: 30, context: 4096)),
            ("long", nil, rec("long", disk: 10, context: 262_144)),
        ])
        XCTAssertEqual(WelcomeModelPicks.sorted(rows, by: WelcomeLens.mostContext.sort).map(\.id),
                       ["long", "short"])
        XCTAssertEqual(WelcomeModelPicks.sorted(rows, by: WelcomeSort(.disk)).map(\.id),
                       ["long", "short"])
    }

    /// The top pick is the newest that runs, ungated rows included, but never
    /// a caveat row.
    func testTopPickIsNewestButNeverCaveat() throws {
        let catalog = [
            try entry("caveat", status: "caveat", released: "2026-12-10"),
            try entry("ungated", status: "runs", released: "2026-12-03"),
            try entry("verified", released: "2026-11-20"),
        ]
        let recs = [
            try rec("verified"),
            try rec("ungated", evidence: "runs"),
            try rec("caveat", evidence: "caveat"),
        ]
        let picks = WelcomeModelPicks.picks(recommendations: recs, catalog: catalog)
        let top = WelcomeModelPicks.topPick(picks)
        XCTAssertEqual(top?.id, "ungated")
        XCTAssertEqual(top?.isUngated, true)
    }

    /// A header click flips the active column and starts another column in
    /// its natural direction; only the four preset states map to a lens.
    func testHeaderClicksAndLensMapping() {
        let latest = WelcomeLens.latest.sort
        XCTAssertEqual(latest.selecting(.released), WelcomeSort(.released, ascending: true))
        XCTAssertEqual(latest.selecting(.memory), WelcomeSort(.memory, ascending: true))
        XCTAssertEqual(WelcomeLens.matching(WelcomeSort(.memory)), .lightest)
        XCTAssertNil(WelcomeLens.matching(WelcomeSort(.disk)))
        XCTAssertNil(WelcomeLens.matching(WelcomeSort(.released, ascending: true)))
    }

    /// The probe-always flag must not change existing cache fingerprints: a
    /// synthesized encoder omits it when it is off.
    func testProbeAlwaysKeepsExistingCacheFingerprints() throws {
        let off = ModelRecommendationCache.Key(
            telemetry: nil, configuration: "c", catalog: "k", probeIfNeeded: true)
        let on = ModelRecommendationCache.Key(
            telemetry: nil, configuration: "c", catalog: "k", probeIfNeeded: true, probeAlways: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let offJSON = String(decoding: try encoder.encode(off), as: UTF8.self)
        XCTAssertFalse(offJSON.contains("probeAlways"), offJSON)
        XCTAssertNotEqual(try off.fingerprint, try on.fingerprint)
    }

    /// While the first check runs, the unsized models newer than the top pick
    /// are named, one per upstream and newest first; older ones, refused
    /// ones and task models are not.
    func testUncheckedNewerNamesOnlyNewerUnsizedModels() throws {
        let catalog = [
            try entry("qwen4-a", status: "runs", released: "2026-12-03", upstream: "Qwen/Qwen4-35B-A3B"),
            try entry("qwen4-b", status: "runs", released: "2026-12-03", upstream: "Qwen/Qwen4-35B-A3B"),
            try entry("inkling", released: "2026-11-20", upstream: "thinkingmachines/Inkling-2-Mini"),
            try entry("big", released: "2026-11-30", upstream: "o/Too-Big"),
            try entry("old", released: "2026-01-01", upstream: "o/Old"),
            try entry("undated"),
            try entry(VectorizeController.modelAlias, released: "2026-11-25", upstream: "o/Svg"),
        ]
        let recs = [
            try rec("qwen4-a", runs: false, verdict: "unknown", counted: "unknown"),
            try rec("qwen4-b", runs: false, verdict: "unknown", counted: "unknown"),
            try rec("inkling", runs: false, verdict: "unknown", counted: "unknown"),
            try rec("big", runs: false, verdict: "refused"),
            try rec("old", runs: false, verdict: "unknown", counted: "unknown"),
            try rec("undated", runs: false, verdict: "unknown", counted: "unknown"),
            try rec(VectorizeController.modelAlias, runs: false, verdict: "unknown", counted: "unknown"),
        ]
        XCTAssertEqual(
            WelcomeModelPicks.uncheckedNewer(recommendations: recs, catalog: catalog, than: "2026-10-07"),
            ["Qwen4-35B-A3B", "Inkling-2-Mini"])
        XCTAssertEqual(
            WelcomeModelPicks.uncheckedNewer(recommendations: recs, catalog: catalog, than: "2026-12-03"), [],
            "nothing newer than the pick is unsized, so the pick stands")
        XCTAssertEqual(
            WelcomeModelPicks.uncheckedNewer(recommendations: recs, catalog: catalog, than: nil, limit: 10),
            ["Qwen4-35B-A3B", "Inkling-2-Mini", "Old"])
    }

    func testDisplayNamePrefersTheUpstreamName() throws {
        XCTAssertEqual(WelcomeModelPicks.displayName(try entry("a", upstream: "Qwen/Qwen4-35B-A3B")), "Qwen4-35B-A3B")
        let named = try JSONDecoder().decode(CatalogEntry.self, from: Data("""
        {"alias": "m", "name": "MiniCPM-V 4.7 (MLX mxfp4, group 32)", "family": "x", "kind": "model",
         "download_bytes": 1, "install_bytes": 1, "status": "verified", "installed": false}
        """.utf8))
        XCTAssertEqual(WelcomeModelPicks.displayName(named), "MiniCPM-V 4.7")
    }
}
