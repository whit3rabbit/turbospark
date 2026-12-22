import AppKit
import SwiftUI
import TurboSpark
import XCTest

@testable import TurboSparkApp

/// Draws the welcome screen's top pick and model table offscreen, the way
/// `LibraryOfferBannerViewTests` does, at a wide width (columns), a narrow
/// one (stacked rows), the largest text size, right-to-left Arabic and dark.
/// A hosted tree exposes no accessibility nodes in a unit test, so the checks
/// are layout ones: nothing widens past its frame, larger text only grows the
/// height, and every variant draws.
///
/// Set `TURBOSPARK_WELCOME_RENDER_DIR` to a folder to also write each variant
/// as a PNG for a visual check.
@MainActor
final class WelcomeModelTableRenderTests: XCTestCase {
    private func entry(
        _ alias: String, family: String, status: String = "verified",
        released: String? = nil, upstream: String? = nil, featuredRank: Int? = nil
    ) throws -> CatalogEntry {
        var fields = [
            "\"alias\": \"\(alias)\"", "\"name\": \"\(alias)\"", "\"family\": \"\(family)\"",
            "\"kind\": \"model\"", "\"download_bytes\": 1", "\"install_bytes\": 1",
            "\"status\": \"\(status)\"", "\"installed\": false",
        ]
        if let released { fields.append("\"released\": \"\(released)\"") }
        if let upstream { fields.append("\"upstream\": \"\(upstream)\"") }
        if let featuredRank { fields.append("\"featured_rank\": \(featuredRank)") }
        return try JSONDecoder().decode(CatalogEntry.self, from: Data(("{" + fields.joined(separator: ",") + "}").utf8))
    }

    private func rec(
        _ alias: String, family: String, memoryMiB: UInt64, counted: String = "estimated",
        diskGiB: Double, context: UInt32, speed: (Double, Double)?, evidence: String
    ) throws -> ModelRecommendation {
        let low = speed.map { "\($0.0)" } ?? "null"
        let high = speed.map { "\($0.1)" } ?? "null"
        let json = """
        {"alias": "\(alias)", "name": "\(alias)", "family": "\(family)",
         "verdict": "resident", "verdictSummary": "", "runs": true,
         "countedBytes": \(memoryMiB << 20), "countedSource": "\(counted)",
         "installBytes": \(UInt64(diskGiB * 1_073_741_824)), "slotCacheSlots": 16,
         "largestContext": \(context), "notes": [], "toksPerSecondMin": \(low),
         "toksPerSecondMax": \(high), "evidence": "\(evidence)", "suspicious": false}
        """
        return try JSONDecoder().decode(ModelRecommendation.self, from: Data(json.utf8))
    }

    /// A mix like a 36 GB Mac sees: the newest model is a `runs`-tier MoE
    /// with many quants, then dated verified rows, then an undated one.
    private func picks() throws -> [WelcomeModelPick] {
        let qwen4 = (0..<30).map { "qwen4-35b-a3b-q\($0)" }
        var catalog = try qwen4.map {
            try entry($0, family: "qwen4exp", status: "runs", released: "2026-12-03", upstream: "Qwen/Qwen4-35B-A3B")
        }
        var recs = try qwen4.map {
            try rec($0, family: "qwen4exp", memoryMiB: 1_712, diskGiB: 21.8, context: 65_536, speed: nil, evidence: "runs")
        }
        let rows: [(String, String, String?, String?, UInt64, Double, UInt32, (Double, Double)?)] = [
            ("inkling2-mini", "inkling2_loop", "2026-11-20", "thinkingmachines/Inkling-2-Mini", 2_662, 18.8, 131_072, (15, 18)),
            ("qwen38-27b", "qwen38", "2026-08-05", "Qwen/Qwen3.8-27B", 661, 14.2, 226_304, (17, 19)),
            ("qwen36", "qwen36", "2026-04-15", "Qwen/Qwen3.6-35B-A3B", 1_638, 16.8, 65_536, (33, 38)),
            ("gemma4", "gemma4", "2026-03-11", "google/gemma-4-26B-A4B-it", 2_150, 12.1, 32_768, (33, 46)),
            ("lfm3-1.7b", "lfm3", "2026-10-23", "LiquidAI/LFM3-1.7B", 351, 0.95, 32_768, (68, 198)),
            ("ornith9b", "ornith", nil, nil, 438, 8.9, 16_384, (24, 25)),
            ("mistral7b", "llama", "2024-05-22", "mistralai/Mistral-7B-Instruct-v0.3", 1_203, 4.1, 8_192, nil),
        ]
        for (alias, family, released, upstream, memory, disk, context, speed) in rows {
            catalog.append(try entry(alias, family: family, released: released, upstream: upstream))
            recs.append(try rec(alias, family: family, memoryMiB: memory, diskGiB: disk, context: context, speed: speed, evidence: "verified"))
        }
        return WelcomeModelPicks.picks(recommendations: recs, catalog: catalog)
    }

    private func screen(_ picks: [WelcomeModelPick], model: AppModel) -> AnyView {
        AnyView(
            VStack(alignment: .leading, spacing: 16) {
                if let top = WelcomeModelPicks.topPick(picks) {
                    WelcomeTopPickCard(pick: top, model: model)
                }
                WelcomeModelTable(picks: picks, sort: .constant(WelcomeLens.latest.sort), model: model)
            }
            .padding(24))
    }

    private func host(
        _ content: AnyView, width: CGFloat, dark: Bool = false, rtl: Bool = false,
        dynamicType: DynamicTypeSize? = nil, locale: String = "en"
    ) async -> NSHostingView<AnyView> {
        var view = AnyView(
            content
                .appThemed()
                .frame(width: width)
                .background(Color(nsColor: .windowBackgroundColor))
                .environment(\.colorScheme, dark ? .dark : .light)
                .environment(\.layoutDirection, rtl ? .rightToLeft : .leftToRight)
                .environment(\.locale, Locale(identifier: locale)))
        if let dynamicType { view = AnyView(view.environment(\.dynamicTypeSize, dynamicType)) }
        let host = NSHostingView(rootView: view)
        host.frame = NSRect(x: 0, y: 0, width: width, height: 1_600)
        let window = NSWindow(contentRect: host.frame, styleMask: [.titled], backing: .buffered, defer: false)
        window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        window.contentView = host
        // The table measures its own width through a preference, so let a few
        // layout passes run before the final size is read.
        for _ in 0..<12 {
            host.layoutSubtreeIfNeeded()
            host.displayIfNeeded()
            try? await Task.sleep(nanoseconds: 50_000_000)
            spinMainRunLoop()
        }
        host.frame.size.height = host.fittingSize.height
        host.layoutSubtreeIfNeeded()
        return host
    }

    /// Synchronous on purpose: `RunLoop.run(until:)` is unavailable directly
    /// inside an async function.
    private func spinMainRunLoop() {
        RunLoop.main.run(until: Date().addingTimeInterval(0.05))
    }

    private func draw(_ host: NSHostingView<AnyView>, name: String) throws -> NSBitmapImageRep {
        let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
        host.cacheDisplay(in: host.bounds, to: bitmap)
        if let dir = ProcessInfo.processInfo.environment["TURBOSPARK_WELCOME_RENDER_DIR"], !dir.isEmpty {
            let url = URL(fileURLWithPath: dir).appendingPathComponent("welcome-\(name).png")
            try bitmap.representation(using: .png, properties: [:])?.write(to: url)
        }
        return bitmap
    }

    private func drewSomething(_ bitmap: NSBitmapImageRep) -> Bool {
        guard let data = bitmap.bitmapData else { return false }
        let count = bitmap.bytesPerRow * bitmap.pixelsHigh
        guard count > 8 else { return false }
        return (0..<count).contains { data[$0] != data[0] }
    }

    func testTheWelcomeListHoldsAcrossWidthsTextSizesAndDirections() async throws {
        let picks = try picks()
        XCTAssertEqual(picks.count, 8, "thirty Qwen4 quants are one row")
        XCTAssertEqual(WelcomeModelPicks.topPick(picks)?.id, "qwen4-35b-a3b-q0", "the newest model leads")
        let model = AppModel()
        let variants: [(String, CGFloat, Bool, Bool, DynamicTypeSize?, String)] = [
            ("wide", 1_000, false, false, nil, "en"),
            ("narrow", 560, false, false, nil, "en"),
            ("wide-dark", 1_000, true, false, nil, "en"),
            ("wide-largest", 1_000, false, false, .accessibility3, "en"),
            ("wide-ar", 1_000, false, true, nil, "ar"),
            ("narrow-de", 560, false, false, nil, "de"),
        ]
        var heights: [String: CGFloat] = [:]
        for (name, width, dark, rtl, dynamicType, locale) in variants {
            let hosted = await host(screen(picks, model: model), width: width, dark: dark, rtl: rtl,
                                    dynamicType: dynamicType, locale: locale)
            XCTAssertEqual(hosted.fittingSize.width, width, accuracy: 1, "\(name) must not widen past its frame")
            heights[name] = hosted.bounds.height
            XCTAssertTrue(drewSomething(try draw(hosted, name: name)), "\(name) drew nothing")
        }
        for (name, width, locale) in [("pending", CGFloat(1_000), "en"), ("pending-narrow-de", CGFloat(560), "de")] {
            let card = AnyView(WelcomePendingTopPickCard(
                names: ["Qwen4-35B-A3B", "Inkling-2-Mini"],
                progress: ModelRecommendationProbeProgress(completed: 40, total: 150)).padding(24))
            let hosted = await host(card, width: width, locale: locale)
            XCTAssertEqual(hosted.fittingSize.width, width, accuracy: 1, "\(name) must not widen past its frame")
            XCTAssertTrue(drewSomething(try draw(hosted, name: name)), "\(name) drew nothing")
        }
        XCTAssertGreaterThan(heights["narrow"] ?? 0, heights["wide"] ?? 0, "a narrow window stacks rows instead of clipping")
        XCTAssertGreaterThan(heights["wide-largest"] ?? 0, heights["wide"] ?? 0, "larger text grows the list")
    }
}
