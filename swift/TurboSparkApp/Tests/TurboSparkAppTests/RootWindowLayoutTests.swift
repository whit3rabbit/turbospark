import AppKit
import SwiftUI
import XCTest
@testable import TurboSparkApp

@MainActor
final class RootWindowLayoutTests: XCTestCase {
    private func withWindow(
        size: CGSize,
        styleMask: NSWindow.StyleMask = [.borderless, .resizable],
        check: (AppModel, NSWindow, NSView) async throws -> Void
    ) async throws {
        let model = AppModel()
        model.stopCronScheduler()
        model.activeSection = .files
        model.installed = []
        model.selected = nil
        model.modelDownloads = []
        model.isDownloadManagerExpanded = false
        model.activeToast = nil
        let suite = "RootWindowLayoutTests-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defaults.set(true, forKey: "TurboSpark.chatSidebarVisible")
        defaults.set(true, forKey: "TurboSpark.inspectorVisible")
        let previousShutdown = AppShutdownCoordinator.shared.onTerminate
        let previousMotion = AppearanceManager.shared.reduceMotion
        AppearanceManager.shared.reduceMotion = .on
        let host = NSHostingView(rootView: RootView(model: model)
            .defaultAppStorage(defaults).environment(\.colorScheme, .dark))
        host.appearance = NSAppearance(named: .darkAqua)
        let window = NSWindow(
            contentRect: NSRect(origin: .zero, size: size),
            styleMask: styleMask, backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = host
        defer {
            window.close()
            AppearanceManager.shared.reduceMotion = previousMotion
            AppShutdownCoordinator.shared.onTerminate = previousShutdown
            defaults.removePersistentDomain(forName: suite)
        }
        try await settle(host)
        try await check(model, window, host)
    }

    private func settle(_ host: NSView) async throws {
        for _ in 0..<3 {
            host.layoutSubtreeIfNeeded()
            if let warm = host.bitmapImageRepForCachingDisplay(in: host.bounds) {
                host.cacheDisplay(in: host.bounds, to: warm)
            }
            try await Task.sleep(for: .milliseconds(60))
        }
    }

    func testDownloadsDoNotPaintOverTheInspector() async throws {
        try await withWindow(size: CGSize(width: 1320, height: 800)) { model, _, host in
            for expanded in [false, true] {
                model.isDownloadManagerExpanded = expanded
                try await settle(host)
                let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
                host.cacheDisplay(in: host.bounds, to: bitmap)
                // This region contains the inspector's form, above the open
                // download card. An opaque overlay turns it into a solid strip.
                let scale = CGFloat(bitmap.pixelsWide) / host.bounds.width
                let left = Int((host.bounds.width - 280) * scale)
                let right = Int((host.bounds.width - 30) * scale)
                let top = Int(60 * scale)
                let bottom = Int(250 * scale)
                let reference = try XCTUnwrap(bitmap.colorAt(x: left, y: top)?.usingColorSpace(.deviceRGB))
                var visibleDetails = 0
                for y in stride(from: top, to: bottom, by: 3) {
                    for x in stride(from: left, to: right, by: 3) {
                        let color = try XCTUnwrap(bitmap.colorAt(x: x, y: y)?.usingColorSpace(.deviceRGB))
                        let difference = abs(color.redComponent - reference.redComponent)
                            + abs(color.greenComponent - reference.greenComponent)
                            + abs(color.blueComponent - reference.blueComponent)
                        if difference > 0.15 { visibleDetails += 1 }
                    }
                }
                XCTAssertGreaterThan(visibleDetails, 50, "Downloads expanded=\(expanded) hid the inspector")
            }
        }
    }

    func testNativeWindowFloorProtectsRestoredFramesAndTracksVisiblePanes() async throws {
        // Unified sidebar is expanded in every section: sidebar + divider + content + inspector.
        // 260 + 1 + 640 + 320 + 1 = 1222.
        try await withWindow(size: CGSize(width: 600, height: 360)) { _, window, host in
            XCTAssertEqual(window.contentMinSize, CGSize(width: 1222, height: 640))
            XCTAssertGreaterThanOrEqual(host.bounds.width, 1222)
            XCTAssertGreaterThanOrEqual(host.bounds.height, 640)
            let expandedSize = window.frame.size

            NotificationCenter.default.post(name: .toggleInspector, object: nil)
            try await settle(host)
            XCTAssertEqual(window.contentMinSize, CGSize(width: 901, height: 640))
            XCTAssertEqual(window.frame.size, expandedSize, "closing a pane must not shrink the user's window")
        }
    }

    func testTheFloorFollowsUnifiedSidebarExpansionAcrossSections() async throws {
        try await withWindow(size: CGSize(width: 600, height: 360)) { model, window, host in
            NotificationCenter.default.post(name: .toggleInspector, object: nil)
            try await settle(host)

            // Expanded unified sidebar across all sections: 260 + 1 + 640 = 901.
            for section in [
                AppModel.AppNavigationSection.audio, .modelManager, .server, .files, .chat,
            ] {
                model.activeSection = section
                try await settle(host)
                XCTAssertEqual(
                    window.contentMinSize, CGSize(width: 901, height: 640), "\(section)")
            }

            // Collapsing drops to the 52pt icon rail: 52 + 1 + 640 = 693.
            NotificationCenter.default.post(name: .toggleChatSidebar, object: nil)
            try await settle(host)
            XCTAssertEqual(window.contentMinSize, CGSize(width: 693, height: 640))

            // Expanding restores the 260pt unified sidebar.
            NotificationCenter.default.post(name: .toggleChatSidebar, object: nil)
            try await settle(host)
            XCTAssertEqual(window.contentMinSize, CGSize(width: 901, height: 640))
        }
    }

    private func bitmap(_ host: NSView) async throws -> NSBitmapImageRep {
        try await settle(host)
        let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
        host.cacheDisplay(in: host.bounds, to: bitmap)
        return bitmap
    }

    private func color(_ bitmap: NSBitmapImageRep, _ host: NSView, x: CGFloat, y: CGFloat) throws -> [Int] {
        let scale = CGFloat(bitmap.pixelsWide) / host.bounds.width
        let color = try XCTUnwrap(
            bitmap.colorAt(x: Int(x * scale), y: Int(y * scale))?.usingColorSpace(.deviceRGB))
        return [color.redComponent, color.greenComponent, color.blueComponent].map { Int(($0 * 255).rounded()) }
    }

    /// Chat used to draw its own controls above the navigation, so opening or
    /// leaving it moved every row. The rows under the two whose selection
    /// changes must draw the same pixels in the same place.
    func testNavigationRowsStayPutWhenTheSectionChanges() async throws {
        try await withWindow(size: CGSize(width: 1320, height: 800)) { model, _, host in
            let rowHeight = ResolvedAppTheme.fallback.sidebarRowHeight
            // Past Chat and Humanize (with spacing), then the next three rows.
            let top: CGFloat = 10 + 2 * (rowHeight + 2)
            let rows = stride(from: top, to: top + 3 * rowHeight, by: 1)
            let columns = stride(from: CGFloat(12), to: 200, by: 1)

            model.activeSection = .humanize
            let humanize = try await bitmap(host)
            model.activeSection = .chat
            let chat = try await bitmap(host)

            var drawn = Set<[Int]>()
            var moved = 0
            for y in rows {
                for x in columns {
                    let reference = try color(humanize, host, x: x, y: y)
                    drawn.insert(reference)
                    if try color(chat, host, x: x, y: y) != reference { moved += 1 }
                }
            }
            XCTAssertGreaterThan(drawn.count, 5, "the sampled area holds no rows")
            XCTAssertEqual(moved, 0, "navigation rows moved between Humanize and Chat")
        }
    }

    /// A modifier that drops the split view's safe area (`.clipped()` does)
    /// slides the sidebar's first rows and every pane under the toolbar.
    func testNothingDrawsUnderTheTitleBar() async throws {
        try await withWindow(
            size: CGSize(width: 1320, height: 800),
            styleMask: [.titled, .resizable, .fullSizeContentView]
        ) { model, window, host in
            // The first row is the selected one, so its fill is in the strip
            // if the list starts too high.
            model.activeSection = .chat
            let bitmap = try await bitmap(host)
            let barHeight = window.frame.height - window.contentLayoutRect.height
            XCTAssertGreaterThan(barHeight, 20, "the window reserves no title bar")
            @MainActor func colors(_ rows: StrideTo<CGFloat>) throws -> Set<[Int]> {
                var found = Set<[Int]>()
                for y in rows {
                    for x in stride(from: CGFloat(20), to: 180, by: 1) {
                        found.insert(try color(bitmap, host, x: x, y: y))
                    }
                }
                return found
            }
            XCTAssertLessThanOrEqual(try colors(stride(from: 1, to: barHeight - 2, by: 1)).count, 3)
            XCTAssertGreaterThan(
                try colors(stride(from: barHeight + 2, to: barHeight + 40, by: 1)).count, 5,
                "the sidebar drew no rows below the bar")
        }
    }
}
