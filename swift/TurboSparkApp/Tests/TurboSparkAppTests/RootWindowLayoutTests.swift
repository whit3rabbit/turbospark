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

    /// Drives the real control: a tool leaves it with no segment selected, and
    /// a click from there must still open the mode.
    func testTheSelectorOpensEachModeAndClearsForATool() async throws {
        try await withWindow(size: CGSize(width: 1320, height: 800)) { model, _, host in
            @MainActor func selector() throws -> NSSegmentedControl {
                var found: [NSSegmentedControl] = []
                @MainActor func visit(_ view: NSView) {
                    if let control = view as? NSSegmentedControl, control.segmentCount == 3,
                       control.convert(control.bounds, to: host).maxX <= AppChromeLayout.sidebarPanelWidth {
                        found.append(control)
                    }
                    view.subviews.forEach(visit)
                }
                visit(host)
                return try XCTUnwrap(found.first, "no mode selector in the sidebar")
            }
            for (segment, mode) in SidebarLayout.modes.enumerated() {
                model.activeSection = .files
                try await settle(host)
                XCTAssertEqual(try selector().selectedSegment, -1, "Files belongs to no mode")
                let control = try selector()
                control.selectedSegment = segment
                _ = control.sendAction(control.action, to: control.target)
                try await settle(host)
                XCTAssertEqual(model.activeSection, mode)
                XCTAssertEqual(try selector().selectedSegment, segment)
            }
        }
    }

    /// The selector at the top and the tools at the foot must draw the same
    /// pixels in the same place in every mode, so nothing moves under the
    /// pointer when the section changes.
    func testSelectorAndToolsStayPutWhenTheSectionChanges() async throws {
        try await withWindow(size: CGSize(width: 1320, height: 800)) { model, _, host in
            let columns = stride(from: CGFloat(12), to: 240, by: 1)
            let selector = stride(from: CGFloat(2), to: 40, by: 1)
            // The tools and the profile footer under them.
            let foot = stride(from: host.bounds.height - 76, to: host.bounds.height - 2, by: 1)

            @MainActor func compare(
                _ first: AppModel.AppNavigationSection, _ second: AppModel.AppNavigationSection,
                _ rows: StrideTo<CGFloat>, _ part: String
            ) async throws {
                model.activeSection = first
                let before = try await bitmap(host)
                model.activeSection = second
                let after = try await bitmap(host)
                var drawn = Set<[Int]>()
                var moved = 0
                for y in rows {
                    for x in columns {
                        let reference = try color(before, host, x: x, y: y)
                        drawn.insert(reference)
                        if try color(after, host, x: x, y: y) != reference { moved += 1 }
                    }
                }
                XCTAssertGreaterThan(drawn.count, 5, "the sampled \(part) holds nothing")
                XCTAssertEqual(moved, 0, "the \(part) moved between \(first) and \(second)")
            }
            try await compare(.humanize, .chat, selector, "selector")
            try await compare(.files, .server, selector, "selector")
            try await compare(.chat, .images, foot, "tools")
            try await compare(.images, .audio, foot, "tools")
        }
    }

    /// A modifier that drops the split view's safe area (`.clipped()` does)
    /// slides the sidebar's first rows and every pane under the toolbar.
    func testNothingDrawsUnderTheTitleBar() async throws {
        try await withWindow(
            size: CGSize(width: 1320, height: 800),
            styleMask: [.titled, .resizable, .fullSizeContentView]
        ) { model, window, host in
            // The selector's selected segment is in the strip if it starts too
            // high.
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
                "the sidebar drew nothing below the bar")
        }
    }
}
