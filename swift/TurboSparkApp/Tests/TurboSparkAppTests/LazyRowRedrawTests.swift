import AppKit
import SwiftUI
import XCTest

@testable import TurboSparkApp

/// A `LazyVStack` row that moves to another `ForEach` under the same id can
/// keep the values it was first drawn with. These tests change a live view and
/// compare it with one built fresh from the same state: the two must match.
@MainActor
final class LazyRowRedrawTests: XCTestCase {
    func testChatSidebarRedrawsARowThatPinningMoves() async throws {
        let model = AppModel()
        defer { model.stopCronScheduler() }
        let chats = ["Alpha", "Beta", "Gamma"].map {
            AppChat(title: $0, messages: [AppChatMessage(role: .user, content: $0)])
        }
        model.chats = chats
        model.selectedChatID = chats[0].id

        try await assertLiveViewMatchesFresh(
            size: NSSize(width: 260, height: 500),
            make: { ChatSidebarView(model: model) },
            change: { model.setChatPinned(id: chats[2].id, pinned: true) })
        try await assertLiveViewMatchesFresh(
            size: NSSize(width: 260, height: 500),
            make: { ChatSidebarView(model: model) },
            change: { model.setChatPinned(id: chats[2].id, pinned: false) })
    }

    /// A queued prompt moves an Inbox row from Finished to Working; a rename
    /// afterwards must still reach it.
    func testInboxRedrawsARowThatChangedSection() async throws {
        let model = AppModel()
        defer { model.stopCronScheduler() }
        let chats = ["Alpha", "Beta"].map {
            AppChat(
                title: $0, messages: [AppChatMessage(role: .assistant, content: $0)],
                lastReadAt: .distantPast)
        }
        model.chats = chats
        model.selectedChatID = UUID()
        model.setChatSidebarMode(.inbox)
        defer { model.setChatSidebarMode(.chats) }

        try await assertLiveViewMatchesFresh(
            size: NSSize(width: 260, height: 500),
            make: { ChatSidebarView(model: model) },
            change: {
                model.pendingUserMessages[chats[1].id] = [QueuedUserPrompt(text: "next")]
                // Draw the move before the rename, as two separate updates.
                RunLoop.main.run(until: Date().addingTimeInterval(0.4))
                model.chats[1].title = "Renamed"
            })
    }

    private func assertLiveViewMatchesFresh<V: View>(
        size: NSSize, make: () -> V, change: () -> Void,
        file: StaticString = #filePath, line: UInt = #line
    ) async throws {
        let live = host(make(), size: size)
        defer { live.close() }
        let before = try await pixels(live)

        change()
        let after = try await pixels(live)

        let rebuilt = host(make(), size: size)
        defer { rebuilt.close() }
        let fresh = try await pixels(rebuilt)

        // Without this the comparison could pass on two views that drew nothing new.
        XCTAssertNotEqual(before, fresh, "The change must be visible.", file: file, line: line)
        XCTAssertEqual(after, fresh, "The live view kept a stale row.", file: file, line: line)
    }

    private func host<V: View>(_ view: V, size: NSSize) -> NSWindow {
        let window = NSWindow(
            contentRect: NSRect(origin: .zero, size: size), styleMask: [.borderless],
            backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = NSHostingView(rootView: view)
        return window
    }

    private func pixels(_ window: NSWindow) async throws -> Data {
        let view = try XCTUnwrap(window.contentView)
        view.layoutSubtreeIfNeeded()
        // Long enough for the sidebar's select and hover animations to finish.
        try await Task.sleep(for: .milliseconds(600))
        view.layoutSubtreeIfNeeded()
        let bitmap = try XCTUnwrap(view.bitmapImageRepForCachingDisplay(in: view.bounds))
        view.cacheDisplay(in: view.bounds, to: bitmap)
        return try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
    }
}
