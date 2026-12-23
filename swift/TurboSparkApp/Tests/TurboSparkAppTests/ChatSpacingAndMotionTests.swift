import AppKit
import SwiftUI
import TurboSpark
import XCTest

@testable import TurboSparkApp

/// The chat's shared sizes, the gaps between turns, and the two motions that
/// can break something real: Send turning into Stop, and a message arriving.
@MainActor
final class ChatSpacingAndMotionTests: XCTestCase {
    private func size(_ view: some View, in width: CGFloat = 900) -> CGSize {
        NSHostingController(rootView: view.appThemed()).sizeThatFits(in: CGSize(width: width, height: 2_000))
    }

    private func window(_ content: some View, width: CGFloat, height: CGFloat) async -> NSWindow {
        let host = NSHostingView(rootView: AnyView(
            content.appThemed().frame(width: width, height: height, alignment: .topLeading)
                .background(.appPage)
                .environment(\.locale, Locale(identifier: "en"))
                .environment(\.colorScheme, .dark)))
        host.frame = NSRect(x: 0, y: 0, width: width, height: height)
        let window = NSWindow(contentRect: host.frame, styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.appearance = NSAppearance(named: .darkAqua)
        window.contentView = host
        await settle(window)
        return window
    }

    private func settle(_ window: NSWindow) async {
        for _ in 0..<8 {
            window.contentView?.layoutSubtreeIfNeeded()
            try? await Task.sleep(for: .milliseconds(50))
        }
    }

    // MARK: Sizes

    func testAShortMessageIsNotStretchedAndALongOneWraps() {
        let short = size(Text(verbatim: "Hi").appBubbleSurface())
        XCTAssertLessThan(short.width, 80, "a two-letter message drew a \(short.width)pt bubble")

        let long = size(Text(verbatim: String(repeating: "several more words ", count: 60)).appBubbleSurface())
        XCTAssertLessThanOrEqual(long.width, AppMetrics.bubbleMaxWidth)
        XCTAssertGreaterThan(long.width, AppMetrics.bubbleMaxWidth * 0.9)
        XCTAssertGreaterThan(long.height, short.height * 3, "a long message has to wrap, not truncate")

        // A column narrower than the cap still holds the whole bubble.
        let narrow = size(Text(verbatim: String(repeating: "several more words ", count: 60)).appBubbleSurface(), in: 300)
        XCTAssertLessThanOrEqual(narrow.width, 300)
    }

    func testControlsThatShareARowShareAHeight() {
        let chip = size(AppChip(Text(verbatim: "Tools"), systemImage: "wrench") {})
        let field = size(AppSearchField(text: .constant(""), prompt: Text(verbatim: "Filter")))
        XCTAssertEqual(chip.height, AppMetrics.pillHeight, accuracy: 0.5)
        XCTAssertEqual(field.height, AppMetrics.pillHeight, accuracy: 0.5)
    }

    /// The outer corner minus the inset is the round control's own radius.
    func testTheComposerSharesItsCornerWithItsRoundControls() {
        XCTAssertEqual(
            AppMetrics.composerRadius - AppMetrics.composerInset, AppMetrics.composerControlSize / 2)
    }

    // MARK: Transcript

    private func transcript(running: Bool) async throws -> (icon: CGFloat, window: NSWindow) {
        let old = Date(timeIntervalSinceNow: -3_600)
        let model = AppModel()
        defer { model.stopCronScheduler() }
        var chat = AppChat(title: "Spacing")
        chat.messages = [AppChatMessage(role: .user, content: "Where does the reply start?", createdAt: old)]
        if !running { chat.messages.append(AppChatMessage(role: .assistant, content: "Right here.", createdAt: old)) }
        model.chats = [chat]
        model.selectedChatID = chat.id
        if running {
            model.generating = true
            model.outputText = "Right here."
        }
        let window = await window(ChatTranscriptView(model: model), width: 640, height: 420)
        model.generating = false
        let view = try XCTUnwrap(window.contentView)
        let bitmap = try XCTUnwrap(view.bitmapImageRepForCachingDisplay(in: view.bounds))
        view.cacheDisplay(in: view.bounds, to: bitmap)
        let scale = CGFloat(bitmap.pixelsWide) / view.bounds.width
        let page = try XCTUnwrap(bitmap.colorAt(x: 2, y: bitmap.pixelsHigh - 4)?.usingColorSpace(.sRGB))
        // The bubble is trailing, so the first ink in the leading 14pt of the
        // column is the mark at the start of the reply.
        for y in 0..<bitmap.pixelsHigh {
            for x in stride(from: Int(24 * scale), to: Int(38 * scale), by: 1) {
                guard let color = bitmap.colorAt(x: x, y: y)?.usingColorSpace(.sRGB) else { continue }
                if abs(color.blueComponent - page.blueComponent) > 0.12 { return (CGFloat(y) / scale, window) }
            }
        }
        XCTFail("no reply drawn, running: \(running)")
        return (0, window)
    }

    /// The live reply is a separate row from the one it becomes. If their gaps
    /// differ, the whole answer jumps at the moment it finishes.
    func testAReplyDoesNotMoveWhenItFinishes() async throws {
        let live = try await transcript(running: true).icon
        let committed = try await transcript(running: false).icon
        XCTAssertEqual(live, committed, accuracy: 1)
    }

    // MARK: Motion

    func testOnlyAMessageSentJustNowArrives() {
        let now = Date()
        func message(_ role: ChatMessage.Role, ago: TimeInterval) -> AppChatMessage {
            AppChatMessage(role: role, content: "text", createdAt: now.addingTimeInterval(-ago))
        }
        XCTAssertTrue(ConversationLayout.isFresh(message(.user, ago: 0.1), now: now))
        XCTAssertFalse(ConversationLayout.isFresh(message(.user, ago: 60), now: now), "an old chat must open still")
        XCTAssertFalse(
            ConversationLayout.isFresh(message(.assistant, ago: 0.1), now: now),
            "a finished reply replaces the live one in place")
        XCTAssertFalse(ConversationLayout.isFresh(nil, now: now))
    }

    private func command(_ characters: String, keyCode: UInt16, in window: NSWindow) throws -> Bool {
        let event = try XCTUnwrap(NSEvent.keyEvent(
            with: .keyDown, location: .zero, modifierFlags: .command, timestamp: 0,
            windowNumber: window.windowNumber, context: nil, characters: characters,
            charactersIgnoringModifiers: characters, isARepeat: false, keyCode: keyCode))
        return window.performKeyEquivalent(with: event)
    }

    /// Send and Stop are one button, so its shortcut has to follow the state.
    func testStopTakesOverTheShortcutWhileAReplyRuns() async throws {
        let model = AppModel()
        defer { model.stopCronScheduler() }
        let window = await window(GenerateControl(model: model), width: 80, height: 80)
        XCTAssertFalse(try command(".", keyCode: 47, in: window), "nothing is running to stop")

        model.generating = true
        await settle(window)
        XCTAssertTrue(try command(".", keyCode: 47, in: window))
        XCTAssertTrue(model.isCancellationPending, "Cmd+. has to stop the reply")

        model.isCancellationPending = false
        model.generating = false
        await settle(window)
        XCTAssertFalse(try command(".", keyCode: 47, in: window))
        XCTAssertFalse(model.isCancellationPending)
    }
}
