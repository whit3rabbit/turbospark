import AppKit
import SwiftUI
import XCTest

@testable import TurboSparkApp

/// Draws the chat sidebar, a reply and the composer offscreen and checks what
/// a source scan cannot: where the caret sits, what color a row fills with.
///
/// Set `TURBOSPARK_CHAT_RENDER_DIR` to a folder to also write each one as a PNG.
@MainActor
final class ChatLayoutRenderTests: XCTestCase {
    private func host(
        _ content: some View, width: CGFloat, height: CGFloat, dark: Bool = true, settle: Int = 6
    ) async -> NSHostingView<AnyView> {
        let host = NSHostingView(rootView: AnyView(
            content.appThemed().frame(width: width, height: height, alignment: .topLeading)
                .background(.appPage)
                .environment(\.locale, Locale(identifier: "en"))
                .environment(\.colorScheme, dark ? .dark : .light)))
        host.frame = NSRect(x: 0, y: 0, width: width, height: height)
        let window = NSWindow(contentRect: host.frame, styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        window.contentView = host
        for _ in 0..<settle {
            host.layoutSubtreeIfNeeded()
            try? await Task.sleep(for: .milliseconds(50))
        }
        return host
    }

    @discardableResult
    private func draw(_ host: NSView, name: String) throws -> NSBitmapImageRep {
        let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
        host.cacheDisplay(in: host.bounds, to: bitmap)
        if let dir = ProcessInfo.processInfo.environment["TURBOSPARK_CHAT_RENDER_DIR"], !dir.isEmpty {
            let url = URL(fileURLWithPath: dir).appendingPathComponent("chat-\(name).png")
            try bitmap.representation(using: .png, properties: [:])?.write(to: url)
        }
        return bitmap
    }

    private func descendant<V: NSView>(_ type: V.Type, of view: NSView) -> V? {
        if let match = view as? V { return match }
        return view.subviews.lazy.compactMap { self.descendant(type, of: $0) }.first
    }

    private func model() -> AppModel {
        let model = AppModel()
        var first = AppChat(title: "Rename the batch script")
        first.messages = [AppChatMessage(role: .user, content: "Hello")]
        var second = AppChat(title: "Plan a week of dinners")
        second.messages = [AppChatMessage(role: .user, content: "Hello")]
        model.chats = [first, second]
        model.selectedChatID = first.id
        return model
    }

    // MARK: Sidebar

    func testSelectedChatFillsWithTheNeutralRowColor() async throws {
        for dark in [true, false] {
            let model = model()
            let row = ChatSidebarChatRowView(
                model: model, chat: model.chats[0], chatBeingRenamed: .constant(nil), renameText: .constant(""),
                chatPendingDeletion: .constant(nil), chatForSystemPrompt: .constant(nil))
            let view = await host(row, width: 260, height: 32, dark: dark)
            let bitmap = try draw(view, name: dark ? "row-dark" : "row-light")
            // The row's left edge, where the old accent bar was, then a spot
            // past the title. Both must be a gray that differs from the page.
            let scale = CGFloat(bitmap.pixelsWide) / view.bounds.width
            let page = try XCTUnwrap(bitmap.colorAt(x: Int(130 * scale), y: bitmap.pixelsHigh - 1)?.usingColorSpace(.sRGB))
            for x in [1.5, 215] {
                let color = try XCTUnwrap(bitmap.colorAt(x: Int(x * scale), y: Int(14 * scale))?.usingColorSpace(.sRGB))
                let channels = [color.redComponent, color.greenComponent, color.blueComponent]
                XCTAssertLessThan(channels.max()! - channels.min()!, 0.06, "x \(x), dark \(dark): not neutral")
                XCTAssertGreaterThan(abs(color.greenComponent - page.greenComponent), 0.02, "x \(x), dark \(dark): no fill")
            }
        }
    }

    func testSidebarDraws() async throws {
        let model = model()
        for width in [220.0, 260] {
            try draw(await host(SidebarPanelSurface(model: model), width: width, height: 640), name: "sidebar-\(Int(width))")
        }
    }

    // MARK: Reply

    func testTableCellsRenderInlineMarkdown() {
        let cell = InteractiveMarkdownTableView.styledCell(
            "`a_b.jpg` and **bold**, see [docs](https://example.com/x)", weight: .regular, theme: .fallback)
        XCTAssertEqual(String(cell.characters), "a_b.jpg and bold, see docs")
        XCTAssertEqual(cell.runs.compactMap(\.link), [URL(string: "https://example.com/x")!])
        let code = cell.runs.first { $0.inlinePresentationIntent?.contains(.code) == true }
        XCTAssertEqual(code?.font, ResolvedAppTheme.fallback.code(.base, weight: .regular))
        XCTAssertNotNil(code?.backgroundColor)
        // Text that only looks like markup stays as typed.
        XCTAssertEqual(
            String(InteractiveMarkdownTableView.styledCell("2 * 3 * 4 snake_case", weight: .regular, theme: .fallback).characters),
            "2 * 3 * 4 snake_case")
    }

    /// A card shares the parser and must still drop the address.
    func testCardTextStillDropsLinks() {
        XCTAssertTrue(GenUiCardsTree.inline("[docs](https://example.com)").runs.allSatisfy { $0.link == nil })
    }

    func testReplyDraws() async throws {
        let text = """
        This reads the date from each photo and renames the copy, so your originals stay as they are.

        ```python
        from pathlib import Path

        for photo in sorted(Path("photos").glob("IMG_*.jpg")):
            print(photo)
        ```

        | Before | After |
        | --- | --- |
        | `IMG_1234.jpg` | `2026-12-20-IMG_1234.jpg` |
        | `IMG_1235.jpg` | **renamed**, see [the log](https://example.com) |

        - Photos with no date keep their name.
        - Two photos from one day stay apart, because the old name is kept.

        ## How it works

        It sorts first. This second paragraph is long enough to wrap onto another line at the width a reply is drawn at.

        > `if target.exists(): continue`

        1. First step
        2. Second step
        """
        for dark in [true, false] {
            let reply = MarkdownContentWithTablesView(text: text).fixedSize(horizontal: false, vertical: true).padding(20)
            try draw(await host(reply, width: 700, height: 860, dark: dark), name: dark ? "reply-dark" : "reply-light")
        }
    }

    // MARK: Composer

    private struct ComposerHost: View {
        let model: AppModel
        @FocusState var focused: Bool
        var body: some View { PromptComposerEditor(model: model, promptFocused: $focused) }
    }

    /// The caret belongs on the placeholder's line. `TextEditor` has no top
    /// inset, so the editor adds the 8pt the placeholder is drawn with.
    func testCaretStartsOnThePlaceholderLine() async throws {
        let view = await host(ComposerHost(model: model()), width: 400, height: 120)
        let text = try XCTUnwrap(descendant(NSTextView.self, of: view))
        let origin = text.convert(text.textContainerOrigin, to: view)
        XCTAssertEqual(origin.y, 8, accuracy: 1)
        let container = try XCTUnwrap(text.textContainer)
        XCTAssertEqual(origin.x + container.lineFragmentPadding, 5, accuracy: 1)
    }

    func testOneLineComposerHasNoScroller() async throws {
        let view = await host(ComposerHost(model: model()), width: 400, height: 120)
        let scroll = try XCTUnwrap(descendant(NSScrollView.self, of: view))
        XCTAssertFalse(scroll.hasVerticalScroller && scroll.verticalScroller?.isHidden == false)
    }

    func testAttachedPictureGrowsTheComposer() async throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("composer-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let file = folder.appendingPathComponent("sunset.png")
        let picture = NSImage(size: NSSize(width: 320, height: 200), flipped: false) { rect in
            NSGradient(starting: .systemOrange, ending: .systemPurple)?.draw(in: rect, angle: 90)
            return true
        }
        let tiff = try XCTUnwrap(picture.tiffRepresentation)
        try XCTUnwrap(NSBitmapImageRep(data: tiff)?.representation(using: .png, properties: [:])).write(to: file)

        let model = model()
        func composerHeight() -> CGFloat {
            NSHostingView(rootView: PromptComposerView(model: model).frame(width: 640).appThemed()).fittingSize.height
        }
        let plain = composerHeight()
        model.chats[0].draftAttachments = [
            AppPromptAttachment(
                fileName: "sunset.png", formatLabel: "PNG", extractedText: "",
                wasTruncatedDuringExtraction: false, sourcePath: file.path),
            AppPromptAttachment(
                fileName: "quarterly-report.pdf", formatLabel: "PDF", extractedText: "Some text",
                wasTruncatedDuringExtraction: false),
        ]
        let attached = composerHeight()
        XCTAssertGreaterThanOrEqual(attached - plain, 72)
        let view = await host(
            PromptComposerView(model: model).padding(20), width: 680, height: 240, settle: 20)
        try draw(view, name: "composer-attached")
        model.chats[0].draftAttachments = []
        try draw(await host(PromptComposerView(model: model).padding(20), width: 680, height: 160), name: "composer-empty")
    }
}
