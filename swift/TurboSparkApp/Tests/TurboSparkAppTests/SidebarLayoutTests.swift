import SwiftUI
import XCTest

@testable import TurboSparkApp

final class SidebarLayoutTests: XCTestCase {
    typealias Section = AppModel.AppNavigationSection

    func testModesThenTools() {
        let layout = SidebarLayout.default
        XCTAssertEqual(layout.visibleModes(), [.chat, .images, .audio])
        XCTAssertEqual(layout.visibleTools(), [.modelManager, .server, .files])
    }

    /// The selector must light the mode a section belongs to, and nothing for a
    /// tool. A section in neither place could only be reached from a menu.
    func testEverySectionHasOnePlaceInTheSidebar() {
        XCTAssertEqual(Section.humanize.sidebarMode, .chat)
        for section in Section.allCases {
            let isTool = SidebarLayout.tools.contains(section.navigationRow)
            XCTAssertNotEqual(section.sidebarMode != nil, isTool, "\(section)")
            if let mode = section.sidebarMode {
                XCTAssertTrue(SidebarLayout.modes.contains(mode), "\(section)")
            }
        }
    }

    /// Collapsing the sidebar hides Chat's panel, which lists Humanize.
    func testTheRailListsEverySectionOnce() {
        let rail = SidebarLayout.default.railGroups().flatMap { $0 }
        XCTAssertEqual(rail, [.chat, .images, .audio, .humanize, .modelManager, .server, .files])
        XCTAssertEqual(Set(rail), Set(Section.allCases.map(\.navigationRow)))
    }

    func testChatAndModelsCannotBeHidden() {
        var layout = SidebarLayout.default
        layout.setHidden(.chat, true)
        layout.setHidden(.modelManager, true)
        XCTAssertTrue(layout.isDefault)
        XCTAssertFalse(SidebarLayout.isHideable(.chat))
        XCTAssertFalse(SidebarLayout.isHideable(.modelManager))
    }

    func testHideAndShowRoundTrip() {
        var layout = SidebarLayout.default
        for section in SidebarLayout.hideable {
            layout.setHidden(section, true)
            XCTAssertFalse(layout.railGroups().flatMap { $0 }.contains(section), "\(section)")
            layout.setHidden(section, false)
            XCTAssertEqual(layout, .default)
        }
    }

    func testTheSectionBeingShownStaysListedEvenIfHidden() {
        var layout = SidebarLayout.default
        layout.setHidden(.audio, true)
        layout.setHidden(.files, true)
        XCTAssertEqual(layout.visibleModes(), [.chat, .images])
        XCTAssertEqual(layout.visibleModes(keeping: .audio), [.chat, .images, .audio])
        XCTAssertEqual(layout.visibleTools(keeping: .files), [.modelManager, .server, .files])
    }

    func testToolsMoveAndModesDoNot() {
        var layout = SidebarLayout.default
        XCTAssertFalse(layout.canMove(.modelManager, by: -1))
        XCTAssertFalse(layout.canMove(.files, by: 1))
        XCTAssertFalse(layout.canMove(.audio, by: -1))
        layout.move(.files, by: -1)
        XCTAssertEqual(layout.visibleTools(), [.modelManager, .files, .server])
        layout.move(.audio, by: -1)
        XCTAssertEqual(layout.visibleModes(), [.chat, .images, .audio])
    }

    func testDropBeforeReordersToolsOnly() {
        var layout = SidebarLayout.default
        layout.move(.files, before: .modelManager)
        XCTAssertEqual(layout.visibleTools(), [.files, .modelManager, .server])
        layout.move(.files, before: .server)
        XCTAssertEqual(layout.visibleTools(), [.modelManager, .files, .server])
        layout.move(.audio, before: .server)
        XCTAssertEqual(layout.visibleTools(), [.modelManager, .files, .server])
    }

    /// Layouts saved when every row could be pinned and ordered still load.
    func testALayoutSavedWithPinsStillDecodes() throws {
        let saved = #"{"order":["audio","images","files","server"],"pinned":["audio"],"hidden":["humanize"]}"#
        let layout = try JSONDecoder().decode(SidebarLayout.self, from: Data(saved.utf8))
        XCTAssertEqual(layout.visibleModes(), [.chat, .images, .audio])
        XCTAssertEqual(layout.visibleTools(), [.files, .server, .modelManager])
        XCTAssertFalse(layout.isVisible(.humanize))
    }

    @MainActor
    func testStorePersistsAndFallsBackOnCorruptData() throws {
        let suite = "SidebarLayoutTests.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        let store = SidebarLayoutStore(defaults: defaults)
        XCTAssertTrue(store.layout.isDefault)
        store.update { $0.move(.server, by: -1); $0.setHidden(.files, true) }

        let reloaded = SidebarLayoutStore(defaults: defaults)
        XCTAssertEqual(reloaded.layout.visibleTools(), [.server, .modelManager])
        XCTAssertEqual(reloaded.layout.hidden, [Section.files.rawValue])

        reloaded.update { $0.reset() }
        XCTAssertNil(defaults.data(forKey: SidebarLayoutStore.defaultsKey))

        defaults.set(Data("not json".utf8), forKey: SidebarLayoutStore.defaultsKey)
        XCTAssertTrue(SidebarLayoutStore(defaults: defaults).layout.isDefault)
    }

    /// A part that cannot shrink pushes the whole column past both edges: the
    /// footer's name did at the narrowest sidebar.
    @MainActor
    func testTheSidebarFitsItsNarrowestWidth() {
        let manager = AppearanceManager.shared
        let textSize = manager.textSize
        defer { manager.textSize = textSize }
        let model = AppModel()
        model.stopCronScheduler()
        let width = AppChromeLayout.sidebarPanelMinimumWidth
        for size in [AppTextSize.standard, .extraLarge] {
            manager.textSize = size
            for language in ["en", "de", "nl", "ru", "pl", "ar"] {
                for section in [Section.chat, .images, .audio, .modelManager] {
                    model.activeSection = section
                    let host = NSHostingController(rootView: SidebarPanelSurface(model: model)
                        .environment(\.locale, Locale(identifier: language))
                        .modifier(AppThemeInjector()))
                    let needed = host.sizeThatFits(in: CGSize(width: width, height: 640)).width
                    XCTAssertLessThanOrEqual(needed, width, "\(language) \(size) \(section)")
                }
            }
        }
    }
}
