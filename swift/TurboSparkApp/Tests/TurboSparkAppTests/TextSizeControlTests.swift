import AppKit
import SwiftUI
import XCTest
@testable import TurboSparkApp

/// Native controls must follow Text Size. macOS ignores a SwiftUI font set on
/// a bordered button, a menu or a picker, so these measure what is drawn
/// rather than what was asked for.
@MainActor
final class TextSizeControlTests: XCTestCase {
    private enum Mode: String, CaseIterable { case first, second }

    private func theme(_ points: CGFloat) -> ResolvedAppTheme {
        var theme = ResolvedAppTheme.fallback
        theme.uiFontDescriptor.size = points
        return theme
    }

    private func host<V: View>(_ view: V, points: CGFloat, width: CGFloat? = nil) -> NSHostingView<AnyView> {
        let theme = theme(points)
        let host = NSHostingView(rootView: AnyView(
            view.environment(\.appTheme, theme).font(theme.uiFont).frame(width: width)))
        host.frame.size = host.fittingSize
        host.layoutSubtreeIfNeeded()
        return host
    }

    private func size<V: View>(_ view: V, points: CGFloat) -> CGSize { host(view, points: points).fittingSize }

    private func descendants<T: NSView>(_ type: T.Type, in view: NSView) -> [T] {
        view.subviews.flatMap { (($0 as? T).map { [$0] } ?? []) + descendants(type, in: $0) }
    }

    /// 14 is the Default base and 18 what Extra Large makes of it.
    private func assertGrows<V: View>(_ name: String, height: Bool = true, _ view: V, line: UInt = #line) {
        let standard = size(view, points: 14)
        let large = size(view, points: 18)
        XCTAssertGreaterThan(large.width, standard.width * 1.1, "\(name) keeps its width", line: line)
        if height { XCTAssertGreaterThan(large.height, standard.height, "\(name) keeps its height", line: line) }
    }

    private func button(_ role: AppActionRole, _ size: ControlSize) -> some View {
        Button {} label: { Text(verbatim: "Sample label") }.appAction(role, size: size)
    }

    private func menu(_ size: ControlSize) -> some View {
        AppMenu { Text(verbatim: "Item") } label: { Text(verbatim: "Sample label") }.appMenuAction(size: size)
    }

    private var popUp: some View {
        AppPicker(selection: .constant(Mode.first)) {
            Text(verbatim: "Sample label").tag(Mode.first)
            Text(verbatim: "Second").tag(Mode.second)
        } label: { Text(verbatim: "Name") }
            .pickerStyle(.menu).labelsHidden().fixedSize()
    }

    private func segmented(
        _ selection: Binding<Mode> = .constant(.first), overflow: AppSegmentedOverflow = .none, symbols: Bool = false
    ) -> some View {
        AppSegmentedPicker(selection: selection, label: Text(verbatim: "Name"), overflow: overflow) {
            [AppSegment("Sample label", value: Mode.first, systemImage: symbols ? "photo" : nil, symbolOnly: symbols),
             AppSegment("Second", value: Mode.second, systemImage: symbols ? "waveform" : nil, symbolOnly: symbols)]
        }
        .labelsHidden()
    }

    func testControlsGrowWithTextSize() {
        for role in [AppActionRole.primary, .secondary, .destructive] {
            assertGrows("\(role) button", button(role, .regular))
            assertGrows("\(role) small button", button(role, .small))
        }
        assertGrows("menu", menu(.regular))
        assertGrows("small menu", menu(.small))
        assertGrows("pop-up picker", height: false, popUp)
        assertGrows("segmented picker", segmented())
    }

    /// The shared font must not move anything for a user on the Default size.
    func testDefaultSizeMatchesTheSystemControls() {
        let native = Button {} label: { Text(verbatim: "Sample label") }.buttonStyle(.bordered)
        for (control, name) in [(ControlSize.regular, "regular"), (.small, "small")] {
            let ours = size(button(.secondary, control), points: 14)
            let system = size(native.controlSize(control), points: 14)
            XCTAssertEqual(ours.width, system.width, accuracy: 2, name)
            XCTAssertEqual(ours.height, system.height, accuracy: 1, name)
        }
    }

    func testAFontInsideTheLabelStillWins() {
        let own = Button {} label: { Text(verbatim: "Sample label").font(.system(size: 10)) }.appAction(.secondary)
        XCTAssertEqual(size(own, points: 14).width, size(own, points: 24).width, accuracy: 1)
    }

    func testControlSizeHoldsItsLabelAndNeverShrinks() {
        XCTAssertEqual(AppMetrics.controlSize(fitting: 13, requested: .regular), .regular)
        XCTAssertEqual(AppMetrics.controlSize(fitting: 11, requested: .small), .small)
        XCTAssertEqual(AppMetrics.controlSize(fitting: 14, requested: .small), .regular)
        XCTAssertEqual(AppMetrics.controlSize(fitting: 17, requested: .regular), .large)
        XCTAssertEqual(AppMetrics.controlSize(fitting: 10, requested: .large), .large)
        XCTAssertEqual(AppMetrics.controlSize(fitting: 40, requested: .small), .extraLarge)
    }

    func testSegmentsSelectAndFollowTheBinding() throws {
        var mode = Mode.first
        let binding = Binding(get: { mode }, set: { mode = $0 })
        let control = try XCTUnwrap(descendants(NSSegmentedControl.self, in: host(segmented(binding), points: 18)).first)
        XCTAssertEqual(control.font?.pointSize, 17)
        XCTAssertEqual(control.selectedSegment, 0)
        control.selectedSegment = 1
        control.sendAction(control.action, to: control.target)
        XCTAssertEqual(mode, .second)
    }

    /// AppKit takes no SwiftUI `Font`, so the family and weight the user picked
    /// are rebuilt for it.
    func testSegmentsUseTheChosenFamilyAndWeight() {
        var theme = theme(16)
        theme.uiFontDescriptor.family = "Georgia"
        theme.uiFontDescriptor.weight = .bold
        let font = theme.controlLabelNSFont(for: .regular)
        XCTAssertEqual(font.familyName, "Georgia")
        XCTAssertEqual(font.pointSize, 15)
        XCTAssertTrue(NSFontManager.shared.traits(of: font).contains(.boldFontMask))
    }

    func testADisabledSegmentedPickerIsDisabled() throws {
        let view = segmented().disabled(true)
        XCTAssertFalse(try XCTUnwrap(descendants(NSSegmentedControl.self, in: host(view, points: 14)).first).isEnabled)
    }

    func testSymbolSegmentsKeepTheirNames() throws {
        let control = try XCTUnwrap(descendants(NSSegmentedControl.self, in: host(segmented(symbols: true), points: 14)).first)
        XCTAssertEqual(control.label(forSegment: 0), "")
        XCTAssertEqual(control.image(forSegment: 0)?.accessibilityDescription, "Sample label")
        XCTAssertEqual(control.toolTip(forSegment: 0), "Sample label")
    }

    func testSegmentsThatDoNotFitBecomeAMenu() {
        let wide = host(segmented(overflow: .menu), points: 18, width: 400)
        XCTAssertEqual(descendants(NSSegmentedControl.self, in: wide).count, 1)
        let narrow = host(segmented(overflow: .menu), points: 18, width: 150)
        XCTAssertEqual(descendants(NSSegmentedControl.self, in: narrow).count, 0)
    }
}
