import AppKit
import SwiftUI

// Native buttons, menus and pickers that follow Text Size.
//
// macOS draws a bordered button, a menu and a picker in the control's own
// system font. A `.font` on the control or above it never arrives (measured on
// macOS 27.2: the same bezel at 14 and 18pt), so every one of them stayed at
// its Default size while the text around it grew. Only a font set INSIDE the
// label reaches the glyphs, and a segmented control takes none from SwiftUI at
// all. These wrappers put the theme font where it is read and change nothing
// else: the controls, their keyboard handling and VoiceOver stay the system's.

extension AppMetrics {
    /// The type role a control's label takes at `size`. At the Default text
    /// size these equal AppKit's own control fonts (13, 11 and about 10pt),
    /// so nothing moves until the user changes a size.
    static func labelFontStep(for size: ControlSize) -> AppFontStep {
        switch size {
        case .mini: return .tiny
        case .small: return .small
        default: return .label
        }
    }

    /// The smallest control size, no smaller than `requested`, whose bezel
    /// holds a label of `pointSize`. Menus, pickers and segmented controls
    /// keep a fixed height per control size, unlike a button, which grows
    /// with its label.
    static func controlSize(fitting pointSize: CGFloat, requested: ControlSize) -> ControlSize {
        let ladder: [(size: ControlSize, height: CGFloat)] = [
            (.mini, 16), (.small, 20), (.regular, 24), (.large, 28), (.extraLarge, 36),
        ]
        let start = ladder.firstIndex { $0.size == requested } ?? 2
        let needed = (pointSize * 1.2).rounded(.up) + 4
        return ladder[start...].first { $0.height >= needed }?.size ?? .extraLarge
    }

    /// The largest label the tallest bezel (36pt) holds. Only an interface
    /// size well above the default at Extra Large reaches it.
    static let maximumControlLabelSize: CGFloat = 26
}

extension ResolvedAppTheme {
    /// The point size of a native control's label at `size`. `capped` holds it
    /// to what the tallest fixed-height bezel can show.
    func controlLabelPoints(for size: ControlSize, capped: Bool) -> CGFloat {
        let points = AppFontCatalog.legible(uiFontDescriptor.size * AppMetrics.labelFontStep(for: size).factor)
        return capped ? min(points, AppMetrics.maximumControlLabelSize) : points
    }

    func controlLabelFont(for size: ControlSize, capped: Bool) -> Font {
        uiFontDescriptor.resolved(
            size: controlLabelPoints(for: size, capped: capped), weight: uiFontDescriptor.weight, systemDesign: nil)
    }

    /// The same font for an AppKit control, which takes no SwiftUI `Font`.
    func controlLabelNSFont(for size: ControlSize) -> NSFont {
        let points = controlLabelPoints(for: size, capped: true)
        let weight = NSFont.Weight(uiFontDescriptor.weight)
        guard let family = uiFontDescriptor.customFamilyName else {
            let system = NSFont.systemFont(ofSize: points, weight: weight)
            guard uiFontDescriptor.fixedSystemDesign == .serif,
                  let serif = system.fontDescriptor.withDesign(.serif) else { return system }
            return NSFont(descriptor: serif, size: points) ?? system
        }
        let descriptor = NSFontDescriptor(fontAttributes: [
            .family: family, .traits: [NSFontDescriptor.TraitKey.weight: weight.rawValue],
        ])
        return NSFont(descriptor: descriptor, size: points) ?? .systemFont(ofSize: points, weight: weight)
    }

    /// The control size whose fixed bezel holds the label `requested` takes.
    func controlSize(fittingLabelOf requested: ControlSize) -> ControlSize {
        AppMetrics.controlSize(fitting: controlLabelPoints(for: requested, capped: true), requested: requested)
    }
}

private extension NSFont.Weight {
    init(_ weight: Font.Weight) {
        switch weight {
        case .ultraLight: self = .ultraLight
        case .thin: self = .thin
        case .light: self = .light
        case .medium: self = .medium
        case .semibold: self = .semibold
        case .bold: self = .bold
        case .heavy: self = .heavy
        case .black: self = .black
        default: self = .regular
        }
    }
}

/// Draws a control's label in the theme font for the current control size. A
/// font the call site sets on its own label still wins, being nearer the text.
private struct AppControlLabelFont: ViewModifier {
    @Environment(\.appTheme) private var theme
    let size: ControlSize
    /// Set where the control keeps a fixed height and cannot grow further.
    var capped = false

    func body(content: Content) -> some View {
        content.font(theme.controlLabelFont(for: size, capped: capped))
    }
}

private extension View {
    /// The control size that holds the label. A large bezel is a capsule, so a
    /// control that only grew for its text keeps the shape of the size asked
    /// for, which the button beside it still has.
    @ViewBuilder
    func appFittedBezel(_ theme: ResolvedAppTheme, requested: ControlSize) -> some View {
        let fitted = theme.controlSize(fittingLabelOf: requested)
        if fitted == requested {
            self
        } else {
            controlSize(fitted).buttonBorderShape(.roundedRectangle)
        }
    }
}

/// Applies the theme's label font inside a bordered native button.
struct AppBezelButtonStyle: PrimitiveButtonStyle {
    var prominent = false

    func makeBody(configuration: Configuration) -> some View {
        Bezel(configuration: configuration, prominent: prominent)
    }

    private struct Bezel: View {
        @Environment(\.controlSize) private var controlSize
        let configuration: Configuration
        let prominent: Bool

        var body: some View {
            let button = Button(role: configuration.role, action: configuration.trigger) {
                configuration.label.modifier(AppControlLabelFont(size: controlSize))
            }
            if prominent {
                button.buttonStyle(.borderedProminent)
            } else {
                button.buttonStyle(.bordered)
            }
        }
    }
}

/// A pull-down `Menu` whose label follows Text Size. Pair it with
/// `.appMenuAction`. A menu nested in another menu stays a plain `Menu`.
struct AppMenu<Content: View, MenuLabel: View>: View {
    @Environment(\.appTheme) private var theme
    @Environment(\.controlSize) private var controlSize
    private let content: () -> Content
    private let label: () -> MenuLabel
    /// What a click does when the arrow alone opens the menu.
    private let primaryAction: (() -> Void)?

    init(
        @ViewBuilder content: @escaping () -> Content, @ViewBuilder label: @escaping () -> MenuLabel,
        primaryAction: (() -> Void)? = nil
    ) {
        self.content = content
        self.label = label
        self.primaryAction = primaryAction
    }

    var body: some View {
        menu.appFittedBezel(theme, requested: controlSize)
    }

    @ViewBuilder
    private var menu: some View {
        if let primaryAction {
            Menu(content: content, label: { sizedLabel }, primaryAction: primaryAction)
        } else {
            Menu(content: content, label: { sizedLabel })
        }
    }

    private var sizedLabel: some View {
        label().modifier(AppControlLabelFont(size: controlSize, capped: true))
    }
}

/// A `Picker` whose options and closed label follow Text Size. Use it for
/// every picker except a segmented one (`AppSegmentedPicker`) and those inside
/// a menu, which the system draws.
struct AppPicker<Value: Hashable, Options: View, PickerLabel: View>: View {
    @Environment(\.appTheme) private var theme
    @Environment(\.controlSize) private var controlSize
    @Binding var selection: Value
    @ViewBuilder let content: () -> Options
    @ViewBuilder let label: () -> PickerLabel

    init(
        selection: Binding<Value>,
        @ViewBuilder content: @escaping () -> Options,
        @ViewBuilder label: @escaping () -> PickerLabel
    ) {
        _selection = selection
        self.content = content
        self.label = label
    }

    var body: some View {
        Picker(selection: $selection) {
            Group { content() }.modifier(AppControlLabelFont(size: controlSize, capped: true))
        } label: {
            label()
        }
        .appFittedBezel(theme, requested: controlSize)
    }
}

/// One segment of an `AppSegmentedPicker`. `title` is already localized: pass
/// `AppStrings.localized("Key")`, or the raw string for a name that is never
/// translated. `init(key:)` looks up a key held in a variable.
struct AppSegment<Value: Hashable> {
    let title: String
    let value: Value
    var systemImage: String?
    /// Draws only the symbol and keeps `title` as the VoiceOver name and tooltip.
    var symbolOnly = false

    init(_ title: String, value: Value, systemImage: String? = nil, symbolOnly: Bool = false) {
        self.title = title
        self.value = value
        self.systemImage = systemImage
        self.symbolOnly = symbolOnly
    }

    init(key: String, value: Value, systemImage: String? = nil, symbolOnly: Bool = false) {
        self.init(
            AppStrings.localized(String.LocalizationValue(key)), value: value,
            systemImage: systemImage, symbolOnly: symbolOnly)
    }
}

/// What an `AppSegmentedPicker` becomes where its segments do not fit.
enum AppSegmentedOverflow {
    /// Stay segmented. For a picker inside `AppAdaptiveHeader` or another
    /// `ViewThatFits`, which must not measure a second one.
    case none
    /// A pop-up menu of the same options: for view switches and one-line rows.
    case menu
    /// Radio buttons whose names wrap: for a form choice with long names.
    case stacked
}

/// The system's segmented control, with its labels in the theme font.
///
/// `Picker(...).pickerStyle(.segmented)` ignores every SwiftUI font, so this
/// hosts the same `NSSegmentedControl` and sets the font AppKit reads.
struct AppSegmentedPicker<Value: Hashable>: View {
    @Environment(\.appTheme) private var theme
    @Environment(\.controlSize) private var controlSize
    /// Read so a language change rebuilds the segment titles.
    @Environment(\.locale) private var locale
    @Binding var selection: Value
    let label: Text
    /// Stretches the segments over the offered width.
    let fillsWidth: Bool
    let overflow: AppSegmentedOverflow
    let segments: () -> [AppSegment<Value>]

    init(
        selection: Binding<Value>, label: Text, fillsWidth: Bool = false, overflow: AppSegmentedOverflow = .none,
        segments: @escaping () -> [AppSegment<Value>]
    ) {
        _selection = selection
        self.label = label
        self.fillsWidth = fillsWidth
        self.overflow = overflow
        self.segments = segments
    }

    var body: some View {
        _ = locale
        let items = segments()
        return LabeledContent {
            switch overflow {
            case .none:
                control(items)
            case .menu:
                ViewThatFits(in: .horizontal) {
                    control(items)
                    menu(items)
                }
            case .stacked:
                ViewThatFits(in: .horizontal) {
                    control(items)
                    stacked(items)
                }
            }
        } label: {
            label
        }
    }

    private func control(_ items: [AppSegment<Value>]) -> some View {
        AppSegmentedControl(
            selection: $selection, segments: items, font: theme.controlLabelNSFont(for: controlSize),
            size: theme.controlSize(fittingLabelOf: controlSize), requested: controlSize, fillsWidth: fillsWidth)
            .accessibilityLabel(label)
    }

    private func menu(_ items: [AppSegment<Value>]) -> some View {
        AppPicker(selection: $selection) {
            ForEach(items, id: \.value) { item in Text(verbatim: item.title).tag(item.value) }
        } label: {
            label
        }
        .pickerStyle(.menu)
        .labelsHidden()
    }

    private func stacked(_ items: [AppSegment<Value>]) -> some View {
        Picker(selection: $selection) {
            ForEach(items, id: \.value) { item in
                Text(verbatim: item.title).fixedSize(horizontal: false, vertical: true).tag(item.value)
            }
        } label: {
            label
        }
        .pickerStyle(.radioGroup)
        .labelsHidden()
        .font(theme.controlLabelFont(for: controlSize, capped: false))
    }
}

/// Bridges `NSSegmentedControl`. Equal segments, as SwiftUI draws them.
private struct AppSegmentedControl<Value: Hashable>: NSViewRepresentable {
    @Binding var selection: Value
    let segments: [AppSegment<Value>]
    let font: NSFont
    let size: ControlSize
    /// What the site asked for, before the size grew to hold the text.
    let requested: ControlSize
    let fillsWidth: Bool

    @MainActor
    final class Coordinator: NSObject {
        var onSelect: (Int) -> Void = { _ in }
        @objc func select(_ sender: NSSegmentedControl) { onSelect(sender.selectedSegment) }
    }

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeNSView(context: Context) -> NSSegmentedControl {
        let control = NSSegmentedControl()
        control.trackingMode = .selectOne
        control.segmentDistribution = .fillEqually
        control.target = context.coordinator
        control.action = #selector(Coordinator.select(_:))
        control.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        return control
    }

    func updateNSView(_ control: NSSegmentedControl, context: Context) {
        let values = segments.map(\.value)
        context.coordinator.onSelect = { index in
            if values.indices.contains(index) { selection = values[index] }
        }
        control.font = font
        control.controlSize = NSControl.ControlSize(size)
        #if compiler(>=6.2)
        if #available(macOS 26, *) { control.borderShape = size == requested ? .automatic : .roundedRectangle }
        #endif
        control.isEnabled = context.environment.isEnabled
        control.userInterfaceLayoutDirection =
            context.environment.layoutDirection == .rightToLeft ? .rightToLeft : .leftToRight
        if control.segmentCount != segments.count { control.segmentCount = segments.count }
        for (index, segment) in segments.enumerated() {
            let symbol = segment.systemImage.flatMap {
                NSImage(systemSymbolName: $0, accessibilityDescription: segment.title)?
                    .withSymbolConfiguration(.init(pointSize: font.pointSize, weight: .regular))
            }
            control.setImage(symbol, forSegment: index)
            control.setLabel(segment.symbolOnly && symbol != nil ? "" : segment.title, forSegment: index)
            control.setToolTip(segment.symbolOnly ? segment.title : nil, forSegment: index)
            control.setWidth(0, forSegment: index)
        }
        control.selectedSegment = values.firstIndex(of: selection) ?? -1
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView: NSSegmentedControl, context: Context) -> CGSize? {
        let natural = nsView.fittingSize
        guard let width = proposal.width, width.isFinite else { return natural }
        return CGSize(width: fillsWidth ? width : min(natural.width, width), height: natural.height)
    }
}

private extension NSControl.ControlSize {
    init(_ size: ControlSize) {
        switch size {
        case .mini: self = .mini
        case .small: self = .small
        case .large: self = .large
        case .extraLarge:
            #if compiler(>=6.2)
            if #available(macOS 26, *) { self = .extraLarge } else { self = .large }
            #else
            self = .large
            #endif
        default: self = .regular
        }
    }
}
