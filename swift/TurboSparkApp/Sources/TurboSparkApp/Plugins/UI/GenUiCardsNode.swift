import Foundation
import TurboSpark

// The value types of the `ui` library's nodes. Names, colours and sizes are
// closed sets: a card picks a role and the app's theme picks the shade.

/// Which component library a program is written for.
enum GenUiLibrary: Equatable {
    /// The 24 Intelligent UI components, in a `ui` fence.
    case cards
    /// The first 11 components, in an `openui-lang` or `openui` fence.
    case legacy

    init?(fence language: String?) {
        switch language?.lowercased() {
        case "ui": self = .cards
        case "openui-lang", "openui": self = .legacy
        default: return nil
        }
    }
}

enum GenUiAlign: String, Equatable { case start, center, end, stretch }
enum GenUiJustify: String, Equatable { case start, center, end, between }

/// A color role. OpenUI also allows a CSS color; a card does not get one,
/// since it could not follow the theme or high contrast, so text in one is
/// plain ink and a box filled with one is a plain surface.
enum GenUiTone: String, Equatable {
    case ink, muted, info, success, warning, danger, purple, pink
    case chart1, chart2, chart3, chart4, chart5, chart6

    init?(text name: String) {
        self.init(name: name, other: .ink)
    }

    init?(fill name: String) {
        self.init(name: name, other: .muted)
    }

    private init?(name: String, other: GenUiTone) {
        if name.isEmpty { return nil }
        switch name {
        case "faint": self = .muted
        case "neutral": self = .muted
        default: self = GenUiTone(rawValue: name) ?? other
        }
    }
}

enum GenUiTitleSize: String, Equatable { case sm, md, lg, xl, xxl = "2xl", xxxl = "3xl" }
enum GenUiTextSize: String, Equatable { case xs, sm, md, lg }
enum GenUiWeight: String, Equatable { case normal, medium, semibold }
enum GenUiRadius: Equatable { case sm, md, lg, xl, full, points(Double) }
enum GenUiListMarker: String, Equatable { case bullet, number, none }
enum GenUiButtonRole: Equatable { case primary, secondary, quiet, destructive }

/// How a button looks, apart from what it means.
struct GenUiButtonLook: Equatable {
    var isLarge = false
    /// Fills the width it is given.
    var isBlock = false
    var isDisabled = false
}

struct GenUiRow: Equatable {
    var gap: Double = 8
    var align = GenUiAlign.center
    var justify = GenUiJustify.start
    /// Moves what does not fit to the next line instead of stacking all of it.
    var wraps = false
}

struct GenUiPanel: Equatable {
    var isRow = false
    var wraps = false
    var align: GenUiAlign?
    var justify = GenUiJustify.start
    /// Nil spaces the blocks by what they are (`GenUiFlow`).
    var gap: Double?
    var padding: Double
    var background: GenUiTone?
    var isSoft = false
    var hasBorder = false
    var radius = GenUiRadius.md
    /// The most it may take, in points at the default text size.
    var width: Double?
    /// The least it takes: text that needs more is never cut.
    var height: Double?
}

struct GenUiProse: Equatable {
    var size = GenUiTextSize.md
    var tone = GenUiTone.ink
    var weight = GenUiWeight.normal
    var italic = false
    var strikes = false
    /// Digits of one width, for numbers that change or line up.
    var isTabular = false
    var maxLines: Int?
}

/// A piece of a Text made of several: "Leaves at [9:40] from **Gate 4**".
enum GenUiPart: Equatable {
    /// Nil takes the style of the whole Text.
    case words(String, GenUiProse?)
    case badge(String, GenUiTone)
}

struct GenUiListItem: Equatable {
    let title: String
    var detail = ""
    var marker = ""
    var children: [GenUiNode] = []
}

struct GenUiInput: Equatable {
    let label: String
    let placeholder: String
    let binding: String?
    let text: String
    let isNumber: Bool
}

struct GenUiOption: Equatable {
    let value: String
    let label: String
    var detail = ""
}

struct GenUiChoice: Equatable {
    enum Style: Equatable { case menu, segmented, radio }
    let style: Style
    let label: String
    let placeholder: String
    let options: [GenUiOption]
    let binding: String?
    /// Nil when the state names none of the options.
    let selected: String?
    var isBlock = false
}

struct GenUiTable: Equatable {
    let columns: [String]
    /// Every row has `columns.count` cells.
    let rows: [[GenUiCell]]
    /// Columns whose cells are all numbers, drawn right-aligned.
    let numeric: Set<Int>
}

enum GenUiCell: Equatable {
    case text(String)
    /// Formatted when drawn, for the reader's locale. Years are not grouped.
    case number(Double, isYear: Bool)
    case node(GenUiNode)
}

struct GenUiScatter: Equatable {
    struct Point: Equatable { let x: Double; let y: Double }
    struct Series: Equatable { let name: String; let points: [Point] }
    let xName: String
    let series: [Series]
    var height: Double?
}

/// The space above a block in a column that sets no `gap`, so a heading sits
/// with what it heads and sections stand apart. The order of the sizes is
/// OpenUI's; the points are smaller, for a card inside a chat.
enum GenUiFlow {
    static let heading: Double = 6
    static let related: Double = 12
    static let section: Double = 20

    /// `isNested` is a column inside a card, box or another column, which is
    /// one section already.
    static func space(after previous: GenUiNode, before next: GenUiNode, isNested: Bool) -> Double {
        if previous.isHeading, next.isProse || next.holdsBadge { return heading }
        if previous.isCaption, next.isHeading { return heading }
        if isNested || previous.isHeading || (previous.isProse && next.isProse) { return related }
        return section
    }
}

private extension GenUiNode {
    var isHeading: Bool { if case .title = self { return true } else { return false } }
    var isCaption: Bool { if case .prose(_, let style) = self { return style.size == .xs } else { return false } }
    var isProse: Bool {
        switch self {
        case .prose, .phrase: return true
        default: return false
        }
    }
    var holdsBadge: Bool {
        guard case .row(let kids, _) = self else { return false }
        return kids.contains { if case .badge = $0 { return true } else { return false } }
    }
}
