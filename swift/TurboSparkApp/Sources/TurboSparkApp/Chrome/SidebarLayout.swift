import SwiftUI

/// The user's arrangement of the sidebar: which destinations are hidden, and
/// the order of the tools at its foot.
///
/// Pure value logic, so every rule is testable without a view. The default is
/// an empty layout.
///
/// Rules that keep navigation from stranding anyone:
/// - Chat holds the conversations and Models holds the model manager, so
///   neither can be hidden.
/// - A hidden destination stays reachable from the View menu and its shortcut,
///   and the section being shown is always listed even if hidden.
/// - The modes keep a fixed order, because the selector is learned by position.
struct SidebarLayout: Codable, Equatable {
    typealias Section = AppModel.AppNavigationSection

    /// What the selector at the top of the sidebar switches between.
    static let modes: [Section] = [.chat, .images, .audio]
    /// Not tied to one mode, so listed at the foot in every mode. Discover is
    /// not here: it is a mode of Models.
    static let tools: [Section] = [.modelManager, .server, .files]

    /// Section raw values in the user's order. A partial list is fine, and
    /// anything that is not a tool is ignored (older layouts ordered every row).
    var order: [String] = []
    /// Section raw values removed from the sidebar.
    var hidden: [String] = []

    static let `default` = SidebarLayout()

    var isDefault: Bool { self == Self.default }

    // MARK: Rules

    static let hideable: [Section] = [.images, .audio, .humanize, .server, .files]

    static func isHideable(_ section: Section) -> Bool { hideable.contains(section) }

    func isHidden(_ section: Section) -> Bool { hidden.contains(section.rawValue) }

    /// - Parameter keeping: a section that must stay listed even if hidden, so
    ///   the place the user is in is always visible.
    func isVisible(_ section: Section, keeping: Section? = nil) -> Bool {
        !isHidden(section) || !Self.isHideable(section) || section == keeping
    }

    // MARK: Layout

    func visibleModes(keeping: Section? = nil) -> [Section] {
        Self.modes.filter { isVisible($0, keeping: keeping) }
    }

    func visibleTools(keeping: Section? = nil) -> [Section] {
        Self.tools.filter { isVisible($0, keeping: keeping) }
            .enumerated()
            .sorted { lhs, rhs in
                let l = rank(lhs.element), r = rank(rhs.element)
                return l == r ? lhs.offset < rhs.offset : l < r
            }
            .map { $0.element }
    }

    /// The collapsed rail's groups. Humanize is listed in Chat's panel, which
    /// the rail hides, so it gets an icon of its own here.
    func railGroups(keeping: Section? = nil) -> [[Section]] {
        let humanize: [Section] = isVisible(.humanize, keeping: keeping) ? [.humanize] : []
        return [visibleModes(keeping: keeping), humanize + visibleTools(keeping: keeping)]
    }

    private func rank(_ section: Section) -> Int {
        order.firstIndex(of: section.rawValue) ?? Int.max
    }

    // MARK: Editing

    mutating func setHidden(_ section: Section, _ isHidden: Bool) {
        hidden.removeAll { $0 == section.rawValue }
        if isHidden, Self.isHideable(section) { hidden.append(section.rawValue) }
    }

    mutating func reset() { self = .default }

    func canMove(_ section: Section, by step: Int) -> Bool {
        let tools = visibleTools(keeping: section)
        guard let index = tools.firstIndex(of: section) else { return false }
        return tools.indices.contains(index + step)
    }

    /// Move a tool one place earlier (-1) or later (+1).
    mutating func move(_ section: Section, by step: Int) {
        guard canMove(section, by: step) else { return }
        var tools = visibleTools(keeping: section)
        guard let index = tools.firstIndex(of: section) else { return }
        tools.swapAt(index, index + step)
        order = tools.map(\.rawValue)
    }

    /// Drop a tool before `target`. Anything that is not a tool is ignored.
    mutating func move(_ section: Section, before target: Section) {
        var tools = visibleTools(keeping: section)
        guard section != target,
              let from = tools.firstIndex(of: section),
              let to = tools.firstIndex(of: target) else { return }
        tools.remove(at: from)
        tools.insert(section, at: from < to ? to - 1 : to)
        order = tools.map(\.rawValue)
    }
}

/// Persists `SidebarLayout` in UserDefaults and publishes changes, so the
/// sidebar and the icon rail redraw together. A value that no longer decodes
/// reads as the default layout rather than failing.
@MainActor
final class SidebarLayoutStore: ObservableObject {
    static let shared = SidebarLayoutStore()
    static let defaultsKey = "TurboSpark.sidebarLayout"

    @Published private(set) var layout: SidebarLayout
    private let defaults: UserDefaults

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        if let data = defaults.data(forKey: Self.defaultsKey),
           let stored = try? JSONDecoder().decode(SidebarLayout.self, from: data) {
            layout = stored
        } else {
            layout = .default
        }
    }

    func update(_ change: (inout SidebarLayout) -> Void) {
        var next = layout
        change(&next)
        guard next != layout else { return }
        layout = next
        if next.isDefault {
            defaults.removeObject(forKey: Self.defaultsKey)
        } else if let data = try? JSONEncoder().encode(next) {
            defaults.set(data, forKey: Self.defaultsKey)
        }
    }
}

/// The context menu shared by the sidebar's navigation and the rail icons.
@MainActor
struct SidebarCustomizationMenu: View {
    @ObservedObject var store: SidebarLayoutStore
    /// The item that was clicked, or nil for the mode selector as a whole.
    let section: AppModel.AppNavigationSection?
    /// Up and Down only describe the rail. The sidebar's tools sit side by
    /// side, where they are reordered by dragging or a VoiceOver action.
    var offersMove = false

    var body: some View {
        let layout = store.layout
        if let section {
            if offersMove, SidebarLayout.tools.contains(section) {
                Button { store.update { $0.move(section, by: -1) } } label: {
                    Text("Move Up", bundle: .module)
                }
                .disabled(!layout.canMove(section, by: -1))
                Button { store.update { $0.move(section, by: 1) } } label: {
                    Text("Move Down", bundle: .module)
                }
                .disabled(!layout.canMove(section, by: 1))
            }
            if SidebarLayout.isHideable(section) {
                Button { store.update { $0.setHidden(section, true) } } label: {
                    Text("Hide from Sidebar", bundle: .module)
                }
            }
            Divider()
        }
        Menu {
            ForEach(SidebarLayout.hideable) { item in
                Toggle(isOn: Binding(
                    get: { !store.layout.isHidden(item) },
                    set: { shown in store.update { $0.setHidden(item, !shown) } }
                )) {
                    Text(LocalizedStringKey(item.title), bundle: .module)
                }
            }
        } label: { Text("Show in Sidebar", bundle: .module) }
        if !layout.isDefault {
            Button(role: .destructive) { store.update { $0.reset() } } label: {
                Text("Reset Sidebar Layout", bundle: .module)
            }
        }
    }
}

/// The context menu for one destination, plus drag-to-reorder and its
/// accessibility actions when the destination is a tool.
@MainActor
struct CustomizableNavigationItem: ViewModifier {
    let section: AppModel.AppNavigationSection
    let store: SidebarLayoutStore
    var offersMove = false

    @ViewBuilder
    func body(content: Content) -> some View {
        let item = content.contextMenu {
            SidebarCustomizationMenu(store: store, section: section, offersMove: offersMove)
        }
        if SidebarLayout.tools.contains(section) {
            item
                .draggable(section.rawValue)
                .dropDestination(for: String.self) { items, _ in
                    guard let id = items.first,
                          let dragged = AppModel.AppNavigationSection(rawValue: id)
                    else { return false }
                    store.update { $0.move(dragged, before: section) }
                    return true
                }
                .accessibilityAction(named: Text("Move Up", bundle: .module)) {
                    store.update { $0.move(section, by: -1) }
                }
                .accessibilityAction(named: Text("Move Down", bundle: .module)) {
                    store.update { $0.move(section, by: 1) }
                }
        } else {
            item
        }
    }
}
