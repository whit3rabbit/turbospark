import SwiftUI

// Isolated explicitly: only `body` is isolated by the protocol on the
// macOS 14 SDK (swift/CLAUDE.md Gotcha 45).
/// The icon rail: top-level navigation while the sidebar is collapsed, so
/// hiding the sidebar never strands a section. It sits in the detail column
/// on the page itself, with no band of its own.
///
/// Selection is a single indicator bar that SLIDES between rows
/// (`matchedGeometryEffect`) over a quiet fill. One moving mark reads as "you
/// are here"; independently fading rects read as separate states.
@MainActor
struct NavigationRailView: View {
    @Environment(\.appTheme) private var theme
    @ObservedObject var model: AppModel

    private var itemSize: CGFloat { min(42, 34 * theme.sidebarScale) }
    @State private var hoveredSection: AppModel.AppNavigationSection? = nil
    @State private var isSettingsHovered = false
    /// The live chord map, so rail tooltips show what is bound now.
    @ObservedObject private var keybinds = KeybindOverrideStore.shared
    @ObservedObject private var layoutStore = SidebarLayoutStore.shared
    @Namespace private var selectionNamespace

    var body: some View {
        VStack(spacing: 4) {
            ScrollView {
                VStack(spacing: 4) {
                    let groups = layoutStore.layout.railGroups(
                        keeping: model.activeSection.navigationRow)
                    ForEach(Array(groups.enumerated()), id: \.offset) { index, sections in
                        if index > 0 {
                            SidebarDivider().padding(.horizontal, 12).padding(.vertical, 4)
                        }
                        ForEach(sections) { section in
                            Group {
                                if Self.hasDestinationMenu(section) {
                                    railMenu(section)
                                } else {
                                    railButton(section)
                                }
                            }
                            .modifier(CustomizableNavigationItem(
                                section: section, store: layoutStore, offersMove: true))
                        }
                    }
                }
            }
            .scrollIndicators(.hidden)
            Spacer(minLength: 0)
            ProfileMenuButton(model: model, itemSize: itemSize)
            settingsButton
        }
        .padding(.vertical, 8)
        .frame(width: AppChromeLayout.navigationRailWidth)
        .frame(maxHeight: .infinity)
        .tsAnimation(TSMotion.select, value: model.activeSection)
    }

    /// Every panel except Chat's lists the section's destinations, so with
    /// the panel hidden those would be unreachable without this menu. Chat's
    /// panel is its conversation list, which the chat pane does not need, and
    /// Humanize has an icon of its own.
    /// Discover has the Models panel but no rail icon of its own: the Models
    /// icon covers it.
    nonisolated static func hasDestinationMenu(_ section: AppModel.AppNavigationSection) -> Bool {
        section.hasSidebarPanel && ![.chat, .humanize, .modelHub].contains(section)
    }

    private func railMenu(_ section: AppModel.AppNavigationSection) -> some View {
        let isSelected = model.activeSection.navigationRow == section
        let isHovered = hoveredSection == section
        return Menu {
            switch section {
            case .audio:
                AudioDestinationMenu(model: model)
            case .images:
                SidebarModeMenu<ImagesWorkspaceMode> { mode in
                    model.imagesMode = mode
                    model.activeSection = .images
                }
            case .modelManager:
                SidebarModeMenu<InstalledModelKind> { kind in
                    model.installedModelKind = kind
                    model.activeSection = .modelManager
                }
            case .server:
                SidebarModeMenu<APIWorkspaceTab> { tab in
                    model.apiWorkspaceTab = tab
                    model.activeSection = .server
                }
            default:
                // Unreachable: `hasDestinationMenu` admits only the cases above.
                EmptyView()
            }
        } label: {
            Image(systemName: isSelected ? section.selectedSystemImage : section.systemImage)
                .font(theme.ui(.callout, weight: .medium))
                .foregroundStyle(isSelected ? theme.accentText : theme.secondaryText)
                .frame(width: itemSize, height: itemSize)
                .background(isSelected ? theme.accentTint : .clear,
                            in: RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous))
        }
        // `.button` + `.plain`: `.borderlessButton` flattens the label and
        // drops the tint.
        .menuStyle(.button).buttonStyle(.plain)
        .menuIndicator(.hidden).fixedSize()
        // Same hover answer as the plain button beside it: a menu-labeled
        // rail item used to be the one row that ignored the pointer.
        .background {
            RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous)
                .fill(theme.foreground.opacity(!isSelected && isHovered ? 0.07 : 0))
        }
        .onHover { hovering in
            TSMotion.animate(TSMotion.hover) {
                if hovering {
                    hoveredSection = section
                } else if hoveredSection == section {
                    hoveredSection = nil
                }
            }
        }
        .help(Text(LocalizedStringKey(section.title), bundle: .module)
              + (keybinds.chord(for: .navigation(section)).map { Text(verbatim: " (\($0.display))") }
                 ?? Text(verbatim: "")))
        .accessibilityLabel(Text(LocalizedStringKey(section.title), bundle: .module))
        .accessibilityAddTraits(isSelected ? [.isButton, .isSelected] : .isButton)
    }

    private func railButton(_ section: AppModel.AppNavigationSection) -> some View {
        let isSelected = model.activeSection.navigationRow == section
        let isHovered = hoveredSection == section

        return Button {
            model.activeSection = section
        } label: {
            Image(systemName: isSelected ? section.selectedSystemImage : section.systemImage)
                .font(theme.ui(.callout, weight: .medium))
                .foregroundStyle(isSelected ? theme.accentText : theme.secondaryText)
                .frame(width: itemSize, height: itemSize)
                .background {
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(
                            isSelected
                                ? theme.selection
                                : theme.foreground.opacity(isHovered ? 0.07 : 0))
                }
                // The one moving mark. Only the selected row hosts it, so
                // SwiftUI interpolates its frame from the old row to the new.
                .overlay(alignment: .leading) {
                    if isSelected {
                        Capsule()
                            .fill(theme.accent)
                            .frame(width: 2.5, height: itemSize * 0.55)
                            .offset(x: -7)
                            .matchedGeometryEffect(id: "railSelection", in: selectionNamespace)
                    }
                }
                // Symbol swap (outline to filled) crossfades instead of
                // popping. Cheap: one glyph, only on selection change.
                .contentTransition(.symbolEffect(.replace))
                .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        }
        .buttonStyle(TSPressScaleStyle(scale: 0.92))
        // The live chord from the keybind store, not a hardcoded default: a
        // rebinding must not leave the tooltip advertising a dead chord.
        .help(Text(LocalizedStringKey(section.title), bundle: .module)
              + (keybinds.chord(for: .navigation(section)).map { Text(verbatim: " (\($0.display))") }
                 ?? Text(verbatim: "")))
        .accessibilityLabel(Text(LocalizedStringKey(section.title), bundle: .module))
        .accessibilityAddTraits(isSelected ? [.isButton, .isSelected] : .isButton)
        .onHover { hovering in
            TSMotion.animate(TSMotion.hover) {
                if hovering {
                    hoveredSection = section
                } else if hoveredSection == section {
                    hoveredSection = nil
                }
            }
        }
    }

    private var settingsButton: some View {
        SettingsLink {
            Image(systemName: "gearshape")
                .font(theme.ui(.callout, weight: .medium))
                .foregroundStyle(.appSecondary)
                .frame(width: itemSize, height: itemSize)
                .background {
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .fill(theme.foreground.opacity(isSettingsHovered ? 0.07 : 0))
                }
                .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        }
        .buttonStyle(TSPressScaleStyle(scale: 0.92))
        .help(Text("Settings", bundle: .module) + Text(verbatim: " (Cmd+,)"))
        .accessibilityLabel(Text("Settings", bundle: .module))
        .onHover { hovering in
            TSMotion.animate(TSMotion.select) { isSettingsHovered = hovering }
        }
    }
}
