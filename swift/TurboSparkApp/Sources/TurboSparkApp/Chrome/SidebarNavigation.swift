import SwiftUI

// Isolated explicitly: only `body` is isolated by the protocol on the
// macOS 14 SDK (swift/CLAUDE.md Gotcha 45).
/// The Chat, Image and Audio selector, first in the sidebar in every section.
///
/// The system's segmented control. Nothing is selected while a tool (Models,
/// API, Files) is open, because none of those belongs to a mode.
@MainActor
struct SidebarModeSelector: View {
    @ObservedObject var model: AppModel
    @ObservedObject private var layoutStore = SidebarLayoutStore.shared

    private var modes: [AppModel.AppNavigationSection] {
        layoutStore.layout.visibleModes(keeping: model.activeSection.sidebarMode)
    }

    var body: some View {
        // Words first. Long languages on a narrow sidebar fall back to the
        // symbols, which the rail also uses, rather than truncated words.
        ViewThatFits(in: .horizontal) {
            picker(symbols: false)
            picker(symbols: true)
        }
        // The menu goes on the control, inside the padding. Attached outside it,
        // the segmented control drew over its own padding, out to the sidebar's
        // edges, once any accessibility client (VoiceOver) read the window.
        .contextMenu { SidebarCustomizationMenu(store: layoutStore, section: nil) }
        .padding(.horizontal, SidebarMetrics.gutter)
        .padding(.vertical, 8)
    }

    private func picker(symbols: Bool) -> some View {
        AppSegmentedPicker(selection: Binding<AppModel.AppNavigationSection?>(
            get: { model.activeSection.sidebarMode },
            // Plain assignment: a `withAnimation` here cross-faded the old
            // pane into the new one.
            set: { mode in if let mode { model.activeSection = mode } }),
            label: Text("Mode", bundle: .module), fillsWidth: true
        ) {
            modes.map {
                AppSegment(key: $0.modeTitle, value: Optional($0), systemImage: symbols ? $0.systemImage : nil, symbolOnly: symbols)
            }
        }
        .labelsHidden()
        .controlSize(.large)
    }
}

/// Models, API and Files: one line at the sidebar's foot in every section.
///
/// Selection reads as it does in the rows above, a neutral fill under an
/// accent symbol. Discover is a mode of Models, so it lights Models.
@MainActor
struct SidebarToolStrip: View {
    @ObservedObject var model: AppModel
    @ObservedObject private var layoutStore = SidebarLayoutStore.shared

    var body: some View {
        ViewThatFits(in: .horizontal) {
            row(icon: true, title: true)
            row(icon: false, title: true)
            row(icon: true, title: false)
        }
        .padding(.horizontal, SidebarMetrics.gutter)
        .padding(.vertical, 4)
    }

    private func row(icon: Bool, title: Bool) -> some View {
        HStack(spacing: 2) {
            ForEach(layoutStore.layout.visibleTools(keeping: model.activeSection.navigationRow)) { tool in
                SidebarToolButton(
                    section: tool, isSelected: model.activeSection.navigationRow == tool,
                    showsIcon: icon, showsTitle: title
                ) { model.activeSection = tool }
                .modifier(CustomizableNavigationItem(section: tool, store: layoutStore))
            }
        }
    }
}

@MainActor
private struct SidebarToolButton: View {
    @Environment(\.appTheme) private var theme
    @ObservedObject private var keybinds = KeybindOverrideStore.shared
    let section: AppModel.AppNavigationSection
    let isSelected: Bool
    let showsIcon: Bool
    let showsTitle: Bool
    let action: () -> Void
    @State private var isHovered = false

    private var title: Text { Text(LocalizedStringKey(section.title), bundle: .module) }

    var body: some View {
        Button(action: action) {
            HStack(spacing: 5) {
                if showsIcon {
                    Image(systemName: isSelected ? section.selectedSystemImage : section.systemImage)
                        .foregroundStyle(isSelected ? theme.accentText : theme.secondaryText)
                }
                if showsTitle {
                    // Its natural width, so `ViewThatFits` measures the word.
                    title.foregroundStyle(theme.foreground).lineLimit(1).fixedSize()
                }
            }
            .font(theme.ui(.label, weight: isSelected ? .medium : .regular))
            .padding(.horizontal, 6)
            .frame(maxWidth: .infinity, minHeight: theme.sidebarRowHeight)
            .background {
                RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous)
                    .fill(theme.sidebarRowFill(isSelected: isSelected, isHovered: isHovered))
            }
            .contentShape(RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous))
        }
        .buttonStyle(TSPressScaleStyle(scale: 0.985))
        .help(title + (keybinds.chord(for: .navigation(section)).map { Text(verbatim: " (\($0.display))") }
                       ?? Text(verbatim: "")))
        .accessibilityLabel(title)
        .accessibilityAddTraits(isSelected ? [.isButton, .isSelected] : .isButton)
        .onHover { hovering in
            TSMotion.animate(TSMotion.hover) { isHovered = hovering }
        }
    }
}

/// Pinned bottom footer for the expanded unified sidebar: user profile &
/// appearance menu on the leading side, Settings link on the trailing side.
@MainActor
struct SidebarFooterView: View {
    @Environment(\.appTheme) private var theme
    @ObservedObject var model: AppModel
    @State private var isSettingsHovered = false

    private var itemSize: CGFloat { min(34, 28 * theme.sidebarScale) }

    var body: some View {
        VStack(spacing: 0) {
            SidebarDivider()
            HStack(spacing: 6) {
                ProfileMenuButton(model: model, itemSize: itemSize, showsLabel: true)
                Spacer(minLength: 4)
                SettingsLink {
                    Image(systemName: "gearshape")
                        .font(theme.ui(.label, weight: .medium))
                        .foregroundStyle(.appSecondary)
                        .frame(width: itemSize, height: itemSize)
                        .background {
                            RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous)
                                .fill(theme.foreground.opacity(isSettingsHovered ? 0.07 : 0))
                        }
                        .contentShape(RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous))
                }
                .buttonStyle(TSPressScaleStyle(scale: 0.92))
                .help(Text("Settings", bundle: .module) + Text(verbatim: " (Cmd+,)"))
                .accessibilityLabel(Text("Settings", bundle: .module))
                .onHover { hovering in
                    TSMotion.animate(TSMotion.select) { isSettingsHovered = hovering }
                }
            }
            .padding(.horizontal, SidebarMetrics.gutter)
            .padding(.vertical, 4)
        }
    }
}
