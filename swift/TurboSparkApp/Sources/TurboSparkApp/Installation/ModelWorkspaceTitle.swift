import SwiftUI

/// The leading block of both model workspace headers (Installed and
/// Discover): the Installed | Discover switcher and one summary line. The
/// window carries the title, so neither header repeats it.
///
/// One definition so the two workspaces cannot drift apart again. The summary
/// wraps instead of truncating, so a long translation adds a line rather than
/// losing the counts.
struct ModelHeaderLeading: View {
    @ObservedObject var model: AppModel
    let summary: Text

    var body: some View {
        HStack(spacing: 12) {
            ModelWorkspaceSwitcher(model: model)
            summary
                .themedFont(.small)
                .foregroundStyle(.appSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

/// A filter dropdown shared by the Installed and Discover filter bars: the
/// shared menu treatment, the current value as its title (so an active
/// filter reads without opening it), and the filter's name as tooltip and
/// VoiceOver name.
struct ModelFilterMenu<Content: View>: View {
    let name: Text
    let value: Text
    @ViewBuilder let content: () -> Content

    var body: some View {
        AppMenu {
            content()
        } label: {
            value.lineLimit(1)
        }
        .appMenuAction(size: .small)
        .help(name)
        .accessibilityLabel(name)
        .accessibilityValue(value)
    }
}
