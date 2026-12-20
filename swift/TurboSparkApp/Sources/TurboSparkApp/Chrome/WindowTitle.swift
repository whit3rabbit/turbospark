import SwiftUI

/// Names the window after what it shows: the section, or the chat. Every
/// workspace gets its title from here, in the place macOS users look for it,
/// instead of each pane drawing a header of its own.
///
/// Strings, not `Text`: the title bar resolves a `Text` in the language the
/// process launched with, so a language picked since then never reached it.
struct WindowTitle: ViewModifier {
    @ObservedObject var model: AppModel
    @ObservedObject var audio: AudioWorkspaceController
    /// Read so a language change redraws the title.
    @Environment(\.locale) private var locale

    func body(content: Content) -> some View {
        _ = locale
        return content
            .navigationTitle(title)
            .navigationSubtitle(subtitle)
    }

    private var title: String {
        switch model.activeSection {
        case .chat:
            return model.showsModelSetupScreen
                ? "TurboSpark" : model.sessionTabTitle(for: model.selectedChatID)
        case .audio: return localized(audio.page.title)
        default:
            return localized(model.activeSection.navigationRow.title)
        }
    }

    /// The mode picked in the sidebar, what the pane holds, or the chat's
    /// project.
    private var subtitle: String {
        switch model.activeSection {
        case .chat:
            let project = model.projects.first { $0.id == model.selectedChat.projectID }
            return project?.name ?? ""
        case .images:
            return model.imagesMode == .organize
                ? AppStrings.localized("\(model.savedImageArtifacts.count) image(s)")
                : localized(model.imagesMode.title)
        case .files: return FilesSectionView.summaryText(for: model)
        case .modelManager: return localized(model.installedModelKind.title)
        case .modelHub: return localized(model.activeSection.title)
        case .server: return localized(model.apiWorkspaceTab.title)
        case .audio, .humanize: return ""
        }
    }

    private func localized(_ key: String) -> String {
        AppStrings.localized(String.LocalizationValue(key))
    }
}
