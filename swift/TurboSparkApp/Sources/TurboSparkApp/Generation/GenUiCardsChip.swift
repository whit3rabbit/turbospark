import SwiftUI

/// Composer shortcut for the "Interactive cards in replies" setting
/// (`genUiCardsEnabled`, canonical home: General settings).
///
/// DESIGN.md allows a second location for a setting only with the same label,
/// so the VoiceOver name is the settings label and the tooltip is the settings
/// description, which also states the per-request token cost. The visible
/// title is the short "Cards", because the full label would crowd the footer's
/// leading row and push it onto a second line sooner.
///
/// Off and disabled while the chat's context window cannot hold the prompt
/// section, because the turn leaves it out then (`genUiCardsFitWindow`).
struct GenUiCardsChip: View {
    @ObservedObject var model: AppModel

    var body: some View {
        let fits = model.genUiCardsFitWindow(chatID: model.selectedChatID)
        let isOn = fits && model.genUiCardsEnabled
        AppChip(
            Text("Cards", bundle: .module),
            systemImage: "rectangle.3.group",
            isOn: isOn
        ) {
            // Same write path as the settings binding
            // (`ChatRuntimeSettingsBindings`), so the choice persists.
            model.genUiCardsEnabled.toggle()
            model.persistSettingsDebounced()
        }
        .disabled(!fits)
        .help(explanation(fits: fits))
        .accessibilityLabel(Text("Interactive cards in replies", bundle: .module))
        .accessibilityValue(isOn ? Text("On", bundle: .module) : Text("Off", bundle: .module))
        .accessibilityHint(explanation(fits: fits))
    }

    private func explanation(fits: Bool) -> Text {
        fits
            ? Text(
                "Teaches the model to add sliders, tables and charts to a reply. The app draws them itself: a card runs no code and reaches no network, and a button only fills the message box. Adds about 4,200 tokens to every request.",
                bundle: .module)
            : Text(
                "The context window is too small for interactive cards, which add about 4,200 tokens to every request. Choose a larger context or another model.",
                bundle: .module)
    }
}
