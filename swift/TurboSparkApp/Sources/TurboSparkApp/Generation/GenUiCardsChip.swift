import SwiftUI

/// Composer shortcut for the "Interactive cards in replies" setting
/// (`genUiCardsEnabled`, canonical home: General settings).
///
/// DESIGN.md allows a second location for a setting only with the same label,
/// so the VoiceOver name is the settings label and the tooltip is the settings
/// description, which also states the per-request token cost. Icon-only
/// because the full label would crowd the footer's leading row and push it
/// onto a second line sooner.
struct GenUiCardsChip: View {
    @ObservedObject var model: AppModel

    var body: some View {
        let isOn = model.genUiCardsEnabled
        AppChip(
            Text("Interactive cards in replies", bundle: .module),
            systemImage: "rectangle.3.group",
            isOn: isOn,
            iconOnly: true
        ) {
            // Same write path as the settings binding
            // (`ChatRuntimeSettingsBindings`), so the choice persists.
            model.genUiCardsEnabled.toggle()
            model.persistSettingsDebounced()
        }
        .help(Text(
            "Teaches the model to add sliders, tables and charts to a reply. The app draws them itself: a card runs no code and reaches no network, and a button only fills the message box. Adds about 2,300 tokens to every request.",
            bundle: .module))
        .accessibilityValue(isOn ? Text("On", bundle: .module) : Text("Off", bundle: .module))
    }
}
