import SwiftUI

/// The controls above the cards: the model bar, then the Advanced toggle. The
/// window carries the title.
///
/// `AppAdaptiveHeader` rather than one fixed row, which truncated the model
/// bar in a narrow window and at the largest text size. The toggle moves
/// under the bar when the row does not fit; in the narrowest layout the
/// Advanced toggle folds into a labeled menu so the model bar, which holds
/// Load and Download, stays visible.
@MainActor
struct HumanizeHeader: View {
    @ObservedObject var model: AppModel
    @ObservedObject var controller: HumanizeController
    @Binding var showAdvanced: Bool
    let onDelete: () -> Void

    var body: some View {
        AppAdaptiveHeader {
            modelBar
        } actions: {
            // The dot says rules are set even while the panel is closed, so a
            // rewrite that behaves differently is not a mystery. Its shape
            // (filled dot) and the spoken value carry it without color.
            AppChip(Text("Advanced", bundle: .module), systemImage: "sidebar.right", isOn: showAdvanced,
                    indicator: controller.rules.isEmpty ? nil : .on) {
                TSMotion.animate(TSMotion.pane) { showAdvanced.toggle() }
            }
            .accessibilityValue(controller.rules.isEmpty ? Text("Off", bundle: .module) : Text("On", bundle: .module))
        } compactActions: {
            AppMenu {
                // A Toggle, so the menu item carries the panel's on state as
                // a checkmark the way the chip carries it as a tint.
                Toggle(isOn: animatedAdvanced) {
                    Label { Text("Advanced", bundle: .module) } icon: { Image(systemName: "sidebar.right") }
                }
            } label: {
                Label { Text("More", bundle: .module) } icon: { Image(systemName: "ellipsis.circle") }
            }
            .appMenuAction()
        }
        .padding(.horizontal, 24).padding(.vertical, 10)
    }

    private var modelBar: some View {
        HumanizeModelBar(model: model, controller: controller, onDelete: onDelete)
    }

    /// The panel slides in from the menu exactly as it does from the chip.
    private var animatedAdvanced: Binding<Bool> {
        Binding(get: { showAdvanced }, set: { value in
            TSMotion.animate(TSMotion.pane) { showAdvanced = value }
        })
    }
}
