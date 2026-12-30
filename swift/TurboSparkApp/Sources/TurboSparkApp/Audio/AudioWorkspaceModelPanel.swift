import SwiftUI

/// Keep model setup in view when a take cannot run. An installed model
/// takes one line, keeps Load and Unload in view, and opens the other model
/// controls when needed.
@MainActor
struct AudioWorkspaceModelPanel: View {
    @ObservedObject var model: AppModel
    @ObservedObject var controller: AudioWorkspaceController

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            // Outside the disclosure: the other model must not be hidden behind
            // the installed one.
            if controller.page == .music, !controller.availableProfiles.isEmpty {
                MusicModelMenu(controller: controller)
            }
            if let profile = controller.selectedProfile, controller.modelInstalled {
                DisclosureGroup {
                    picker.padding(.top, 8)
                } label: {
                    Label {
                        // On Music the menu above already names the model.
                        (controller.page == .music
                            ? Text("Manage model", bundle: .module)
                            : Text(verbatim: profile.displayName))
                            .fixedSize(horizontal: false, vertical: true)
                    } icon: {
                        Image(systemName: "cpu").foregroundStyle(.appAccentText)
                    }
                    .themedFont(.small, weight: .medium)
                }
                // Outside the disclosure: loading is a routine step, not setup.
                if controller.offersModelLoad {
                    AudioModelLoadControls(controller: controller, profile: profile)
                }
            } else {
                picker
            }
        }
        .appCardSurface(padding: 12)
    }

    private var picker: some View {
        AudioModelPickerView(
            model: model, controller: controller, showsLoadControls: !controller.offersModelLoad)
    }
}
