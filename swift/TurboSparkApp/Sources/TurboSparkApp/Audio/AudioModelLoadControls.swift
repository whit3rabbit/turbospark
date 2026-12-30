import SwiftUI
import TurboSpark

/// Load, loading progress, or Unload for the selected installed model.
@MainActor
struct AudioModelLoadControls: View {
    @ObservedObject var controller: AudioWorkspaceController
    let profile: AudioProfile

    var body: some View {
        if controller.isModelLoading {
            HStack(spacing: 8) {
                ProgressView().controlSize(.small)
                Text("Loading model", bundle: .module)
                    .themedFont(.small, weight: .medium)
                Spacer()
                Button { controller.cancel() } label: {
                    Text("Cancel", bundle: .module)
                }
                .appAction(.quiet, size: .small)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        } else if controller.isProfileLoaded(profile) {
            Button { controller.unloadModel() } label: {
                Label { Text("Unload", bundle: .module) } icon: { Image(systemName: "eject.fill") }
                    .frame(maxWidth: .infinity)
            }
            .appAction(.secondary, size: .large)
            .disabled(!controller.canUnloadModel)
            .help(Text("Eject model and release unified memory", bundle: .module))
            .accessibilityLabel(Text("Unload Model", bundle: .module))
        } else {
            Button { controller.loadModel() } label: {
                Label { Text("Load Model", bundle: .module) } icon: { Image(systemName: "bolt.fill") }
                    .frame(maxWidth: .infinity)
            }
            .appAction(.secondary, size: .large)
            .disabled(!controller.canLoadModel)
            .help(
                controller.isBusy
                    ? Text("Cannot change model while audio is active or recording.", bundle: .module)
                    : Text("Load model into memory slot cache for inference", bundle: .module))
            .accessibilityLabel(Text("Load Model", bundle: .module))
        }
    }
}
