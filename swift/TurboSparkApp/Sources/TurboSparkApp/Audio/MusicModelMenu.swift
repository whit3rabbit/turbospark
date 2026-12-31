import SwiftUI
import TurboSpark

/// The Music page's model choice. It lists every model whether or not it is
/// installed, so the others can be found and downloaded in place.
@MainActor
struct MusicModelMenu: View {
    @ObservedObject var controller: AudioWorkspaceController

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Music model", bundle: .module)
                .themedFont(.small, weight: .semibold)
                .accessibilityAddTraits(.isHeader)
            AppPicker(selection: Binding(
                get: { controller.recipe.modelID },
                set: { controller.selectModel($0) }
            )) {
                ForEach(controller.availableProfiles) { profile in
                    row(profile).tag(Optional(profile.identity.alias))
                }
            } label: { Text("Music model", bundle: .module) }
                .labelsHidden()
                .frame(maxWidth: .infinity, alignment: .leading)
                .disabled(controller.isBusy || controller.hasRecordingActivity)
                .help((controller.isBusy || controller.hasRecordingActivity)
                    ? Text("Cannot change model while audio is active or recording.", bundle: .module)
                    : Text("Music model", bundle: .module))
            // The gate below describes every model in its own row.
            if controller.modelGate == nil {
                AudioModelDescriptionText(alias: controller.selectedProfile?.identity.alias)
            }
            if controller.musicDescriptor.takesSongSettings && controller.musicMemoryAdvice.maxSupportedSeconds <= 0 {
                Label { tooLittleMemory }
                    icon: { Image(systemName: "exclamationmark.triangle.fill").accessibilityHidden(true) }
                    .themedFont(.small).foregroundStyle(AppAttention.color)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if controller.availableProfiles.contains(where: { $0.family == MusicModelDescriptor.flashFamily }) {
                ACEMusicAttribution()
            }
        }
    }

    private var tooLittleMemory: Text {
        controller.musicDescriptor.isAceStep
            ? Text("This Mac does not have enough memory to run ACE-Step.", bundle: .module)
            : Text("This Mac does not have enough memory to run ACE Music V1 Flash.", bundle: .module)
    }

    private func row(_ profile: AudioProfile) -> Text {
        let name = Text(verbatim: profile.displayName)
        switch controller.installStatus(for: profile) {
        case .notInstalled where controller.adoptable(profile.identity.alias) == nil
            && controller.installingAlias?() != profile.identity.alias:
            return name + Text(verbatim: " - ") + Text("Not downloaded", bundle: .module)
        case .notConnected:
            return name + Text(verbatim: " - ") + Text("Not connected", bundle: .module)
        default:
            return name
        }
    }
}
