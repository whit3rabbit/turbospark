import SwiftUI
import TurboSpark

/// BPM, key and time signature. Each is written into ACE-Step's prompt, and
/// Auto leaves it out. They guide the song rather than control it exactly.
@MainActor
struct AceStepMusicalSettings: View {
    @Environment(\.appTheme) private var theme
    @ObservedObject var controller: AudioWorkspaceController

    var body: some View {
        DisclosureGroup {
            VStack(alignment: .leading, spacing: 10) {
                HStack {
                    Text("BPM", bundle: .module)
                    TextField(
                        value: $controller.recipe.aceSettings.bpm,
                        format: IntegerFormatStyle<Int>().grouping(.never),
                        prompt: Text("Auto", bundle: .module)
                    ) { Text("BPM", bundle: .module) }
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 76 * AppMetrics.textScale(theme))
                    Text(verbatim: "\(AudioAceStepSettings.bpmRange.lowerBound)-\(AudioAceStepSettings.bpmRange.upperBound)")
                        .themedFont(.small).foregroundStyle(.appSecondary)
                }
                Picker(selection: $controller.recipe.aceSettings.keyScale) {
                    Text("Auto", bundle: .module).tag(String?.none)
                    ForEach(AudioAceStepSettings.keys, id: \.self) { key in
                        AudioAceStepSettings.keyName(key).tag(String?.some(key))
                    }
                } label: { Text("Musical key", bundle: .module) }
                    .pickerStyle(.menu).fixedSize()
                Picker(selection: $controller.recipe.aceSettings.timeSignature) {
                    Text("Auto", bundle: .module).tag(String?.none)
                    ForEach(AudioAceStepSettings.timeSignatures, id: \.self) { beats in
                        Text(verbatim: AudioAceStepSettings.meterName(beats)).tag(String?.some(beats))
                    }
                } label: { Text("Time signature", bundle: .module) }
                    .pickerStyle(.menu).fixedSize()
            }
            .padding(.top, 8)
        } label: {
            Text("Musical settings", bundle: .module)
        }
    }
}

extension AceStepMusicalSettings {
    /// "F# minor" in the reader's language.
}

/// How the picker and a take's details name a key and a meter, so both read alike.
extension AudioAceStepSettings {
    static func keyName(_ key: String) -> Text {
        let note = String(key.prefix { $0 != " " })
        return key.hasSuffix("minor")
            ? Text("\(note) minor", bundle: .module)
            : Text("\(note) major", bundle: .module)
    }

    /// The model takes beats per bar; "6" is the compound 6/8.
    static func meterName(_ beats: String) -> String { beats == "6" ? "6/8" : "\(beats)/4" }
}

/// Seed and the two sampler settings ACE-Step turbo takes. Its step count is
/// fixed at 8, so there is none to edit.
@MainActor
struct AceStepGenerationSettings: View {
    @ObservedObject var controller: AudioWorkspaceController

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Seed", bundle: .module)
                TextField(value: $controller.recipe.seed, format: .number) { Text("Seed", bundle: .module) }
                    .textFieldStyle(.roundedBorder).frame(maxWidth: 200)
            }
            Text("0 picks a new seed for each take.", bundle: .module)
                .themedFont(.small).foregroundStyle(.appSecondary)
            Picker(selection: Binding(
                get: { controller.recipe.aceSettings.shift ?? AudioAceStepSettings.defaultShift },
                set: { controller.recipe.aceSettings.shift = $0 == AudioAceStepSettings.defaultShift ? nil : $0 }
            )) {
                ForEach(AudioAceStepSettings.shifts, id: \.self) { shift in
                    Text(verbatim: String(shift)).tag(shift)
                }
            } label: { Text("Timestep shift", bundle: .module) }
                .pickerStyle(.menu).fixedSize()
            Toggle(isOn: Binding(
                get: { controller.recipe.aceSettings.dcw ?? true },
                set: { controller.recipe.aceSettings.dcw = $0 ? nil : false }
            )) { Text("Wavelet correction (DCW)", bundle: .module) }
                .toggleStyle(.checkbox)
        }
    }
}

/// Which VAE decodes the song (and encodes a restyle or repaint source): the
/// checkpoint's own, or the ScragVAE add-on. Choosing ScragVAE before it is
/// installed offers its download here, and the run waits for it.
@MainActor
struct AceStepDecoderSettings: View {
    @ObservedObject var model: AppModel
    @ObservedObject var controller: AudioWorkspaceController

    var body: some View {
        if let profile = controller.scragVAEProfile {
            VStack(alignment: .leading, spacing: 6) {
                Picker(selection: Binding(
                    get: { controller.recipe.aceSettings.vae },
                    set: { controller.recipe.aceSettings.vae = $0 }
                )) {
                    Text("Official", bundle: .module).tag(String?.none)
                    Text(verbatim: "ScragVAE").tag(String?.some(profile.identity.alias))
                } label: { Text("Decoder", bundle: .module) }
                    .pickerStyle(.menu).fixedSize()
                Text("A community fine-tune of ACE-Step's decoder. It changes how songs sound, not what the model writes.", bundle: .module)
                    .themedFont(.small).foregroundStyle(.appSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                if controller.recipe.ace?.vae == profile.identity.alias, controller.installedPaths[profile.identity.alias] == nil {
                    download(profile)
                }
            }
        }
    }

    @ViewBuilder
    private func download(_ profile: AudioProfile) -> some View {
        let download = model.audioDownload(for: profile)
        if let download, !download.status.isTerminal {
            AppProgressBar(value: download.fractionDone, label: Text("Downloading \(profile.displayName)", bundle: .module), size: .compact)
        } else {
            Button { controller.install(profile, library: controller.defaultInstallLibrary?()) } label: {
                Label {
                    Text("Download \(profile.displayName) (\(ByteCountFormatter.string(fromByteCount: Int64(profile.downloadBytes), countStyle: .file)))", bundle: .module)
                } icon: { Image(systemName: "arrow.down.circle") }
            }
            .appAction(.secondary, size: .small)
            .disabled(!model.canQueueModelDownload(.audio(identity: profile.identity)) || controller.isBusy)
        }
    }
}
