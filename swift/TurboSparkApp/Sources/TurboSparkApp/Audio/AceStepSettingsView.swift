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
                AppPicker(selection: $controller.recipe.aceSettings.keyScale) {
                    Text("Auto", bundle: .module).tag(String?.none)
                    ForEach(AudioAceStepSettings.keys, id: \.self) { key in
                        AudioAceStepSettings.keyName(key).tag(String?.some(key))
                    }
                } label: { Text("Musical key", bundle: .module) }
                    .pickerStyle(.menu).fixedSize()
                AppPicker(selection: $controller.recipe.aceSettings.timeSignature) {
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

/// Seed and the two sampler settings every ACE-Step variant takes. Turbo's
/// step count is fixed at 8; SFT and Base edit theirs in the variant settings.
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
            AppPicker(selection: Binding(
                get: { controller.recipe.aceSettings.shift ?? AudioAceStepSettings.defaultShift },
                set: { controller.recipe.aceSettings.shift = $0 == AudioAceStepSettings.defaultShift ? nil : $0 }
            )) {
                ForEach(controller.recipe.aceSettings.shiftChoices, id: \.self) { shift in
                    Text(verbatim: String(shift)).tag(shift)
                }
            } label: { Text("Timestep shift", bundle: .module) }
                .pickerStyle(.menu).fixedSize()
            Toggle(isOn: Binding(
                get: { controller.recipe.aceSettings.effectiveDCW },
                // Matching the variant's default stores nothing, so a later
                // variant change applies its own default.
                set: { controller.recipe.aceSettings.dcw = $0 == !controller.recipe.aceSettings.isGuided ? nil : $0 }
            )) { Text("Wavelet correction (DCW)", bundle: .module) }
                .toggleStyle(.checkbox)
        }
    }
}

/// Plan with LM: the planner add-on writes the song's structure before the
/// DiT renders it. Choosing it before the planner is installed offers its
/// download here, and the run waits for it. A restyle or repaint follows its
/// source instead, so the choice is hidden there.
@MainActor
struct AceStepPlannerSettings: View {
    @ObservedObject var model: AppModel
    @ObservedObject var controller: AudioWorkspaceController

    var body: some View {
        if let profile = controller.aceStepPlannerProfile, !controller.isRestyling {
            VStack(alignment: .leading, spacing: 6) {
                Toggle(isOn: Binding(
                    get: { controller.recipe.aceSettings.plan == true },
                    // Off stores nothing, so an untouched recipe stays empty.
                    set: { controller.recipe.aceSettings.plan = $0 ? true : nil }
                )) { Text("Plan with LM", bundle: .module) }
                    .toggleStyle(.checkbox)
                Text("A language model plans the song from the caption, lyrics, length and musical settings before it renders. Planning takes extra time and memory.", bundle: .module)
                    .themedFont(.small).foregroundStyle(.appSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                if controller.recipe.ace?.plan == true, controller.installedPaths[profile.identity.alias] == nil {
                    AceStepAddOnDownload(model: model, controller: controller, profile: profile)
                }
            }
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
                AppPicker(selection: Binding(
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
                    AceStepAddOnDownload(model: model, controller: controller, profile: profile)
                }
            }
        }
    }
}

/// The download offer for a chosen ACE-Step add-on (a decoder or a DiT)
/// that is not installed yet, or its progress.
@MainActor
struct AceStepAddOnDownload: View {
    @ObservedObject var model: AppModel
    @ObservedObject var controller: AudioWorkspaceController
    let profile: AudioProfile

    var body: some View {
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

/// Which DiT samples the song: the checkpoint's turbo one, or the SFT or Base
/// add-on, which use guidance and take a step count, a guidance scale and the
/// part of the run guidance applies to. Choosing one before it is installed
/// offers its download here, and the run waits for it.
@MainActor
struct AceStepVariantSettings: View {
    @Environment(\.appTheme) private var theme
    @ObservedObject var model: AppModel
    @ObservedObject var controller: AudioWorkspaceController

    var body: some View {
        let variants = controller.aceStepDiTProfiles
        if !variants.isEmpty {
            VStack(alignment: .leading, spacing: 10) {
                AppPicker(selection: Binding(
                    get: { controller.recipe.aceSettings.dit },
                    set: { controller.recipe.aceSettings.selectDiT($0) }
                )) {
                    Text(verbatim: "Turbo").tag(String?.none)
                    ForEach(variants, id: \.identity.alias) { profile in
                        Text(verbatim: Self.name(profile.identity.alias)).tag(String?.some(profile.identity.alias))
                    }
                } label: { Text("Model variant", bundle: .module) }
                    .pickerStyle(.menu).fixedSize()
                Text("Turbo and XL Turbo make a take in 8 steps. SFT, Base and XL SFT use guidance and run the model twice per step, so a take takes much longer. The XL variants are larger and need about 5 GB more memory.", bundle: .module)
                    .themedFont(.small).foregroundStyle(.appSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                if let alias = controller.recipe.ace?.dit,
                   let profile = variants.first(where: { $0.identity.alias == alias }) {
                    if controller.installedPaths[alias] == nil {
                        AceStepAddOnDownload(model: model, controller: controller, profile: profile)
                    }
                    if controller.recipe.aceSettings.isGuided { guidedSettings(alias) }
                }
            }
        }
    }

    /// The variant's name as upstream's checkpoints spell it.
    static func name(_ alias: String) -> String {
        switch alias {
        case AudioWorkspaceController.sftDiTAlias: "SFT"
        case AudioWorkspaceController.xlTurboDiTAlias: "XL Turbo"
        case AudioWorkspaceController.xlSFTDiTAlias: "XL SFT"
        default: "Base"
        }
    }

    @ViewBuilder
    private func guidedSettings(_ alias: String) -> some View {
        let width = 76 * AppMetrics.textScale(theme)
        HStack {
            Text("Steps", bundle: .module)
            TextField(
                value: $controller.recipe.aceSettings.steps,
                format: IntegerFormatStyle<Int>().grouping(.never),
                prompt: Text(verbatim: String(AudioAceStepSettings.defaultSteps(dit: alias)))
            ) { Text("Steps", bundle: .module) }
                .textFieldStyle(.roundedBorder).frame(width: width)
            Text(verbatim: "\(AudioAceStepSettings.stepRange.lowerBound)-\(AudioAceStepSettings.stepRange.upperBound)")
                .themedFont(.small).foregroundStyle(.appSecondary)
        }
        HStack {
            Text("Guidance", bundle: .module)
            TextField(
                value: $controller.recipe.aceSettings.guidance,
                format: .number.precision(.fractionLength(0...2)),
                prompt: Text(AudioAceStepSettings.defaultGuidance, format: .number)
            ) { Text("Guidance", bundle: .module) }
                .textFieldStyle(.roundedBorder).frame(width: width)
            Text(verbatim: "\(Int(AudioAceStepSettings.guidanceRange.lowerBound))-\(Int(AudioAceStepSettings.guidanceRange.upperBound))")
                .themedFont(.small).foregroundStyle(.appSecondary)
        }
        HStack {
            Text("Guidance start", bundle: .module)
            TextField(
                value: $controller.recipe.aceSettings.guidanceStart,
                format: .number.precision(.fractionLength(0...2)),
                prompt: Text(0.0, format: .number)
            ) { Text("Guidance start", bundle: .module) }
                .textFieldStyle(.roundedBorder).frame(width: width)
            Text("Guidance end", bundle: .module)
            TextField(
                value: $controller.recipe.aceSettings.guidanceEnd,
                format: .number.precision(.fractionLength(0...2)),
                prompt: Text(1.0, format: .number)
            ) { Text("Guidance end", bundle: .module) }
                .textFieldStyle(.roundedBorder).frame(width: width)
        }
        Text("A take runs from 1 (noise) to 0 (the finished song). Guidance applies between the start and the end.", bundle: .module)
            .themedFont(.small).foregroundStyle(.appSecondary)
            .fixedSize(horizontal: false, vertical: true)
    }
}

/// A LoRA the user trained or downloaded: a folder they pick, run beside
/// the DiT at a strength from 0 (the model alone) to 1. Applies to every
/// mode, a restyle and repaint included, as upstream applies it.
@MainActor
struct AceStepLoRASettings: View {
    @ObservedObject var controller: AudioWorkspaceController

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("LoRA", bundle: .module)
                if let folder = controller.recipe.ace?.lora {
                    SettingsPathText(folder, size: .small)
                    Button { controller.recipe.aceSettings.removeLoRA() } label: {
                        Label { Text("Remove", bundle: .module) } icon: { Image(systemName: "minus.circle") }
                    }
                    .appAction(.quiet, size: .small)
                    .disabled(controller.isBusy)
                } else {
                    Button { controller.chooseAceStepLoRA() } label: {
                        Text("Choose LoRA...", bundle: .module)
                    }
                    .appAction(.secondary, size: .small)
                    .disabled(controller.isBusy)
                }
            }
            if controller.recipe.ace?.lora != nil { strength }
            Text("A LoRA fine-tunes ACE-Step toward a style. Choose the folder holding adapter_config.json and adapter_model.safetensors. Only use LoRAs from sources you trust.", bundle: .module)
                .themedFont(.small).foregroundStyle(.appSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var strength: some View {
        let value = Binding(
            get: { controller.recipe.aceSettings.effectiveLoRAStrength },
            // The default stores nothing, so an untouched recipe stays empty.
            set: { controller.recipe.aceSettings.loraStrength = $0 == AudioAceStepSettings.defaultLoRAStrength ? nil : $0 }
        )
        let percent = value.wrappedValue.formatted(.percent.precision(.fractionLength(0)))
        return VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("LoRA strength", bundle: .module).themedFont(.small, weight: .medium)
                Spacer()
                Text(verbatim: percent).themedFont(.small).foregroundStyle(.appSecondary).monospacedDigit()
            }
            Slider(value: value, in: AudioAceStepSettings.loraStrengthRange, step: 0.05) {
                Text("LoRA strength", bundle: .module)
            }
            .labelsHidden()
            .accessibilityValue(Text(verbatim: percent))
            .disabled(controller.isBusy)
        }
    }
}
