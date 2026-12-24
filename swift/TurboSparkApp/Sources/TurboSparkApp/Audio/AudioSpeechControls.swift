import SwiftUI

@MainActor
struct AudioSpeechOptions: View {
    @ObservedObject var controller: AudioWorkspaceController
    @Environment(\.appTheme) private var theme

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 12) {
                AudioVoicePicker(controller: controller).fixedSize(horizontal: true, vertical: false)
                AudioLanguagePicker(controller: controller).fixedSize()
                AudioSpeedControl(controller: controller)
                    .frame(minWidth: 160 * AppMetrics.textScale(theme))
            }
            VStack(alignment: .leading, spacing: 8) {
                AudioVoicePicker(controller: controller)
                AudioLanguagePicker(controller: controller)
                AudioSpeedControl(controller: controller)
            }
        }
        .themedFont(.small)
    }
}

/// Speech controls shared by the Audio workspace's generic speech editor and
/// the Voice Cloning composer. Moved out of `AudioWorkspaceView` unchanged.
@MainActor
struct AudioLanguagePicker: View {
    @ObservedObject var controller: AudioWorkspaceController

    var body: some View {
        if let profile = controller.selectedProfile, !profile.capabilities.languages.isEmpty {
            AppPicker(selection: $controller.recipe.language) {
                if controller.task == .speechToText || profile.capabilities.languages.contains("auto") {
                    Text("Detect automatically", bundle: .module).tag("auto")
                }
                ForEach(profile.capabilities.languages.filter { $0 != "auto" }, id: \.self) { language in
                    Text(Locale.current.localizedString(forLanguageCode: language) ?? language).tag(language)
                }
            } label: { Text("Language", bundle: .module) }
        }
    }
}

/// The named voices, or for a native cloner on Voiceover (Drama 3,
/// OmniVoice), which has none, where to go to choose one.
@MainActor
struct AudioVoicePicker: View {
    @ObservedObject var controller: AudioWorkspaceController

    var body: some View {
        if let profile = controller.selectedProfile, !profile.capabilities.voices.isEmpty {
            AppPicker(selection: $controller.recipe.voice) {
                ForEach(profile.capabilities.voices, id: \.self) { voice in Text(voice).tag(voice) }
            } label: { Text("Voice", bundle: .module) }
        } else if controller.selectedProfileSpeaksWithoutReference {
            Text("This model picks the voice. To speak in a voice you choose, use Voice Cloning.", bundle: .module)
                .themedFont(.small).foregroundStyle(.appSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

/// Speech speed. Qwen3-TTS, Drama 3 and Breeze have no speed control, and
/// the Drama 3 and Breeze requests always send 1.0.
@MainActor
struct AudioSpeedControl: View {
    @ObservedObject var controller: AudioWorkspaceController

    var body: some View {
        if let family = controller.selectedProfile?.family, family != "qwen3_tts", family != "fish_drama3", family != "breeze_tts" {
            HStack {
                Text("Speed", bundle: .module)
                Slider(value: $controller.recipe.speed, in: 0.5...2, step: 0.05)
                    .accessibilityLabel(Text("Speech speed", bundle: .module))
                    .accessibilityValue(Text(controller.recipe.speed, format: .number.precision(.fractionLength(2))))
                Text(controller.recipe.speed, format: .number.precision(.fractionLength(2)))
                    .monospacedDigit()
            }
        }
    }
}

/// Sections of the script, split on blank lines, each generated on its own.
@MainActor
struct AudioScriptSections: View {
    @ObservedObject var controller: AudioWorkspaceController

    var body: some View {
        let sections = controller.recipe.text.components(separatedBy: "\n\n")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter { !$0.isEmpty }
        if !sections.isEmpty {
            DisclosureGroup {
                ForEach(Array(sections.enumerated()), id: \.offset) { index, text in
                    HStack(alignment: .top, spacing: 12) {
                        Text(verbatim: String(index + 1)).monospacedDigit().foregroundStyle(.appSecondary)
                        Text(text).lineLimit(4).frame(maxWidth: .infinity, alignment: .leading)
                        Button { controller.runSection(text) } label: {
                            controller.usesSystemVoice
                                ? Text("Read aloud", bundle: .module) : Text("Generate section", bundle: .module)
                        }
                        .appAction(.secondary)
                        .disabled(!controller.canRun)
                    }
                    .padding(.vertical, 8)
                }
            } label: { Text("Script sections", bundle: .module) }
        }
    }
}
