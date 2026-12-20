import SwiftUI

/// The lyrics disclosure of the music controls: an Instrumental switch that
/// keeps the draft, the editor, the model's section tags, and the vocal language
/// for a model that takes one.
@MainActor
struct MusicLyricsSection: View {
    @Environment(\.appTheme) private var theme
    @Environment(\.locale) private var locale
    @ObservedObject var controller: AudioWorkspaceController
    @State private var showing = false
    @FocusState private var focused: Bool

    private var descriptor: MusicModelDescriptor { controller.musicDescriptor }
    private var instrumental: Bool { controller.recipe.instrumental == true }
    private var hasLyrics: Bool { !AudioWorkspaceController.isInstrumental(controller.recipe.lyrics) }

    var body: some View {
        DisclosureGroup(isExpanded: $showing) {
            VStack(alignment: .leading, spacing: 10) {
                Toggle(isOn: Binding(
                    get: { instrumental },
                    set: { controller.recipe.instrumental = $0 ? true : nil }
                )) { Text("Instrumental", bundle: .module) }
                    .toggleStyle(.checkbox)
                if controller.isRestyling {
                    Text("Type the song's words to keep them sung. Leave empty for an instrumental version.", bundle: .module)
                        .themedFont(.small).foregroundStyle(.appSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                editor
                tags
                if descriptor.takesSongSettings { vocalLanguage }
            }
            .padding(.top, 8)
        } label: {
            HStack(spacing: 8) {
                Text("Lyrics", bundle: .module)
                if instrumental || !hasLyrics {
                    Text("Instrumental", bundle: .module).foregroundStyle(.appSecondary)
                }
            }
            .themedFont(.small)
        }
        // A restyle drops the vocals unless the words are typed, so show where.
        .onAppear { showing = hasLyrics || controller.isRestyling }
        .onChange(of: controller.recipe.lyrics) { _, _ in
            if hasLyrics { showing = true }
        }
        .onChange(of: controller.isRestyling) { _, restyling in
            if restyling { showing = true }
        }
    }

    private var editor: some View {
        ZStack(alignment: .topLeading) {
            TextEditor(text: $controller.recipe.lyrics)
                .themedFont(.base)
                .appEditorSurface(minHeight: 100 * AppMetrics.textScale(theme))
                .focused($focused)
                .appFocusGlow(focused)
                .accessibilityLabel(Text("Lyrics", bundle: .module))
                .disabled(instrumental)
            if controller.recipe.lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                Text(verbatim: descriptor.instrumentalToken)
                    .foregroundStyle(.appSecondary)
                    .padding(.horizontal, 13).padding(.vertical, 16)
                    .allowsHitTesting(false).accessibilityHidden(true)
            }
        }
        .help(instrumental
            ? Text("Turn off Instrumental to use your lyrics.", bundle: .module)
            : Text("Lyrics", bundle: .module))
    }

    private var tags: some View {
        FlowLayout(spacing: 6, lineSpacing: 6) {
            ForEach(descriptor.sectionTags, id: \.self) { tag in
                Button {
                    controller.recipe.instrumental = nil
                    controller.recipe.lyrics = MusicLyricsGuide.appending([tag], to: controller.recipe.lyrics)
                } label: {
                    Text(verbatim: MusicLyricsGuide.line(for: tag))
                }
                .appAction(.secondary, size: .small)
                .disabled(controller.isBusy)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text("Section tags", bundle: .module))
    }

    private var vocalLanguage: some View {
        AppPicker(selection: Binding(
            get: { controller.recipe.aceSettings.vocalLanguage ?? AudioAceStepSettings.defaultVocalLanguage },
            set: {
                controller.recipe.aceSettings.vocalLanguage =
                    $0 == AudioAceStepSettings.defaultVocalLanguage ? nil : $0
            }
        )) {
            Text("Auto", bundle: .module).tag(AudioAceStepSettings.unknownVocalLanguage)
            ForEach(languages, id: \.code) { language in
                Text(verbatim: language.name).tag(language.code)
            }
        } label: {
            Text("Vocal language", bundle: .module)
        }
        .pickerStyle(.menu)
        .fixedSize()
    }

    private var languages: [(code: String, name: String)] {
        AudioAceStepSettings.vocalLanguages
            .map { (code: $0, name: AudioModelLanguage.name(for: $0, locale: locale)) }
            .sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }
}
