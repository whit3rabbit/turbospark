import SwiftUI
import TurboSpark

/// Create a new song, render an existing one in a new style, or regenerate
/// a section of one.
@MainActor
struct MusicModePicker: View {
    @ObservedObject var controller: AudioWorkspaceController

    var body: some View {
        AppAdaptiveHeader(
            leading: {
                AppPillPicker(
                    selection: $controller.recipe.musicMode,
                    items: [
                        AppPillItem(value: MusicMode.create, label: Text("Create", bundle: .module)),
                        AppPillItem(value: MusicMode.restyle, label: Text("Restyle", bundle: .module)),
                        AppPillItem(value: MusicMode.repaint, label: Text("Repaint", bundle: .module)),
                    ],
                    label: Text("Music mode", bundle: .module))
                    .disabled(controller.isBusy)
            },
            actions: { EmptyView() }
        )
    }
}

/// The source song of a restyle and how closely to follow it, or of a
/// repaint and the section to regenerate.
@MainActor
struct MusicRestyleSection: View {
    @Environment(\.appTheme) private var theme
    @ObservedObject var controller: AudioWorkspaceController
    @State private var dropTargeted = false

    private var source: AudioRestyleSource? { controller.recipe.restyle?.source }
    private var locked: Bool { controller.isBusy || controller.hasRecordingActivity }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            VStack(alignment: .leading, spacing: 8) {
                Text("Source song", bundle: .module)
                    .themedFont(.small, weight: .semibold)
                    .accessibilityAddTraits(.isHeader)
                if let source { chosen(source) }
                FlowLayout(spacing: 8, lineSpacing: 8) {
                    Button { controller.importAudio(asRestyleSource: true) } label: {
                        Label { Text("Import audio", bundle: .module) } icon: { Image(systemName: "square.and.arrow.down") }
                    }
                    .appAction(.secondary, size: .small)
                    libraryMenu
                }
                .disabled(locked || controller.importTask != nil)
                if source == nil {
                    Text("Drop a song here, import one, or pick one from your library.", bundle: .module)
                        .themedFont(.small).foregroundStyle(.appSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(10)
            .overlay {
                RoundedRectangle(cornerRadius: AppMetrics.cardRadius, style: .continuous)
                    .stroke(dropTargeted ? AnyShapeStyle(.appAccent) : AnyShapeStyle(.appBorder),
                            style: StrokeStyle(lineWidth: dropTargeted ? 2 : 1, dash: [6, 4]))
            }
            .dropDestination(for: URL.self) { urls, _ in
                // A disabled view still receives drops, so the guard lives here.
                guard !locked, controller.importTask == nil,
                      let url = urls.first(where: AudioWorkspaceController.acceptsAudioFile) else { return false }
                return controller.importAudio(from: url, asRestyleSource: true)
            } isTargeted: { dropTargeted = $0 && !locked }

            if controller.recipe.restyle?.repaint != nil {
                region
                strength(
                    Text("Blend into the song", bundle: .module),
                    help: Text("Higher keeps more of the song around the section's edges. Lower lets the new music change more.", bundle: .module),
                    value: Binding(
                        // Shown as how much is kept, the reverse of the model's strength.
                        get: { 1 - (controller.recipe.restyle?.repaint?.strength ?? 0.5) },
                        set: { controller.recipe.restyle?.repaint?.strength = 1 - $0 }
                    ), step: 0.125)
            } else {
                strength(
                    Text("Keep structure", bundle: .module),
                    help: Text("Higher follows the song's melody and rhythm for more of the generation.", bundle: .module),
                    value: $controller.recipe.restyleSettings.strength, step: 0.125)
                strength(
                    Text("Start from the original", bundle: .module),
                    help: Text("Higher begins from the song's own sound and stays closer to it.", bundle: .module),
                    value: $controller.recipe.restyleSettings.noiseStrength, step: 0.05)
            }
        }
    }

    /// The section to regenerate, in seconds of the source. An end past the
    /// song's end extends it.
    private var region: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                Text("Section (seconds)", bundle: .module).themedFont(.small, weight: .medium)
                seconds(\.start, label: Text("Section start (seconds)", bundle: .module))
                Text(verbatim: "-").foregroundStyle(.appSecondary)
                seconds(\.end, label: Text("Section end (seconds)", bundle: .module))
            }
            Text("Regenerate this part of the song. An end past the song's end extends it.", bundle: .module)
                .themedFont(.tiny).foregroundStyle(.appSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func seconds(_ key: WritableKeyPath<AudioRepaintRegion, Double>, label: Text) -> some View {
        TextField(
            value: Binding(
                get: { controller.recipe.restyle?.repaint?[keyPath: key] ?? 0 },
                set: { controller.recipe.restyle?.repaint?[keyPath: key] = $0 }
            ),
            format: .number.precision(.fractionLength(0...1))
        ) { label }
            .labelsHidden()
            .textFieldStyle(.roundedBorder)
            .frame(width: 64 * AppMetrics.textScale(theme))
            .disabled(locked)
    }

    private func chosen(_ source: AudioRestyleSource) -> some View {
        HStack(spacing: 8) {
            if let item = controller.items.first(where: { $0.id == source.sourceID }) {
                play(item)
            }
            Text(verbatim: source.title)
                .themedFont(.small, weight: .medium)
                .lineLimit(1).truncationMode(.middle)
                .help(source.title)
            Text(verbatim: Duration.seconds(source.duration).formatted(.time(pattern: .minuteSecond)))
                .themedFont(.small).foregroundStyle(.appSecondary)
            Spacer(minLength: 0)
            AppIconButton("xmark.circle", label: Text("Remove source song", bundle: .module)) {
                controller.clearRestyleSource()
            }
            .appAction(.quiet, size: .small)
            .disabled(locked)
        }
    }

    /// Plays the source without selecting it, so the take in view stays.
    private func play(_ item: AudioLibraryItem) -> some View {
        let playing = controller.playbackItemID == item.id && controller.isPlaying
        let label = playing ? Text("Pause", bundle: .module) : Text("Play", bundle: .module)
        return AppIconButton(playing ? "pause.fill" : "play.fill", label: label) {
            if controller.playbackItemID == item.id {
                controller.playPause(item: item)
            } else {
                controller.play(item, at: 0)
            }
        }
        .appAction(.quiet, size: .small)
        .foregroundStyle(.appAccentText)
        .disabled(controller.hasRecordingActivity)
    }

    private var libraryMenu: some View {
        AppMenu {
            ForEach(controller.restyleCandidates) { item in
                Button { controller.setRestyleSource(item) } label: { Text(verbatim: item.title) }
            }
        } label: {
            Label { Text("From library", bundle: .module) } icon: { Image(systemName: "books.vertical") }
        }
        .appMenuAction(size: .small)
        .disabled(controller.restyleCandidates.isEmpty)
    }

    private func strength(_ title: Text, help: Text, value: Binding<Double>, step: Double) -> some View {
        let percent = value.wrappedValue.formatted(.percent.precision(.fractionLength(0)))
        return VStack(alignment: .leading, spacing: 4) {
            HStack {
                title.themedFont(.small, weight: .medium)
                Spacer()
                Text(verbatim: percent).themedFont(.small).foregroundStyle(.appSecondary).monospacedDigit()
            }
            Slider(value: value, in: 0...1, step: step) { title }
                .labelsHidden()
                .accessibilityValue(Text(verbatim: percent))
                .disabled(controller.isBusy)
            help.themedFont(.tiny).foregroundStyle(.appSecondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}
