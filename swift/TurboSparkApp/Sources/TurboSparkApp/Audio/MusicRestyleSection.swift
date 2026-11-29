import SwiftUI
import TurboSpark

/// Create a new song, or render an existing one in a new style.
@MainActor
struct MusicModePicker: View {
    @ObservedObject var controller: AudioWorkspaceController

    var body: some View {
        AppAdaptiveHeader(
            leading: {
                AppPillPicker(
                    selection: Binding(
                        get: { controller.recipe.restyling == true },
                        set: { controller.recipe.restyling = $0 ? true : nil }
                    ),
                    items: [
                        AppPillItem(value: false, label: Text("Create", bundle: .module)),
                        AppPillItem(value: true, label: Text("Restyle", bundle: .module)),
                    ],
                    label: Text("Music mode", bundle: .module))
                    .disabled(controller.isBusy)
            },
            actions: { EmptyView() }
        )
    }
}

/// The source song of a restyle and how closely to follow it.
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
        Menu {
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
