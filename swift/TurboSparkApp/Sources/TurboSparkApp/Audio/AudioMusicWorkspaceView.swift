import SwiftUI

@MainActor
struct AudioMusicWorkspaceView<PromptActions: View>: View {
    @Environment(\.appTheme) private var theme
    @ObservedObject var model: AppModel
    @ObservedObject var controller: AudioWorkspaceController
    let showGenerator: () -> Void
    @ViewBuilder let promptActions: () -> PromptActions

    private var scale: CGFloat { AppMetrics.textScale(theme) }

    var body: some View {
        GeometryReader { geometry in
            ScrollView {
                let wide = geometry.size.width >= 1000 * scale
                let layout = wide
                    ? AnyLayout(HStackLayout(alignment: .top, spacing: 24))
                    : AnyLayout(VStackLayout(alignment: .leading, spacing: 24))
                layout {
                    composer
                        .frame(maxWidth: 720 * scale, alignment: .leading)
                    listening
                        .frame(maxWidth: (wide ? 420 : 720) * scale, alignment: .leading)
                }
                .padding(24)
                .frame(maxWidth: .infinity, alignment: .top)
            }
        }
    }

    private var composer: some View {
        VStack(alignment: .leading, spacing: 14) {
            AudioMusicInputs(model: model, controller: controller, showGenerator: showGenerator)
            Divider()
            batchControls
            AudioRunControls(model: model, controller: controller, actions: promptActions)
        }
        .appCardSurface(padding: 16)
    }

    @ViewBuilder private var batchControls: some View {
        if controller.canBatchMusic {
            VStack(alignment: .leading, spacing: 4) {
                Stepper(value: $controller.musicBatchSize, in: AudioWorkspaceController.musicBatchRange) {
                    HStack {
                        Text("Takes per run", bundle: .module)
                        Text(controller.musicBatchSize, format: .number).monospacedDigit()
                    }
                }
                .disabled(controller.isBusy)
                if controller.musicBatchSize > 1 && controller.recipe.seed != 0 {
                    Text("Each take uses the next seed.", bundle: .module)
                        .themedFont(.small).foregroundStyle(.appSecondary)
                }
            }
        }
        if let position = controller.musicBatchPosition {
            Text("Take \(position.index) of \(position.total)", bundle: .module)
                .themedFont(.small).foregroundStyle(.appSecondary).monospacedDigit()
        }
    }

    private var listening: some View {
        let takes = controller.orderedMusicTakes
        return VStack(alignment: .leading, spacing: 16) {
            if let gate = controller.modelGate {
                // The model menu stays above the download rows, so either
                // model's settings can be seen before anything is installed.
                MusicModelMenu(controller: controller).appCardSurface(padding: 12)
                AudioModelGateView(model: model, controller: controller, gate: gate, inline: true)
            } else {
                AudioWorkspaceModelPanel(model: model, controller: controller)
            }
            if let item = controller.workspaceResult, item.status != .processing {
                AudioItemDetailView(controller: controller, item: item, showsComparisonMenu: false)
            }
            if takes.isEmpty {
                AppEmptyState(
                    systemImage: "waveform",
                    title: Text("No outputs yet", bundle: .module),
                    message: Text("Describe a soundtrack and keep each take for comparison.", bundle: .module)
                )
                .padding(.vertical, 12)
            } else {
                AppAdaptiveHeader {
                    AppSectionHeader(title: Text("Takes", bundle: .module))
                } actions: {
                    takeOrderPicker
                }
                // Its own row: beside the sort picker the menu under-reports
                // its width, so the header kept one row and drew them overlapping.
                compareMenu(for: takes)
                AudioLibraryList(controller: controller, items: takes,
                                 groupsByDay: controller.musicTakesGroupByDay)
            }
        }
    }

    private var takeOrderPicker: some View {
        AppPillPicker(
            selection: $controller.musicTakeOrder,
            items: [
                AppPillItem(value: MusicTakeOrder.newest, label: Text("Newest", bundle: .module)),
                AppPillItem(value: MusicTakeOrder.favorites, label: Text("Favorites", bundle: .module)),
            ],
            label: Text("Sort", bundle: .module))
    }

    @ViewBuilder
    private func compareMenu(for takes: [AudioLibraryItem]) -> some View {
        if let item = controller.workspaceResult, item.hasPlayableAudio {
            let candidates = takes.filter { $0.id != (controller.playbackItemID ?? item.id) }
            if !candidates.isEmpty { compareMenu(candidates) }
        }
    }

    private func compareMenu(_ candidates: [AudioLibraryItem]) -> some View {
        AppMenu {
            ForEach(candidates) { candidate in
                Button { controller.compare(with: candidate) } label: { Text(verbatim: candidate.title) }
            }
        } label: {
            Label { Text("Compare at this position", bundle: .module) } icon: {
                Image(systemName: "arrow.left.arrow.right")
            }
        }
        .appMenuAction(size: .small, quiet: true)
        .disabled(controller.hasRecordingActivity)
        .help(Text("Switch takes while keeping the playback position.", bundle: .module))
    }
}
