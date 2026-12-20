import SwiftUI

@MainActor
struct AudioLibraryView: View {
    @ObservedObject var controller: AudioWorkspaceController
    @Environment(\.appTheme) private var theme
    @State private var filter: AudioLibraryFilter = .all
    @State private var collection: String?
    @State private var tag: String?
    @State private var compactLibraryExpanded = false

    private var scale: CGFloat { AppMetrics.textScale(theme) }

    private var visibleItems: [AudioLibraryItem] {
        AudioLibraryOrganizer.filter(controller.filteredItems, by: filter, collection: collection, tag: tag)
    }

    var body: some View {
        GeometryReader { geometry in
            if geometry.size.width > (850 * scale).rounded() {
                HSplitView {
                    library(scrollsItems: true).frame(
                        minWidth: (260 * scale).rounded(),
                        idealWidth: (310 * scale).rounded(),
                        maxWidth: (400 * scale).rounded()
                    )
                    detail.frame(minWidth: (360 * scale).rounded())
                }
            } else {
                ScrollViewReader { scroll in
                    ScrollView {
                        VStack(alignment: .leading, spacing: 20) {
                            if let item = controller.selectedItem {
                                DisclosureGroup(isExpanded: $compactLibraryExpanded) {
                                    library(scrollsItems: false)
                                } label: {
                                    Label { Text("Choose a recording or take", bundle: .module) }
                                        icon: { Image(systemName: "books.vertical") }
                                        .themedFont(.small, weight: .medium)
                                }
                                .padding(.horizontal, 24).padding(.top, 20)
                                AudioItemDetailView(controller: controller, item: item).padding(.horizontal, 20)
                            } else {
                                library(scrollsItems: false)
                            }
                        }
                        .padding(.bottom, 20)
                        .id("audio-library-top")
                    }
                    .onChange(of: controller.selectedID) { _, _ in
                        // A choice near the bottom must reveal the new detail.
                        compactLibraryExpanded = false
                        scroll.scrollTo("audio-library-top", anchor: .top)
                    }
                }
            }
        }
    }

    private func library(scrollsItems: Bool) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            AppSearchField(text: $controller.search, prompt: Text("Search recordings and takes", bundle: .module), maxWidth: .infinity)
            AudioLibraryFilterBar(controller: controller, filter: $filter, collection: $collection, tag: $tag)
            // An empty library carries these in its empty state instead.
            if !controller.items.isEmpty {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 8) { importButton; recordButton }
                    VStack(alignment: .leading, spacing: 8) { importButton; recordButton }
                }
            }
            libraryItems(scrolls: scrollsItems)
            if scrollsItems { Spacer(minLength: 0) }
        }
        .padding(20)
        .onChange(of: controller.search) { _, query in controller.librarySearch.run(query, controller: controller) }
        .task { controller.librarySearch.scheduleIndexing(controller) }
    }

    private var importButton: some View {
        Button { controller.importAudio() } label: {
            Label { Text("Import audio", bundle: .module) } icon: { Image(systemName: "square.and.arrow.down") }
        }
        .appAction(controller.items.isEmpty ? .primary : .quiet, size: .small)
        .disabled(controller.isBusy || controller.hasRecordingActivity)
    }

    private var recordButton: some View {
        Button { controller.selectPage(.record) } label: {
            Label { Text("Record", bundle: .module) } icon: { Image(systemName: "mic") }
        }
        .appAction(.quiet, size: .small)
    }

    @ViewBuilder private func libraryItems(scrolls: Bool) -> some View {
        if !controller.search.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            AudioSearchResultsView(controller: controller, search: controller.librarySearch)
        } else if visibleItems.isEmpty {
            AppEmptyState(
                systemImage: "waveform",
                title: Text("No recordings or takes found", bundle: .module),
                message: Text("Reopen recordings and takes, or start with an audio file.", bundle: .module)
            ) {
                if controller.items.isEmpty {
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 8) { importButton; recordButton }
                        VStack(spacing: 8) { importButton; recordButton }
                    }
                }
            }
            .padding(.vertical, 20)
        } else if scrolls {
            ScrollView {
                AudioLibraryList(controller: controller, items: visibleItems)
            }.frame(minHeight: 180)
        } else {
            AudioLibraryList(controller: controller, items: visibleItems)
        }
    }

    @ViewBuilder private var detail: some View {
        if let item = controller.selectedItem {
            ScrollView {
                AudioItemDetailView(controller: controller, item: item)
                    .padding(24).frame(maxWidth: 900 * scale, alignment: .leading).frame(maxWidth: .infinity)
            }
        } else {
            AppEmptyState(
                systemImage: "waveform",
                title: Text("Choose a recording or take", bundle: .module),
                message: Text("Audio and edits are saved in your encrypted profile.", bundle: .module)
            )
            .padding(24)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }
}

@MainActor
struct AudioItemDetailView: View {
    @ObservedObject var controller: AudioWorkspaceController
    let item: AudioLibraryItem
    var showsComparisonMenu = true
    /// Meeting takes put the user's notes beside the transcript and summary.
    var meetingLayout = false

    enum DetailViewTab: String, CaseIterable, Identifiable {
        case transcript = "Transcript"
        case notes = "Notes & Summary"
        /// Meeting takes only: questions answered from the take.
        case ask = "Ask"
        var id: String { rawValue }
    }

    @State private var selectedTab: DetailViewTab = .transcript
    @State private var deletingItem: AudioLibraryItem?

    private var comparisonItems: [AudioLibraryItem] {
        controller.items.filter { $0.id != item.id && !$0.clips.isEmpty }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            detailHeader
            if !item.clips.isEmpty {
                AudioTransportView(controller: controller, item: item)
            }
            if meetingLayout {
                AudioMeetingColumns {
                    AudioMeetingNotesEditor(controller: controller, item: item)
                } panel: {
                    meetingPanel
                }
            }
            takeDetails
        }
        .modifier(AudioDeleteConfirmation(controller: controller, item: $deletingItem))
    }

    private var takeDetails: some View {
        VStack(alignment: .leading, spacing: 14) {
            if let failure = item.failure {
                Label { Text(failure).textSelection(.enabled) } icon: { Image(systemName: "exclamationmark.triangle") }
                    .foregroundStyle(.appSecondary)
            }
            if !item.markers.isEmpty { markers }
            if item.clips.count > 1 { clips }
            if !meetingLayout, !item.transcripts.isEmpty { detailContentSwitcher }
            DisclosureGroup {
                VStack(alignment: .leading, spacing: 8) {
                    AudioTagEditor(controller: controller, item: item)
                    if let modelID = item.recipe.modelID { Text(modelID).textSelection(.enabled) }
                    if !item.recipe.text.isEmpty { Text(item.recipe.text).textSelection(.enabled) }
                    if !item.recipe.caption.isEmpty { Text(item.recipe.caption).textSelection(.enabled) }
                    if !item.recipe.lyrics.isEmpty { Text(item.recipe.lyrics).textSelection(.enabled) }
                    HStack { Text("Seed", bundle: .module); Text(verbatim: String(item.displaySeed)) }
                    if let ace = item.recipe.ace {
                        aceSettings(ace, planned: item.recipe.plansWithLM(family: MusicModelDescriptor.aceStepFamily),
                                    musicalOnly: item.modelFamily == MusicModelDescriptor.flashFamily)
                    }
                    if item.modelFamily == MusicModelDescriptor.flashFamily { ACEMusicAttribution() }
                    if let parent = controller.items.first(where: { $0.id == item.sourceID }) {
                        Button { controller.select(parent) } label: {
                            Label { Text(parent.title) } icon: { Image(systemName: "arrow.turn.up.left") }
                        }
                    }
                }.themedFont(.small).padding(.top, 8)
            } label: { Text("Saved settings and source", bundle: .module) }
        }
    }

    /// ACE-Step's musical settings as the take asked for them. Unset values
    /// were left to the model and are not shown. `musicalOnly` drops what the
    /// recipe carries for ACE-Step and a Flash take never used.
    @ViewBuilder private func aceSettings(_ ace: AudioAceStepSettings, planned: Bool, musicalOnly: Bool) -> some View {
        if let bpm = ace.bpm { HStack { Text("BPM", bundle: .module); Text(verbatim: String(bpm)) } }
        if let key = ace.keyScale { HStack { Text("Key", bundle: .module); AudioAceStepSettings.keyName(key) } }
        if let meter = ace.timeSignature {
            HStack { Text("Time signature", bundle: .module); Text(verbatim: AudioAceStepSettings.meterName(meter)) }
        }
        if let language = ace.vocalLanguage {
            HStack { Text("Vocal language", bundle: .module); Text(verbatim: language) }
        }
        if !musicalOnly { aceStepOnlySettings(ace, planned: planned) }
    }

    @ViewBuilder private func aceStepOnlySettings(_ ace: AudioAceStepSettings, planned: Bool) -> some View {
        if let dit = ace.dit {
            HStack { Text("Model variant", bundle: .module); Text(verbatim: AceStepVariantSettings.name(dit)) }
        }
        if ace.isGuided {
            HStack { Text("Steps", bundle: .module); Text(verbatim: String(ace.effectiveSteps)) }
            HStack {
                Text("Guidance", bundle: .module)
                Text(ace.guidance ?? AudioAceStepSettings.defaultGuidance, format: .number)
            }
            if ace.guidanceStart != nil || ace.guidanceEnd != nil {
                HStack {
                    Text("Guidance start", bundle: .module); Text(ace.guidanceStart ?? 0, format: .number)
                    Text("Guidance end", bundle: .module); Text(ace.guidanceEnd ?? 1, format: .number)
                }
            }
        }
        if planned { Text("Planned with LM", bundle: .module) }
        if let lora = ace.lora {
            HStack {
                Text("LoRA", bundle: .module)
                Text(verbatim: (lora as NSString).lastPathComponent)
                Text(ace.effectiveLoRAStrength, format: .percent.precision(.fractionLength(0)))
            }
            .help(Text(verbatim: lora))
        }
        if let shift = ace.shift { HStack { Text("Timestep shift", bundle: .module); Text(verbatim: String(shift)) } }
        if let variation = ace.variation {
            HStack {
                Text("Variation strength", bundle: .module)
                Text(variation.strength, format: .number.precision(.fractionLength(2)))
            }
            HStack { Text("Variation seed", bundle: .module); Text(verbatim: String(variation.seed)) }
        }
    }

    private var detailHeader: some View {
        AppAdaptiveHeader {
            VStack(alignment: .leading, spacing: 4) {
                Text(item.title).themedFont(.title2, weight: .semibold).textSelection(.enabled)
                    .accessibilityAddTraits(.isHeader)
                    .fixedSize(horizontal: false, vertical: true)
                Text(item.createdAt, format: .dateTime.month(.wide).day().year().hour().minute())
                    .themedFont(.small).foregroundStyle(.appSecondary)
            }
        } actions: {
            if item.hasPlayableAudio || item.preferredTranscript != nil {
                AudioExportMenu(controller: controller, item: item)
            }
            takeActions
        }
    }

    private var detailContentSwitcher: some View {
        VStack(alignment: .leading, spacing: 14) {
            AudioDetailModeSwitcher(selection: $selectedTab, hasSummary: item.summary != nil)

            if selectedTab == .notes {
                AudioMeetingNotesView(controller: controller, item: item)
            } else {
                AudioTranscriptEditorView(controller: controller, item: item)
            }
        }
    }

    @ViewBuilder private var meetingPanel: some View {
        if item.transcripts.isEmpty {
            Label { Text("The transcript appears here once the recording is processed.", bundle: .module) }
                icon: { Image(systemName: "text.alignleft").accessibilityHidden(true) }
                .themedFont(.small).foregroundStyle(.appSecondary)
                .fixedSize(horizontal: false, vertical: true)
        } else {
            VStack(alignment: .leading, spacing: 14) {
                AudioDetailModeSwitcher(selection: $selectedTab, hasSummary: item.summary != nil, meeting: true)
                switch selectedTab {
                case .transcript: AudioTranscriptEditorView(controller: controller, item: item)
                case .notes: AudioMeetingNotesView(controller: controller, item: item)
                case .ask: AudioMeetingAskView(controller: controller, item: item)
                }
            }
        }
    }

    private var takeActions: some View {
        AppMenu {
            if item.hasPlayableAudio && item.kind == .voiceover {
                Button { controller.reuseVoice(item) } label: { Text("Use as reference voice", bundle: .module) }
                    .disabled(controller.isBusy || controller.hasRecordingActivity)
            }
            if item.kind == .music {
                Button { controller.useSettings(of: item) } label: { Text("Use these settings", bundle: .module) }
                    .disabled(controller.isBusy || controller.hasRecordingActivity)
                if controller.canRestyle(item) {
                    Button { controller.restyleTake(item) } label: { Text("Restyle this take", bundle: .module) }
                        .disabled(controller.isBusy || controller.hasRecordingActivity)
                }
                MusicRepaintActions(controller: controller, item: item)
                    .disabled(controller.isBusy || controller.hasRecordingActivity)
                MusicVariationMenu(controller: controller, item: item)
            }
            Button { controller.duplicateSelected() } label: { Text("Duplicate with changes", bundle: .module) }
                .disabled(controller.isBusy || controller.hasRecordingActivity)
            Button { controller.runAgain(item) } label: { Text("Run again", bundle: .module) }
                .disabled(controller.isBusy || controller.hasRecordingActivity || item.recipe.modelID == nil)
            if showsComparisonMenu { compareMenu }
            Divider()
            Button(role: .destructive) { deletingItem = item } label: { Text("Delete", bundle: .module) }
                .disabled(!controller.canDelete(item))
        } label: {
            Label { Text("More", bundle: .module) } icon: { Image(systemName: "ellipsis.circle") }
        }
        .appMenuAction(size: .small, quiet: true)
        .accessibilityLabel(Text("Audio actions", bundle: .module))
        .help(Text("Audio actions", bundle: .module))
    }

    private var compareMenu: some View {
        AppMenu {
            ForEach(comparisonItems) { candidate in
                Button { controller.compare(with: candidate) } label: { Text(candidate.title) }
            }
        } label: { Text("Compare at this position", bundle: .module) }
        .disabled(item.clips.isEmpty || comparisonItems.isEmpty || controller.hasRecordingActivity)
        .help(Text("Switch takes while keeping the playback position.", bundle: .module))
    }

    private var markers: some View {
        DisclosureGroup {
            ForEach(item.markers) { marker in
                Button { controller.seek(to: marker.time, item: item) } label: {
                    HStack {
                        Image(systemName: "bookmark")
                        Text(audioTime(marker.time)).monospacedDigit()
                        Text(marker.title)
                    }
                }.padding(.vertical, 4)
                    .disabled(controller.hasRecordingActivity)
            }
        } label: { Text("Markers", bundle: .module) }
        .accessibilityRotor(Text("Markers", bundle: .module)) {
            ForEach(item.markers) { marker in
                AccessibilityRotorEntry(marker.title + ", " + audioTime(marker.time), id: marker.id)
            }
        }
    }

    private var clips: some View {
        DisclosureGroup {
            ForEach(item.clips) { clip in
                HStack {
                    Text(clip.source)
                    Spacer()
                    Text(audioTime(clip.duration)).monospacedDigit().foregroundStyle(.appSecondary)
                    AppMenu {
                        Button { controller.exportClip(clip, preset: .nativeWAV) } label: { Text("WAV (original format)", bundle: .module) }
                        Button { controller.exportClip(clip, preset: .videoWAV) } label: { Text("WAV (48 kHz for video)", bundle: .module) }
                        Button { controller.exportClip(clip, preset: .m4a) } label: { Text("M4A", bundle: .module) }
                    } label: {
                        Label { Text("Export", bundle: .module) } icon: { Image(systemName: "square.and.arrow.up") }
                    }
                    .appMenuAction(size: .small)
                    .disabled(controller.hasRecordingActivity)
                }.padding(.vertical, 4)
            }
        } label: { Text("Tracks and sections", bundle: .module) }
    }
}

/// Switches an item's detail between its transcript and its meeting notes.
/// An `AppPillPicker`, which never shrinks: the labeled segmented picker this
/// replaces was squeezed to 280 pt and wrapped "Detail View" one or two
/// letters per line.
@MainActor
struct AudioDetailModeSwitcher: View {
    @Binding var selection: AudioItemDetailView.DetailViewTab
    let hasSummary: Bool
    /// A meeting shows the user's notes beside this switcher, so its second
    /// pill is only the generated summary.
    var meeting = false

    var body: some View {
        var items = [
            AppPillItem(value: AudioItemDetailView.DetailViewTab.transcript, label: Text("Transcript", bundle: .module)),
            AppPillItem(
                value: .notes,
                label: meeting ? Text("Summary", bundle: .module) : Text("Notes & Summary", bundle: .module),
                systemImage: hasSummary ? "checkmark.circle.fill" : nil),
        ]
        if meeting { items.append(AppPillItem(value: .ask, label: Text("Ask", bundle: .module), systemImage: "bubble.left.and.text.bubble.right")) }
        return AppPillPicker(
            selection: $selection,
            items: items,
            label: Text("Detail View", bundle: .module)
        )
    }
}
