import AppKit
import SwiftUI
import TurboSpark
import UniformTypeIdentifiers

/// Image Generation's SVG mode, laid out like Humanize: the image on the
/// leading side, the SVG on the trailing side, the run button between them,
/// and a gallery of earlier conversions below.
@MainActor
struct VectorizeView: View {
    @ObservedObject var model: AppModel
    @ObservedObject var controller: VectorizeController
    @Environment(\.appTheme) private var theme
    @State private var showCode = false
    @State private var copied = false
    @State private var dropTargeted = false
    @State private var confirmingDeleteModel = false
    @State private var pendingDelete: VectorizeItem?

    var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            VStack(spacing: 12) {
                workspace
                feedback
                if !controller.items.isEmpty { gallery }
            }
            .padding(20)
        }
        .background(.appPage)
        .font(theme.ui(.base))
        .onChange(of: controller.output) { copied = false }
        .confirmationDialog(Text("Delete Model", bundle: .module), isPresented: $confirmingDeleteModel) {
            Button(role: .destructive) { deleteModels() } label: { Text("Delete Model", bundle: .module) }
        } message: {
            Text("This will remove the downloaded model files from disk.", bundle: .module)
        }
        .confirmationDialog(
            Text("Delete Conversion", bundle: .module),
            isPresented: Binding(get: { pendingDelete != nil }, set: { if !$0 { pendingDelete = nil } })
        ) {
            Button(role: .destructive) {
                if let item = pendingDelete { controller.delete(item) }
                pendingDelete = nil
            } label: { Text("Delete", bundle: .module) }
        } message: {
            Text("This removes the image and its SVG from the gallery.", bundle: .module)
        }
    }

    // MARK: - Header

    private var header: some View {
        AppAdaptiveHeader {
            HStack(spacing: 12) {
                Image(systemName: "square.on.circle")
                    .symbolRenderingMode(.monochrome)
                    .themedFont(.title2).foregroundStyle(.appAccent)
                    .accessibilityHidden(true)
                Text("SVG", bundle: .module)
                    .themedFont(.title2, weight: .semibold)
                    .accessibilityAddTraits(.isHeader)
            }
        } actions: {
            VectorizeModelBar(model: model, controller: controller) { confirmingDeleteModel = true }
            presetPicker
        } compactActions: {
            VectorizeModelBar(model: model, controller: controller) { confirmingDeleteModel = true }
            presetPicker
        }
        .padding(.horizontal, 24).padding(.vertical, 12)
    }

    private var presetPicker: some View {
        Picker(selection: $controller.preset) {
            ForEach(VectorizePreset.allCases, id: \.self) { preset in
                Label { preset.titleText } icon: { Image(systemName: preset.symbol) }.tag(preset)
            }
        } label: {
            Text("Mode", bundle: .module)
        }
        .pickerStyle(.segmented)
        .labelsHidden()
        .fixedSize()
        .disabled(controller.isBusy)
        .help(Text("Diagram draws exactly; Photo samples more freely so gradients and textures get more shapes.", bundle: .module))
    }

    // MARK: - Workspace

    private var workspace: some View {
        GeometryReader { geometry in
            let scale = HumanizeMetrics.textScale(theme)
            let wide = geometry.size.width >= (640 * scale).rounded()
            let rail: CGFloat = wide ? (96 * scale).rounded() : (72 * scale).rounded()
            let panel = wide
                ? CGSize(width: max(0, (geometry.size.width - rail) / 2), height: geometry.size.height)
                : CGSize(width: geometry.size.width, height: max(0, (geometry.size.height - rail) / 2))
            let layout = wide ? AnyLayout(HStackLayout(spacing: 0)) : AnyLayout(VStackLayout(spacing: 0))
            layout {
                inputPanel.frame(width: panel.width, height: panel.height).tsEntrance()
                runRail(wide: wide)
                    .frame(width: wide ? rail : geometry.size.width, height: wide ? geometry.size.height : rail)
                    .tsEntrance(delay: 0.02)
                outputPanel.frame(width: panel.width, height: panel.height).tsEntrance(delay: 0.04)
            }
        }
        .frame(minHeight: 400, maxHeight: .infinity)
    }

    private var inputPanel: some View {
        HumanizeCard(focused: dropTargeted) {
            panelTitle(number: "01", title: "Image")
            Spacer(minLength: 8)
        } content: {
            ZStack {
                if let image = controller.inputImage {
                    Image(nsImage: image)
                        .resizable().interpolation(.high).aspectRatio(contentMode: .fit)
                        .padding(16)
                        .accessibilityLabel(Text("Image", bundle: .module))
                } else {
                    VStack(spacing: 10) {
                        HumanizeGlyphTile(systemImage: "photo.badge.plus", size: 30)
                        Text("Drop an image here, paste one, or choose a file.", bundle: .module)
                            .foregroundStyle(.appSecondary)
                            .multilineTextAlignment(.center)
                    }
                    .padding(24)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .contentShape(Rectangle())
            .onDrop(of: [.fileURL, .image], isTargeted: $dropTargeted, perform: handleDrop)
        } footer: {
            AppChip(Text("Choose Image\u{2026}", bundle: .module), systemImage: "folder") { chooseImage() }
                .disabled(controller.isBusy)
            AppChip(Text("Paste", bundle: .module), systemImage: "doc.on.clipboard") { controller.pasteInput() }
                .disabled(controller.isBusy)
            Spacer(minLength: 8)
        }
    }

    private func runRail(wide: Bool) -> some View {
        let busy = controller.isBusy
        let ready = busy || controller.canRun
        return HumanizeRunButton(
            busy: busy, ready: ready, prefill: busy ? controller.prefillProgress : nil,
            arrow: wide ? "arrow.forward" : "arrow.down",
            invite: controller.canRun && controller.output.isEmpty
        ) {
            if busy { controller.cancel() } else { controller.run() }
        }
        .disabled(!ready)
        .keyboardShortcut(busy ? KeyEquivalent(".") : .return, modifiers: .command)
        .help(busy ? Text("Stop", bundle: .module) : Text("Convert to SVG", bundle: .module))
        .accessibilityLabel(busy ? Text("Stop", bundle: .module) : Text("Convert to SVG", bundle: .module))
        .accessibilityIdentifier("vectorize.run")
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var outputPanel: some View {
        HumanizeCard(focused: controller.isBusy) {
            panelTitle(number: "02", title: "SVG")
            Spacer(minLength: 8)
            if controller.newTokens > 0, !controller.isBusy {
                Text(verbatim: statsLine).font(theme.ui(.small)).monospacedDigit()
                    .foregroundStyle(.appSecondary).lineLimit(1)
            }
        } content: {
            if controller.output.isEmpty {
                if controller.isBusy {
                    HumanizeSkeleton()
                        .padding(.horizontal, 21).padding(.vertical, 22)
                        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                } else {
                    VStack(spacing: 10) {
                        HumanizeGlyphTile(systemImage: "square.on.circle", size: 30)
                        Text("The SVG appears here.", bundle: .module).foregroundStyle(.appSecondary)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            } else if !showCode, !controller.isBusy, let preview = controller.previewImage {
                // White behind the drawing: the model paints on the white the
                // input was flattened onto, and many outputs leave it implied.
                Image(nsImage: preview)
                    .resizable().interpolation(.high).aspectRatio(contentMode: .fit)
                    .background(Color.white)
                    .padding(16)
                    .accessibilityLabel(Text("SVG preview", bundle: .module))
            } else {
                ScrollView {
                    Text(verbatim: controller.output)
                        .font(theme.code(.small))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .topLeading)
                        .padding(.horizontal, 16).padding(.vertical, 14)
                }
                .defaultScrollAnchor(controller.isBusy ? .bottom : .top)
            }
        } footer: {
            AppChip(Text("Code", bundle: .module), systemImage: "chevron.left.forwardslash.chevron.right",
                    isOn: showCode || (controller.previewImage == nil && !controller.output.isEmpty)) {
                showCode.toggle()
            }
            .disabled(controller.previewImage == nil || controller.isBusy)
            Spacer(minLength: 8)
            AppChip(copied ? Text("Copied", bundle: .module) : Text("Copy", bundle: .module),
                    systemImage: copied ? "checkmark" : "doc.on.doc", isOn: copied) {
                NSPasteboard.general.clearContents()
                copied = NSPasteboard.general.setString(controller.svg ?? controller.output, forType: .string)
            }
            .disabled(controller.output.isEmpty || controller.isBusy)
            AppChip(Text("Save SVG\u{2026}", bundle: .module), systemImage: "square.and.arrow.down") { saveSVG() }
                .disabled(controller.svg == nil || controller.isBusy)
        }
    }

    // MARK: - Feedback

    @ViewBuilder private var feedback: some View {
        VStack(alignment: .leading, spacing: 6) {
            if let message = controller.errorMessage {
                Label(message, systemImage: "xmark.octagon").foregroundStyle(.appDanger).textSelection(.enabled)
            }
            if !controller.unsafeReasons.isEmpty {
                Label {
                    Text("The SVG contains content that is not shown, such as scripts or external links. Only the code is available.", bundle: .module)
                } icon: { Image(systemName: "exclamationmark.shield") }
                    .foregroundStyle(AppAttention.color)
                    .help(Text(verbatim: controller.unsafeReasons.joined(separator: "\n")))
            }
            if controller.wasTruncated {
                Label { Text("The SVG stopped at the length limit and may be cut off.", bundle: .module) }
                    icon: { Image(systemName: "scissors") }
                    .foregroundStyle(AppAttention.color)
            }
            if controller.stopReason == .cancelled {
                Text("Stopped. The SVG is incomplete.", bundle: .module).foregroundStyle(.appSecondary)
            }
        }
        .font(theme.ui(.small))
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    // MARK: - Gallery

    private var gallery: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Gallery", bundle: .module).font(theme.ui(.callout, weight: .semibold))
                .accessibilityAddTraits(.isHeader)
            ScrollView(.horizontal) {
                LazyHStack(spacing: 10) {
                    ForEach(controller.items) { item in galleryTile(item) }
                }
                .padding(.vertical, 2)
            }
            // A horizontal ScrollView takes all the height it is offered;
            // one row of tiles is all it holds.
            .frame(height: tileSide + 4)
        }
    }

    private var tileSide: CGFloat { (84 * HumanizeMetrics.textScale(theme)).rounded() }

    private func galleryTile(_ item: VectorizeItem) -> some View {
        let side = tileSide
        let selected = controller.selectedItemID == item.id
        return Button { controller.select(item) } label: {
            ZStack {
                Color.white
                if let thumbnail = controller.thumbnail(for: item) {
                    Image(nsImage: thumbnail).resizable().interpolation(.high)
                        .aspectRatio(contentMode: .fit).padding(6)
                }
            }
            .frame(width: side, height: side)
            .clipShape(RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: AppMetrics.controlRadius, style: .continuous)
                    .strokeBorder(selected ? theme.accent : theme.border, lineWidth: selected ? 2 : 0.5)
            }
        }
        .buttonStyle(.plain)
        .disabled(controller.isBusy)
        .accessibilityLabel(Text(item.createdAt, format: .dateTime))
        .accessibilityAddTraits(selected ? .isSelected : [])
        .contextMenu {
            if let url = controller.fileURL(for: item) {
                Button { NSWorkspace.shared.activateFileViewerSelecting([url]) } label: {
                    Text("Show in Finder", bundle: .module)
                }
            }
            Button(role: .destructive) { pendingDelete = item } label: { Text("Delete", bundle: .module) }
        }
    }

    // MARK: - Actions

    private func handleDrop(_ providers: [NSItemProvider]) -> Bool {
        guard !controller.isBusy, let provider = providers.first else { return false }
        if provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
            _ = provider.loadObject(ofClass: URL.self) { url, _ in
                guard let url else { return }
                Task { @MainActor in controller.setInput(contentsOf: url) }
            }
            return true
        }
        guard provider.canLoadObject(ofClass: NSImage.self) else { return false }
        _ = provider.loadObject(ofClass: NSImage.self) { object, _ in
            guard let image = object as? NSImage else { return }
            Task { @MainActor in controller.setInput(image) }
        }
        return true
    }

    private func chooseImage() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.image]
        panel.allowsMultipleSelection = false
        guard panel.runModal() == .OK, let url = panel.url else { return }
        controller.setInput(contentsOf: url)
    }

    private func saveSVG() {
        guard let svg = controller.svg else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [UTType.svg]
        panel.nameFieldStringValue = "drawing.svg"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do { try Data(svg.utf8).write(to: url, options: .atomic) }
        catch { NSSound.beep() }
    }

    private func deleteModels() {
        for alias in [VectorizeController.modelAlias, VectorizeController.towerAlias] {
            if let row = model.installed.first(where: { $0.alias == alias }) { model.deleteModel(row) }
        }
    }

    // MARK: - Pieces

    private var statsLine: String {
        var pieces = ["\(controller.newTokens) tok"]
        if controller.seconds > 0 { pieces.append(String(format: "%.1fs", controller.seconds)) }
        return pieces.joined(separator: " \u{00B7} ")
    }

    private func panelTitle(number: String, title: LocalizedStringKey) -> some View {
        HStack(spacing: 8) {
            Text(verbatim: number)
                .font(theme.ui(.tiny, weight: .semibold)).monospacedDigit().foregroundStyle(.appAccentText)
                .padding(.horizontal, 6).padding(.vertical, 2)
                .background(theme.accent.opacity(0.14), in: Capsule())
                .accessibilityHidden(true)
            Text(title, bundle: .module).font(theme.ui(.callout, weight: .semibold))
                .accessibilityAddTraits(.isHeader)
        }
        .fixedSize()
    }
}

/// The model capsule for the SVG mode: the trunk's name, its state, and one
/// action (Download both parts, Load, or Eject).
struct VectorizeModelBar: View {
    @ObservedObject var model: AppModel
    @ObservedObject var controller: VectorizeController
    let onDelete: () -> Void

    @Environment(\.appTheme) private var theme
    @ScaledMetric private var barHeight: CGFloat = 34

    private var downloadPending: Bool {
        [VectorizeController.modelAlias, VectorizeController.towerAlias].contains {
            model.isModelDownloadPending(.catalog(alias: $0))
        }
    }

    private var state: ModelLoaderControl.LoaderState {
        if downloadPending { return .installing }
        if controller.phase == .loadingModel { return .opening }
        if !controller.isInstalled {
            return controller.notConnectedStatement() == nil ? .noneInstalled : .notConnected
        }
        return controller.engineLoaded ? .ready : .notLoaded
    }

    var body: some View {
        HStack(spacing: 0) {
            chooser
            if state != .notConnected {
                Rectangle().fill(.appBorder).frame(width: 0.5, height: barHeight * 0.55)
                action
            }
        }
        .frame(height: barHeight)
        .background(.appSurface, in: Capsule())
        .overlay {
            Capsule().stroke(
                controller.engineLoaded
                    ? (theme.isHighContrast ? theme.accent : theme.accent.opacity(0.32)) : theme.border,
                lineWidth: 0.5)
        }
        .tsAnimation(TSMotion.select, value: controller.engineLoaded)
        .fixedSize()
    }

    private var chooser: some View {
        Menu {
            if controller.isInstalled {
                Button(role: .destructive, action: onDelete) {
                    Label { Text("Delete Model", bundle: .module) } icon: { Image(systemName: "trash") }
                }
                .disabled(controller.isBusy)
                Divider()
            }
            Button { model.activeSection = .modelManager } label: {
                Label { Text("Manage installed models\u{2026}", bundle: .module) } icon: { Image(systemName: "internaldrive") }
            }
        } label: {
            HStack(spacing: 8) {
                ModelStatusDot(state: state, accent: theme.accent)
                VStack(alignment: .leading, spacing: 1) {
                    Text(verbatim: VectorizeController.modelAlias)
                        .font(theme.ui(.small, weight: .semibold)).foregroundStyle(.appText)
                    secondaryText.font(theme.ui(.micro)).foregroundStyle(.appSecondary)
                }
                .lineLimit(1)
                if state == .opening {
                    ModelLoadProgressBar(fraction: nil, tint: theme.accent)
                        .frame(width: (42 * AppMetrics.textScale(theme)).rounded())
                } else {
                    Image(systemName: "chevron.up.chevron.down")
                        .font(theme.ui(.micro, weight: .bold)).foregroundStyle(.appSecondary)
                        .accessibilityHidden(true)
                }
            }
            .padding(.leading, 10).padding(.trailing, 9)
            .frame(maxHeight: .infinity)
            .contentShape(Rectangle())
        }
        // `.button`, not `.borderlessButton` (see ModelLoaderControl).
        .menuStyle(.button)
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .fixedSize()
        .accessibilityElement(children: .combine)
    }

    @ViewBuilder private var secondaryText: some View {
        switch state {
        case .installing: Text("Installing", bundle: .module)
        case .opening: Text("Loading", bundle: .module)
        case .ready: Text("Ready", bundle: .module)
        case .notLoaded: Text("Not loaded", bundle: .module)
        case .notConnected: Text(verbatim: controller.notConnectedStatement() ?? "")
        case .noneInstalled, .noneSelected: Text("Not downloaded", bundle: .module)
        }
    }

    @ViewBuilder private var action: some View {
        if controller.engineLoaded {
            HumanizeBarButton(title: "Eject", systemImage: "eject.fill", tint: nil) { controller.unload() }
                .disabled(controller.isBusy)
        } else if controller.isInstalled {
            HumanizeBarButton(title: "Load", systemImage: "play.fill", tint: theme.accent) { controller.load() }
                .disabled(controller.isBusy)
        } else if downloadPending {
            HumanizeBarButton(title: "Downloads", systemImage: "arrow.down.circle", tint: nil) {
                model.isDownloadManagerExpanded = true
            }
        } else {
            HumanizeBarButton(title: "Download", systemImage: "arrow.down.circle.fill", tint: theme.accent) {
                controller.download()
            }
            .disabled(!controller.missingAliases.allSatisfy { model.canQueueModelDownload(.catalog(alias: $0)) })
        }
    }
}
