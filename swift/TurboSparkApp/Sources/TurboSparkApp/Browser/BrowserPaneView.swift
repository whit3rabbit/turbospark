import AppKit
import Combine
import SwiftUI
import WebKit

@MainActor
final class BrowserPaneModel: ObservableObject {
    @Published private(set) var tabs: [BrowserTab] = []
    @Published private(set) var selectedTabID: BrowserTabID?
    @Published private(set) var selectedTabState: BrowserEngineTabState?
    @Published private(set) var canGoBack = false
    @Published private(set) var canGoForward = false
    @Published private(set) var isAddressInvalid = false
    @Published private(set) var addressText = ""

    let engine: WebKitBrowserEngine
    let recording: BrowserRecordingController

    private let externalBrowserOpener: (URL) -> Void
    private var isEditingAddress = false

    init(
        engine: WebKitBrowserEngine,
        recording: BrowserRecordingController? = nil,
        externalBrowserOpener: @escaping (URL) -> Void = { _ = NSWorkspace.shared.open($0) }
    ) {
        self.engine = engine
        self.recording = recording ?? .shared
        self.externalBrowserOpener = externalBrowserOpener
        self.tabs = engine.tabStore.tabs
        self.selectedTabID = engine.tabStore.activeTabID
        refresh()
    }

    func refresh() {
        let store = engine.tabStore
        tabs = store.tabs
        if let selectedTabID, !tabs.contains(where: { $0.id == selectedTabID }) {
            self.selectedTabID = store.activeTabID ?? tabs.first?.id
        } else if selectedTabID == nil {
            selectedTabID = store.activeTabID ?? tabs.first?.id
        }

        guard let tabID = selectedTabID else {
            selectedTabState = nil
            canGoBack = false
            canGoForward = false
            if !isEditingAddress {
                addressText = ""
            }
            return
        }

        selectedTabState = engine.tabStates[tabID]
        if let webView = engine.webView(for: tabID) {
            canGoBack = webView.canGoBack
            canGoForward = webView.canGoForward
        } else {
            canGoBack = false
            canGoForward = false
        }
        if !isEditingAddress {
            addressText = selectedTabState?.address ?? store.tab(id: tabID)?.address ?? ""
        }
    }

    func isAgentControlled(tabID: BrowserTabID) -> Bool {
        engine.tabStore.agentControlledTabID == tabID
    }

    @discardableResult
    func createTab() -> BrowserTabID {
        let tabID = engine.createTab(owner: .user)
        selectedTabID = tabID
        isEditingAddress = false
        isAddressInvalid = false
        refresh()
        return tabID
    }

    func selectTab(_ tabID: BrowserTabID) {
        guard tabs.contains(where: { $0.id == tabID }) else { return }
        do {
            try engine.tabStore.selectTab(tabID)
        } catch {
            return
        }
        selectedTabID = tabID
        isEditingAddress = false
        isAddressInvalid = false
        refresh()
    }

    func closeSelectedTab() {
        guard let selectedTabID else { return }
        closeTab(selectedTabID)
    }

    func closeTab(_ tabID: BrowserTabID) {
        guard tabs.contains(where: { $0.id == tabID }) else { return }
        // Finalize first so the file closes on the last frame the tab drew.
        if recording.recordingTabID == tabID {
            Task { await recording.tabClosed(tabID) }
        }
        let closesSelection = selectedTabID == tabID
        do {
            try engine.closeTab(tabID)
        } catch {
            refresh()
            return
        }
        if closesSelection {
            selectedTabID = engine.tabStore.activeTabID ?? engine.tabStore.tabs.first?.id
            isEditingAddress = false
            isAddressInvalid = false
        }
        refresh()
    }

    func updateAddressDraft(_ value: String) {
        addressText = value
        isEditingAddress = true
        isAddressInvalid = false
    }

    @discardableResult
    func submitAddress() -> Bool {
        guard let selectedTabID,
              let destination = addressDestination(from: addressText) else {
            isAddressInvalid = true
            return false
        }

        do {
            try engine.navigateAsUser(to: destination.url, in: selectedTabID)
        } catch {
            isAddressInvalid = true
            return false
        }
        isAddressInvalid = false
        isEditingAddress = false
        refresh()
        return true
    }

    func goBack() {
        performDirectUserAction { _ = $0.goBack() }
    }

    func goForward() {
        performDirectUserAction { _ = $0.goForward() }
    }

    func reload() {
        if case .crashed? = selectedTabState?.loadState {
            // WebKit's reload would bypass the stored crash state.
            _ = retryOrRecover()
            return
        }
        performDirectUserAction { _ = $0.reload() }
    }

    func stopLoading() {
        guard let selectedTabID else { return }
        engine.prepareForDirectUserInput(in: selectedTabID)
        engine.stopLoading(in: selectedTabID)
        refresh()
    }

    /// Whether the record button may start a recording of the selected tab.
    /// Only a tab showing page content: a crashed or failed tab has nothing to
    /// record, and a start while another recording runs is refused by the
    /// controller anyway.
    var canStartRecording: Bool {
        guard selectedTabID != nil, recording.phase == .idle else { return false }
        if case .content = BrowserTabView.presentation(for: selectedTabState) { return true }
        return false
    }

    /// Starts recording the selected tab. The user's click is the only way
    /// in: there is no agent start path and no setting that records by default.
    @discardableResult
    func startRecording() -> Bool {
        guard canStartRecording, let tabID = selectedTabID else { return false }
        let engine = engine
        do {
            try recording.start(tabID: tabID) { id in
                // `captureScreenshot` is the policy-respecting capture: it
                // refuses a page whose iframes were not authorized.
                let image = try await engine.captureScreenshot(for: id)
                var rect = CGRect(origin: .zero, size: image.size)
                guard let cgImage = image.cgImage(forProposedRect: &rect, context: nil, hints: nil) else {
                    throw WebKitBrowserEngineError.screenshotUnavailable
                }
                return cgImage
            }
            return true
        } catch {
            return false
        }
    }

    func stopRecording() {
        Task { await recording.stop() }
    }

    func prepareForViewportInput() {
        guard let selectedTabID,
              engine.tabStore.tab(id: selectedTabID)?.owner == .agent else { return }
        engine.prepareForDirectUserInput(in: selectedTabID)
        refresh()
    }

    @discardableResult
    func retryOrRecover() -> Bool {
        guard let selectedTabID else { return false }
        if case .crashed? = selectedTabState?.loadState {
            do {
                // The user's click is direct input: take the tab over first so
                // the reload is not judged as an agent navigation.
                engine.prepareForDirectUserInput(in: selectedTabID)
                try engine.recoverCrashedTab(selectedTabID)
                refresh()
                return true
            } catch {
                return false
            }
        }
        guard let address = selectedTabState?.address ?? engine.tabStore.tab(id: selectedTabID)?.address,
              let destination = addressDestination(from: address) else {
            return false
        }
        do {
            try engine.navigateAsUser(to: destination.url, in: selectedTabID)
            refresh()
            return true
        } catch {
            return false
        }
    }

    @discardableResult
    func openInSystemBrowser() -> Bool {
        guard let selectedTabID,
              let address = selectedTabState?.address ?? engine.tabStore.tab(id: selectedTabID)?.address,
              let destination = addressDestination(from: address) else {
            return false
        }
        engine.prepareForDirectUserInput(in: selectedTabID)
        externalBrowserOpener(destination.url)
        refresh()
        return true
    }

    private func performDirectUserAction(_ action: (WKWebView) -> Void) {
        guard let selectedTabID, let webView = engine.webView(for: selectedTabID) else { return }
        engine.prepareForDirectUserInput(in: selectedTabID)
        action(webView)
        refresh()
    }

    private func addressDestination(from address: String) -> BrowserNavigationDestination? {
        let trimmed = address.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = URL(string: trimmed) else { return nil }
        return BrowserNavigationDestination(url: url)
    }
}

enum BrowserTabPresentation: Equatable {
    case content
    case loading(progress: Double)
    case failed(message: String)
    case crashed(message: String)
}

@MainActor
struct BrowserTabView: View {
    let engine: WebKitBrowserEngine
    @ObservedObject var viewportController: BrowserViewportController
    @ObservedObject var elementPicker: ElementPickerController
    let tabID: BrowserTabID
    let state: BrowserEngineTabState?
    let isAgentControlled: Bool
    let onRetry: () -> Void
    let onRecover: () -> Void
    @Environment(\.appTheme) private var theme

    var body: some View {
        ZStack(alignment: .topTrailing) {
            if let webView = engine.webView(for: tabID) {
                BrowserViewportWebView(controller: viewportController, webView: webView)
            } else {
                Color.clear
            }

            if elementPicker.isPicking, case .content = Self.presentation(for: state) {
                elementPickerHitLayer
                    .zIndex(2)
            }

            switch Self.presentation(for: state) {
            case .content:
                EmptyView()
            case .loading(let progress):
                AppProgressBar(value: progress, label: Text("Loading", bundle: .module), size: .compact)
                    .frame(maxWidth: 180)
                    .padding(12)
                    .appGlassSurface(.capsule)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                    .padding(12)
            case .failed(let message):
                failureCard(message: message, crashed: false)
            case .crashed(let message):
                failureCard(message: message, crashed: true)
            }

            if isAgentControlled {
                Label {
                    Text("Agent controlled", bundle: .module)
                } icon: {
                    Image(systemName: "hand.raised.fill")
                }
                .themedFont(.small)
                .padding(8)
                .appGlassSurface(.capsule)
                .padding(12)
            }
        }
    }

    private var elementPickerHitLayer: some View {
        GeometryReader { geometry in
            let scale = viewportController.isFixed ? CGFloat(viewportController.preference.zoom) : 1
            ZStack(alignment: .topLeading) {
                Color.clear
                    .frame(width: geometry.size.width, height: geometry.size.height)
                    .contentShape(Rectangle())
                    .onContinuousHover { phase in
                        switch phase {
                        case .active(let location):
                            elementPicker.updateCandidate(at: BrowserViewportController.cssPoint(
                                viewPoint: location,
                                scrollOffset: viewportController.scrollOffset,
                                scale: scale))
                        case .ended:
                            elementPicker.clearHoverCandidate()
                        }
                    }
                    .onTapGesture {
                        _ = elementPicker.selectCandidate()
                    }

                if let candidate = elementPicker.selectedCandidate ?? elementPicker.candidate {
                    let bounds = candidate.bounds
                    RoundedRectangle(cornerRadius: AppMetrics.controlRadius)
                        .fill(theme.accentTint)
                        .overlay {
                            RoundedRectangle(cornerRadius: AppMetrics.controlRadius)
                                .stroke(theme.accent, lineWidth: 2)
                        }
                        .frame(
                            width: max(1, bounds.width * scale),
                            height: max(1, bounds.height * scale)
                        )
                        .position(
                            x: (bounds.x + bounds.width / 2) * scale - viewportController.scrollOffset.x,
                            y: (bounds.y + bounds.height / 2) * scale - viewportController.scrollOffset.y
                        )
                        .allowsHitTesting(false)
                }
            }
            .frame(width: geometry.size.width, height: geometry.size.height)
        }
    }

    static func presentation(for state: BrowserEngineTabState?) -> BrowserTabPresentation {
        guard let state else { return .content }
        switch state.loadState {
        case .loading:
            let progress = state.progress.isFinite ? min(max(state.progress, 0), 1) : 0
            return .loading(progress: progress)
        case .failed(let reason):
            return .failed(message: state.loadError ?? reason)
        case .crashed:
            return .crashed(message: state.loadError ?? "")
        case .idle, .loaded, .restored:
            return .content
        }
    }

    @ViewBuilder
    private func failureCard(message: String, crashed: Bool) -> some View {
        VStack(spacing: 12) {
            if !message.isEmpty {
                Text(message)
                    .multilineTextAlignment(.center)
                    .textSelection(.enabled)
            }
            Button {
                if crashed {
                    onRecover()
                } else {
                    onRetry()
                }
            } label: {
                Label {
                    Text("Retry", bundle: .module)
                } icon: {
                    Image(systemName: "arrow.clockwise")
                }
            }
            .appAction(.primary)
        }
        .padding(20)
        .frame(maxWidth: 360)
        .appGlassSurface(.rect(cornerRadius: AppMetrics.cardRadius))
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

@MainActor
public struct BrowserPaneView: View {
    @ObservedObject private var engine: WebKitBrowserEngine
    @StateObject private var model: BrowserPaneModel
    @StateObject private var viewportController: BrowserViewportController
    @StateObject private var elementPicker: ElementPickerController
    @ObservedObject private var recording = BrowserRecordingController.shared
    @State private var isViewportPopoverPresented = false
    @Environment(\.appTheme) private var theme

    public init(engine: WebKitBrowserEngine) {
        self.engine = engine
        self._model = StateObject(wrappedValue: BrowserPaneModel(engine: engine))
        self._viewportController = StateObject(
            wrappedValue: BrowserViewportController(
                initialPreference: MacAppSettingsFileStore.load().browser.defaultViewport
            )
        )
        self._elementPicker = StateObject(wrappedValue: ElementPickerController(engine: engine))
    }

    public init(engine: WebKitBrowserEngine, appModel: AppModel) {
        self.engine = engine
        self._model = StateObject(wrappedValue: BrowserPaneModel(engine: engine))
        self._viewportController = StateObject(
            wrappedValue: Self.makeViewportController(appModel: appModel)
        )
        self._elementPicker = StateObject(
            wrappedValue: ElementPickerController(engine: engine, appModel: appModel)
        )
    }

    /// A pane session starts from Settings > Browser > Default viewport, read
    /// from AppModel's live settings so an unsaved Settings edit still applies.
    static func makeViewportController(appModel: AppModel) -> BrowserViewportController {
        BrowserViewportController(initialPreference: appModel.browserSettings.defaultViewport)
    }

    public var body: some View {
        VStack(spacing: 0) {
            tabStrip
            browserToolbar
            if elementPicker.isPicking {
                elementPickerBar
            }
            if recording.isRecording {
                recordingBar
            } else if let notice = recording.notice {
                recordingNoticeBar(notice)
            }
            if model.isAddressInvalid {
                Text("Enter a valid HTTP or HTTPS address.", bundle: .module)
                    .themedFont(.small)
                    .foregroundStyle(AppAttention.color)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 12)
                    .padding(.bottom, 8)
            }
            if let tabID = model.selectedTabID {
                BrowserTabView(
                    engine: engine,
                    viewportController: viewportController,
                    elementPicker: elementPicker,
                    tabID: tabID,
                    state: model.selectedTabState,
                    isAgentControlled: model.isAgentControlled(tabID: tabID),
                    onRetry: { _ = model.retryOrRecover() },
                    onRecover: { _ = model.retryOrRecover() }
                )
                .id(tabID)
            } else {
                AppEmptyState(
                    systemImage: "globe",
                    title: Text("New Tab", bundle: .module)
                ) {
                    Button {
                        _ = model.createTab()
                    } label: {
                        Label {
                            Text("New Tab", bundle: .module)
                        } icon: {
                            Image(systemName: "plus")
                        }
                    }
                    .appAction(.primary)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .onAppear { model.refresh() }
        // @Published emits in willSet, so a synchronous refresh would read the
        // PRE-change tabStates. Hop to the next main-queue turn to see the new value.
        .onReceive(engine.$tabStates.receive(on: DispatchQueue.main)) { _ in model.refresh() }
        .onChange(of: model.selectedTabID) { _, _ in elementPicker.cancel() }
        // Show the page that raised a dialog before presenting it, so a
        // background tab cannot draw a prompt over the page being viewed.
        .onChange(of: engine.pendingDialogs.first?.tabID, initial: true) { _, tabID in
            if let tabID { model.selectTab(tabID) }
        }
        .overlay {
            if let request = engine.pendingDialogs.first {
                BrowserDialogApprovalView(request: request) { requestID, decision in
                    engine.resolvePendingDialog(requestID, decision: decision)
                }
                // Fresh view state per dialog: otherwise text typed into one
                // prompt carries over to the next queued dialog's origin.
                .id(request.id)
                .zIndex(4)
            } else if let prompt = engine.pendingSitePermissions.first {
                SitePermissionBubbleView(prompt: prompt) { answer in
                    engine.sitePermissions.answer(promptID: prompt.id, answer)
                }
                // Fresh state per question, same as dialogs above.
                .id(prompt.id)
                .zIndex(4)
            }
        }
        // A bubble belongs to the tab being viewed. Switching away denies it.
        .onChange(of: model.selectedTabID) { _, tabID in
            engine.sitePermissions.cancelPromptsOutside(activeTabID: tabID)
        }
    }

    private var tabStrip: some View {
        HStack(spacing: 8) {
            ScrollView(.horizontal) {
                HStack(spacing: 6) {
                    ForEach(model.tabs) { tab in
                        tabButton(tab)
                    }
                }
                .padding(.horizontal, 8)
            }
            .scrollIndicators(.hidden)

            Button {
                _ = model.createTab()
            } label: {
                Image(systemName: "plus")
            }
            .buttonStyle(.borderless)
            .help(Text("New Tab", bundle: .module))
            .accessibilityLabel(Text("New Tab", bundle: .module))
        }
        .padding(.vertical, 6)
        .background(.bar)
    }

    private func tabButton(_ tab: BrowserTab) -> some View {
        HStack(spacing: 4) {
            Button {
                elementPicker.cancel()
                model.selectTab(tab.id)
            } label: {
                HStack(spacing: 6) {
                    if recording.recordingTabID == tab.id {
                        Image(systemName: "record.circle.fill")
                            .foregroundStyle(.appDanger)
                            .help(Text("Recording", bundle: .module))
                            .accessibilityLabel(Text("Recording", bundle: .module))
                    }
                    if model.isAgentControlled(tabID: tab.id) {
                        Image(systemName: "hand.raised.fill")
                            .help(Text("Agent controlled", bundle: .module))
                            .accessibilityLabel(Text("Agent controlled", bundle: .module))
                    }
                    if let title = tab.title, !title.isEmpty {
                        Text(title)
                            .lineLimit(1)
                    } else {
                        Text("New Tab", bundle: .module)
                            .lineLimit(1)
                    }
                }
                .frame(maxWidth: 180, alignment: .leading)
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .background(
                    AnyShapeStyle(model.selectedTabID == tab.id ? theme.accentTint : Color.clear),
                    in: RoundedRectangle(cornerRadius: AppMetrics.controlRadius)
                )
            }
            .buttonStyle(.plain)

            Button {
                model.closeTab(tab.id)
            } label: {
                Image(systemName: "xmark")
                    .themedFont(.tiny)
            }
            .buttonStyle(.borderless)
            .help(Text("Close Tab", bundle: .module))
            .accessibilityLabel(Text("Close Tab", bundle: .module))
        }
    }

    private var browserToolbar: some View {
        HStack(spacing: 8) {
            Button { elementPicker.cancel(); model.goBack() } label: { Image(systemName: "chevron.backward") }
                .help(Text("Previous", bundle: .module))
                .accessibilityLabel(Text("Previous", bundle: .module))
                .disabled(!model.canGoBack)
            Button { elementPicker.cancel(); model.goForward() } label: { Image(systemName: "chevron.forward") }
                .help(Text("Next", bundle: .module))
                .accessibilityLabel(Text("Next", bundle: .module))
                .disabled(!model.canGoForward)
            Button { elementPicker.cancel(); model.reload() } label: { Image(systemName: "arrow.clockwise") }
                .help(Text("Reload", bundle: .module))
                .accessibilityLabel(Text("Reload", bundle: .module))
                .disabled(model.selectedTabID == nil)
            Button { elementPicker.cancel(); model.stopLoading() } label: { Image(systemName: "xmark") }
                .help(Text("Stop", bundle: .module))
                .accessibilityLabel(Text("Stop", bundle: .module))
                .disabled(model.selectedTabState?.loadState != .loading)

            TextField(
                text: Binding(
                    get: { model.addressText },
                    set: { model.updateAddressDraft($0) }
                )
            ) {
                Text("Address", bundle: .module)
            }
            .textFieldStyle(.roundedBorder)
            .onSubmit { elementPicker.cancel(); _ = model.submitAddress() }
            .disabled(model.selectedTabID == nil)

            Button { elementPicker.cancel(); _ = model.openInSystemBrowser() } label: {
                Image(systemName: "safari")
            }
            .help(Text("Open in System Browser", bundle: .module))
            .accessibilityLabel(Text("Open in System Browser", bundle: .module))
            .disabled(model.selectedTabID == nil)

            if elementPicker.isPicking {
                Button {
                    elementPicker.cancel()
                } label: {
                    Image(systemName: "xmark.circle")
                }
                .help(Text("Cancel", bundle: .module))
                .accessibilityLabel(Text("Cancel", bundle: .module))
            } else {
                Button {
                    if let tabID = model.selectedTabID {
                        _ = elementPicker.startPicking(in: tabID)
                    }
                } label: {
                    Image(systemName: "scope")
                }
                .help(Text("Pick Element", bundle: .module))
                .accessibilityLabel(Text("Pick Element", bundle: .module))
                .disabled(model.selectedTabID.map { !elementPicker.canStartPicking(in: $0) } ?? true)
            }

            if recording.isRecording {
                Button {
                    model.stopRecording()
                } label: {
                    Image(systemName: "stop.circle.fill").foregroundStyle(.appDanger)
                }
                .help(Text("Stop Recording", bundle: .module))
                .accessibilityLabel(Text("Stop Recording", bundle: .module))
            } else {
                Button {
                    elementPicker.cancel()
                    _ = model.startRecording()
                } label: {
                    Image(systemName: "record.circle")
                }
                .help(Text("Record Page", bundle: .module))
                .accessibilityLabel(Text("Record Page", bundle: .module))
                .disabled(!model.canStartRecording)
            }

            Button {
                isViewportPopoverPresented.toggle()
            } label: {
                Image(systemName: "aspectratio")
            }
            .help(Text("Viewport", bundle: .module))
            .accessibilityLabel(Text("Viewport", bundle: .module))
            .popover(isPresented: $isViewportPopoverPresented, arrowEdge: .bottom) {
                viewportControls
            }
        }
        .buttonStyle(.borderless)
        .padding(8)
    }

    private var elementPickerBar: some View {
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                if elementPicker.lastError == .staleCandidate {
                    Text("This element changed. Pick it again.", bundle: .module)
                        .lineLimit(1)
                } else if let candidate = elementPicker.selectedCandidate ?? elementPicker.candidate {
                    Text(verbatim: "\(candidate.role): \(candidate.name)")
                        .lineLimit(1)
                        .truncationMode(.middle)
                } else {
                    Text("Click a highlighted element to select it.", bundle: .module)
                        .lineLimit(1)
                }
            }
            Spacer(minLength: 8)
            Button {
                Task { _ = await elementPicker.attachSelectedCandidate() }
            } label: {
                Text("Attach", bundle: .module)
            }
            .appAction(.secondary)
            .disabled(!elementPicker.canConfirmSelection)
            Button {
                elementPicker.cancel()
            } label: {
                Text("Cancel", bundle: .module)
            }
            .appAction(.secondary)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(.bar)
    }

    /// Shown for the whole recording: what is captured, where it goes, how long.
    private var recordingBar: some View {
        HStack(spacing: 10) {
            Image(systemName: "record.circle.fill")
                .foregroundStyle(.appDanger)
                .tsPulse(active: true)
                .accessibilityHidden(true)
            Text("Recording this tab. The file stays on this Mac and is not sent to the model.", bundle: .module)
                .lineLimit(2)
            Spacer(minLength: 8)
            if case .recording(_, let startedAt) = recording.phase {
                TimelineView(.periodic(from: startedAt, by: 1)) { context in
                    Text(verbatim: Self.elapsedText(since: startedAt, now: context.date))
                        .monospacedDigit()
                }
            }
            Button {
                model.stopRecording()
            } label: {
                Text("Stop Recording", bundle: .module)
            }
            .appAction(.secondary, size: .small)
        }
        .themedFont(.small)
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(.bar)
        .accessibilityElement(children: .contain)
    }

    private func recordingNoticeBar(_ notice: BrowserRecordingNotice) -> some View {
        HStack(spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                recordingNoticeText(notice)
                if case .saved(let result) = notice {
                    Text(verbatim: "\(Self.elapsedText(seconds: result.duration)) \u{2022} \(MetricFormat.fileSize(Int(clamping: result.byteCount)) ?? "")")
                        .foregroundStyle(.appSecondary)
                }
            }
            Spacer(minLength: 8)
            if case .saved(let result) = notice {
                Button {
                    NSWorkspace.shared.activateFileViewerSelecting([result.url])
                } label: {
                    Text("Show in Finder", bundle: .module)
                }
                .appAction(.secondary, size: .small)
            }
            Button {
                recording.dismissNotice()
            } label: {
                Text("Dismiss", bundle: .module)
            }
            .appAction(.quiet, size: .small)
        }
        .themedFont(.small)
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(.bar)
    }

    @ViewBuilder
    private func recordingNoticeText(_ notice: BrowserRecordingNotice) -> some View {
        switch notice {
        case .saved(let result):
            switch result.reason {
            case .user:
                Text("Recording saved.", bundle: .module)
            case .sizeLimit:
                Text("Recording stopped at the size limit. The file was saved.", bundle: .module)
            case .timeLimit:
                Text("Recording stopped at the time limit. The file was saved.", bundle: .module)
            case .captureFailed, .tabClosed, .writerFailed:
                Text("Recording stopped because the page could not be captured. The file was saved.", bundle: .module)
            }
        case .couldNotStart(.insufficientDiskSpace):
            Text("Not enough free disk space to start recording.", bundle: .module)
        case .couldNotStart:
            Text("Recording could not be started.", bundle: .module)
        case .couldNotSave:
            Text("Recording could not be saved.", bundle: .module)
        }
    }

    static func elapsedText(since start: Date, now: Date) -> String {
        elapsedText(seconds: now.timeIntervalSince(start))
    }

    static func elapsedText(seconds: TimeInterval) -> String {
        let total = Int(max(0, seconds.isFinite ? seconds : 0))
        return String(format: "%d:%02d", total / 60, total % 60)
    }

    private var viewportControls: some View {
        VStack(alignment: .leading, spacing: 12) {
            Toggle(
                isOn: Binding(
                    get: { viewportController.isFixed },
                    set: {
                        elementPicker.cancel()
                        model.prepareForViewportInput()
                        viewportController.setMode($0 ? .fixed : .responsive)
                    }
                )
            ) {
                Text("Fixed CSS viewport", bundle: .module)
            }

            Divider()

            Stepper(
                value: Binding(
                    get: { viewportController.preference.width },
                    set: {
                        elementPicker.cancel()
                        model.prepareForViewportInput()
                        viewportController.updatePreference(width: $0)
                    }
                ),
                in: BrowserViewportController.widthRange,
                step: 80
            ) {
                HStack {
                    Text("Width", bundle: .module)
                    Spacer()
                    Text(verbatim: "\(viewportController.preference.width) px")
                }
            }
            .accessibilityValue(Text(verbatim: "\(viewportController.preference.width) px"))
            .disabled(!viewportController.isFixed)

            Stepper(
                value: Binding(
                    get: { viewportController.preference.height },
                    set: {
                        elementPicker.cancel()
                        model.prepareForViewportInput()
                        viewportController.updatePreference(height: $0)
                    }
                ),
                in: BrowserViewportController.heightRange,
                step: 80
            ) {
                HStack {
                    Text("Height", bundle: .module)
                    Spacer()
                    Text(verbatim: "\(viewportController.preference.height) px")
                }
            }
            .accessibilityValue(Text(verbatim: "\(viewportController.preference.height) px"))
            .disabled(!viewportController.isFixed)

            Stepper(
                value: Binding(
                    get: { viewportController.preference.zoom },
                    set: {
                        elementPicker.cancel()
                        model.prepareForViewportInput()
                        viewportController.updatePreference(zoom: $0)
                    }
                ),
                in: BrowserViewportController.zoomRange,
                step: 0.1
            ) {
                HStack {
                    Text("Zoom", bundle: .module)
                    Spacer()
                    Text(verbatim: "\(viewportController.preference.zoom.formatted(.number.precision(.fractionLength(1))))\u{00D7}")
                }
            }
            .accessibilityValue(Text(verbatim: "\(viewportController.preference.zoom.formatted(.number.precision(.fractionLength(1))))\u{00D7}"))
            .disabled(!viewportController.isFixed)
        }
        .padding(14)
        // A floor, not a fixed width: the steppers' labels and values grow
        // with the text size and with longer translations.
        .frame(minWidth: 260)
    }
}
