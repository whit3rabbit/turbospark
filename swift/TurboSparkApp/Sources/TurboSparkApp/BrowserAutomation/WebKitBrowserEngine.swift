import AppKit
import Combine
import CoreGraphics
import Foundation
import WebKit

public struct BrowserNavigationDestination: Equatable, Sendable {
    public let url: URL
    public let origin: BrowserOrigin

    public init?(url: URL) {
        guard let origin = BrowserOrigin(url: url) else { return nil }
        self.url = url
        self.origin = origin
    }
}

public enum BrowserNavigationCheckPhase: Equatable, Sendable {
    case explicitNavigation
    case mainFrameAction
    case formSubmission
    case redirect
    case mainFrameResponse
    case subframeAction
    case subframeResponse
}

public struct BrowserNavigationAuthorizationRequest: Equatable, Sendable {
    public let tabID: BrowserTabID
    public let destination: BrowserOrigin
    public let source: BrowserOrigin?
    public let phase: BrowserNavigationCheckPhase

    public init(
        tabID: BrowserTabID,
        destination: BrowserOrigin,
        source: BrowserOrigin?,
        phase: BrowserNavigationCheckPhase
    ) {
        self.tabID = tabID
        self.destination = destination
        self.source = source
        self.phase = phase
    }
}

public enum BrowserNavigationAuthorizationDecision: Equatable, Sendable {
    case allow
    case deny
}

public enum BrowserJavaScriptDialogKind: String, CaseIterable, Equatable, Sendable {
    case alert
    case confirm
    case prompt
}

public enum BrowserDialogDecision: Equatable, Sendable {
    case accept(promptText: String?)
    case dismiss
}

public enum BrowserDialogResolution: Equatable, Sendable {
    case accepted
    case dismissed
    case cancelled
    case timedOut
    case tabClosed
    case userTakeover
    case engineFailure
}

public enum BrowserDialogCancellationReason: Equatable, Sendable {
    case cancelled
    case timedOut
}

public struct BrowserDialogRequest: Equatable, Identifiable, Sendable {
    public let id: UUID
    public let tabID: BrowserTabID
    public let kind: BrowserJavaScriptDialogKind
    public let message: String
    public let defaultText: String?
    public let sourceOrigin: BrowserOrigin?

    public init(
        id: UUID,
        tabID: BrowserTabID,
        kind: BrowserJavaScriptDialogKind,
        message: String,
        defaultText: String?,
        sourceOrigin: BrowserOrigin?
    ) {
        self.id = id
        self.tabID = tabID
        self.kind = kind
        self.message = message
        self.defaultText = defaultText
        self.sourceOrigin = sourceOrigin
    }
}

public struct BrowserDialogResult: Equatable, Sendable {
    public let requestID: UUID
    public let tabID: BrowserTabID
    public let kind: BrowserJavaScriptDialogKind
    public let message: String
    public let resolution: BrowserDialogResolution

    public init(
        requestID: UUID,
        tabID: BrowserTabID,
        kind: BrowserJavaScriptDialogKind,
        message: String,
        resolution: BrowserDialogResolution
    ) {
        self.requestID = requestID
        self.tabID = tabID
        self.kind = kind
        self.message = message
        self.resolution = resolution
    }
}

public typealias BrowserDialogPolicyProvider = @MainActor () -> BrowserDialogPolicy
public typealias BrowserDialogResolutionHandler = @MainActor (BrowserDialogResult) -> Void

public struct BrowserEngineTabState: Equatable, Sendable {
    public let tabID: BrowserTabID
    public var address: String?
    public var title: String?
    public var progress: Double
    public var loadState: BrowserTabLoadState
    public var loadError: String?
    public var navigationError: BrowserControlError?

    public init(
        tabID: BrowserTabID,
        address: String?,
        title: String?,
        progress: Double = 0,
        loadState: BrowserTabLoadState = .idle,
        loadError: String? = nil,
        navigationError: BrowserControlError? = nil
    ) {
        self.tabID = tabID
        self.address = address
        self.title = title
        self.progress = progress
        self.loadState = loadState
        self.loadError = loadError
        self.navigationError = navigationError
    }
}

public enum WebKitBrowserEngineError: Error, Equatable {
    case noRecoverableAddress
    case unavailableWebView
    case screenshotUnavailable
    case unapprovedFrameOrigin(origin: String)
}

typealias BrowserWebViewSnapshotter = @MainActor (WKWebView) async throws -> NSImage?

public typealias BrowserNavigationAuthorizer = @MainActor (
    BrowserNavigationAuthorizationRequest
) async -> BrowserNavigationAuthorizationDecision

public typealias BrowserUserTakeoverHandler = @MainActor (BrowserTabID) -> Void

private final class BrowserTakeoverWebView: WKWebView {
    var onDirectInput: (() -> Void)?

    override func mouseDown(with event: NSEvent) {
        onDirectInput?()
        super.mouseDown(with: event)
    }

    override func rightMouseDown(with event: NSEvent) {
        onDirectInput?()
        super.rightMouseDown(with: event)
    }

    override func otherMouseDown(with event: NSEvent) {
        onDirectInput?()
        super.otherMouseDown(with: event)
    }

    override func keyDown(with event: NSEvent) {
        onDirectInput?()
        super.keyDown(with: event)
    }

    override func scrollWheel(with event: NSEvent) {
        onDirectInput?()
        super.scrollWheel(with: event)
    }
}

@MainActor
private final class BrowserNavigationPolicyGate {
    private var completion: ((Bool) -> Void)?

    init(completion: @escaping (Bool) -> Void) {
        self.completion = completion
    }

    func resolve(_ shouldAllow: Bool) {
        let completion = self.completion
        self.completion = nil
        completion?(shouldAllow)
    }
}

@MainActor
private final class BrowserDialogGate {
    let request: BrowserDialogRequest
    private var completion: ((BrowserDialogDecision) -> Void)?
    var timeoutTask: Task<Void, Never>?

    init(request: BrowserDialogRequest, completion: @escaping (BrowserDialogDecision) -> Void) {
        self.request = request
        self.completion = completion
    }

    @discardableResult
    func resolve(_ decision: BrowserDialogDecision) -> Bool {
        guard let completion else { return false }
        self.completion = nil
        timeoutTask?.cancel()
        timeoutTask = nil
        completion(decision)
        return true
    }
}

@MainActor
private final class ManagedBrowserTab {
    let webView: BrowserTakeoverWebView
    var observations: [NSKeyValueObservation] = []
    var snapshotService: DOMSnapshotService?
    var snapshotGeneration: UUID?
    var screenshotRevision: UInt64 = 0
    var pendingResponseOrigins = Set<String>()
    var explicitNavigationURLs: [String: Int] = [:]
    var activeNavigationURL: String?
    /// What the last `load(_:)` returned, until that load ends or the page
    /// navigates itself. Tells a superseded load's late callbacks apart from
    /// the current one's when both have the same URL.
    var requestedNavigation: WKNavigation?
    /// The fragment address `navigate(to:in:)` is scrolling to. The policy
    /// delegate cannot tell by itself: during a `load(_:)` the web view
    /// already reports the new address as its current one.
    var requestedFragmentURL: String?
    /// Frame origins whose loads passed destination authorization in this
    /// tab, tracked so a screenshot can refuse to expose frame content from
    /// any origin the agent never received a grant for. Only agent-owned
    /// authorization contributes; user-takeover browsing never enters here.
    var authorizedFrameOrigins = Set<String>()
    /// Whether `AgentBrowserNetworkRules` is on this webview. An agent tab
    /// loads nothing until it is, and a user takeover removes it.
    var networkRulesInstalled = false

    init(webView: BrowserTakeoverWebView) {
        self.webView = webView
    }
}

/// Owns the one WebKit view and its navigation lifecycle for each managed tab ID.
@MainActor
public final class WebKitBrowserEngine: NSObject, ObservableObject {
    @Published public private(set) var tabStates: [BrowserTabID: BrowserEngineTabState] = [:]
    @Published public private(set) var pendingDialogs: [BrowserDialogRequest] = []
    /// Camera, microphone and location questions awaiting the user, in a
    /// user-owned tab. Never populated for an agent-owned tab.
    @Published public private(set) var pendingSitePermissions: [SitePermissionPrompt] = []

    public let tabStore: BrowserTabStore
    /// Default-deny page permission governance (ZP-14).
    public let sitePermissions: SitePermissionPolicy
    public var onDialogResolved: BrowserDialogResolutionHandler?

    private let authorizeNavigation: BrowserNavigationAuthorizer
    private let onUserTakeover: BrowserUserTakeoverHandler
    private let dialogPolicyProvider: BrowserDialogPolicyProvider
    private let dialogDecisionTimeout: TimeInterval
    var screenshotSnapshotter: BrowserWebViewSnapshotter
    private var managedTabs: [BrowserTabID: ManagedBrowserTab] = [:]
    private var tabIDsByWebView: [ObjectIdentifier: BrowserTabID] = [:]
    private var pendingPolicyGates: [BrowserTabID: [UUID: BrowserNavigationPolicyGate]] = [:]
    private var pendingDialogGates: [BrowserTabID: [UUID: BrowserDialogGate]] = [:]

    public init(
        tabStore: BrowserTabStore,
        authorizeNavigation: @escaping BrowserNavigationAuthorizer,
        onUserTakeover: @escaping BrowserUserTakeoverHandler = { _ in },
        dialogPolicyProvider: @escaping BrowserDialogPolicyProvider = {
            MacAppSettingsFileStore.load().browser.dialogPolicy
        },
        dialogDecisionTimeout: TimeInterval = 60,
        sitePermissionStore: SitePermissionStore? = nil,
        sitePermissionScheduler: SitePermissionScheduler? = nil
    ) {
        self.tabStore = tabStore
        self.sitePermissions = SitePermissionPolicy(
            store: sitePermissionStore ?? SitePermissionStore.shared,
            ownerProvider: { [tabStore] in tabStore.tab(id: $0)?.owner },
            activeTabProvider: { [tabStore] in tabStore.activeTabID },
            scheduler: sitePermissionScheduler
        )
        self.authorizeNavigation = authorizeNavigation
        self.onUserTakeover = onUserTakeover
        self.dialogPolicyProvider = dialogPolicyProvider
        self.dialogDecisionTimeout = min(
            max(0, dialogDecisionTimeout.isFinite ? dialogDecisionTimeout : 60),
            60
        )
        self.screenshotSnapshotter = Self.captureWebViewSnapshot
        super.init()
        sitePermissions.onPendingPromptsChanged = { [weak self] prompts in
            self?.pendingSitePermissions = prompts
        }
        // Warm the compile so the first agent navigation rarely waits on it.
        AgentBrowserNetworkRules.shared.withRules { _ in }

        for tab in tabStore.tabs {
            attachWebView(to: tab)
        }
    }

    @discardableResult
    public func createTab(
        owner: BrowserTabOwner,
        address: String? = nil,
        title: String? = nil,
        select: Bool = true
    ) -> BrowserTabID {
        let tabID = tabStore.createTab(owner: owner, address: address, title: title, select: select)
        guard let tab = tabStore.tab(id: tabID) else { return tabID }
        attachWebView(to: tab)
        return tabID
    }

    public func webView(for tabID: BrowserTabID) -> WKWebView? {
        managedTabs[tabID]?.webView
    }

    func snapshotService(for tabID: BrowserTabID) -> DOMSnapshotService? {
        managedTabs[tabID]?.snapshotService
    }

    /// Captures the requested tab's current WebView viewport, including when another tab is
    /// selected. Offscreen WebView hosting is checked on supported macOS hosts, not guaranteed
    /// by WebKit's API contract.
    public func captureScreenshot(for tabID: BrowserTabID) async throws -> NSImage {
        guard let managedTab = managedTabs[tabID] else {
            throw BrowserTabStoreError.tabNotFound(tabID)
        }

        let webView = managedTab.webView
        for attempt in 0..<Self.maximumScreenshotCaptureAttempts {
            try Task.checkCancellation()
            guard managedTabs[tabID] === managedTab,
                  managedTab.webView === webView else {
                throw WebKitBrowserEngineError.screenshotUnavailable
            }

            let startingRevision = managedTab.screenshotRevision
            let startingURL = webView.url
            let image: NSImage?
            do {
                image = try await screenshotSnapshotter(webView)
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                image = nil
            }

            guard managedTabs[tabID] === managedTab,
                  managedTab.webView === webView else {
                throw WebKitBrowserEngineError.screenshotUnavailable
            }
            if managedTab.screenshotRevision == startingRevision,
               webView.url == startingURL,
               let image,
               !autoreleasepool(invoking: { Self.isVisuallyBlank(image) }) {
                // The composited viewport carries every visible frame's
                // pixels, so the capture is discarded unless each frame
                // origin present in the document passed authorization.
                try await assertFrameOriginsAuthorized(
                    for: managedTab,
                    webView: webView
                )
                return image
            }

            if attempt + 1 < Self.maximumScreenshotCaptureAttempts {
                try await Task.sleep(nanoseconds: 25_000_000)
            }
        }

        throw WebKitBrowserEngineError.screenshotUnavailable
    }

    /// Starts a validated HTTP(S) navigation. Agent destinations are authorized by the
    /// navigation delegate before the main-frame request is allowed to proceed.
    public func navigate(to url: URL, in tabID: BrowserTabID) throws {
        guard let destination = BrowserNavigationDestination(url: url) else {
            throw BrowserControlError.invalidInput(reason: .invalidAddress)
        }
        guard tabStore.tab(id: tabID) != nil,
              let managedTab = managedTabs[tabID] else {
            throw BrowserTabStoreError.tabNotFound(tabID)
        }

        // A fragment of the page already open scrolls without a load cycle, so
        // nothing would ever end a `.loading` state or renew the snapshot
        // bridge. The policy delegate still authorizes the request.
        if tabStore.tab(id: tabID)?.loadState == .loaded, destination.url.fragment != nil,
           Self.isSameDocumentNavigation(from: managedTab.webView.url, to: destination.url) {
            managedTab.explicitNavigationURLs[destination.url.absoluteString, default: 0] += 1
            managedTab.requestedFragmentURL = destination.url.absoluteString
            guard managedTab.webView.load(URLRequest(url: destination.url)) != nil else {
                throw BrowserControlError.navigationFailure(reason: .unknown)
            }
            try tabStore.updateAddress(of: tabID, to: destination.url.absoluteString)
            return
        }

        // A new address is an explicit request to leave the crashed page, and
        // WebKit starts a new content process for the load.
        if tabStore.tab(id: tabID)?.loadState == .crashed {
            try tabStore.restoreCrashedTab(tabID)
        }
        managedTab.requestedFragmentURL = nil
        try tabStore.startNavigation(in: tabID, to: destination.url.absoluteString)
        managedTab.screenshotRevision &+= 1
        sitePermissions.cancelPrompts(for: tabID, reason: .navigation)
        managedTab.pendingResponseOrigins.removeAll()
        managedTab.authorizedFrameOrigins = [destination.origin.canonicalString]
        managedTab.explicitNavigationURLs[destination.url.absoluteString, default: 0] += 1
        managedTab.activeNavigationURL = destination.url.absoluteString
        beginSnapshotNavigation(for: managedTab, origin: destination.origin)
        setNavigationStarted(tabID, destination: destination)

        // An agent tab loads nothing before its private-network rules are on
        // the webview: the frame gate cannot see subresources, so the first
        // page would otherwise run its fetches unblocked. Fail closed.
        if tabStore.tab(id: tabID)?.owner == .agent, !managedTab.networkRulesInstalled {
            AgentBrowserNetworkRules.shared.withRules { [weak self] rules in
                guard let self, self.managedTabs[tabID] === managedTab,
                      managedTab.activeNavigationURL == destination.url.absoluteString else { return }
                guard let rules else {
                    self.recordNavigationFailure(
                        tabID, error: .navigationFailure(reason: .unknown),
                        message: "Browser network protections could not be loaded.")
                    return
                }
                self.installNetworkRules(rules, on: managedTab)
                managedTab.requestedNavigation = managedTab.webView.load(URLRequest(url: destination.url))
                if managedTab.requestedNavigation == nil {
                    self.recordNavigationFailure(
                        tabID, error: .navigationFailure(reason: .unknown),
                        message: "WebKit could not start the navigation.")
                }
            }
            return
        }

        managedTab.requestedNavigation = managedTab.webView.load(URLRequest(url: destination.url))
        guard managedTab.requestedNavigation != nil else {
            let error = BrowserControlError.navigationFailure(reason: .unknown)
            recordNavigationFailure(tabID, error: error, message: "WebKit could not start the navigation.")
            throw error
        }
    }

    private func installNetworkRules(_ rules: WKContentRuleList, on managedTab: ManagedBrowserTab) {
        guard !managedTab.networkRulesInstalled else { return }
        managedTab.webView.configuration.userContentController.add(rules)
        managedTab.networkRulesInstalled = true
    }

    /// Transfers an agent-owned tab to the user synchronously, before loading a user address.
    public func navigateAsUser(to url: URL, in tabID: BrowserTabID) throws {
        prepareForDirectUserInput(in: tabID)
        try navigate(to: url, in: tabID)
    }

    /// Called by the hosted WebView before forwarding a direct mouse, keyboard, or scroll event.
    public func prepareForDirectUserInput(in tabID: BrowserTabID) {
        guard let tab = tabStore.tab(id: tabID) else { return }

        if tab.owner == .agent {
            onUserTakeover(tabID)
        }
        dismissPendingDialogs(for: tabID, resolution: .userTakeover)
        guard tab.owner == .agent else { return }

        // Ownership is about to change: nothing pending may be answered
        // against the old owner.
        sitePermissions.cancelPrompts(for: tabID, reason: .ownershipChanged)

        cancelPendingPolicyGates(for: tabID)
        try? tabStore.transferOwnershipToUser(of: tabID)
        // User browsing is outside the agent policy, so the private-network
        // block goes with the agent. Ownership never returns to the agent.
        if let managedTab = managedTabs[tabID], managedTab.networkRulesInstalled {
            managedTab.webView.configuration.userContentController.removeAllContentRuleLists()
            managedTab.networkRulesInstalled = false
        }
        refreshStoredTabState(tabID)
    }

    public func stopLoading(in tabID: BrowserTabID) {
        guard let managedTab = managedTabs[tabID] else { return }
        managedTab.screenshotRevision &+= 1
        dismissPendingDialogs(for: tabID, resolution: .cancelled)
        sitePermissions.cancelPrompts(for: tabID, reason: .navigation)
        managedTab.webView.stopLoading()
        let message = "Navigation was stopped."
        if tabStore.tab(id: tabID)?.loadState == .loading {
            try? tabStore.failNavigation(in: tabID, reason: message)
        }
        updateState(for: tabID) { state in
            state.loadState = tabStore.tab(id: tabID)?.loadState ?? .failed(reason: message)
            state.loadError = message
            state.progress = 0
        }
    }

    public func closeTab(_ tabID: BrowserTabID) throws {
        guard let managedTab = managedTabs[tabID] else {
            throw BrowserTabStoreError.tabNotFound(tabID)
        }
        dismissPendingDialogs(for: tabID, resolution: .tabClosed)
        sitePermissions.cancelPrompts(for: tabID, reason: .tabClosed)
        cancelPendingPolicyGates(for: tabID)
        managedTab.snapshotService?.invalidate()
        managedTab.observations.removeAll()
        managedTab.webView.stopLoading()
        managedTab.webView.navigationDelegate = nil
        managedTab.webView.uiDelegate = nil
        tabIDsByWebView.removeValue(forKey: ObjectIdentifier(managedTab.webView))
        managedTabs.removeValue(forKey: tabID)
        tabStates.removeValue(forKey: tabID)
        try tabStore.closeTab(tabID)
    }

    /// Recreates only the stored address after an explicit recovery request.
    public func recoverCrashedTab(_ tabID: BrowserTabID) throws {
        guard let tab = tabStore.tab(id: tabID) else {
            throw BrowserTabStoreError.tabNotFound(tabID)
        }
        guard tab.loadState == .crashed else {
            throw BrowserTabStoreError.invalidLoadTransition(tab.loadState)
        }
        guard let address = tab.address, let url = URL(string: address),
              BrowserNavigationDestination(url: url) != nil else {
            throw WebKitBrowserEngineError.noRecoverableAddress
        }

        try tabStore.restoreCrashedTab(tabID)
        updateState(for: tabID) { state in
            state.loadState = .restored
            state.loadError = nil
            state.navigationError = nil
            state.progress = 0
        }
        try navigate(to: url, in: tabID)
    }

    public func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationAction: WKNavigationAction,
        decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
    ) {
        guard let tabID = tabID(for: webView),
              let managedTab = managedTabs[tabID] else {
            decisionHandler(.cancel)
            return
        }
        guard let targetFrame = navigationAction.targetFrame else {
            // WebKit asks WKUIDelegate for the new window only after an allow
            // here. `createWebViewWith` opens the managed tab and returns nil,
            // so the page itself never gets a window.
            let isUserPopup = tabStore.tab(id: tabID)?.owner == .user
                && navigationAction.request.url.flatMap(BrowserNavigationDestination.init(url:)) != nil
            decisionHandler(isUserPopup ? .allow : .cancel)
            return
        }
        guard targetFrame.isMainFrame else {
            evaluateSubframeNavigationAction(
                navigationAction,
                webView: webView,
                tabID: tabID,
                managedTab: managedTab,
                decisionHandler: decisionHandler
            )
            return
        }
        guard let url = navigationAction.request.url,
              let destination = BrowserNavigationDestination(url: url) else {
            recordNavigationFailure(
                tabID,
                error: .invalidInput(reason: .invalidAddress),
                message: "The page requested a destination that is not an allowed HTTP(S) address."
            )
            decisionHandler(.cancel)
            return
        }

        let explicitPhase = consumeExplicitNavigationPhase(for: destination.url, in: managedTab)
        let phase: BrowserNavigationCheckPhase
        if let explicitPhase {
            phase = explicitPhase
        } else if navigationAction.navigationType == .formSubmitted {
            phase = .formSubmission
        } else if navigationAction.navigationType == .other,
                  tabStore.tab(id: tabID)?.loadState == .loading,
                  managedTab.activeNavigationURL != destination.url.absoluteString {
            phase = .redirect
        } else {
            phase = .mainFrameAction
        }
        let source = navigationAction.sourceFrame.request.url.flatMap(BrowserOrigin.init(url:))
        // A fragment-only change never commits or finishes, so marking the tab
        // loading (and invalidating the snapshot bridge) would leave it stuck.
        let isSameDocument = managedTab.requestedFragmentURL == destination.url.absoluteString
            || Self.isSameDocumentNavigation(from: webView.url, to: destination.url)
        managedTab.requestedFragmentURL = nil
        let request = BrowserNavigationAuthorizationRequest(
            tabID: tabID,
            destination: destination.origin,
            source: source,
            phase: phase
        )
        evaluatePolicy(
            request,
            tabID: tabID,
            webView: webView,
            gate: BrowserNavigationPolicyGate { [weak self, weak managedTab] shouldAllow in
                guard let self, let managedTab else { return }
                if shouldAllow && isSameDocument {
                    // Policy still ran; only the load bookkeeping is skipped.
                } else if shouldAllow {
                    // A link, form or redirect: not the navigation `load(_:)` returned.
                    if explicitPhase == nil { managedTab.requestedNavigation = nil }
                    managedTab.pendingResponseOrigins.insert(destination.origin.canonicalString)
                    managedTab.activeNavigationURL = destination.url.absoluteString
                    self.noteAuthorizedFrameOrigin(
                        destination.origin,
                        tabID: tabID,
                        managedTab: managedTab,
                        resetsFrameWorld: true
                    )
                    self.startLoadIfNeeded(tabID, destination: destination)
                    self.beginSnapshotNavigation(for: managedTab, origin: destination.origin)
                } else {
                    self.recordNavigationFailure(
                        tabID,
                        error: .blockedNavigation(origin: destination.origin.canonicalString),
                        message: "Navigation blocked by browser permission policy."
                    )
                }
                decisionHandler(shouldAllow ? .allow : .cancel)
            }
        )
    }

    /// Subframe destinations cross the same exact-origin authorization gate
    /// as main frames. Without this, an approved outer page could embed an
    /// iframe, aim a form at an iframe, or script a frame navigation toward
    /// loopback, LAN, metadata, or any other origin that never received a
    /// grant, and the request would leave the host unchecked.
    private func evaluateSubframeNavigationAction(
        _ navigationAction: WKNavigationAction,
        webView: WKWebView,
        tabID: BrowserTabID,
        managedTab: ManagedBrowserTab,
        decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
    ) {
        guard let url = navigationAction.request.url else {
            decisionHandler(.cancel)
            return
        }
        // An about: frame inherits its creator's origin and cannot reach
        // anywhere the approved outer document cannot, so it loads without
        // its own grant. Every other destination must parse as an HTTP(S)
        // origin and pass destination authorization.
        if url.scheme?.lowercased() == "about" {
            decisionHandler(.allow)
            return
        }
        guard let destination = BrowserNavigationDestination(url: url) else {
            decisionHandler(.cancel)
            return
        }

        let request = BrowserNavigationAuthorizationRequest(
            tabID: tabID,
            destination: destination.origin,
            source: navigationAction.sourceFrame.request.url.flatMap(BrowserOrigin.init(url:)),
            phase: .subframeAction
        )
        evaluatePolicy(
            request,
            tabID: tabID,
            webView: webView,
            gate: BrowserNavigationPolicyGate { [weak self, weak managedTab] shouldAllow in
                guard let self, let managedTab else { return }
                if shouldAllow {
                    self.noteAuthorizedFrameOrigin(
                        destination.origin,
                        tabID: tabID,
                        managedTab: managedTab,
                        resetsFrameWorld: false
                    )
                    managedTab.pendingResponseOrigins.insert(destination.origin.canonicalString)
                }
                decisionHandler(shouldAllow ? .allow : .cancel)
            }
        )
    }

    /// True when `destination` differs from `current` only by its fragment, so
    /// WebKit will scroll within the loaded document without a load cycle.
    nonisolated static func isSameDocumentNavigation(from current: URL?, to destination: URL) -> Bool {
        guard let current, destination.fragment != nil || current.fragment != nil else { return false }
        func stripped(_ url: URL) -> String? {
            guard var components = URLComponents(url: url, resolvingAgainstBaseURL: false) else { return nil }
            components.fragment = nil
            return components.string
        }
        guard let a = stripped(current), let b = stripped(destination) else { return false }
        return a == b && current.fragment != destination.fragment
    }

    public func webView(
        _ webView: WKWebView,
        decidePolicyFor navigationResponse: WKNavigationResponse,
        decisionHandler: @escaping (WKNavigationResponsePolicy) -> Void
    ) {
        // Parse before branching so a subframe response with a non-HTTP(S)
        // final URL fails closed instead of riding an unconditional allow.
        guard let tabID = tabID(for: webView),
              let managedTab = managedTabs[tabID],
              let url = navigationResponse.response.url,
              let destination = BrowserNavigationDestination(url: url) else {
            decisionHandler(.cancel)
            return
        }

        guard navigationResponse.isForMainFrame else {
            evaluateSubframeNavigationResponse(
                destination,
                webView: webView,
                tabID: tabID,
                managedTab: managedTab,
                decisionHandler: decisionHandler
            )
            return
        }

        if tabStore.tab(id: tabID)?.owner == .agent,
           managedTab.pendingResponseOrigins.remove(destination.origin.canonicalString) != nil {
            managedTab.activeNavigationURL = destination.url.absoluteString
            noteAuthorizedFrameOrigin(
                destination.origin,
                tabID: tabID,
                managedTab: managedTab,
                resetsFrameWorld: true
            )
            startLoadIfNeeded(tabID, destination: destination)
            beginSnapshotNavigation(for: managedTab, origin: destination.origin)
            decisionHandler(.allow)
            return
        }

        let request = BrowserNavigationAuthorizationRequest(
            tabID: tabID,
            destination: destination.origin,
            source: webView.url.flatMap(BrowserOrigin.init(url:)),
            phase: .mainFrameResponse
        )
        evaluatePolicy(
            request,
            tabID: tabID,
            webView: webView,
            gate: BrowserNavigationPolicyGate { [weak self, weak managedTab] shouldAllow in
                guard let self, let managedTab else { return }
                if shouldAllow {
                    managedTab.pendingResponseOrigins.remove(destination.origin.canonicalString)
                    managedTab.activeNavigationURL = destination.url.absoluteString
                    self.noteAuthorizedFrameOrigin(
                        destination.origin,
                        tabID: tabID,
                        managedTab: managedTab,
                        resetsFrameWorld: true
                    )
                    self.startLoadIfNeeded(tabID, destination: destination)
                    self.beginSnapshotNavigation(for: managedTab, origin: destination.origin)
                } else {
                    self.recordNavigationFailure(
                        tabID,
                        error: .blockedNavigation(origin: destination.origin.canonicalString),
                        message: "Navigation blocked by browser permission policy."
                    )
                }
                decisionHandler(shouldAllow ? .allow : .cancel)
            }
        )
    }

    /// A subframe response's final URL is the result of any redirects the
    /// frame followed, so it is reauthorized here even when its originating
    /// action was approved: a same-origin frame must not be able to redirect
    /// itself to an unapproved or private origin and commit unchecked.
    private func evaluateSubframeNavigationResponse(
        _ destination: BrowserNavigationDestination,
        webView: WKWebView,
        tabID: BrowserTabID,
        managedTab: ManagedBrowserTab,
        decisionHandler: @escaping (WKNavigationResponsePolicy) -> Void
    ) {
        if tabStore.tab(id: tabID)?.owner == .agent,
           managedTab.pendingResponseOrigins.remove(destination.origin.canonicalString) != nil {
            noteAuthorizedFrameOrigin(
                destination.origin,
                tabID: tabID,
                managedTab: managedTab,
                resetsFrameWorld: false
            )
            decisionHandler(.allow)
            return
        }

        let request = BrowserNavigationAuthorizationRequest(
            tabID: tabID,
            destination: destination.origin,
            source: webView.url.flatMap(BrowserOrigin.init(url:)),
            phase: .subframeResponse
        )
        evaluatePolicy(
            request,
            tabID: tabID,
            webView: webView,
            gate: BrowserNavigationPolicyGate { [weak self, weak managedTab] shouldAllow in
                guard let self, let managedTab else { return }
                if shouldAllow {
                    self.noteAuthorizedFrameOrigin(
                        destination.origin,
                        tabID: tabID,
                        managedTab: managedTab,
                        resetsFrameWorld: false
                    )
                }
                decisionHandler(shouldAllow ? .allow : .cancel)
            }
        )
    }

    public func webView(
        _ webView: WKWebView,
        didStartProvisionalNavigation navigation: WKNavigation!
    ) {
        guard let tabID = tabID(for: webView) else { return }
        managedTabs[tabID]?.screenshotRevision &+= 1
        updateState(for: tabID) { state in
            state.progress = min(max(webView.estimatedProgress, 0), 1)
            state.loadError = nil
            state.navigationError = nil
        }
    }

    public func webView(_ webView: WKWebView, didCommit navigation: WKNavigation!) {
        guard let tabID = tabID(for: webView) else { return }
        // A committed navigation replaces the page the bubble was raised for.
        sitePermissions.cancelPrompts(for: tabID, reason: .navigation)
        if let managedTab = managedTabs[tabID], let generation = managedTab.snapshotGeneration {
            managedTab.snapshotService?.navigationCommitted(generation: generation)
        }
        refreshAddressAndTitle(for: tabID, webView: webView)
    }

    public func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        guard let tabID = tabID(for: webView) else { return }
        if let requested = managedTabs[tabID]?.requestedNavigation, let navigation,
           navigation !== requested {
            // The page being replaced finished after its successor was requested.
            return
        }
        if let managedTab = managedTabs[tabID], let generation = managedTab.snapshotGeneration {
            managedTab.snapshotService?.navigationCommitted(generation: generation)
        }
        if tabStore.tab(id: tabID)?.loadState == .loading {
            try? tabStore.completeNavigation(
                in: tabID,
                title: webView.title,
                address: webView.url?.absoluteString
            )
        }
        managedTabs[tabID]?.pendingResponseOrigins.removeAll()
        managedTabs[tabID]?.explicitNavigationURLs.removeAll()
        managedTabs[tabID]?.activeNavigationURL = nil
        managedTabs[tabID]?.requestedNavigation = nil
        updateState(for: tabID) { state in
            state.address = webView.url?.absoluteString ?? state.address
            state.title = webView.title
            state.progress = 1
            state.loadState = tabStore.tab(id: tabID)?.loadState ?? .loaded
            state.loadError = nil
            state.navigationError = nil
        }
    }

    public func webView(
        _ webView: WKWebView,
        didFail navigation: WKNavigation!,
        withError error: Error
    ) {
        recordWebKitFailure(error, navigation: navigation, for: webView)
    }

    public func webView(
        _ webView: WKWebView,
        didFailProvisionalNavigation navigation: WKNavigation!,
        withError error: Error
    ) {
        recordWebKitFailure(error, navigation: navigation, for: webView)
    }

    public func webView(
        _ webView: WKWebView,
        runJavaScriptAlertPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping () -> Void
    ) {
        guard let tabID = tabID(for: webView), managedTabs[tabID] != nil else {
            completionHandler()
            return
        }
        _ = handleJavaScriptDialog(
            tabID: tabID,
            kind: .alert,
            message: message,
            sourceOrigin: sourceOrigin(for: frame, webView: webView)
        ) { _ in completionHandler() }
    }

    public func webView(
        _ webView: WKWebView,
        runJavaScriptConfirmPanelWithMessage message: String,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping (Bool) -> Void
    ) {
        guard let tabID = tabID(for: webView), managedTabs[tabID] != nil else {
            completionHandler(false)
            return
        }
        _ = handleJavaScriptDialog(
            tabID: tabID,
            kind: .confirm,
            message: message,
            sourceOrigin: sourceOrigin(for: frame, webView: webView)
        ) { decision in
            if case .accept = decision {
                completionHandler(true)
            } else {
                completionHandler(false)
            }
        }
    }

    public func webView(
        _ webView: WKWebView,
        runJavaScriptTextInputPanelWithPrompt prompt: String,
        defaultText: String?,
        initiatedByFrame frame: WKFrameInfo,
        completionHandler: @escaping (String?) -> Void
    ) {
        guard let tabID = tabID(for: webView), managedTabs[tabID] != nil else {
            completionHandler(nil)
            return
        }
        _ = handleJavaScriptDialog(
            tabID: tabID,
            kind: .prompt,
            message: prompt,
            defaultText: defaultText,
            sourceOrigin: sourceOrigin(for: frame, webView: webView)
        ) { decision in
            if case let .accept(promptText) = decision {
                completionHandler(promptText ?? "")
            } else {
                completionHandler(nil)
            }
        }
    }

    public func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        guard let tabID = tabID(for: webView), let managedTab = managedTabs[tabID] else { return }
        managedTab.screenshotRevision &+= 1
        dismissPendingDialogs(for: tabID, resolution: .engineFailure)
        sitePermissions.cancelPrompts(for: tabID, reason: .processTerminated)
        cancelPendingPolicyGates(for: tabID)
        managedTab.pendingResponseOrigins.removeAll()
        managedTab.authorizedFrameOrigins.removeAll()
        managedTab.explicitNavigationURLs.removeAll()
        managedTab.activeNavigationURL = nil
        managedTab.requestedNavigation = nil
        managedTab.snapshotGeneration = managedTab.snapshotService?.navigationStarted()
        try? tabStore.markCrashed(tabID)
        updateState(for: tabID) { state in
            state.loadState = .crashed
            state.progress = 0
            state.loadError = "The browser content process terminated."
            state.navigationError = .engineCrashed
        }
    }

    /// Routes a WebKit dialog through the configured policy and keeps its callback
    /// pending only while the app owns an ask-policy request.
    @discardableResult
    func handleJavaScriptDialog(
        tabID: BrowserTabID,
        kind: BrowserJavaScriptDialogKind,
        message: String,
        defaultText: String? = nil,
        sourceOrigin: BrowserOrigin? = nil,
        completion: @escaping (BrowserDialogDecision) -> Void
    ) -> UUID? {
        guard managedTabs[tabID] != nil else {
            completion(.dismiss)
            return nil
        }

        let request = BrowserDialogRequest(
            id: UUID(),
            tabID: tabID,
            kind: kind,
            message: message,
            defaultText: defaultText,
            sourceOrigin: sourceOrigin
        )
        let gate = BrowserDialogGate(request: request, completion: completion)

        switch dialogPolicyProvider() {
        case .autoAccept:
            finishDialog(
                gate,
                decision: .accept(promptText: kind == .prompt ? defaultText : nil),
                resolution: .accepted
            )
        case .autoDismiss:
            finishDialog(gate, decision: .dismiss, resolution: .dismissed)
        case .ask:
            pendingDialogGates[tabID, default: [:]][request.id] = gate
            pendingDialogs.append(request)
            scheduleDialogTimeout(for: gate)
        }
        return request.id
    }

    /// Resolves an ask-policy dialog from app-owned UI without starting another tool call.
    @discardableResult
    public func resolvePendingDialog(_ requestID: UUID, decision: BrowserDialogDecision) -> Bool {
        guard let gate = pendingDialog(for: requestID) else { return false }
        let resolution: BrowserDialogResolution
        switch decision {
        case .accept:
            resolution = .accepted
        case .dismiss:
            resolution = .dismissed
        }
        return finishDialog(gate, decision: decision, resolution: resolution)
    }

    /// Safe dismissal entry point for command cancellation and its deadline.
    @discardableResult
    public func cancelPendingDialog(
        _ requestID: UUID,
        reason: BrowserDialogCancellationReason
    ) -> Bool {
        guard let gate = pendingDialog(for: requestID) else { return false }
        let resolution: BrowserDialogResolution = reason == .timedOut ? .timedOut : .cancelled
        return finishDialog(gate, decision: .dismiss, resolution: resolution)
    }

    public func webView(
        _ webView: WKWebView,
        createWebViewWith configuration: WKWebViewConfiguration,
        for navigationAction: WKNavigationAction,
        windowFeatures: WKWindowFeatures
    ) -> WKWebView? {
        guard let sourceTabID = tabID(for: webView),
              let url = navigationAction.request.url else {
            return nil
        }
        _ = routeManagedPopup(from: sourceTabID, to: url)
        return nil
    }

    @discardableResult
    func routeManagedPopup(from sourceTabID: BrowserTabID, to url: URL) -> BrowserTabID? {
        guard let destination = BrowserNavigationDestination(url: url) else { return nil }
        let result: BrowserPopupRequestResult
        do {
            result = try tabStore.requestPopup(from: sourceTabID, address: destination.url.absoluteString)
        } catch {
            return nil
        }

        switch result {
        case .deniedAgentPopup:
            return nil
        case .opened(let popupTabID):
            guard let tab = tabStore.tab(id: popupTabID) else { return nil }
            attachWebView(to: tab)
            do {
                try navigate(to: destination.url, in: popupTabID)
                return popupTabID
            } catch {
                try? closeTab(popupTabID)
                return nil
            }
        }
    }

    private func attachWebView(to tab: BrowserTab) {
        guard managedTabs[tab.id] == nil else { return }
        // Agent tabs get their own data store, so an origin grant never
        // carries the user's cookies and signed-in sessions with it.
        let configuration = WKWebViewConfiguration()
        if tab.owner == .agent {
            configuration.websiteDataStore = AgentBrowserDataStore.store
        }
        let webView = BrowserTakeoverWebView(frame: .zero, configuration: configuration)
        webView.onDirectInput = { [weak self] in
            self?.prepareForDirectUserInput(in: tab.id)
        }
        webView.navigationDelegate = self
        webView.uiDelegate = self
        let managedTab = ManagedBrowserTab(webView: webView)
        if tab.owner == .agent, let rules = AgentBrowserNetworkRules.shared.compiledRules {
            installNetworkRules(rules, on: managedTab)
        }
        managedTabs[tab.id] = managedTab
        tabIDsByWebView[ObjectIdentifier(webView)] = tab.id
        tabStates[tab.id] = BrowserEngineTabState(
            tabID: tab.id,
            address: tab.address,
            title: tab.title,
            loadState: tab.loadState
        )
        managedTab.observations = [
            webView.observe(\.estimatedProgress, options: [.new]) { [weak self] view, change in
                guard let progress = change.newValue else { return }
                Task { @MainActor [weak self] in
                    self?.updateState(for: tab.id) { $0.progress = min(max(progress, 0), 1) }
                    self?.refreshAddressAndTitle(for: tab.id, webView: view)
                }
            },
            webView.observe(\.title, options: [.new]) { [weak self] view, _ in
                Task { @MainActor [weak self] in
                    self?.refreshAddressAndTitle(for: tab.id, webView: view)
                }
            },
            webView.observe(\.url, options: [.new]) { [weak self] view, _ in
                Task { @MainActor [weak self] in
                    self?.refreshAddressAndTitle(for: tab.id, webView: view)
                }
            }
        ]
    }

    private static let maximumScreenshotCaptureAttempts = 3

    private static func captureWebViewSnapshot(of webView: WKWebView) async throws -> NSImage? {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<NSImage?, Error>) in
            autoreleasepool {
                webView.takeSnapshot(with: nil) { image, error in
                    autoreleasepool {
                        if let error {
                            continuation.resume(throwing: error)
                        } else {
                            continuation.resume(returning: image)
                        }
                    }
                }
            }
        }
    }

    private static func isVisuallyBlank(_ image: NSImage) -> Bool {
        var proposedRect = CGRect(origin: .zero, size: image.size)
        guard let cgImage = image.cgImage(forProposedRect: &proposedRect, context: nil, hints: nil),
              cgImage.width > 0,
              cgImage.height > 0 else {
            return true
        }

        let width = min(32, cgImage.width)
        let height = min(32, cgImage.height)
        let bytesPerRow = width * 4
        var pixels = [UInt8](repeating: 0, count: height * bytesPerRow)
        let rendered = pixels.withUnsafeMutableBytes { buffer -> Bool in
            guard let context = CGContext(
                data: buffer.baseAddress,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: bytesPerRow,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                    | CGBitmapInfo.byteOrder32Big.rawValue
            ) else {
                return false
            }
            context.interpolationQuality = .low
            context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard rendered else { return true }

        let firstPixel = Array(pixels.prefix(4))
        for offset in stride(from: 4, to: pixels.count, by: 4) {
            if (0..<4).contains(where: { abs(Int(pixels[offset + $0]) - Int(firstPixel[$0])) > 8 }) {
                return false
            }
        }
        return true
    }

    private func tabID(for webView: WKWebView) -> BrowserTabID? {
        tabIDsByWebView[ObjectIdentifier(webView)]
    }

    private func evaluatePolicy(
        _ request: BrowserNavigationAuthorizationRequest,
        tabID: BrowserTabID,
        webView: WKWebView,
        gate: BrowserNavigationPolicyGate
    ) {
        let requestID = UUID()
        let trackedGate = BrowserNavigationPolicyGate { [weak self, gate] shouldAllow in
            self?.pendingPolicyGates[tabID]?.removeValue(forKey: requestID)
            if self?.pendingPolicyGates[tabID]?.isEmpty == true {
                self?.pendingPolicyGates.removeValue(forKey: tabID)
            }
            gate.resolve(shouldAllow)
        }
        pendingPolicyGates[tabID, default: [:]][requestID] = trackedGate

        Task { @MainActor [weak self, trackedGate] in
            guard let self else {
                trackedGate.resolve(false)
                return
            }
            guard self.managedTabs[tabID]?.webView === webView,
                  let currentTab = self.tabStore.tab(id: tabID) else {
                self.completePolicyGate(tabID: tabID, requestID: requestID, allow: false)
                return
            }
            if currentTab.owner == .user {
                self.completePolicyGate(tabID: tabID, requestID: requestID, allow: true)
                return
            }

            let decision = await self.authorizeNavigation(request)
            let stillManaged = self.managedTabs[tabID]?.webView === webView
            let ownerIsUser = self.tabStore.tab(id: tabID)?.owner == .user
            self.completePolicyGate(
                tabID: tabID,
                requestID: requestID,
                allow: stillManaged && (ownerIsUser || decision == .allow)
            )
        }
    }

    private func completePolicyGate(tabID: BrowserTabID, requestID: UUID, allow: Bool) {
        guard let gate = pendingPolicyGates[tabID]?.removeValue(forKey: requestID) else { return }
        if pendingPolicyGates[tabID]?.isEmpty == true {
            pendingPolicyGates.removeValue(forKey: tabID)
        }
        gate.resolve(allow)
    }

    private func cancelPendingPolicyGates(for tabID: BrowserTabID) {
        let gates = pendingPolicyGates.removeValue(forKey: tabID)?.values ?? Dictionary<UUID, BrowserNavigationPolicyGate>().values
        for gate in gates {
            gate.resolve(false)
        }
    }

    private func pendingDialog(for requestID: UUID) -> BrowserDialogGate? {
        pendingDialogGates.values.lazy.compactMap { $0[requestID] }.first
    }

    @discardableResult
    private func finishDialog(
        _ gate: BrowserDialogGate,
        decision: BrowserDialogDecision,
        resolution: BrowserDialogResolution
    ) -> Bool {
        guard gate.resolve(decision) else { return false }
        let request = gate.request
        pendingDialogGates[request.tabID]?.removeValue(forKey: request.id)
        if pendingDialogGates[request.tabID]?.isEmpty == true {
            pendingDialogGates.removeValue(forKey: request.tabID)
        }
        pendingDialogs.removeAll { $0.id == request.id }
        onDialogResolved?(BrowserDialogResult(
            requestID: request.id,
            tabID: request.tabID,
            kind: request.kind,
            message: request.message,
            resolution: resolution
        ))
        return true
    }

    private func scheduleDialogTimeout(for gate: BrowserDialogGate) {
        let timeoutNanoseconds = UInt64(dialogDecisionTimeout * 1_000_000_000)
        gate.timeoutTask = Task { @MainActor [weak self, gate] in
            do {
                try await Task.sleep(nanoseconds: timeoutNanoseconds)
            } catch {
                return
            }
            guard let self else {
                gate.resolve(.dismiss)
                return
            }
            _ = self.finishDialog(gate, decision: .dismiss, resolution: .timedOut)
        }
    }

    private func dismissPendingDialogs(
        for tabID: BrowserTabID,
        resolution: BrowserDialogResolution
    ) {
        let gates = Array(pendingDialogGates[tabID]?.values ?? Dictionary<UUID, BrowserDialogGate>().values)
        for gate in gates {
            _ = finishDialog(gate, decision: .dismiss, resolution: resolution)
        }
    }

    private func sourceOrigin(for frame: WKFrameInfo, webView: WKWebView) -> BrowserOrigin? {
        frame.request.url.flatMap(BrowserOrigin.init(url:)) ?? webView.url.flatMap(BrowserOrigin.init(url:))
    }

    private func consumeExplicitNavigationPhase(
        for url: URL,
        in managedTab: ManagedBrowserTab
    ) -> BrowserNavigationCheckPhase? {
        let key = url.absoluteString
        guard let count = managedTab.explicitNavigationURLs[key], count > 0 else { return nil }
        if count == 1 {
            managedTab.explicitNavigationURLs.removeValue(forKey: key)
        } else {
            managedTab.explicitNavigationURLs[key] = count - 1
        }
        return .explicitNavigation
    }

    private func startLoadIfNeeded(_ tabID: BrowserTabID, destination: BrowserNavigationDestination) {
        guard tabStore.tab(id: tabID)?.loadState != .loading else { return }
        guard (try? tabStore.startNavigation(in: tabID, to: destination.url.absoluteString)) != nil else { return }
        setNavigationStarted(tabID, destination: destination)
    }

    private func setNavigationStarted(_ tabID: BrowserTabID, destination: BrowserNavigationDestination) {
        updateState(for: tabID) { state in
            state.address = destination.url.absoluteString
            state.progress = 0
            state.loadState = .loading
            state.loadError = nil
            state.navigationError = nil
        }
    }

    private func beginSnapshotNavigation(for managedTab: ManagedBrowserTab, origin: BrowserOrigin) {
        if managedTab.snapshotService == nil {
            managedTab.snapshotService = DOMSnapshotService(
                webView: managedTab.webView,
                expectedOrigin: origin.canonicalString
            )
        }
        managedTab.snapshotGeneration = managedTab.snapshotService?.navigationStarted(
            expectedOrigin: origin.canonicalString
        )
    }

    /// Records that `origin` passed destination authorization for this tab.
    /// Only agent-owned authorization counts: after a user takeover the tab
    /// can hold privately addressed content the agent never received a grant
    /// for, and that content must not become screenshot-eligible.
    private func noteAuthorizedFrameOrigin(
        _ origin: BrowserOrigin,
        tabID: BrowserTabID,
        managedTab: ManagedBrowserTab,
        resetsFrameWorld: Bool
    ) {
        guard tabStore.tab(id: tabID)?.owner == .agent else { return }
        if resetsFrameWorld {
            // A new main-frame document replaces every frame the old one held.
            managedTab.authorizedFrameOrigins = [origin.canonicalString]
        } else {
            managedTab.authorizedFrameOrigins.insert(origin.canonicalString)
        }
    }

    /// Refuses a screenshot when the document embeds frame content from an
    /// origin that never passed authorization. The navigation delegates are
    /// the primary boundary; this scan is the sink-side check that keeps
    /// unauthorized frame origins out of model-visible media even when a
    /// frame element was created outside an agent-authorized load (for
    /// example during a user takeover, or a denied frame whose element
    /// remains in the DOM pointing at the refused destination).
    private func assertFrameOriginsAuthorized(
        for managedTab: ManagedBrowserTab,
        webView: WKWebView
    ) async throws {
        let scannedOrigins = try await Self.scannedFrameOrigins(of: webView)
        let mainOrigin = webView.url.flatMap(BrowserOrigin.init(url:))?.canonicalString
        for scannedOrigin in scannedOrigins {
            // A null (opaque) origin such as about:blank or srcdoc inherits
            // its creator's origin and cannot reach further than the approved
            // outer document already can.
            guard scannedOrigin != Self.nullOriginMarker else { continue }
            if scannedOrigin == mainOrigin { continue }
            guard managedTab.authorizedFrameOrigins.contains(scannedOrigin) else {
                throw WebKitBrowserEngineError.unapprovedFrameOrigin(origin: scannedOrigin)
            }
        }
    }

    /// Read-only frame inventory of the committed document. Frame `src`
    /// attributes are readable from the host process regardless of the
    /// frame's own origin, and the resolved origins never leave it.
    private static func scannedFrameOrigins(of webView: WKWebView) async throws -> [String] {
        let script = """
        (function() {
          var origins = [];
          var frames = document.querySelectorAll('iframe, frame');
          for (var i = 0; i < frames.length; i++) {
            var raw = frames[i].getAttribute('src');
            try {
              origins.push(new URL(raw || '', document.baseURI).origin);
            } catch (e) {
              origins.push(null);
            }
          }
          return JSON.stringify(origins);
        })()
        """
        let result = try await webView.evaluateJavaScript(script)
        guard let json = result as? String,
              let data = json.data(using: .utf8),
              let decoded = try? JSONDecoder().decode([String?].self, from: data) else {
            throw WebKitBrowserEngineError.screenshotUnavailable
        }
        return decoded.compactMap { $0 ?? Self.nullOriginMarker }
    }

    private static let nullOriginMarker = "null"

    private func recordNavigationFailure(
        _ tabID: BrowserTabID,
        error: BrowserControlError,
        message: String
    ) {
        if tabStore.tab(id: tabID)?.loadState == .loading {
            try? tabStore.failNavigation(in: tabID, reason: message)
        }
        updateState(for: tabID) { state in
            state.loadState = tabStore.tab(id: tabID)?.loadState ?? state.loadState
            state.loadError = message
            state.navigationError = error
            if case .loading = state.loadState {
                state.loadState = .failed(reason: message)
            }
            state.progress = 0
        }
    }

    /// WebKit reports the load a newer one replaced as cancelled, after the
    /// newer one began. That report says nothing about the current load.
    private func isSupersededCancellation(
        _ error: NSError, navigation: WKNavigation?, in managedTab: ManagedBrowserTab
    ) -> Bool {
        guard error.domain == NSURLErrorDomain, error.code == NSURLErrorCancelled else { return false }
        if let active = managedTab.activeNavigationURL,
           let failed = error.userInfo[NSURLErrorFailingURLErrorKey] as? URL,
           failed.absoluteString != active {
            return true
        }
        guard let requested = managedTab.requestedNavigation, let navigation else { return false }
        return navigation !== requested
    }

    private func recordWebKitFailure(_ error: Error, navigation: WKNavigation?, for webView: WKWebView) {
        guard let tabID = tabID(for: webView) else { return }
        if let managedTab = managedTabs[tabID],
           isSupersededCancellation(error as NSError, navigation: navigation, in: managedTab) { return }
        dismissPendingDialogs(for: tabID, resolution: .engineFailure)
        let nsError = error as NSError
        let reason: BrowserNavigationFailureReason
        if nsError.code == NSURLErrorCancelled {
            reason = .cancelled
        } else if nsError.domain == NSURLErrorDomain, nsError.code == NSURLErrorServerCertificateUntrusted {
            reason = .tls
        } else {
            reason = .transport
        }
        let message: String
        switch reason {
        case .cancelled:
            message = "Navigation was cancelled."
        case .tls:
            message = "The page could not establish a trusted TLS connection."
        case .serverResponse:
            message = "The server could not complete the request."
        case .transport:
            message = "The page could not be reached."
        case .unknown:
            message = "The page could not be loaded."
        }
        if tabStore.tab(id: tabID)?.loadState == .loading {
            try? tabStore.failNavigation(in: tabID, reason: message)
        }
        managedTabs[tabID]?.pendingResponseOrigins.removeAll()
        managedTabs[tabID]?.explicitNavigationURLs.removeAll()
        managedTabs[tabID]?.activeNavigationURL = nil
        managedTabs[tabID]?.requestedNavigation = nil
        updateState(for: tabID) { state in
            state.loadState = tabStore.tab(id: tabID)?.loadState ?? state.loadState
            state.progress = 0
            state.loadError = message
            if case .blockedNavigation = state.navigationError {
                return
            }
            state.navigationError = .navigationFailure(reason: reason)
        }
    }

    private func refreshAddressAndTitle(for tabID: BrowserTabID, webView: WKWebView) {
        guard managedTabs[tabID] != nil else { return }
        let address = webView.url?.absoluteString
        let title = webView.title
        updateState(for: tabID) { state in
            if let address { state.address = address }
            if let title { state.title = title }
        }
    }

    private func refreshStoredTabState(_ tabID: BrowserTabID) {
        guard let tab = tabStore.tab(id: tabID) else { return }
        updateState(for: tabID) { state in
            state.address = tab.address
            state.title = tab.title
            state.loadState = tab.loadState
        }
    }

    private func updateState(
        for tabID: BrowserTabID,
        _ update: (inout BrowserEngineTabState) -> Void
    ) {
        guard var state = tabStates[tabID] else { return }
        update(&state)
        tabStates[tabID] = state
    }
}

extension WebKitBrowserEngine: WKNavigationDelegate {
    // The delegate conformance is explicit so its callback surface remains visible to review.
}

extension WebKitBrowserEngine: WKUIDelegate {
    // The UI delegate conformance is explicit so popup routing stays at the engine boundary.

    // Page permissions (ZP-14). Only the classes WKUIDelegate can intercept are
    // here; the rest have no hook (see `SitePermissionClassifier`). Every path
    // answers `.grant` or `.deny`, never `.prompt`, so WebKit's own prompt and
    // the system TCC prompt are reached only after an explicit app-level allow.

    public func webView(
        _ webView: WKWebView,
        requestMediaCapturePermissionFor origin: WKSecurityOrigin,
        initiatedByFrame frame: WKFrameInfo,
        type: WKMediaCaptureType,
        decisionHandler: @escaping @MainActor @Sendable (WKPermissionDecision) -> Void
    ) {
        routeSitePermission(
            webView: webView,
            origin: origin,
            classes: SitePermissionClassifier.classes(forCapture: type),
            decisionHandler: decisionHandler
        )
    }

    /// macOS 27 only. On macOS 14 through 26 the app has no usage string for
    /// location, so WebKit fails the request without a prompt.
    @available(macOS 27.0, *)
    @objc(webView:requestGeolocationPermissionForOrigin:initiatedByFrame:decisionHandler:)
    public func webView(
        _ webView: WKWebView,
        requestGeolocationPermissionFor origin: WKSecurityOrigin,
        initiatedByFrame frame: WKFrameInfo,
        decisionHandler: @escaping @MainActor @Sendable (WKPermissionDecision) -> Void
    ) {
        routeSitePermission(
            webView: webView,
            origin: origin,
            classes: SitePermissionClassifier.geolocation,
            decisionHandler: decisionHandler
        )
    }

    private func routeSitePermission(
        webView: WKWebView,
        origin: WKSecurityOrigin,
        classes: [SitePermissionClass],
        decisionHandler: @escaping @MainActor @Sendable (WKPermissionDecision) -> Void
    ) {
        let decision = SingleShotPermissionDecision { allow in
            Self.deliverOnMain { decisionHandler(allow ? .grant : .deny) }
        }
        guard let tabID = tabID(for: webView), managedTabs[tabID] != nil else {
            decision.resolve(false)
            return
        }
        handleSitePermissionRequest(
            SitePermissionRequest(
                tabID: tabID,
                requestingOrigin: SitePermissionClassifier.origin(
                    scheme: origin.protocol, host: origin.host, port: origin.port),
                topLevelOrigin: webView.url.flatMap(BrowserOrigin.init(url:)),
                classes: classes
            ),
            decision: decision
        )
    }

    /// The seam tests drive without WebKit objects.
    func handleSitePermissionRequest(
        _ request: SitePermissionRequest,
        decision: SingleShotPermissionDecision
    ) {
        sitePermissions.decide(request, decision: decision)
    }

    private nonisolated static func deliverOnMain(_ work: @escaping @MainActor @Sendable () -> Void) {
        if Thread.isMainThread {
            MainActor.assumeIsolated(work)
        } else {
            Task { @MainActor in work() }
        }
    }
}
