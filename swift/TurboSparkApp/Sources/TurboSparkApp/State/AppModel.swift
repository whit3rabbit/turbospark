import AppKit
import Combine
import Foundation
import SwiftUI
import TurboSpark
import OpenKind
import ComputerUseKit

/// Primary application model and state coordinator for the TurboSpark macOS
/// application.
///
/// **THIS FILE IS PUBLISHED STATE AND THE LIFECYCLE THAT OWNS IT, AND
/// NOTHING ELSE.** That is the package's own convention (`swift/CLAUDE.md`),
/// and the base file had drifted to 863 lines by growing accessors rather
/// than extensions. The nested vocabulary is in `AppModel+Types`, the
/// `can*` predicates in `AppModel+Gating`, the reasoning-level accessors in
/// `AppModel+Reasoning`, the guardrails resolution in `AppModel+Guardrails`,
/// and the selected-chat accessors moved into `AppModel+Chat` beside the
/// chat operations that call them. What stays here is what an extension
/// cannot hold anyway: stored properties.
@MainActor
public final class AppModel: ObservableObject {
    /// Per-turn file checkpoints shown above each turn (`AppModel+Checkpoints`).
    /// Its own observable so a capture redraws only the divider rows.
    let turnCheckpoints = TurnCheckpointIndex()
    /// Currently active navigation section in the main window.
    var audioSummaryInFlight = false
    /// Whether `audioWorkspace` has been built. The eject coordinator asks
    /// before it reads the workspace, because reading a lazy property builds it
    /// (it loads the audio library), and a launch with no audio use must not.
    var audioWorkspaceCreated = false
    lazy var audioWorkspace: AudioWorkspaceController = {
        let workspace = AudioWorkspaceController(installService: libraryState.service)
        audioWorkspaceCreated = true
        workspace.externalCaptureActive = { [weak self] in self?.voiceCallActive == true }
        workspace.onResidentModelChanged = { [weak self] in
            self?.ejectCoordination?.coordinator.scheduleRefresh()
        }
        workspace.installHandler = { [weak self] profile, acknowledged, library in
            self?.enqueueAudioDownload(profile: profile, acknowledged: acknowledged, library: library) ?? false
        }
        workspace.downloadStatus = { [weak self] in self?.audioDownload(for: $0)?.status }
        workspace.modelMoving = { [weak self] in self?.isMoving(path: $0) == true }
        workspace.deleteBlockedReason = { [weak self, weak workspace] alias in
            self?.audioDeleteBlockedReason(alias: alias, path: workspace?.installedPaths[alias])
        }
        workspace.installingAlias = { [weak self] in self?.installingAlias }
        workspace.onInstalledModelsChanged = { [weak self] _ in self?.audioInstalledModelsDidChange() }
        workspace.defaultInstallLibrary = { [weak self] in
            self?.installDestinations.libraryForInstall(selection: nil)
        }
        // Only models that can load now (requirement 3.3), through the gate.
        workspace.availableChatModels = { [weak self] in
            self?.loadableModels.filter { $0.modality == "text" } ?? []
        }
        workspace.selectedChatModel = { [weak self] in
            self?.selected
        }
        workspace.selectChatModel = { [weak self] model in
            self?.requestLoad(model)
        }
        workspace.summaryAvailable = { [weak self] in
            self?.canSummarizeAudio == true || (self?.loadableModels.contains(where: { $0.modality == "text" }) == true)
        }
        workspace.summaryHandler = { [weak self] item, targetModel, progress in
            guard let self else { throw CancellationError() }
            return try await self.summarizeAudioTranscript(item, targetModel: targetModel, progress: progress)
        }
        workspace.promptHandler = { [weak self] system, user, targetModel, progress in
            guard let self else { throw CancellationError() }
            return try await self.runAudioPrompt(system: system, user: user, targetModel: targetModel, progress: progress)
        }
        forwardAudioUnloadChanges(from: workspace)
        return workspace
    }() {
        // Tests swap in their own controller; it must drive the top bar too.
        didSet { forwardAudioUnloadChanges(from: audioWorkspace) }
    }
    /// See `forwardAudioUnloadChanges(from:)`.
    var audioUnloadObserver: AnyCancellable?
    lazy var humanizeWorkspace: HumanizeController = {
        let controller = HumanizeController()
        // The loadable list, not `installed`: a Humanizer on a drive that is away
        // cannot be opened, and "not installed" would offer to download it again.
        controller.installedPath = { [weak self] in
            self?.loadableModels.first { $0.alias == HumanizeController.modelAlias }?.path
        }
        controller.notConnectedStatement = { [weak self] in
            self?.notConnectedStatement(forAlias: HumanizeController.modelAlias)
        }
        controller.installHandler = { [weak self] in
            self?.installModel(alias: HumanizeController.modelAlias)
        }
        controller.modelMoving = { [weak self] in self?.isMoving(path: $0) == true }
        controller.baseOptions = { [weak self] in
            var options = OpenOptions()
            guard let self else { return options }
            options.powerProfile = self.runtimeOptions.powerProfile.powerProfile
            options.loadGuard = self.activeLoadGuard
            return options
        }
        return controller
    }()
    lazy var vectorizeWorkspace: VectorizeController = {
        let controller = VectorizeController()
        controller.trunkPath = { [weak self] in
            self?.loadableModels.first { $0.alias == VectorizeController.modelAlias }?.path
        }
        // The tower is an add-on, so it is never in the loadable list. The
        // same live-availability rule, read from `installed`.
        controller.towerPath = { [weak self] in
            guard let self else { return nil }
            return self.installed.first {
                $0.alias == VectorizeController.towerAlias
                    && LoadableModelList.availability(of: $0, live: self.libraryState.allInstalled) == .available
            }?.path
        }
        controller.notConnectedStatement = { [weak self] in
            self?.notConnectedStatement(forAlias: VectorizeController.modelAlias)
                ?? self?.notConnectedStatement(forAlias: VectorizeController.towerAlias)
        }
        controller.installHandler = { [weak self] alias in self?.installModel(alias: alias) }
        controller.modelMoving = { [weak self] in self?.isMoving(path: $0) == true }
        controller.baseOptions = { [weak self] in
            var options = OpenOptions()
            guard let self else { return options }
            options.powerProfile = self.runtimeOptions.powerProfile.powerProfile
            options.loadGuard = self.activeLoadGuard
            return options
        }
        return controller
    }()
    @Published public var activeSection: AppNavigationSection = .chat {
        willSet {
            // OC-05: one observer for every writer. See AppModel+NavigationHistory.
            navigationStateWillChange(
                from: NavigationEntry(section: activeSection, chatID: selectedChatID))
        }
    }
    /// Back/forward stack over section and chat switches (OC-05).
    @Published var navigationHistory = NavigationHistory()
    var navigationFlushScheduled = false
    /// Sub-modes listed in a section's panel beside the rail (Gotcha 17).
    /// Held here rather than in the pane's `@State` because the panel and the
    /// rail's fallback menu set them while the pane reads them; the pane no
    /// longer draws its own switcher, so there is one control per choice.
    @Published var imagesMode: ImagesWorkspaceMode = .create
    @Published var installedModelKind: InstalledModelKind = .text
    @Published var apiWorkspaceTab: APIWorkspaceTab = .text

    /// Attachment currently shown in the right-hand preview pane, if any.
    ///
    /// Non-nil is what makes the preview pane visible; there is no second
    /// visibility flag that could disagree with it.
    @Published public var previewAttachmentID: UUID? = nil

    /// Artifact currently shown in the right-hand artifact panel, if any.
    ///
    /// Same one-flag rule as `previewAttachmentID`. The three right-column
    /// claimants clear each other in their setters
    /// (`AppModel+ArtifactPanel`), never by ordering in a view.
    @Published public var openArtifactID: UUID? = nil

    /// Inline HTML preview from a chat fence's "Preview" click.
    ///
    /// Bytes in MEMORY and never persisted: the artifact archive stores paths
    /// and metadata rather than bytes (`AppArtifact`), and a fence is not a
    /// file on disk at all. Ghost chats keep their ghosting for free -- there
    /// is nothing on disk to seal or leak. Mutate only through
    /// `openHTMLPreview`/`dismissHTMLPreview` so the claimant invariant
    /// holds.
    @Published public var htmlPreview: ArtifactHTMLPreview? = nil

    /// Network grants for the sandboxed web panel, by grant key.
    ///
    /// In-memory on purpose: a grant survives a panel close within the
    /// session but a relaunch asks again, which is the safe direction for a
    /// switch whose whole job is to be deliberate. Keys are namespaced by
    /// source (`artifact:` + contentKey, `html:` + content hash) so a rewritten
    /// file or an edited fence never inherits the old grant.
    ///
    /// `@Published` is load-bearing: the panel banner and webview read this
    /// through the observed model, so a grant written without a publish
    /// would leave the banner up and the page offline until an unrelated
    /// property happened to change.
    @Published var artifactNetworkGrants: [String: Bool] = [:]

    /// Artifacts whose panel has already auto-opened.
    ///
    /// `AppArtifact.upsert` keeps ids stable across rewrites precisely so
    /// this set stays honest: a file rewritten three times pops the panel
    /// once, not once per write.
    var autoOpenedArtifactIDs: Set<UUID> = []

    /// New-chat suggestion dismissals, per chat, in memory.
    ///
    /// On the model rather than the banner's own `@State` because the
    /// banner sits in the transcript's LazyVStack: row state is discarded
    /// when it scrolls away, and a dismissal that un-dismisses on the way
    /// back down reads as a banner the user cannot get rid of.
    @Published var dismissedNewChatSuggestionChatIDs: Set<UUID> = []

    // Model management
    /// Models currently installed locally on disk.
    @Published public var installed: [InstalledModel] = []
    /// Model libraries: which are connected, link speed, free space, every
    /// installed row including offline ones, and add-library offers. `installed`
    /// above stays the available-only list the pickers read. Not `@Published`
    /// here on purpose: views that show library state observe this object
    /// directly, so a mount does not redraw every screen.
    var libraryState = LibraryState()
    /// Reads the engine's available-only installed list. A seam: the app suites
    /// link the release engine, which cannot be given a library to list, so a test
    /// answers from its fake service the way the engine answers from its registry.
    var catalogInstalledReader: () throws -> [InstalledModel] = { try TurboSparkCatalog.installed() }
    /// Classifies an additional model scan folder before `refreshModels()` walks
    /// it (task 6.12). A seam: a test marks a real temp folder as being on an
    /// unplugged drive and checks that nothing in it is listed.
    var scanFolderStatusReader: @Sendable (String) -> ScanFolderStatus = {
        ModelStorageManager.scanFolderStatus($0)
    }
    /// Reads This Mac's free space for the install gate and the destination menu.
    /// A seam: a test cannot make the boot disk full or empty.
    var thisMacFreeSpaceReader: () -> UInt64? = { ModelInstallGate.freeSpaceOnThisMac() }
    /// Re-reads `installed` when the library list changes, so it follows mounts,
    /// unmounts and renames (task 6.8, `LoadableModels.swift`). Started with
    /// library monitoring, cancelled by `shutdown()`.
    var installedListFollower: AnyCancellable?
    /// A reload is already waiting for the main actor: further changes join it.
    var installedReloadScheduled = false
    /// A warned model the user chose and has not yet answered for: the one
    /// "Load anyway" question (task 6.7). Presented once, at the window root
    /// (`LoadAnywayConfirmation`); set only by `requestLoad`.
    @Published var pendingLoadConfirmation: PendingLoadConfirmation?
    /// Told, right before the engine open begins, which model it is for. A test
    /// seam: a real open needs a multi-gigabyte install, and what these cases
    /// assert is WHETHER a path started one.
    var loadObserver: ((InstalledModel) -> Void)?
    /// Install ids of the rows a delete or a remove-from-list is running on.
    /// The engine call can take minutes on a large model, so the row's Delete is
    /// disabled meanwhile and a second request for the same row is refused.
    @Published var modelsBeingChanged: Set<String> = []
    /// The model move in flight, from the moment it starts until it ends in ANY way
    /// (task 6.11, `AppModel+Moves.swift`). `isInstallOrMoveRunning` reads it.
    @Published var activeMove: MoveProgress?
    /// The move sheet on screen. Hosted by the Installed Models list and the Audio
    /// picker, which present it for their own kinds of model.
    @Published var moveSheet: ModelMoveSheetModel?
    /// The model the last move put somewhere else, for the screens that remember
    /// a model by path (the Installed Models list keeps its own selected path).
    @Published var lastMovedModel: MovedModelEvent?
    /// Bookkeeping a move needs that no view reads.
    var moveDriver = MoveDriverState()
    /// How the move asks what holds a model. Live by default; a test replaces the
    /// readers it cannot build (a loaded session needs a multi-gigabyte model).
    var moveHolderProbe = MoveHolderProbe()
    /// The size of a model folder the listing does not record. Blocking: it walks
    /// the folder, so the sheet calls it off the main actor.
    var modelSizeReader: @Sendable (String) -> UInt64 = { ModelStorageManager.directorySize(at: $0) }
    /// Reads the engine's image installs, which a move re-reads to find where the
    /// image went. A seam: the app suites link the release engine.
    var imageInstalledReader: () throws -> [ImageInstalledModel] = { try TurboSparkCatalog.imageInstalled() }
    /// Hands a moved model's per-model state (favorite, tags, notes, nickname and
    /// reasoning default) to its new install id: the old id, the new id and the path
    /// the model had BEFORE the move. A seam so a test can see exactly what the move
    /// passed; `ModelOrganizationStoreTests` pin what the store does with it.
    var metadataRekey: (String, String, String?) -> Void = { old, new, legacyPath in
        ModelOrganizationStore.shared.rekey(from: old, to: new, legacyPath: legacyPath)
    }
    /// The least time between two progress figures the sheet is told about.
    var moveProgressInterval: TimeInterval = 0.1
    /// How long a move waits for the library listing after it ended before it says
    /// how. A listing that hangs on a pulled drive must not hold the answer back.
    var moveRefreshPatience: Duration = .seconds(3)
    /// The one-time conversion of a store a past Move Store moved. Created when
    /// library monitoring starts, never at `init`.
    var moveStoreMigration: MoveStoreMigration?
    /// Lets a drive with loaded models eject in one action, and ends the
    /// sessions of a drive pulled without ejecting (tasks 5.11 and 5.12).
    /// Created with library monitoring, dropped by `shutdown()`.
    var ejectCoordination: LibraryEjectCoordination?
    /// Posts the one info toast that announces an add-library offer when it
    /// becomes the offer on screen (task 6.6). `LibraryState` has no toast
    /// reference by design, so the trigger lives here. Created with library
    /// monitoring, dropped by `shutdown()`.
    var libraryOfferAnnouncer: LibraryOfferAnnouncer?
    /// How many releases for an eject are in progress. While it is above zero
    /// nothing may start a model turn on the chat session (`isEjecting`).
    var ejectHoldCount = 0
    /// Where each audio model attached to the running server was loaded from,
    /// by the id the server serves it under. The server reports only ids, and
    /// the eject coordinator needs the path to know which drive holds it.
    @Published var serverAudioModelPaths: [String: String] = [:]
    /// Catalog entries available for download.
    @Published public var catalog: [CatalogEntry] = []
    /// Valid image-generation installs, separate from text model rows.
    @Published public var imageModels: [ImageInstalledModel] = []
    /// Curated image sources available for download.
    @Published public var imageCatalog: [ImageCatalogEntry] = []
    /// Currently selected installed model.
    @Published public var selected: InstalledModel?
    /// Active TurboSpark session when a model is loaded.
    @Published public var session: TurboSparkSession? {
        // App grants were given while one model was driving; a different
        // model (maybe without vision) must ask again.
        didSet {
            if oldValue !== session, !computerUseSessions.isEmpty { revokeAllComputerUseGrants() }
            // A chat model that becomes the chosen decider needs no second copy.
            if oldValue !== session, voiceCallDeciderModelID != nil { syncVoiceCallDecider() }
        }
    }
    /// Whether a model is currently being loaded into memory.
    @Published public var opening: Bool = false
    /// Custom filesystem path entered for manual model loading.
    @Published public var modelPathText: String = ""
    /// Routes the composer to the native image session for the selected image install.
    @Published public var imageModeEnabled: Bool = false
    /// Explicit image install path. Image installs are not text catalog rows,
    /// so an empty value must never fall back to the selected text model.
    @Published public var imageModelPathText: String = ""
    /// Image installs the app manages (the shared store). The rest of
    /// `imageModels` was found by scanning the user's additional model
    /// folders, which the app never installed and must not delete.
    var managedImageModels: [ImageInstalledModel] = []
    /// Image installs found in the additional model folders by the last scan.
    var scannedImageModels: [ImageInstalledModel] = []
    /// Empty means choose a fresh random seed for each new request.
    @Published public var imageSeedText: String = ""
    /// Multiple outputs run serially under one admission, keeping batch-one memory use.
    @Published public var imageCount: Int = 1
    /// Output geometry is selected independently of the install's default dimensions.
    @Published var imageResolution: ImageResolutionPreset = .square1024
    /// Image style chosen in the composer pickers; nil means "None".
    @Published public var imageStyleID: String?
    /// The style whose text is currently inserted in the draft. Diverges from
    /// `imageStyleID` once a generation consumes the draft: the menu keeps the
    /// last choice while the composer no longer carries its text.
    @Published public var appliedImageStyleID: String?
    /// LoRAs for the next image, in order of choosing. Each model has its own,
    /// kept while another is selected.
    @Published var imageLoRASelections: [ImageLoRAModel: [ImageLoRA]] = [:]
    @Published public var imageBatchIndex: Int = 0
    @Published public var imageBatchCount: Int = 0
    /// The current image job is intentionally transient. A relaunch never
    /// restores an interrupted generation as completed; saved PNGs and chat
    /// artifacts are the durable record.
    @Published public var imageJob: AppImageJob?
    var imageSession: (any ImageGenerationSession)?
    var imageSessionPath: String?
    @Published public var serverImageAttachedModel: ImageInstalledModel?
    @Published public var serverImageProgress: String = "Idle"
    var serverImageTasks: [UInt64: Task<Void, Never>] = [:]
    @Published public var serverSpeechAttachedModel: AudioInstalledRecord?
    @Published public var serverSpeechProgress: String = "Idle"
    var serverSpeechTasks: [UInt64: Task<Void, Never>] = [:]
    /// The seam tests use to answer a speech request without a model.
    var serverSpeechSynthesizer: ServerSpeechSynthesizer = AppModel.synthesizeServerSpeech
    var imageGenerationTask: Task<Void, Never>?
    var imageInstallTask: Task<Void, Never>?
    @Published public var isInstallingImageModel: Bool = false
    @Published public var imageInstallAlias: String?
    @Published public var imageInstallStage: String?
    @Published public var imageInstallProgressFraction: Double?
    /// The in-process HTTP server, when one is running.
    ///
    /// It serves ALREADY-OPEN models rather than opening its own, and holds
    /// each one alive independently of whoever else has a reference. So a
    /// server can outlive `session`, and every site that clears `session`
    /// calls `detachChatSessionFromServer()` first -- otherwise the model
    /// stays resident and served with nothing in the Chat pane still showing
    /// it as loaded. That is `swift/CLAUDE.md` Gotcha 26 in its multi-model
    /// form: it used to be `stopServer()`, which is now the wrong tool
    /// (stopping a whole server to unload one of its models).
    @Published public var server: TurboSparkServer?
    @Published public var typeSafeServer: OpenKindServer?
    @Published public var typeSafeBusy = false
    @Published public var typeSafePort = "18080"
    /// One launch-time provisioning feeds both the field and the failure flag
    /// below, so the daemon always starts authenticated by default. The key is
    /// a fresh in-memory one unless the user opted in to Keychain storage,
    /// in which case the Keychain is read here and only then.
    private static let initialTypeSafeKeyRead = TypeSafeKeychain.initialKey(
        useKeychain: TypeSafeKeychain.isKeychainEnabled())
    /// Whether the TypeSafe key is remembered in the Keychain. Off until the
    /// user turns it on (`setTypeSafeKeyInKeychain`).
    @Published public var typeSafeKeyInKeychain = TypeSafeKeychain.isKeychainEnabled()
    @Published public var typeSafeAPIKeyInput = AppModel.initialTypeSafeKeyRead.key
    /// True when the launch-time Keychain read failed (locked or denied): the
    /// empty field then means "unknown", so Start must not delete the item.
    var typeSafeKeyLoadFailed = AppModel.initialTypeSafeKeyRead.loadFailed
    @Published public var typeSafeHealth = "Stopped"
    @Published public var typeSafeModels: [LocalModel] = []
    @Published public var typeSafeError: String?
    /// Whether `startServer()`/`stopServer()` is in flight.
    @Published public var serverBusy: Bool = false
    /// Why the last start failed, until the next start begins.
    ///
    /// The failure toast fades, and the menu bar panel opened afterwards
    /// would otherwise show a plain "Stopped" for a server that refused to
    /// bind, with nothing saying why or what to try.
    @Published public var serverStartFailure: String?
    /// A stop pressed while a start was still binding (state#28).
    ///
    /// `server` is published only after the awaited bind, so `stopServer()`
    /// found nil and returned -- leaving a server listening that the UI
    /// showed as stopped. The start path checks this before publishing.
    var serverStopRequested = false
    /// Bearer / `x-api-key` value to require on the server, or empty for no
    /// auth. Read at `startServer()` time, not persisted: a key typed for
    /// one session sharing a machine is not something to write to disk by
    /// default.
    @Published public var serverAPIKeyInput: String = ""
    /// True when the launch-time Keychain read failed (locked or denied): the
    /// empty field then means "unknown", so persist must not delete the item.
    var serverKeyLoadFailed = false
    /// Whether the server key is remembered in the Keychain. Off for a new
    /// install, on for someone who already had a key stored
    /// (`ServerKeychain.resolveOptIn`), changed by `setServerKeyInKeychain`.
    @Published public var serverKeyInKeychain = false
    /// The port to ask for, or 0 to let the OS choose.
    ///
    /// 0 is the default because nothing needs a fixed one to work: the pane
    /// shows the bound address and it is one click to copy. A user pins one
    /// when something ELSE holds the number -- a config file, a shell
    /// profile, a teammate's notes -- and then a changing port is the bug.
    @Published public var serverHost = "127.0.0.1"
    @Published public var serverCaptureText = false
    @Published public var serverPortIsValid = true
    @Published public var serverFavorites: [ServerFavorite] = []
    @Published public var serverLive = ServerLiveHistory()
    @Published public var serverPinnedPort: UInt16 = 0
    /// The embedding model (a pinned alias or a model directory) chosen in
    /// the API Embeddings tab. Persisted, and attached again after every
    /// server start.
    @Published public var serverEmbeddingModelInput: String = ""
    /// The id the server gave each attached embedding argument. For a folder
    /// that is its last path component, so the argument alone cannot tell
    /// whether it is attached.
    @Published var serverEmbeddingIDsByArgument: [String: String] = [:]
    /// An embedding attach is crossing the C ABI. A first Core ML load takes
    /// tens of seconds and `TurboSparkServer` holds its lock throughout, so
    /// the poll skips its ticks until it returns rather than block the main
    /// thread on that lock.
    @Published public var serverEmbeddingAttachInFlight = false
    /// The same, for an audio model. Separate because the Embeddings pane
    /// shows its own progress from the flag above.
    @Published var serverAudioAttachInFlight = false
    /// Either attach holds the server's lock: nothing on the main thread may
    /// call the server until it returns.
    var serverAttachHoldsLock: Bool { serverEmbeddingAttachInFlight || serverAudioAttachInFlight }
    /// The seam tests use to attach without a model.
    var serverAudioAttach: @Sendable (TurboSparkServer, String, String) throws -> String = {
        try $0.attachAudioModel($1, task: $2)
    }
    /// A Stop pressed during either attach, applied when it returns.
    /// Kept apart from `serverStopRequested`, which belongs to the start
    /// path (state#53).
    var serverStopAfterAttach = false
    /// Hugging Face mirror endpoint override ($HF_ENDPOINT), e.g. https://hf-mirror.com.
    @Published public var hfEndpointInput: String = ""
    /// What the running server last reported: bound host and port, attached
    /// models, auth state, uptime.
    ///
    /// **PUBLISHED RATHER THAN READ PER BODY.** `TurboSparkServer.info()`
    /// takes a lock, crosses the C ABI and decodes JSON; a SwiftUI body runs
    /// far more often than a server changes. `refreshServerInfo()` is the
    /// only writer, called when something changed it and once per poll tick
    /// for the uptime.
    @Published public var serverInfo: ServerInfo?
    /// Whether the last `info()` failure has already been reported (state#86).
    ///
    /// The poll runs at 2 Hz, so a server that has genuinely gone away would
    /// otherwise raise the same banner twice a second for as long as the pane
    /// is open.
    var serverInfoErrorReported = false
    /// Sessions the server is holding, by the model id it serves them under.
    ///
    /// A model attached from the Server pane has its session here and
    /// NOWHERE else in the app, so this is what keeps it alive -- and
    /// removing an entry is half of what frees it, the server's own detach
    /// being the other half. The chat model appears here too when it is
    /// being served, and is the one entry `session` also holds.
    @Published public var serverAttachedSessions: [String: TurboSparkSession] = [:]
    /// The rolling window behind the Server pane's charts.
    @Published public var serverMetrics = ServerMetricsStore()
    /// The console's own buffer, bounded.
    @Published public var serverEventLog: [ServerEvent] = []
    /// Drains the server's event ring while one is running. Not `@Published`:
    /// nothing draws it, and republishing on every tick would re-render the
    /// pane for a timer identity nobody reads.
    var serverPollTimer: Timer?
    /// Whether to display the menu bar status extra icon in macOS menu bar.
    @Published public var showMenuBarItem: Bool = true
    /// Whether fans pinned through the status bar's ThermalForge control
    /// stay pinned when the app quits. Mirrored onto
    /// `FanController.keepFansPinnedOnQuit` at load, because the quit path
    /// cannot consult the debounced settings write.
    @Published public var keepFansPinnedOnQuit: Bool = false
    /// Whether the server automatically starts when the app launches.
    @Published public var serverAutoStartOnLaunch: Bool = false
    /// Whether the server keeps running in the background when the main window is closed.
    @Published public var keepServerRunningInBackground: Bool = true

    /// Current UI interaction mode (Chat vs Projects / Coding).
    @Published public var interactionMode: AppInteractionMode = .chat
    /// OC-02: per-event notification toggles and sounds. Persisted in
    /// `MacAppSettings`; everything is off until the user turns it on.
    @Published var attentionPreferences = AttentionPreferences()
    /// OC-02: the one owner of attention notifications. Holds no system
    /// state until the user opts in from Settings.
    var attentionCenter = AppNotificationCenter()
    var attentionActivationObserver: NSObjectProtocol?
    /// Chats whose turn ended in an error this tail, so the finish cue is
    /// not also sent for them.
    var attentionErroredChats: Set<UUID> = []
    /// OC-08: whether voice call mode is offered (Call button, menu item).
    /// Off by default and persisted in `MacAppSettings`. Turning it off ends
    /// a live call. Nothing about a call exists until the user presses Call.
    @Published var voiceCallEnabled = false {
        didSet {
            if !voiceCallEnabled, voiceCallBuilt { voiceCall.end() }
        }
    }
    /// OC-08: auto-send of a voice utterance after a local decider allows it.
    /// Off by default. Needs `voiceCallEnabled` and a loaded local model.
    @Published var voiceCallAutoSendEnabled = false
    /// The installed model (`installId`) that answers the auto-send check, or
    /// nil for Automatic (the loaded chat model).
    @Published var voiceCallDeciderModelID: String?
    /// The call's microphone by Core Audio UID, or nil for the system default.
    @Published var voiceCallMicrophoneUID: String?
    /// The call's voice, echo cancellation and persona mode.
    @Published var voiceCallVoice = VoiceCallVoiceSettings()
    /// The chat a persona call is running on, nil when none. In memory
    /// only: persona mode lasts one call (`AppModel+VoiceCallPersona`).
    var voiceCallPersonaChatID: UUID?
    /// The caller's lines so far this call, seeding the reply-length draw.
    var voiceCallPersonaTurnIndex = 0
    /// The next persona turn's transient note and cue, consumed by it.
    var voiceCallPendingNote: String?
    var voiceCallPendingCue: VoiceCallCue?
    /// The second resident session for a dedicated decider model. Built on
    /// first use and empty until a call with auto-send on asks for it.
    lazy var voiceCallDeciderHost: VoiceCallDeciderHost = makeVoiceCallDeciderHost()
    /// OC-08: the one call controller, built on first use so a launch with
    /// the setting off creates no audio objects.
    var voiceCallBuilt = false
    /// Mirror of the call's `state.isActive`, so the menu item and the Call
    /// button redraw without observing the controller itself.
    @Published var voiceCallActive = false
    var voiceCallStateObserver: AnyCancellable?
    lazy var voiceCall: VoiceCallController = makeVoiceCallController()
    var voiceCallPort: AppModelVoiceCallPort?
    /// OC-03: how the chat sidebar groups rows. Persisted in `MacAppSettings`.
    @Published var chatSidebarMode: ChatSidebarMode = .chats
    /// OC-03: the chat the user just opened from a Finished inbox row. Opening
    /// marks it read, so without this it would leave the list under the
    /// pointer; it stays in Finished until the selection moves on.
    @Published var inboxRetainedChatID: UUID?
    /// Profile-scoped browser automation preferences.
    @Published public var browserSettings = BrowserSettings()
    @Published public var computerUseSettings = ComputerUseSettings()
    /// The helper connection and the surface it reported. Both nil until the
    /// helper ships, which keeps every computer tool hidden.
    var computerUsePort: (any ComputerUseControlPort)?
    var computerUseManifest: ComputerUseBackendManifest?
    /// Last grant status the helper reported. Nil while it is not running.
    @Published public internal(set) var computerUseHelperStatus: ComputerUseHelperStatus?
    var computerUseHelperLaunch: Task<Void, Never>?
    /// Per-chat app grants. Dropped with the chat, on model change, and by
    /// the kill switch.
    var computerUseSessions: [UUID: ComputerUseSession] = [:]
    /// App-wide network policy for tool calls. Mirrored to
    /// `AppNetworkPolicyStore` so executors, subagents and the permission
    /// engine read it without holding an `AppModel`.
    @Published public var networkPolicy = AppNetworkPolicy() {
        didSet { AppNetworkPolicyStore.current = networkPolicy }
    }
    /// Whether the browser side pane currently owns the shared right column.
    @Published public var browserPaneIsOpen = false
    /// Whether the whiteboard side pane currently owns the shared right
    /// column (ZP-10). Mutually exclusive with `browserPaneIsOpen`.
    @Published public var whiteboardPaneIsOpen = false
    /// Built on first use so a model that never opens a board never reads or
    /// creates the whiteboard folder.
    private(set) var whiteboardStoreIfCreated: WhiteboardStore?
    var whiteboardStore: WhiteboardStore {
        if let whiteboardStoreIfCreated { return whiteboardStoreIfCreated }
        let store = WhiteboardStore()
        whiteboardStoreIfCreated = store
        return store
    }
    public lazy var browserAutomationCoordinator = AppBrowserAutomationCoordinator(
        authorizeNavigation: { [weak self] request in
            guard let self else { return .deny }
            return await self.authorizeBrowserNavigation(request)
        }
    )
    /// Whether the app opens a temporary (Ghost Mode) chat on launch.
    @Published public var alwaysStartInGhostMode: Bool = false
    /// Whether older turns are summarized automatically as the prompt
    /// approaches the context window (context compaction).
    @Published public var autoCompactEnabled: Bool = true
    /// Native action fusion, observation packing, verified reduction, and
    /// completed-todo compaction are independent reversible defaults.
    @Published public var actionFusionEnabled: Bool = true
    @Published public var observationPackEnabled: Bool = true
    @Published public var evidenceReducerEnabled: Bool = true
    @Published public var todoBoundaryCompactionEnabled: Bool = true
    /// Whether old tool-result bodies may be compacted in request history.
    @Published public var microcompactEnabled: Bool = true
    /// Whether output-limit responses may continue automatically.
    @Published public var autoContinuationEnabled: Bool = true
    /// Whether tools are offered in conversational Chat mode.
    @Published public var chatToolsEnabled: Bool = true
    /// The user's own tool profiles; built-ins are `AppToolProfile.builtIns`.
    @Published public var customToolProfiles: [AppToolProfile] = []
    /// The selected profile. A stale ID resolves to Default (`activeToolProfile`).
    @Published public var activeToolProfileID: UUID = AppToolProfile.defaultID
    /// Unsaved changes made from the composer popover, layered over the
    /// selected profile. Never persisted: it ends with the launch or on Reset,
    /// and Default is never edited.
    @Published public var toolProfileOverride: AppToolProfile?
    /// Offer tools through the engine's native tool calling when the loaded
    /// checkpoint supports it, instead of describing them in the prompt.
    @Published public var nativeToolCallingEnabled: Bool = true
    /// Use native tool calling even when the definitions would take longer than
    /// the prefill-time budget to process the first time. Off by default.
    @Published public var nativeToolCallingIgnoresSpeed: Bool = false
    /// Fixed follow-up chips under the newest reply. Off by default.
    @Published public var followUpSuggestionsEnabled: Bool = false
    /// Interactive cards (OpenUI Lang) in replies. On by default.
    @Published public var genUiCardsEnabled: Bool = true
    /// What a tool set costs in prompt tokens, measured once per (session,
    /// tool set) by `nativeToolTokenCost`. Not published: nothing renders it.
    var nativeToolCostCache: [Int: Int] = [:]
    /// Observed prefill speed per checkpoint, for the native lane's time budget.
    var prefillRates = PrefillRateStore()
    /// Whether pinned standing instructions may be injected into requests.
    @Published public var instructionPinningEnabled: Bool = true
    /// Minimum token savings required before microcompact changes a request.
    @Published public var microcompactMinimumSavingsTokens: Int = 512
    /// Maximum tokens of pinned instructions injected into a request; zero disables injection.
    @Published public var instructionPinTokenCeiling: Int = 512
    /// Token-counted instructions for the current compacted prefix, keyed by chat.
    /// Rebuilt with the active session tokenizer and never persisted as transcript state.
    var instructionPinningCache: [UUID: AppChatInstructionPin.CacheEntry] = [:]
    /// Test seams for exercising compaction triggers without a real model session.
    var compactionSummaryOverride: (@MainActor ([ChatMessage], GenerateOptions) async -> String?)?
    var compactionTokenCountOverride:
        (@MainActor ([ChatMessage], GenerateOptions.Reasoning) async -> Int?)?
    /// Whether the model sees the auto-memory section and the `memory` tool
    /// (swift/docs/SWIFT_MEMORY.md). The `didSet` mirrors the value into
    /// `MemoryStore.shared`, the static surface `AppToolCatalog` and
    /// `SubagentRunner` read -- neither holds an `AppModel`.
    @Published public var memoryEnabled: Bool = false {
        didSet { MemoryStore.shared.isModelEnabled = memoryEnabled }
    }
    /// Profile-local encoder used for semantic memory recall.
    @Published public var memoryEmbeddingModel: String = ""
    /// Pinned embedding models the app can download (`EmbeddingCatalog`).
    /// Refreshed when an embedding field appears and after an install.
    @Published public var embeddingProfiles: [EmbeddingProfile] = []
    /// Family verdicts for typed embedding model inputs, keyed by the
    /// trimmed input (`refreshEmbeddingProbe`).
    @Published public var embeddingProbes: [String: EmbeddingProbe] = [:]
    @Published public var memoryAutoCaptureEnabled = false
    var memorySchedulerTimer: Timer?
    var memoryCaptureTask: Task<Void, Never>?
    var memoryRecallSnapshot: [MemoryClaim] = []
    var memoryRecallKey: String = ""
    var memorySemanticInFlight: Task<Void, Never>?
    var memorySemanticResult: (key: String, claims: [MemoryClaim])?
    /// Whether Syntext code search and project indexing is enabled globally.
    /// Mirrored to `AppToolRegistry.syntextIndexingEnabled` so tool execution and background
    /// indexers can check it without holding an `AppModel`.
    @Published public var syntextIndexingEnabled: Bool = true {
        didSet { AppToolRegistry.syntextIndexingEnabled = syntextIndexingEnabled }
    }
    /// Whether long chats recall earlier turns from the conversation store.
    /// Mirrored into `ChatRecallStore`, which deletes its folder when this
    /// turns off (the store is a derived, plaintext copy of transcripts).
    @Published public var conversationRecallEnabled: Bool = true {
        didSet { ChatRecallStore.shared.setEnabled(conversationRecallEnabled) }
    }
    /// Whether chats keep a local trajectory log (`RolloutStore`). Off by
    /// default; turning it off deletes every stored log
    /// (`AppModel+Trajectory.swift`).
    /// The chat whose trajectory pane is open, if any (ZP-03).
    @Published var trajectoryPaneChatID: UUID?
    // Remote providers (ZP-22). Off by default: with no provider configured
    // none of this runs. Selection is per chat and in memory only, so a
    // relaunch returns every chat to the local model, and the Keychain is not
    // touched until a remote model is used.
    var remoteProviders = RemoteProviderStore()
    /// The transport remote turns use. A seam so tests never open a socket.
    var remoteTransport: any RemoteHTTPTransport = URLSessionRemoteTransport()
    @Published var remoteSelections: [UUID: RemoteModelSelection] = [:]
    @Published var remoteConfirmation: RemoteConfirmationRequest?
    /// The last API-reported token count per remote chat (prompt plus output),
    /// the ring's reading and a compaction input. Absent until a reply reports
    /// usage, when the labeled estimate is shown instead.
    @Published var remoteUsage: [UUID: Int] = [:]
    @Published public var trajectoryLoggingEnabled: Bool = false {
        didSet { trajectoryLoggingDidChange(from: oldValue) }
    }
    /// Trailing message rows that stay verbatim after a compaction.
    @Published public var compactionKeepRecentTurns: Int = 2
    /// Whether a compaction summarizer is running right now, auto or manual.
    /// What the status bar's "Compacting conversation" state keys on; set and
    /// cleared by `performCompaction` around the generate loop.
    @Published public var isCompacting: Bool = false

    // Project and Agent State
    /// All configured codebase projects.
    @Published public var projects: [AppProject] = []
    /// Currently active project filter (nil = all chats).
    @Published public var selectedProjectID: UUID? = nil {
        didSet {
            if oldValue != selectedProjectID { workspaceTabsFollowProjectSelection() }
        }
    }
    /// ZP-21: open workspace tabs. Empty (dormant) until the user opens a
    /// second tab; see `AppModel+TabContext.swift`.
    @Published var workspaceTabs = WorkspaceTabStore()
    /// OC-04: open session tabs (chat ids) and the in-memory Recently Closed
    /// stack. Dormant until a second tab opens; see `AppModel+SessionTabs.swift`.
    @Published var sessionTabs = SessionTabStore()
    /// True while a tab command creates or moves a chat itself, so the
    /// selection follower does not retarget the current tab (OC-04).
    var sessionTabFollowSuppressed = false
    /// OC-04: per-tab transcript scroll positions. Memory only; it gates
    /// nothing a view observes, so it is not published.
    var transcriptScroll = TranscriptScrollMemory()
    /// Working tree model for git status and diffs when a project is selected.
    @Published public var worktree: WorktreeModel? = nil {
        didSet {
            // RootView sizes the inspector column and the window minimum from
            // `isExpandedSplitMode` but only observes AppModel. Forward JUST
            // that flag (not every git refresh) so those widths update at once.
            worktreeExpansionObserver = worktree?.$isExpandedSplitMode
                .removeDuplicates()
                .dropFirst()
                .sink { [weak self] _ in self?.objectWillChange.send() }
        }
    }
    private var worktreeExpansionObserver: AnyCancellable?
    /// Global application-level MCP server configurations.
    @Published public var globalMcpServers: [McpServerConfig] = []
    /// MCP servers detected in the selected project's config files that are
    /// awaiting an approve/reject decision (`AppModel+Mcp`). Drives the
    /// project approval sheet.
    @Published public var pendingMcpApprovals: [PendingMcpServerApproval] = []
    /// Untrusted custom tools the selected project ships in its tool folders
    /// (`AppModel+ProjectTools`). Drives the project tool approval sheet.
    @Published public var pendingProjectToolApprovals: [ProjectToolReview] = []
    /// Review ids rejected this session. Not persisted: a rejected tool just
    /// stays off, and asks again next launch.
    var rejectedProjectToolIDs: Set<String> = []
    /// Global / rootless chat permission mode (defaults to .auto / Approve for me).
    @Published public var activePermissionMode: AppPermissionMode = .auto
    /// Web search tool toggle state in the chat bar.
    @Published public var webSearchEnabled: Bool = false

    /// The project whose permissions the next turn uses. None in the Chats
    /// view, even with a project selected: a turn there runs without one
    /// (`turnProject`), so showing or editing that project's mode would name a
    /// rule the turn does not follow.
    private var permissionModeProject: AppProject? {
        interactionMode == .projects ? selectedProject : nil
    }

    /// Effective permission mode for current chat or project.
    public var effectivePermissionMode: AppPermissionMode {
        permissionModeProject?.permissions.mode ?? activePermissionMode
    }

    /// Updates permission mode for current project or global chat.
    public func setEffectivePermissionMode(_ mode: AppPermissionMode) {
        // Entering Agent mode starts its fallback counters fresh: a streak
        // recorded under an earlier selection is not this selection's
        // history, and `AgentModeGate.reset` also lifts a session
        // suspension, which re-selecting the mode is the documented way to
        // end (`swift/docs/SWIFT_AGENT_MODE.md`).
        if mode == .agentAuto {
            let sessionID = selectedChatID.uuidString
            Task { await AgentModeGate.shared.reset(sessionID: sessionID) }
        }
        if let project = permissionModeProject {
            var updated = project
            // The presets own only the category matrix. Deny/allow rules,
            // browser origin grants and REPL roots are owned elsewhere (the
            // MCP and browser approval cards, the project sheet); a preset
            // swap that dropped them would silently lift a user's deny rule.
            let live = project.permissions
            updated.permissions = AppProjectPermissions.preset(for: mode)
            updated.permissions.mode = mode
            updated.permissions.mcpAllowRules = live.mcpAllowRules
            updated.permissions.mcpDenyRules = live.mcpDenyRules
            updated.permissions.browserOriginAllowlist = live.browserOriginAllowlist
            updated.permissions.replFileAccessRoots = live.replFileAccessRoots
            updateProject(updated)
        } else {
            activePermissionMode = mode
            persistSettings()
            // The open chat too: in the Chats view it follows this mode even
            // when it belongs to a project.
            clearSessionApprovals { $0.projectID == nil || $0.id == selectedChatID }
        }
    }

    /// Currently pending tool call requiring user approval.
    @Published public var pendingToolCall: AppToolCall? = nil {
        didSet {
            // OC-02: a card that just opened is a chat waiting on the user.
            // The chat id is assigned right after this, so the cue is read
            // one hop later.
            // A card restored from the parked store (ZP-23) is not news: the
            // cue already fired when it first opened.
            if oldValue == nil, pendingToolCall != nil, !restoringParkedApproval {
                scheduleNeedsPermissionCue()
            }
        }
    }
    let browserPermissionApprovalCoordinator = BrowserPermissionApprovalCoordinator()
    /// The chat the pending tool call was proposed in, captured at proposal
    /// time. Approving/denying appends to THIS chat, never to whatever
    /// `selectedChatID` happens to be when the user responds -- `generating`
    /// goes false as soon as the call is proposed (state#9), so a chat
    /// switch in between is possible and must not misroute the result.
    @Published public var pendingToolCallChatID: UUID? = nil
    /// The agent-loop step the pending tool call was proposed at (state#6):
    /// resuming after approval continues from HERE, not from step 1, or
    /// `maxAutonomousSteps` resets every time a call needs confirmation.
    @Published public var pendingToolCallStep: Int = 0
    /// The project the pending tool call was EVALUATED against, captured at
    /// proposal time (state#19). `AppToolPermissionEngine` computed its `.allow` from
    /// this project's permissions and this project's root, so running the
    /// call against whatever `selectedProject` resolves to at approval time
    /// executes it under a policy nothing ever checked -- and `selectProject`
    /// guards only on `!generating`, which is false while a call waits
    /// (state#9). Not `@Published`: nothing draws it.
    var pendingToolCallProject: AppProject?
    /// The full agent batch parked behind `pendingToolCall` (nil for a solo
    /// call). A parallel subagent launch under an asking project shows ONE
    /// card; approving runs every call of the batch concurrently, denying
    /// refuses all. `pendingToolCall` remains the call whose verdict the
    /// card renders.
    var pendingBatchCalls: [AppToolCall]? = nil
    /// Synthetic terminal leg already checked alongside the pending mutation.
    var pendingValidationCall: AppToolCall? = nil
    /// Why Agent mode (`swift/docs/SWIFT_AGENT_MODE.md`) punted this call to
    /// the card: classifier unavailable, or the skip thresholds tripped. Nil
    /// for an ordinary ask, so the card renders exactly as before.
    @Published public var pendingToolCallClassifierNotice: String? = nil
    /// Natural-language classifier steering (allow / softDeny / hardDeny /
    /// environment), mirrored from settings like every other preference.
    /// Read at classification time by the router; edited in the Permissions
    /// settings pane.
    @Published public var agentModeHints: AgentModeHints = AgentModeHints()
    /// Test seam for `resolveAskUnderAgentMode`: when set, it classifies
    /// instead of `LocalModelToolClassifier`, so verdict routing is
    /// testable with no model loaded. Not published; nothing draws it.
    var agentModeClassifierOverride: ToolCallClassifying? = nil
    /// Why the last SKILL.state patch was rejected, or nil if the last one
    /// merged. Surfaced rather than swallowed: a dropped patch means the run
    /// lost a step's bookkeeping, which is invisible in the transcript.
    @Published public var skillStateLastError: String? = nil
    /// The questions an `AskUserQuestion` tool call is parked on (the
    /// qwen-code inline question card). Non-nil while the model's turn is
    /// suspended inside the tool waiting for the user's pick; the
    /// transcript card renders tappable options while it is set.
    @Published public var pendingUserQuestions: PendingUserQuestions? = nil
    /// The plan an `ExitPlanMode` call is parked on: non-nil while the turn
    /// waits inside the tool for Start or Request changes on the plan card.
    @Published public var pendingPlanApproval: PendingPlanApproval? = nil
    /// Whether the git info sheet (`/diff`, `/log`, `/prs`) is showing.
    @Published public var showGitSheet: Bool = false
    @Published public var gitInfoTab: GitInfoTab = .diff
    /// The full unified diff behind `/diff`, fetched once per presentation.
    @Published public var gitDiffText: String = ""
    /// The commits behind `/log`, newest first.
    @Published public var gitCommits: [WorktreeCommit] = []
    /// The pull requests behind `/prs`, newest first.
    @Published public var gitPullRequests: [GitPullRequestRow] = []
    @Published public var isLoadingGitInfo: Bool = false
    /// A load error, shown inside the sheet above the stale rows.
    @Published public var gitInfoError: String? = nil
    /// The chats shown as secondary split panes (qwen-code split-view
    /// parity), in pane order. Restored from defaults so the pane set
    /// survives a relaunch, the way the web shell's `?split=` URL does.
    @Published public var splitChatIDs: [UUID] = AppModel.loadSplitPaneIDs()

    // Skills State
    /// User-scoped skills (~/.turbospark/skills and user agent directories).
    @Published public var userSkills: [AppSkill] = []
    /// Project-scoped skills for the currently selected project.
    @Published public var projectSkills: [AppSkill] = []

    // Plugins State
    /// Every plugin discovered across both roots, precedence-ordered,
    /// including disabled ones. Refreshed by `reloadPlugins()`.
    @Published public var installedPlugins: [LoadedPlugin] = []
    /// One line per plugin that failed to load, plus shadowed-name notes.
    @Published public var pluginLoadDiagnostics: [String] = []
    /// User-scope plugin enable state, keyed `<plugin>@<origin>`. Persisted
    /// inside `settings.json` via `persistSettings`, NOT by `PluginManager`
    /// -- a direct write there would be clobbered by this model's own
    /// debounced settings save.
    @Published public var pluginEnableState: [String: Bool] = [:]
    /// The plugin page the right column shows, if any (ZP-06). Written only by
    /// `PluginUiHost` through `onSidePaneChange`, so the claimant and the
    /// live-page registry cannot disagree.
    @Published public var openPluginPageID: UUID? = nil
    /// The plugin page host: live pages, the cap, teardown, the per-plugin
    /// opt-in. Lazy so an app that never opens a page builds nothing.
    lazy var pluginUiHost: PluginUiHost = makePluginUiHost()
    var pluginUiHostIsLive = false
    /// Whether user-global skills, agents, plugins, and hooks are discovered
    /// live from other agent tools' home folders. Mirrors
    /// `MacAppSettings.autoLoadExternalAgentContent`; off by default, and the
    /// only other path to cross-agent content is the Import wizard copying
    /// items into TurboSpark's own folders. Change it through
    /// `setAutoLoadExternalAgentContent(_:)`, which also refreshes every
    /// gated surface.
    @Published public var autoLoadExternalAgentContent: Bool = false

    // Profiles State
    /// The ADDITIONAL users this installation knows about. The Default user
    /// is implicit and never in this list; `currentProfile` resolves it.
    /// Which user a run belongs to was fixed before any store opened
    /// (`UserProfileStore.active`); this list is display and management.
    @Published public var profiles: [UserProfile] = []
    /// A profile backup export or import is running, so the pane's backup
    /// buttons disable rather than letting the operations stack.
    @Published public var profileBackupInFlight = false

    // Agents State
    /// All discovered agents (built-in, user, project).
    @Published public var discoveredAgents: [AppAgentDefinition] = []

    // Subagent State
    /// Live FOREGROUND subagent runs, keyed by the tool-call UUID string
    /// that started them. A run is removed when its `finished` event lands,
    /// which is within moments of the transcript's own tool card appearing
    /// -- the card is the durable record, this dict is the live view.
    @Published public var liveSubagentRuns: [String: SubagentRunState] = [:]
    /// Background subagent runs, keyed `bga_N`. Unlike the foreground dict,
    /// finished runs STAY here until pruned: nothing else in the transcript
    /// represents a background run, so its card (with its result) is the
    /// only record the chat has.
    @Published public var backgroundAgentRuns: [String: SubagentRunState] = [:]
    /// User-role `<task-notification>` turns a background agent finished
    /// while its chat was busy, parked per chat until a turn tail can inject
    /// them (Claude Code's pending-notification queue).
    var pendingTaskNotifications: [UUID: [PendingTaskNotification]] = [:]
    /// Prompts submitted while their chat was busy, parked per chat and
    /// sent from a turn tail (Claude Code's message queue). Published for
    /// the composer's queued-count pill; in-memory only, never persisted.
    @Published public var pendingUserMessages: [UUID: [QueuedUserPrompt]] = [:]
    /// Attachments `deliverSteersAtBoundary` holds while its hook runs: they
    /// have left the queue and the row, and no message carries them yet.
    var steerAttachmentsInFlight: [AppPromptAttachment] = []
    /// The spawned `Task` per background agent id. Deliberately NOT a child
    /// of `runTask`: an unstructured `Task` inherits no cancellation, which
    /// is the whole point -- chat Stop must not kill an agent the model was
    /// told runs independently.
    var backgroundAgentTasks: [String: Task<SubagentRunResult, Never>] = [:]
    /// Launch parameters and last transcript per background agent id, for
    /// `send_message` continuation. In memory, pruned with `backgroundAgentRuns`.
    var retainedBackgroundChildren: [String: RetainedBackgroundChild] = [:]
    /// Mid-task messages from running background children, parked per chat
    /// until a step boundary or turn tail delivers them (`respond_to_coordinator`).
    var subagentMessageHub = SubagentMessageHub()
    /// Ids the user or the model asked to stop, so their completion reads
    /// `killed` rather than `cancelled`.
    var killedBackgroundAgentIDs: Set<String> = []
    var nextBackgroundAgentID = 1

    /// Running background shells, for the kill strip. Value-type snapshots
    /// rebuilt off the registry's change hook; the strip filters by chat.
    @Published public var backgroundShellSummaries: [BackgroundShellSummary] = []

    // Goal state (swift/docs/SWIFT_GOALS.md). The row (or ghost payload)
    // is the persisted source; this mirror is what SwiftUI and the stop
    // seam read, kept in step by `AppModel+Goal.updateGoal`.
    /// Each chat's active `/goal`, keyed by chat id. Published for the
    /// transcript banner.
    @Published public var activeGoals: [UUID: ChatGoalState] = [:]
    /// The idle check-in timer per chat, cancelled on clear, teardown and
    /// re-arm. The pipeline's first recurring timer: it exists so a
    /// deferral that goes QUIET (nothing left to start a turn) still
    /// surfaces its check-in.
    var goalIdleTimerTasks: [UUID: Task<Void, Never>] = [:]
    /// Transcript message count at the goal's set point / last evaluation:
    /// what the evaluator's slice and the stall detector read since.
    var goalEvalMessageCounts: [UUID: Int] = [:]
    /// Consecutive tool-free evaluation rounds, per chat (the stall
    /// counter).
    var goalToolFreeEvals: [UUID: Int] = [:]
    /// Whether the goal evaluator's side query is running right now.
    @Published public var isEvaluatingGoal = false

    // Message editing state
    /// The transcript row currently open in the in-place edit composer, or
    /// nil. Pure UI state: set by `beginEdit`, cleared on commit and cancel,
    /// never persisted.
    @Published public var editingMessageID: UUID? = nil
    /// Response variants parked by Retry and Edit, keyed by chat. The
    /// replaced prose response waits here and is seeded as the NEXT
    /// assistant message's `alternates` the moment one commits
    /// (`finishProseTurn`), or onto a cancelled turn's partial append
    /// (`finishCancelled`). Both consumers REMOVE their entry; a turn that
    /// came back as tool calls drops it (variants describe a prose reply,
    /// and seeding one onto a chain of tool rows would swap content under
    /// live tool cards), except an anchored recovery retry carries its
    /// partial response through the tool cycle to the next prose reply. An
    /// ordinary submission clears it up front. Without those exits a stale
    /// entry would graft old text onto a turn it was never written for.
    var pendingResponseVariants: [UUID: [AppChatMessage]] = [:]
    /// Retry count for an anchored recovery attempt while it is in flight.
    /// A later interrupted row persists this count in its recovery anchor.
    var pendingRecoveryRetryCounts: [UUID: Int] = [:]

    // Multi-chat State
    /// All user chat conversations.
    @Published public var chats: [AppChat] = []
    /// First-message title attempts waiting for the foreground session to idle.
    var pendingTitleGenerations: [PendingAppTitleGeneration] = []
    /// In-memory attempt tokens prevent an old sidecar result from claiming a renamed chat.
    var pendingTitleGenerationTokens: [UUID: UUID] = [:]
    /// The request behind the last local reply of a chat that still wants a
    /// title. Held only until the title is asked for.
    var titleTurn: AppTitleTurn?
    /// The one auxiliary title call currently using the local session queue.
    var titleGenerationTask: Task<Void, Never>?
    /// Test seam for lifecycle behavior without opening a local model.
    var titleGenerationEnqueueOverride: (@MainActor (String) async -> String?)?
    /// Broken `ui` cards waiting for the session to idle (`AppGenUiCardRepair`).
    var pendingGenUiCardRepairs: [PendingGenUiCardRepair] = []
    /// The one card repair currently using the local session queue.
    var genUiCardRepairTask: Task<Void, Never>?
    /// The message whose card is being repaired, for the card's own notice.
    @Published var repairingGenUiMessageID: UUID?
    /// Test seam for lifecycle behavior without opening a local model.
    var genUiCardRepairOverride: AppGenUiCardRepair.Completion?
    /// Unique identifier of the currently active chat conversation.
    ///
    /// `didSet` keeps `activeDraftChat`'s identity in step with every
    /// assignment (load, select, create, delete), which is what lets
    /// `selectedChat` below be a PURE getter: the repair used to happen
    /// lazily inside that getter, mutating `@Published` state while a
    /// SwiftUI view was reading it (state#7).
    @Published public var selectedChatID: UUID = UUID() {
        willSet {
            navigationStateWillChange(
                from: NavigationEntry(section: activeSection, chatID: selectedChatID))
        }
        didSet {
            if activeDraftChat.id != selectedChatID {
                // **STAMPED WITH THE PROJECT** (state#79). `run()`'s lazy
                // create passes `selectedProjectID` and this did not, so
                // after deleting the last chat under a project, typing built
                // a chat the sidebar filters OUT -- and one whose turns get
                // no system prompt, no tools and no workspace root, because
                // every one of those is resolved from the chat's project.
                activeDraftChat = AppChat(id: selectedChatID, projectID: selectedProjectID)
            }
            selectionChangedForReadState(from: oldValue)
            workspaceTabsNoteSelectedChat()
            sessionTabsFollowChatSelection()
        }
    }
    /// Transient active chat draft when the chats list is empty.
    ///
    /// **NEITHER PUBLISHED NOR PERSISTED** until state#63. Every write to it
    /// went to a plain stored property, so no view re-rendered on it and the
    /// quit flush -- which walks `chats` -- never saw it: draft text and a
    /// whole checklist written before any chat existed were gone on relaunch.
    /// `materializeDraftChatIfNeeded()` promotes it into `chats` as soon as
    /// it carries anything worth losing, after which every existing path
    /// (publication, the debounce, the flush) applies to it unchanged.
    var activeDraftChat = AppChat()
    /// AES-GCM vault holding the conversation contents of every ghost chat.
    ///
    /// A ghost row in `chats` keeps its messages, todos, draft, context
    /// summary and skill state EMPTY; they are sealed in here under a
    /// per-launch key. See `GhostChatVault` and `AppModel+Ghost.swift`.
    var ghostVault = GhostChatVault()
    /// App-wide prompt history behind the composer's Up/Down recall
    /// (`InputHistoryStore`). Loads its own file at init, records at
    /// submission, and is shared across chats: recall is a habit of the
    /// keyboard, not of the conversation.
    let promptHistory = InputHistoryStore()

    // Live Generation State
    /// Whether token generation is currently running.
    @Published public var generating: Bool = false {
        didSet {
            if !generating && oldValue {
                // The flag is the source of truth for the lane (ZP-23): when
                // it drops, nobody owns the turn, whatever a stale tail says.
                generatingChatID = nil
                turnCoordinator.releaseHolder()
                onGenerationFinished()
            }
        }
    }
    /// The chat that owns the running turn, or nil when nothing runs or the
    /// work is not a chat turn (audio summary, bang command, image job).
    /// Set by `claimLane(for:)`, cleared when `generating` drops. Selecting
    /// another chat while this is set is legal (ZP-23); while `generating`
    /// is true and this is nil the old blanket refusal still applies.
    @Published public var generatingChatID: UUID? = nil
    /// Single-lane scheduler state for concurrent chats (ZP-23).
    @Published var turnCoordinator = ChatGenerationCoordinator()
    /// Tool calls proposed by a chat that was not selected. Nothing runs in
    /// the background, so the proposal parks here whole, and is replayed
    /// through the ordinary permission path once the chat is foreground.
    @Published var deferredToolProposals: [UUID: DeferredToolProposal] = [:]
    /// Approval cards whose chat the user switched away from (ZP-23). The
    /// approval slot (`pendingToolCall` and its siblings) describes the
    /// SELECTED chat only: leaving the chat moves the card here, selecting it
    /// again moves it back after re-validation. Keyed by chat, so two chats
    /// each hold their own approval and neither can answer the other's.
    @Published var parkedApprovals: [UUID: ParkedApproval] = [:]
    /// True only while `restoreParkedApproval` refills the slot.
    var restoringParkedApproval = false
    /// Whether `run()` has accepted a submission and not yet reached
    /// `executeGenerationTurn`.
    ///
    /// `run()` awaits `UserPromptSubmit` hooks before it appends anything, so
    /// `generating` stays false across that await and `canRun` stays true --
    /// a second Return with any such hook installed appends the prompt twice
    /// and overwrites `runTask`. This flag is set SYNCHRONOUSLY, before the
    /// `Task`, which is the only place a second `run()` can be refused.
    @Published public var submitting: Bool = false
    /// Set while the engine has gone silent mid-generate for the watchdog
    /// window and the user has not answered (OC-14). Cleared by the next
    /// stream event, Keep Waiting, Stop, or the end of the call.
    @Published var generationStallNotice: GenerationStallNotice?
    /// Lazily built by `AppModel+StallWatchdog`, one per `StallSource`; each
    /// is armed per generate call.
    var stallWatchdogs: [StallSource: GenerationStallWatchdog] = [:]
    /// Test seams: the monotonic clock the monitors read, and their poll
    /// interval (nil: the test calls `tick()` itself, nothing polls).
    var stallClock: () -> TimeInterval = GenerationStallWatchdog.defaultClock
    var stallPollInterval: TimeInterval? = 1
    /// Test seam: replaces the live relaunch so a test never quits or
    /// spawns anything. Nil means the real one.
    var guardedRelaunchOverride: GuardedRelaunch?
    /// The live relaunch, kept so a double click hits its in-progress latch.
    var stallRelaunch: GuardedRelaunch?
    /// Current phase of the generation runner.
    @Published public var phase: GenerationPhase = .idle
    /// Number of prompt tokens processed so far during prefill.
    @Published public var livePrefillDone: Int = 0
    /// Total number of prompt tokens to process during prefill.
    @Published public var livePrefillTotal: Int = 0
    /// Number of tokens emitted so far during decode.
    @Published public var liveTokenCount: Int = 0
    /// Elapsed wall-clock decode time in seconds.
    @Published public var liveElapsedDecodeSeconds: Double = 0
    /// Whether cancellation has been requested by the user.
    @Published public var isCancellationPending: Bool = false
    /// Prompt text submitted for the active turn.
    @Published public var outputPromptText: String = ""
    /// Streamed assistant output text for the active turn.
    @Published public var outputText: String = ""
    /// Streamed reasoning text for the active turn.
    @Published public var outputReasoningText: String = ""
    /// Times the active turn's reasoning for the committed row's "Thought
    /// for N" label. Not published: no view reads it while streaming.
    var reasoningClock = ReasoningClock()

    // Status & Diagnostics
    /// Diagnostics summary from the last generation run.
    @Published public var diagnostics: AppDiagnostics?
    /// Request-only microcompact notices, kept out of transcript persistence.
    @Published var compactionBoundaryEvents: [UUID: CompactionBoundaryEvent] = [:]
    /// What conversation recall did per turn, for the reply's Context group.
    /// In memory only, never on a message (`RecallInspection`).
    @Published var recallInspections = RecallInspectionLog()
    /// Typed stream-recovery events awaiting transcript and diagnostics presentation.
    @Published var streamRecoveryEvents: [UUID: [StreamRecoveryEvent]] = [:]
    /// Estimated token count of the current prompt draft.
    @Published public var estimatedPromptTokens: Int = 0
    /// Per-component breakdown of what the context window holds. Nil until
    /// the first estimate after a session loads; refreshed by the same
    /// debounced task that writes `estimatedPromptTokens`.
    @Published public var contextUsageSummary: ContextUsageSummary?
    /// System thermal and memory telemetry readings.
    @Published public var telemetry: SystemTelemetry?
    /// Active error banner message, if any.
    @Published public var error: String?
    /// The last chat-model load that failed, typed for the strip above the
    /// composer. Takes the place of `error` for that event so the two banners
    /// never say the same thing twice. Cleared when the next load starts.
    @Published var modelLoadFailure: ModelLoadFailure?
    /// Active toast notification displayed on screen and announced to assistive technologies.
    @Published public var activeToast: AppToast? = nil

    // Local command surfaces (qwen-code /stats and /help parity). Pure UI
    // state; sheets on the chat pane present while these are true.
    /// Whether the session stats sheet (`/stats`) is showing.
    @Published public var showSessionStats: Bool = false
    /// Whether the help sheet (`/help`: commands and shortcuts) is showing.
    @Published public var showHelpSheet: Bool = false
    /// Whether the context usage sheet (`/context`) is showing.
    @Published public var showContextSheet: Bool = false
    /// Whether the background tasks sheet (`/tasks`) is showing.
    @Published public var showTasksSheet: Bool = false
    /// Whether the tool catalog sheet (`/tools`) is showing.
    @Published public var showToolsSheet: Bool = false
    /// Whether the status sheet (`/status`) is showing.
    @Published public var showStatusSheet: Bool = false
    /// Whether the rewind sheet (`/rewind`) is showing.
    @Published public var showRewindSheet: Bool = false
    /// Whether the recap sheet (`/recap`) is showing, with the recap text
    /// beside it. The text is transient: it dies with the sheet, unlike a
    /// compaction summary which replaces transcript in the prompt.
    @Published public var showRecapSheet: Bool = false
    @Published public var recapText: String = ""
    @Published public var isRecapping: Bool = false
    /// Arms the `/delete` confirmation alert: the command refuses to delete
    /// without one, exactly like the sidebar's own Delete action.
    @Published public var confirmDeleteChat: Bool = false
    /// Transcript collapse (qwen-code turn folding): anchors of the turns
    /// currently folded to prompt + final answer. Session-only state, like
    /// turn navigation; there is no persisted "was collapsed" to restore.
    @Published public var collapsedTurnAnchors: Set<UUID> = []
    /// Two-stage Esc cancel (qwen-code `escapeIntent` parity): the first
    /// Escape while generating ARMS the cancel and the footer says so; the
    /// second within the window stops the turn. Auto-disarms.
    @Published public var isEscCancelArmed: Bool = false
    var escCancelArmTask: Task<Void, Never>? = nil

    // Turn navigation (qwen-code turn-jump parity). `turnNavigationToken`
    // is what the transcript's ScrollViewReader observes; the target it
    // points at travels beside it. Both die with the view: no persistence.
    /// Message id the transcript should scroll to, per `jumpTurn`.
    @Published public var turnNavigationTargetID: UUID? = nil
    /// Bumped on every jump so repeating a jump to the SAME row still
    /// scrolls (an onChange keyed on the id alone would not).
    @Published public var turnNavigationToken: Int = 0
    /// The tool card the sources popover asked to reveal (OC-09). Cards and
    /// groups read it; the transcript scrolls to it. Never persisted.
    @Published var toolCardReveal: ToolCardReveal? = nil
    /// Highest reveal token a card has acted on, so a lazily recreated card
    /// does not re-expand after the reader collapsed it. Not published: it
    /// only gates, and a change needs no redraw.
    var toolCardRevealConsumedToken = 0
    /// The cron poll timer, installed by `startCronScheduler`; held so
    /// shutdown can invalidate it.
    var cronPollTimer: Timer?
    /// Whether queued off-peak tasks may be admitted (default off). Persisted
    /// in `MacAppSettings.offPeakEnabled`.
    @Published public var offPeakEnabled: Bool = false
    /// Own timer, store and dispatcher: independent of the cron poller.
    var offPeakTimer: Timer?
    var offPeakDispatcher: OffPeakTaskDispatcher?


    // Runtime Settings
    /// Custom maximum context tokens (0 for automatic model default).
    @Published public var maxContextTokens: Int = 0
    /// High-level runtime options such as speculative decoding and steering.
    @Published public var runtimeOptions = AppRuntimeOptions()
    /// Installs, by path, whose last open sent auto in place of a Mapped
    /// residency request, and why (`buildOpenOptions`). Read by the Engine
    /// pane's Resolved row for the loaded model.
    @Published public var expertResidencyFallbacks: [String: ExpertResidencyFallback] = [:]
    /// Sampling temperature.
    @Published public var temperature: Double = 0.2
    /// Whether top-k filtering is enabled.
    @Published public var topKEnabled: Bool = true
    /// Maximum candidate tokens considered during top-k sampling.
    @Published public var topK: Int = 64
    /// Whether nucleus (top-p) filtering is enabled.
    @Published public var topPEnabled: Bool = true
    /// Cumulative probability threshold for nucleus sampling.
    @Published public var topP: Double = 0.95
    /// Reasoning effort level for reasoning-capable models.
    @Published public var reasoning: GenerateOptions.Reasoning = .off
    /// The level the person chose, while the loaded model cannot express it and
    /// `reasoning` stands in for it. Kept so a stand-in never becomes their
    /// setting: Off runs as Low on Muse Glimmer and must be Off again on the
    /// next model.
    var reasoningBeforeClamp: GenerateOptions.Reasoning?
    /// Remembered reasoning default preferences per model alias or path.
    @Published public var modelReasoningDefaults: [String: String] = [:]
    /// Maximum new tokens to generate per response.
    @Published public var maxNewTokens: Int = 2048
    /// Depth counter around programmatic draft writes (history recall,
    /// queued restore, autocomplete, command expansion), so the large-paste
    /// policy cannot mistake one for a paste. Managed only by
    /// `writePromptTextDirectly` (`AppModel+Paste`); never rendered.
    public var promptWriteSuppressionDepth = 0
    /// The last value written through `writePromptTextDirectly`. SwiftUI's
    /// onChange fires on a later update, after the depth counter is back to
    /// zero, so the counter alone never suppressed anything in production.
    var lastProgrammaticPromptWrite: String?
    /// The Settings tab a deep link asked for; consumed by `AppSettingsView`.
    @Published var requestedSettingsTab: AppSettingsView.SettingsTab?
    /// Whether repetition penalty is enabled.
    @Published public var repetitionPenaltyEnabled: Bool = false
    /// Repetition penalty multiplier applied to generated tokens.
    @Published public var repetitionPenalty: Double = 1.0
    /// Whether a fixed random seed is specified for deterministic sampling.
    @Published public var seedEnabled: Bool = false
    /// Fixed random seed value.
    @Published public var seed: UInt64 = 0
    /// Comma-separated list of custom stop sequences.
    @Published public var stopSequences: String = ""
    /// Named sampling snapshots saved from the Inspector's Generation
    /// Sampling section, applied into whichever scope is being edited. See
    /// `AppSamplingSettings`.
    @Published public var samplingPresets: [AppSamplingPreset] = []
    /// Compatibility mirror of the selected reusable system prompt. New UI
    /// writes go through `systemPrompts`; this remains the direct source used
    /// by legacy callers and per-chat fallback tests. Empty unless a prompt
    /// is selected.
    @Published public var defaultSystemPrompt: String = ""

    /// Reusable app-wide prompts, stocked with the starter library. Nothing
    /// is selected by default: sending an app-wide system prompt is an
    /// explicit choice, while an empty selection sends none.
    @Published public var systemPrompts: [AppSystemPrompt] = AppSystemPrompt.builtIns

    /// `nil` means no app-wide system prompt is selected.
    @Published public var selectedSystemPromptID: UUID? = nil

    /// App-wide response styles, including the compact starter library.
    @Published public var personalities: [AppPersonality] = AppPersonality.builtIns

    /// `nil` means no personality is added to a turn's system prompt.
    @Published public var selectedPersonalityID: UUID? = nil
    /// Whether the selected SOUL entry is injected into the system prompt.
    /// Disabled by default; detected external SOUL.md files are import
    /// sources only.
    @Published public var soulPromptEnabled: Bool = false
    /// Saved SOUL.md entries. Empty until one is imported or authored.
    @Published public var soulPrompts: [AppSoulPrompt] = []
    /// `nil` means no saved soul is selected.
    @Published public var selectedSoulPromptID: UUID? = nil
    /// Path to activation steering vectors file.
    @Published public var steeringPath: String? = nil
    /// Named steering directions the operator registered. Empty until one is
    /// added: nothing ships a direction.
    @Published public var steeringPresets: [AppSteeringPreset] = []
    /// `id` of the selected preset, or nil for the Inspector's raw knobs.
    @Published public var activeSteeringPresetID: UUID? = nil
    /// Whether steering is applied at the next model open. **Not derived from
    /// "a path is set"**: a path is configuration, running the edit is a
    /// decision, and separating them is what makes the A/B one click.
    @Published public var steeringEnabled: Bool = false
    /// Exact behavior-affecting steering intent captured at successful open.
    /// The engine summary cannot identify the vector or every option.
    @Published var loadedSteeringConfiguration: AppSteeringPolicy.Configuration? = nil
    /// Forge Tool-Call Guardrails global mode ("alwaysOn", "alwaysOff", "select").
    @Published public var guardrailsMode: AppGuardrailsMode = .select
    /// What the RUNNING server was started with, or nil when none is.
    ///
    /// Not persisted and not derived from `guardrailsMode`: a server resolves
    /// its guardrails once at start and keeps them, so changing the setting
    /// afterwards does not move what is already serving. Reporting the
    /// setting instead of the start value would tell an operator the server
    /// changed when it did not.
    @Published public var serverStartedGuardrails: ServerOptions.Guardrails? = nil
    /// Per-session manual override for guardrails when not in a project workspace.
    @Published public var composerGuardrailsOverride: Bool? = nil

    // Storage and Model Discovery Settings
    /// Whether to automatically scan and include models from LM Studio library.
    @Published public var enableLMStudioDetection: Bool = true
    /// Custom LM Studio models directory (empty uses default ~/.lmstudio/models).
    @Published public var lmStudioDirectory: String = ""
    /// Additional custom directories to scan for models without copying.
    @Published public var customModelDirectories: [String] = []
    /// The root a past Move Store recorded, kept only so `settings.json` still
    /// round-trips it and `loadSettings` can promote it to the machine record
    /// (`ModelStoreRootRecord`), the input of `MoveStoreMigration`. NOT a store
    /// root: nothing applies it to the engine and no UI sets it any more, since
    /// the engine root is always the home (requirements 1.1 and 9.1).
    @Published public var turboSparkStoreRoot: String = ""

    // Installation State
    @Published public var modelDownloads: [ModelDownload] = []
    @Published public var isDownloadManagerExpanded = false
    @Published public var isInstallPaused = false
    @Published public var isCancellingModelInstall = false
    var activeModelDownloadID: UUID?
    var downloadHistoryStore = ModelDownloadHistoryStore()
    var downloadHistoryWritable = false
    var downloadHistorySaveFailed = false
    var lastDownloadHistorySaveUptime: TimeInterval?
    var downloadTransferMeter = DownloadTransferMeter()
    var modelDownloadsShuttingDown = false
    /// Test seam: replaces the native install start for triggers that cannot pass a closure.
    var modelDownloadStartOverride: ((ModelDownload.Request) -> Void)?
    /// True while the Images-screen job owns the ImageJobCoordinator permit.
    var imageJobHoldsPermit = false
    /// The path the CURRENT session was opened with. Only meaningful while
    /// `session != nil`; read it through `loadedModelPath`.
    var sessionModelPath: String?
    /// Path of the model actually resident, as opposed to `selected`, which
    /// can run ahead of it (an install finishing mid-turn, a failed open).
    var loadedModelPath: String? { session == nil ? nil : sessionModelPath }
    // A profile may reopen before its previous model's native worker exits.
    static weak var modelInstallOwner: AppModel? {
        didSet { modelInstallOwnershipChanged.send() }
    }
    static let modelInstallOwnershipChanged = PassthroughSubject<Void, Never>()
    var modelInstallOwnershipObserver: AnyCancellable?
    /// Whether a model download and installation task is currently running.
    @Published public var isInstallingModel: Bool = false
    /// Description of the current installation stage.
    @Published public var installStageText: String? = nil
    /// Download progress fraction between 0.0 and 1.0.
    @Published public var installProgressFraction: Double? = nil
    /// Number of bytes downloaded so far.
    @Published public var installDownloadedBytes: UInt64? = nil
    /// Total expected download size in bytes.
    @Published public var installTotalBytes: UInt64? = nil
    /// Human-readable estimated time remaining for download.
    @Published public var installETAText: String? = nil
    /// The alias currently installing, if any.
    @Published public var installingAlias: String? = nil
    var runTask: Task<Void, Never>?
    /// Work spawned OUTSIDE `runTask`: an approved or denied pending call,
    /// which runs a tool and then re-enters the loop. `runTask` cannot reach
    /// it (that turn's stream ended when the call was proposed), so `cancel()`
    /// cancels this too or Stop cannot stop a shell command started from the
    /// approval card.
    var toolExecutionTask: Task<Void, Never>?
    /// `run()`'s pre-append work: the awaited `UserPromptSubmit` hook and the
    /// agent slash-command dispatch (state#33).
    ///
    /// Stored so `cancel()` can reach it. The hook is awaited with a 120 s
    /// budget, and while it runs `submitting` is true -- so Send is refused
    /// by `canRun` and Stop was refused by `canCancel`, leaving a wedged hook
    /// with no exit at all and nothing for `cancel()` to cancel.
    var submissionTask: Task<Void, Never>?
    /// The trimmed draft the in-flight submission was started from, while
    /// `submitting` is true. The composer still holds that text until the
    /// awaited hook finishes, so a second Return would otherwise queue the
    /// SAME draft and send it twice.
    var submittingDraft: String?
    var installTask: Task<Void, Never>?
    /// The off-main-actor scan of the LM Studio and custom model directories.
    /// Cancelled and restarted per `refreshModels()`, which several views call
    /// in quick succession.
    var modelScanTask: Task<Void, Never>?
    var tokenEstimateTask: Task<Void, Never>?
    /// Pending debounced archive write; see `persistChatsDebounced()`.
    var chatPersistDebounceTask: Task<Void, Never>?
    /// Pending debounced settings write; see `persistSettingsDebounced()`.
    var settingsPersistDebounceTask: Task<Void, Never>?
    var decodeStartTime: Date?

    /// Bumped once per `executeGenerationTurn` call. A turn's own
    /// `runTask` compares its captured value against this at its tail
    /// before resetting `generating`/`phase`/`runTask`; if a NEWER turn has
    /// already started (the tool-call-continuation trampoline reenters
    /// `executeGenerationTurn` while the previous turn's tail is still
    /// pending), the stale tail is a no-op instead of clobbering the new
    /// turn's state out from under it (state#10).
    var generationEpoch: Int = 0

    /// A non-fork `/skill` expansion produced INSIDE the submission task.
    /// `run()` would park it (the task still holds `submitting`), so the
    /// submission's defer replays it once `submitting` is clear.
    struct DeferredSkillSubmission: Equatable {
        let chatID: UUID
        let text: String
        let presentation: MidTurnInputPresentation?
    }
    var deferredSkillSubmission: DeferredSkillSubmission?

    /// Test seam for scheduled-prompt delivery: a `TurboSparkSession` cannot
    /// be built without a real model. Nil in production.
    var scheduledDeliveryModelReadyOverride: Bool?
    var hasModelReadyForScheduledDelivery: Bool {
        scheduledDeliveryModelReadyOverride ?? (session != nil)
    }

    /// Prevent a stale install consumer from changing a newer install's state.
    /// Cancellation keeps its consumer alive until the native writer exits.
    var installEpoch: Int = 0

    /// Install terms the user accepted, keyed by the audio profile's asset
    /// fingerprint. In memory only: a queued download that outlives a relaunch
    /// is refused by the native installer until the terms are accepted again.
    var acceptedAudioTerms: [String: [String]] = [:]

    /// Consecutive times a `Stop` hook has blocked and re-entered the
    /// current turn (`AppModel+Generation.swift`'s
    /// `dispatchStopAndContinueIfBlocked`). Reset when a turn starts and
    /// when a `Stop` dispatch is not blocked; capped at 8 (Claude Code's
    /// own cap) so a hook that always blocks cannot loop forever.
    var stopHookReentryCount: Int = 0

    /// Creates and initializes the application model, restoring saved settings and chats.
    public init() {
        loadSettings()
        installAttentionEvents()
        loadProfiles()
        restoreModelDownloads()
        modelInstallOwnershipObserver = Self.modelInstallOwnershipChanged.sink { [weak self] in
            self?.objectWillChange.send()
            self?.startNextModelDownloadIfPossible()
        }
        loadProjects()
        loadChats()
        loadWorkspaceTabs()
        loadSessionTabs()
        try? MemoryLedgerStore.shared.importLegacyIfNeeded()
        installBackgroundShellObserver()
        // Ghost Mode opt-in, AFTER `loadChats`: the restored archive is
        // already in place and the temporary chat sits on top of it, selected.
        if alwaysStartInGhostMode {
            enterGhostChat()
        }
        loadGlobalMcpServers()
        reloadSkills()
        reloadAgents()
        reloadPlugins()
        seedBuiltinPlugins()
        refreshModels()
        startCronScheduler()
        startOffPeakDispatcher()
        startMemoryScheduler()
        AppToolRegistry.activeSessionProvider = { [weak self] in
            self?.session
        }
        AppToolRegistry.userSystemPromptProvider = { [weak self] in
            self?.appWideSystemPrompt ?? ""
        }
        AppToolRegistry.subagentSamplingOptionsProvider = { [weak self] in
            self?.samplingOptions() ?? GenerateOptions()
        }
        AppToolRegistry.webToolsEnabledProvider = { [weak self] in
            self?.webSearchEnabled ?? true
        }
        AppToolRegistry.browserActionApprovalProvider = { [weak self] call, project, origin in
            guard let self, let project else { return false }
            return self.browserPermissionApprovalCoordinator.allowsOnce(
                callID: call.id,
                projectID: project.id,
                origin: origin
            )
        }
        AppToolRegistry.browserToolAvailabilityProvider = { [weak self] in
            self?.browserToolAvailability() ?? .disabled
        }
        AppToolRegistry.computerUseToolRuntimeProvider = { [weak self] _, chatID in
            self?.computerUseToolRuntime(chatID: chatID)
        }
        // A no-op unless the user turned computer use on and the helper is
        // in the app bundle (never under tests or `swift run`).
        Task { [weak self] in await self?.startComputerUseHelperIfEnabled() }
        AppToolRegistry.browserToolRuntimeProvider = { [weak self] call, project in
            guard let self, self.browserSettings.enabled else { return nil }
            self.setBrowserPaneOpen(true)
            return self.browserAutomationCoordinator.runtime(
                for: call,
                project: project,
                availability: self.browserToolAvailability()
            )
        }
        AppToolRegistry.subagentProgressSink = { [weak self] key, event in
            await self?.applySubagentEvent(key, event)
        }
        AppToolRegistry.backgroundAgentLauncher = { [weak self] launch in
            guard let self else {
                throw NSError(domain: "TurboSparkTool", code: 26, userInfo: [
                    NSLocalizedDescriptionKey: "Background subagents are unavailable: the app model is gone."
                ])
            }
            return try await self.launchBackgroundAgent(launch)
        }
        AppToolRegistry.backgroundAgentStopper = { [weak self] id, callerChatID in
            guard let self else {
                throw NSError(domain: "TurboSparkTool", code: 26, userInfo: [
                    NSLocalizedDescriptionKey: "Background subagents are unavailable: the app model is gone."
                ])
            }
            return try await self.stopBackgroundAgent(id, callerChatID: callerChatID)
        }
        AppToolRegistry.backgroundAgentContinuer = { [weak self] id, message, callerChatID in
            guard let self else {
                throw NSError(domain: "TurboSparkTool", code: 26, userInfo: [
                    NSLocalizedDescriptionKey: "Background subagents are unavailable: the app model is gone."
                ])
            }
            return try await self.resumeBackgroundAgent(id, message: message, callerChatID: callerChatID)
        }
        AppToolRegistry.subagentCoordinatorPoster = { [weak self] childID, chatID, text in
            guard let self else {
                throw NSError(domain: "TurboSparkTool", code: 26, userInfo: [
                    NSLocalizedDescriptionKey: "Coordinator messaging is unavailable: the app model is gone."
                ])
            }
            return try await self.postSubagentMessage(childID: childID, chatID: chatID, text: text)
        }
        installTurnCheckpointCapture()
        AppToolRegistry.observationRecaller = { [weak self] chatID, id, offset, maximum in
            guard let self else {
                throw ToolObservationStore.ObservationError.invalidRange
            }
            return try await self.recallToolOutput(
                chatID: chatID, observationID: id, offsetBytes: offset, maxBytes: maximum)
        }
        TodoWriteExecutor.onTodosUpdated = { [weak self] targetChatID, newTodos in
            Task { @MainActor [weak self] in
                guard let self = self else { return }
                let chatID = targetChatID ?? self.selectedChatID
                self.updateTodos(for: chatID, todos: newTodos)
            }
        }
        TaskManager.shared.onTasksUpdated = { [weak self] targetChatID, tasks in
            Task { @MainActor [weak self] in
                guard let self = self else { return }
                // Trigger view update
                self.objectWillChange.send()
            }
        }
        SendUserFileExecutor.onFileSent = { [weak self] targetChatID, fileURL, note in
            Task { @MainActor [weak self] in
                guard let self = self else { return }
                NSWorkspace.shared.activateFileViewerSelecting([fileURL])
                self.activeToast = AppToast(
                    message: AppStrings.localized("Presented file: \(fileURL.lastPathComponent)"), style: .info)
            }
        }
        ArtifactRegistrar.onArtifactsProduced = { [weak self] targetChatID, files in
            Task { @MainActor [weak self] in
                self?.registerProducedArtifacts(chatID: targetChatID, files: files)
            }
        }
        PushNotificationExecutor.deliver = { [weak self] title, body, chatID in
            guard let self else { return .optedOut }
            return await self.deliverAgentPush(title: title, body: body, chatID: chatID)
        }
        PushNotificationExecutor.onNotificationPushed = { [weak self] title, message in
            Task { @MainActor [weak self] in
                guard let self = self else { return }
                self.activeToast = AppToast(message: "\(title): \(message)", style: .info)
            }
        }
        // The interactive AskUserQuestion surface (qwen-code parity): the
        // registry routes question calls through this waiter, the transcript
        // card answers them, and the tool result carries the reply back.
        AskUserQuestionExecutor.answerWaiter = { [weak self] chatID, items, toolCallID in
            guard let self else {
                return "The user interface is not available to answer questions."
            }
            return await self.waitForUserAnswers(
                chatID: chatID, items: items, toolCallID: toolCallID)
        }
        // The blocking ExitPlanMode gate, the same shape as the question
        // waiter: the plan card's Start or Request changes is the result.
        PlanModeExecutor.decisionWaiter = { [weak self] chatID, plan, toolCallID in
            guard let self else { return .cancelled }
            return await self.waitForPlanDecision(
                chatID: chatID, plan: plan, toolCallID: toolCallID)
        }
        AppHookStore.shared.refresh(projectDirectory: selectedProject?.rootDirectoryPath)
        // A quarantined settings, chat or project file is the one thing the
        // user must be told about at launch: the app comes up looking EMPTY,
        // which reads as lost data rather than as a file set aside (state#42).
        surfaceStorageIssues()
        Task {
            _ = await self.dispatchLifecycleHook(
                event: .sessionStart, chatID: self.selectedChatID, project: self.selectedProject,
                source: "startup")
        }
    }

    deinit {
        // Releasing our reference alone leaves the run loop polling shared state.
        cronPollTimer?.invalidate()
        offPeakTimer?.invalidate()
        memorySchedulerTimer?.invalidate()
    }

    /// Combined list of all currently active (enabled) MCP servers from global settings and active project.
    public var activeMcpServers: [McpServerConfig] {
        AppToolCatalogMcp.visibleServers(global: globalMcpServers, project: selectedProject)
    }

    /// Currently selected project if any.
    public var selectedProject: AppProject? {
        guard let id = selectedProjectID else { return nil }
        return projects.first { $0.id == id }
    }

    /// Active agent profile for the current context.
    public var activeAgentType: AppAgentType {
        selectedProject?.agentType ?? .coder
    }

    /// Metadata and capabilities for the currently loaded model session.
    public var info: SessionInfo? { session?.info }

    /// Switches the primary interaction mode and saves it as the default for future launches.
    func setChatSidebarMode(_ mode: ChatSidebarMode) {
        guard chatSidebarMode != mode else { return }
        chatSidebarMode = mode
        persistSettings()
    }

    public func setInteractionMode(_ mode: AppInteractionMode) {
        self.interactionMode = mode
        persistSettings()
    }

    /// Opens the application Settings window and navigates to the requested tab.
    public func openSettings(tab: AppSettingsView.SettingsTab = .engine) {
        // Stored as well as posted: on a fresh launch the Settings view does
        // not exist yet, so the notification reaches no subscriber. The view
        // consumes this value when it appears.
        requestedSettingsTab = tab
        NotificationCenter.default.post(name: .openSettingsTab, object: tab)
        NSApp.sendAction(Selector(("showSettingsWindow:")), to: nil, from: nil)
    }

    /// Displays a toast notification and posts an accessible VoiceOver announcement.
    public func showToast(_ message: String, style: AppToast.Style = .info, duration: TimeInterval = 3.0) {
        activeToast = AppToast(message: message, style: style, duration: duration)
        _ = AccessibilityNotification.Announcement.post(.init(message))
    }

    /// Dismisses the active toast notification immediately.
    public func dismissToast() {
        activeToast = nil
    }

    /// Brings the application to the foreground and presents the main window,
    /// optionally navigating to a specific application section.
    public func showMainWindow(navigatingTo section: AppNavigationSection? = nil) {
        if let section {
            activeSection = section
        }
        NSApp.activate(ignoringOtherApps: true)
        if let window = NSApp.windows.first(where: { $0.canBecomeMain }) {
            window.makeKeyAndOrderFront(nil)
        }
    }

    /// Background synchronization hook invoked when a generation turn completes.
    private func onGenerationFinished() {
        // startNextModelDownloadIfPossible refuses while `generating`, so an
        // install that finished mid-reply left the next queued row waiting
        // for a trigger that never came again.
        startNextModelDownloadIfPossible()
        if syntextIndexingEnabled,
           selectedProject?.syntextIndexEnabled == true,
           let rootURL = selectedProject?.rootDirectoryURL {
            Task.detached(priority: .utility) {
                await SyntextIndexManager.shared.syncQuietly(for: rootURL)
            }
        }
    }
}
