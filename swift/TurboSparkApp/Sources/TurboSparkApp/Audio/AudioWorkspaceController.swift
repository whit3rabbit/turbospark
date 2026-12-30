import AppKit
import AVFoundation
import Combine
import Foundation
import Metal
import MLX
import Qwen3TTS
import TurboSpark
import UniformTypeIdentifiers

enum AudioTranscriptExportFormat: String, CaseIterable { case text, srt, vtt, json }
struct AudioCaptureApplication: Identifiable { var id: Int32; var name: String }
struct AudioCaptureMicrophone: Identifiable { var id: String; var name: String }

@MainActor
final class AudioWorkspaceController: ObservableObject {
    @Published var page: AudioWorkspacePage = .transcribe { didSet { persistPreferences(); dropPendingMusicRunIfReplaced() } }
    @Published var recipe = AudioRecipe() { didSet { persistPreferences(); dropPendingMusicRunIfReplaced() } }
    @Published var items: [AudioLibraryItem] = []
    // Several paths select a take by assigning here (a new generation, an
    // import, a recording), not through `select`. A player left over from the
    // previous selection would otherwise be resumed by Play and replay the old take.
    @Published var selectedID: UUID? { didSet { if selectedID != oldValue { stopPlayback() } } }
    @Published var profiles: [AudioProfile] = []
    @Published var isRefreshingModels = false
    @Published var modelCatalogError: String?
    /// Installs the receipt store does not recognise yet but whose identity
    /// matches a pinned profile (for example a music model pulled by the CLI,
    /// which writes no receipt). Adopting one verifies it and makes it usable.
    @Published var needsAdoption: [AudioLegacyInstall] = []
    /// Installs that exist on disk but cannot be used as they are, with the
    /// engine's reason. Shown so a broken install is visible, not just absent.
    @Published var incompatibleInstalls: [AudioIncompatibleInstall] = []
    /// Installs in a library whose drive is not connected (task 6.10). A state to
    /// show, not an error: they are not `incompatibleInstalls`, they are not in
    /// `installedPaths`, and none of them can be run.
    @Published var notConnectedInstalls: [AudioNotConnectedInstall] = []
    /// The verified installs with their sizes, and managed audio installs the
    /// catalog no longer lists, for Installed > Audio. The rows carry the library
    /// and the size a move needs (task 6.11); `installedPaths` is derived from
    /// the same rows.
    @Published var installedRecords: [AudioInstalledRecord] = []
    @Published var otherAudioInstalls: [AudioInstalledRecord] = []
    @Published var isManagingInstall = false
    @Published var familyCapabilities: [AudioFamilyCapability] = []
    @Published var search = ""
    @Published var isBusy = false
    /// A voice call reads replies with the resident Qwen3-TTS or Breeze
    /// model, so the idle unload leaves it loaded until the call ends.
    var voiceCallHoldsModel = false
    @Published var isInstalling = false
    @Published var isRecording = false
    @Published var recordingSetupStatus: String?
    /// The page that started the current capture (SpeechToTextMode.swift).
    @Published var captureOrigin: AudioCaptureOrigin?
    var hasRecordingActivity: Bool { isRecording || recordingSetupStatus != nil }
    /// True while another feature holds the microphone: a voice call (OC-08).
    /// Set by the app model; recording refuses to start beside it.
    var externalCaptureActive: () -> Bool = { false }
    @Published var isPaused = false
    @Published var recordingSeconds: Double = 0
    @Published var recordingLevels: [AudioCapture.InputSource: Float] = [:]
    var inputLevel: Float { recordingLevels.values.max() ?? 0 }
    /// Whether this take has heard anything from the system source. A refused
    /// tap delivers silence, which is the only sign of the refusal.
    @Published var heardSystemAudio = false
    @Published var status = AppStrings.localized("Saved in this profile")
    @Published var error: String?
    @Published var progress: Double?
    @Published var generationProgress: AudioGenerationProgress?
    /// The run in progress, not saved yet: its assets must not be collected.
    @Published var activeGeneration: AudioLibraryItem? { didSet { refreshPendingPins() } }
    /// Stages of the active speech run, for the Voice Cloning progress card.
    @Published var speechRun: AudioSpeechRunProgress?
    var activeRunID: UUID?
    @Published var transcriptBacklog = 0
    @Published var isPlaying = false
    @Published var isExporting = false
    @Published var playbackTime: Double = 0
    @Published var playbackItemID: UUID?
    @Published var captureMicrophone = true
    @Published var captureSystemAudio = false
    @Published var selectedApplicationID: Int32?
    @Published var audioApplications: [AudioCaptureApplication] = []
    @Published var microphoneID: String?
    @Published var microphones: [AudioCaptureMicrophone] = []
    var allowPortableExperiment: Bool {
        get { recipe.experimentalBackend == "portable" }
        set { recipe.experimentalBackend = newValue ? "portable" : nil }
    }
    var allowExperimentalMetal: Bool {
        get { recipe.experimentalBackend == "experimental_metal" }
        set { recipe.experimentalBackend = newValue ? "experimental_metal" : nil }
    }
    @Published var liveTranscription = true
    /// Streaming live text for the take being recorded (AudioWorkspaceLive.swift).
    let live = AudioLiveText()
    /// Words, meaning and sound search over the library (AudioLibrarySearch.swift).
    let librarySearch = AudioLibrarySearch()
    @Published var pendingSaves: [UUID: AudioLibraryItem] = [:]
    @Published var pendingTranscriptEdits: [UUID: [AudioLibrarySegment]] = [:]
    /// Typed notes not yet saved, by item (AudioWorkspaceNotes.swift).
    @Published var pendingUserNotes: [UUID: String] = [:]
    @Published var preferences = AudioWorkspacePreferences()
    @Published var installedPaths: [String: String] = [:]
    private var cachedMusicSamplingPath: String?
    private var cachedMusicSampling: AudioMusicSamplingRecommendation?

    let pendingAssetOwner = UUID()
    let lifetime = AudioOperationLifetime()
    var summaryHandler: ((AudioLibraryItem, InstalledModel?, @escaping @MainActor (AudioSummaryProgress) -> Void) async throws -> AudioMeetingSummary)?
    /// Runs one prompt on the chat model (loading `InstalledModel` first when
    /// given) and streams its text. Set by the owner; Ask uses it.
    var promptHandler: ((_ system: String, _ user: String, InstalledModel?, @escaping @MainActor (String) -> Void) async throws -> String)?
    /// Questions asked about meetings this session (AudioMeetingAskView.swift).
    let ask = AudioMeetingAskState()
    /// Notes being written for one take, shown while they stream in. Never
    /// saved: only the finished summary reaches `item.summary`.
    @Published var summaryPreview: AudioSummaryPreview?
    /// Whether the model at a path is being moved to another library. The move removes
    /// the original folder when it ends, so a session is never opened from a path for
    /// which this says yes (`residentSession`, the Qwen speech job). Set by the owner.
    var modelMoving: ((String) -> Bool)?
    /// Why the model with this alias must not be deleted now (it is attached to
    /// the local server), or nil. The server holds the files open, and text and
    /// image installs already refuse for the same reason. Set by the owner.
    var deleteBlockedReason: ((String) -> String?)?
    /// Told after an install is removed or forgotten, so the owner can refresh
    /// the Libraries view and drop a server attachment that named it.
    var onInstalledModelsChanged: ((String) -> Void)?
    /// The alias of the download in flight, if any. Set by the owner, which
    /// runs the queue; a download keeps its picker row until it lands.
    var installingAlias: (() -> String?)?
    var summaryAvailable: (() -> Bool)?
    var availableChatModels: (() -> [InstalledModel])?
    var selectedChatModel: (() -> InstalledModel?)?
    var selectChatModel: ((InstalledModel) -> Void)?
    var canSummarizeMeeting: Bool {
        selectedItem?.preferredTranscript != nil &&
            (summaryAvailable?() == true || selectedChatModel?() != nil || !(availableChatModels?().isEmpty ?? true))
    }
    /// Queues a managed download. The second argument lists the ids of the
    /// profile's acknowledgments the user accepted; the third is the library it
    /// goes into (nil is This Mac).
    var installHandler: ((AudioProfile, [String], String?) -> Bool)?
    /// The default library for downloads, nil for This Mac (requirement 2.2), for
    /// installs that offer no destination menu. Set by the owner.
    var defaultInstallLibrary: (() -> String?)?
    /// How the catalog is read: the live engine, or a test's answer. It runs off
    /// the main actor.
    let catalogReader: @Sendable () throws -> AudioCatalogSnapshot
    /// The one door to the engine for an install that no queue owns.
    let installService: ModelLibraryService
    let library: AudioLibraryStore
    let assets: ManagedAssetStore
    var profileID: String?
    var epoch = UUID()
    var isShutDown = false
    var loading = true
    var modelsRefreshPending = false
    var jobTask: Task<Void, Never>?
    var preferencesTask: Task<Void, Never>?
    var transcriptSaveTasks: [UUID: Task<Void, Never>] = [:]
    var userNotesSaveTasks: [UUID: Task<Void, Never>] = [:]
    var idleTask: Task<Void, Never>?
    var deletionCleanupTask: Task<Void, Never>?
    @Published var opening: AudioModelOpening?
    var qwenSpeechJob: Qwen3TTSSpeechJob?
    var qwenLoadDependencies = AudioQwenLoadDependencies()
    var breezeLoad: @Sendable (URL) async throws -> BreezeTTSModel = { try await BreezeTTSModel.fromModelDirectory($0) }
    var voiceIsolatorLoadDependencies = AudioVoiceIsolatorLoadDependencies()
    var referencePreviewTask: Task<Void, Never>?
    var referencePlayer: AVAudioPlayer?
    @Published var referencePlaying = false
    /// Told whenever the resident session is set or cleared, from any of the
    /// sites that do so, so the eject coordinator's snapshot of loaded models
    /// stays current without polling.
    var onResidentModelChanged: (() -> Void)?
    /// The Meeting take whose Name the Speakers sheet is due, and the voice
    /// whose sample plays there, by speaker key (AudioSpeakerLabels.swift).
    @Published var speakerNamingID: UUID?
    @Published var speakerSampleKey: String?
    @Published var session: AudioSession? { didSet { onResidentModelChanged?() } }
    @Published var qwenModel: Qwen3TTSModel?
    /// Breeze TTS 2 on MLX (BreezeTTSSpeechJob.swift). Released wherever the
    /// Qwen model is, so two Swift speech models are never resident at once.
    @Published var breezeModel: BreezeTTSModel?
    /// The offline Voice Isolator on MLX (VoiceIsolatorMLXModel.swift).
    /// Released wherever the Qwen model is.
    var voiceIsolatorModel: VoiceIsolatorMLXModel?
    /// The realtime Voice Isolator on MLX for live noise reduction and the
    /// install it came from (VoiceIsolatorMLXLive.swift). Released wherever
    /// the Qwen model is.
    var liveVoiceIsolator: (path: String, model: VoiceIsolatorMLXLiveModel)?
    var liveCleanerDependencies = AudioLiveCleanerDependencies()
    /// A resident FluidAudio recognizer (AudioWorkspaceFluid.swift). Released
    /// wherever the Rust session and Qwen model are.
    var fluidTranscriber: (any FluidAudioTranscriber)?
    @Published var loadedModelAlias: String?
    var sessionKey: String?
    /// The folder `session` was opened from. Only meaningful while `session`
    /// is set; read it through `residentModelPath`.
    var sessionPath: String?
    var residentModelPath: String? { session == nil ? nil : sessionPath }
    var modelAccessURL: URL?
    var capture: AudioCapture?
    var recordingSetupTask: Task<Void, Never>?
    var recordingSetupAttempt: UUID?
    var recordingSetupDependencies = AudioRecordingSetupDependencies()
    var isDraftJob = false
    var recordingID: UUID?
    /// The recording that becomes the cloning reference when it stops.
    @Published var voiceReferenceRecordingID: UUID?
    /// Clean reference is running (AudioWorkspaceReferenceCleaning.swift).
    @Published var isCleaningVoiceReference = false
    /// Runs the enhancement job for Clean reference. Nil uses the resident
    /// session; tests replace it so no model is needed.
    var referenceCleaningRunner: AudioReferenceCleaningRunner?
    var pendingRefinementIDs: [UUID] = []
    var nextDraftAttemptAt = Date.distantPast
    var draftThrough: Double = 0
    var draftRequestedThrough: Double = 0
    var timer: Timer?
    var player: AVAudioPlayer?
    var playbackURL: URL?
    var playbackTask: Task<Void, Never>?
    var playbackLifetime: AudioOperationLifetime?
    var exportTask: Task<Void, Never>?
    var importTask: Task<Void, Never>?
    var scratchURLs: Set<URL> = []

    init(
        library: AudioLibraryStore = AudioLibraryStore(), assets: ManagedAssetStore = .shared,
        catalogReader: @escaping @Sendable () throws -> AudioCatalogSnapshot = AudioCatalogSnapshot.live,
        installService: ModelLibraryService = LiveModelLibraryService()
    ) {
        self.library = library; self.assets = assets
        self.catalogReader = catalogReader; self.installService = installService
        profileID = ProfileVaultStore.shared.session?.profileID
        do {
            preferences = try library.preferences()
            recipe = preferences.recipe; page = preferences.page
            // The saved recipe's duration is its own model's.
            if page == .music { musicDurationAlias = recipe.modelID }
            restoreCaptureSources()
            // A saved page or task from a build that offered controls the
            // runtime cannot open would restore into a dead end.
            if !AudioWorkspacePage.tools.contains(page), page == .cleanup { page = .library }
            if AudioTask(rawValue: recipe.task)?.isRunnable == false {
                recipe.task = AudioTask.speechToText.rawValue
            }
            let loaded = try library.loadReporting()
            items = loaded.items
            if loaded.unreadable > 0 {
                status = AppStrings.localized("Recordings set aside because they could not be read: \(loaded.unreadable)")
            }
            try library.collectUnusedAssets()
            for index in items.indices where items[index].recoverInterrupted() { try library.save(items[index]) }
        } catch { self.error = error.localizedDescription }
        loading = false
        refreshModels()
        timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
            Task { @MainActor in self?.tick() }
        }
    }
    var selectedItem: AudioLibraryItem? {
        if let activeGeneration, activeGeneration.id == selectedID { return activeGeneration }
        return items.first { $0.id == selectedID }
    }
    var task: AudioTask {
        switch page {
        case .record, .transcribe: return .speechToText
        case .voiceover, .voiceClone, .voiceDesign: return .textToSpeech
        case .music: return .music
        case .cleanup: return recipe.task == AudioTask.separation.rawValue ? .separation : .enhancement
        case .library: return AudioTask(rawValue: recipe.task) ?? .speechToText
        case .advanced:
            // Clean Up's operations are not in Advanced's picker. Carried over,
            // they left the picker blank.
            let saved = AudioTask(rawValue: recipe.task) ?? .speechToText
            return saved == .enhancement || saved == .separation ? .speechToText : saved
        }
    }
    var availableProfiles: [AudioProfile] {
        // VAE, DiT and planner add-ons are choices on the ACE-Step model, never models to run.
        var choices = profiles.filter {
            $0.identity.task == task && speechProfileMatchesPage($0) && AudioRuntimeProvider($0) != .unsupported
                && $0.family != Self.aceStepVAEFamily && $0.family != Self.aceStepDiTFamily
                && $0.family != Self.aceStepPlannerFamily
        }
        if page == .music { return Self.curatedMusicProfiles(choices) }
        if page == .voiceClone { return Self.curatedCloneProfiles(choices) }
        if page == .advanced && task == .speechToText { choices.append(Self.localQwenProfile) }
        if task == .music { choices = Self.preferredMusicProfiles(choices) }
        return choices
    }
    /// What the model menu lists: `availableProfiles` that exist on this Mac. The
    /// catalog is not a menu of models to pick, it is where Discover downloads from,
    /// so a deleted model leaves the menu instead of turning into a download button.
    /// A drive that is away, an install without a receipt, a checkpoint folder, the
    /// download in flight and a profile with nothing to download (the local Qwen
    /// checkpoint) stay listed.
    var pickerProfiles: [AudioProfile] {
        // Both Music models are listed before either is installed: this menu is
        // where the second one is found and downloaded.
        if page == .music { return availableProfiles }
        let downloading = installingAlias?()
        return availableProfiles.filter { profile in
            let alias = profile.identity.alias
            return !installStatus(for: profile).offersDownload
                || adoptable(alias) != nil
                || alias == downloading
                || profile.identity.repository.isEmpty
        }
    }
    /// The voice-cloning models the Voice Cloning page offers, in the order it
    /// lists them. One size per engine: the other Qwen3-TTS and OmniVoice installs
    /// in the catalog stay usable from Advanced and Voiceover, they are not choices
    /// here. A model absent from this list is never listed on the page.
    nonisolated static let curatedCloneAliases = [
        "omnivoice-8bit", "qwen3-tts-12hz-17b-base-8bit", "fish-drama3-4bit", "breeze-tts-2-mxfp4", "megatts3-f32",
    ]
    /// `profiles` narrowed to `curatedCloneAliases`, in that order.
    nonisolated static func curatedCloneProfiles(_ profiles: [AudioProfile]) -> [AudioProfile] {
        curatedCloneAliases.compactMap { alias in profiles.first { $0.identity.alias == alias } }
    }
    static let localQwenProfile = AudioProfile(
        identity: AudioProfileIdentity(task: .speechToText, alias: "local-qwen3-asr", repository: "", revision: "", assetFingerprint: ""),
        family: "qwen3_asr", displayName: "Qwen3-ASR (local checkpoint)",
        capabilities: AudioCapabilities(operations: ["transcribe"], timing: "clip", backend: "experimental_metal_or_portable", cancellation: "decode_step", canRun: false,
            unavailableReason: "Choose a local checkpoint and an experimental backend in Advanced."),
        pcmFormat: AudioPCMFormat(sampleRate: 16_000, channels: 1), readiness: "implemented_unqualified")
    var selectedProfile: AudioProfile? { availableProfiles.first { $0.identity.alias == recipe.modelID } }
    var modelInstalled: Bool {
        guard let id = recipe.modelID else { return false }
        return installedPaths[id] != nil || preferences.localModels[id] != nil || AppleSpeech.isBuiltIn(id)
    }
    /// Whether `profile` can be used, is installed on a drive that is away, or is
    /// not installed. The picker and the install button read this, so an offline
    /// install is shown as such and never offered a download.
    func installStatus(for profile: AudioProfile) -> AudioInstallStatus {
        if AppleSpeech.isBuiltIn(profile.identity.alias) { return .installed }
        return AudioInstallStatus.resolve(
            alias: profile.identity.alias, installedPaths: installedPaths,
            localModels: Set(preferences.localModels.keys), notConnected: notConnectedInstalls)
    }
    var selectedLocalModelURL: URL? {
        guard let id = recipe.modelID, let bookmark = preferences.localModels[id] else { return nil }
        var stale = false
        return try? URL(resolvingBookmarkData: bookmark, options: [.withSecurityScope, .withoutUI, .withoutMounting], relativeTo: nil, bookmarkDataIsStale: &stale)
    }
    var selectedProfileIsRunnable: Bool {
        selectedProfile.map { AudioRuntimeProvider($0).canRun($0) } == true
            || (page == .advanced && allowPortableExperiment && ["kokoro", "omnivoice", "qwen3_asr"].contains(selectedProfile?.family ?? ""))
            || (page == .advanced && allowExperimentalMetal && selectedProfile?.family == "qwen3_asr")
    }
    var canRun: Bool {
        if usesSystemVoice { return canSpeakWithSystemVoice }
        // A run opens its model itself, so one started during a manual load
        // would open a second copy beside it.
        guard !isBusy, opening == nil, !isInstalling, !isShutDown, !hasRecordingActivity, importTask == nil, modelInstalled else { return false }
        guard selectedProfileIsRunnable else { return false }
        switch task {
        case .speechToText, .enhancement, .separation, .alignment, .diarization, .speechDetection, .codec, .languageIdentification:
            return selectedItem?.clips.isEmpty == false
        case .textToSpeech: return !recipe.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && speechValidationMessage == nil
        case .music:
            return musicMissingPartMessage == nil && musicSettingsAllowRun
        }
    }
    /// Whether the music settings can run, apart from parts not installed yet.
    var musicSettingsAllowRun: Bool {
        !recipe.caption.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && musicSettingsValidationMessage == nil
            && (!isRestyling || recipe.restyle?.source != nil)
            && (musicDescriptor.takesSongSettings
                || recipe.effectiveMusicStepsOverride.map { (1...30).contains($0) } ?? true)
    }
    var musicMemoryAdvice: MusicMemoryAdvisor.Profile {
        MusicMemoryAdvisor.evaluate(for: selectedProfile)
    }
    /// The model whose duration `recipe.durationSeconds` currently holds on
    /// the Music page. Nil after another page had the recipe.
    var musicDurationAlias: String?
    @Published var musicTakeOrder: MusicTakeOrder = .newest
    /// Takes per Generate on the Music page (`musicBatchRange`).
    @Published var musicBatchSize = 1
    /// A batch's runs still to start, and its size; empty and 0 outside one.
    @Published var musicBatchQueue: [AudioRecipe] = []
    @Published var musicBatchTotal = 0
    /// The song waiting for its downloads (MusicRequiredDownloads.swift).
    @Published var pendingMusicRun: PendingMusicRun?
    /// Why the last waiting song was not generated, until the next press.
    @Published var musicRunNotice: String?
    /// The state of a profile's newest row in the app's download queue, or nil
    /// for none. Set by the owner.
    var downloadStatus: ((AudioProfile) -> ModelDownload.Status?)?
    /// The batch's running take. Only its end starts the next one.
    var musicBatchRunID: UUID?
    var musicSamplingRecommendation: AudioMusicSamplingRecommendation {
        let installed = selectedProfile.flatMap { installedPaths[$0.identity.alias] }
        let modelURL = selectedLocalModelURL ?? installed.map { URL(fileURLWithPath: $0) }
        guard let modelURL else { return .fast }
        if cachedMusicSamplingPath == modelURL.path, let cachedMusicSampling {
            return cachedMusicSampling
        }
        let scoped = modelURL.startAccessingSecurityScopedResource()
        defer { if scoped { modelURL.stopAccessingSecurityScopedResource() } }
        let recommendation = AudioMusicSamplingRecommendation.read(configAt: modelURL)
        cachedMusicSamplingPath = modelURL.path
        cachedMusicSampling = recommendation
        return recommendation
    }
    var musicValidationMessage: String? {
        guard task == .music else { return nil }
        return musicMissingPartMessage ?? musicSettingsValidationMessage
    }
    /// The part of `musicValidationMessage` a download cannot fix.
    var musicSettingsValidationMessage: String? {
        if musicDescriptor.isAceStep, let message = recipe.aceSettings.guidedSettingsProblem { return message }
        if let message = musicLoRAValidationMessage { return message }
        guard isRestyling else { return MusicMemoryAdvisor.validate(recipe: recipe, profile: selectedProfile) }
        // A restyle is as long as its source; without one there is nothing to size yet.
        guard let source = recipe.restyle?.source else { return nil }
        if let message = repaintValidationMessage { return message }
        return MusicMemoryAdvisor.validateRestyle(
            recipe: recipe, duration: source.duration, profile: selectedProfile,
            extendedTo: isRepainting ? recipe.restyle?.repaint?.end : nil)
    }
    func setMusicContextToMaxIfSupported() {
        let advice = musicMemoryAdvice
        if recipe.music == nil {
            recipe.music = AudioMusicSettings(
                contextSize: advice.maxModelContextTokens,
                maxFrames: advice.maxSupportedFrames,
                frameRate: advice.frameRate
            )
        } else {
            recipe.music?.contextSize = advice.maxModelContextTokens
            recipe.music?.maxFrames = advice.maxSupportedFrames
            recipe.music?.frameRate = advice.frameRate
        }
        recipe.durationSeconds = advice.maxSupportedSeconds
    }
    var presets: [AudioPreset] { preferences.presets }
    var playbackDuration: Double {
        if let player { return player.duration }
        if let playbackItemID, let take = items.first(where: { $0.id == playbackItemID }) { return take.duration }
        return selectedItem?.duration ?? 0
    }
    var filteredItems: [AudioLibraryItem] {
        let query = search.trimmingCharacters(in: .whitespacesAndNewlines)
        return items.filter {
            !$0.isEmptyGeneratedAttempt && (query.isEmpty || $0.title.localizedCaseInsensitiveContains(query)
                || $0.collection.localizedCaseInsensitiveContains(query)
                || ($0.preferredTranscript?.segments.contains { $0.text.localizedCaseInsensitiveContains(query) } ?? false))
        }.sorted { $0.favorite == $1.favorite ? $0.createdAt > $1.createdAt : $0.favorite }
    }
    func valid(_ token: UUID) -> Bool {
        guard !isShutDown, epoch == token else { return false }
        if profileID == nil, let current = ProfileVaultStore.shared.session?.profileID {
            profileID = current
        }
        if let profileID {
            return ProfileVaultStore.shared.session?.profileID == profileID
        }
        return true
    }
    func tick() {
        if let capture, isRecording { recordingSeconds = capture.currentElapsed() }
        enforceVoiceReferenceRecordingLimit()
        // Assigning an unchanged value still publishes, which redrew every
        // view observing the controller four times a second.
        let playing = referencePlayer?.isPlaying == true
        if referencePlaying != playing { referencePlaying = playing }
        if let player {
            let time = player.currentTime
            if playbackTime != time { playbackTime = time }
            if isPlaying != player.isPlaying { isPlaying = player.isPlaying }
        }
        advancePendingMusicRun()
        if !isBusy { startNextDraft() }
    }
    func persistPreferences() {
        guard !loading, !isShutDown else { return }
        preferencesTask?.cancel()
        preferencesTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(250))
            guard !Task.isCancelled, let self else { return }
            self.flushPreferences()
        }
    }
    func flushPreferences() {
        preferences.page = page; preferences.recipe = recipe
        if task == .textToSpeech, let speech = recipe.speech {
            if preferences.speechModes == nil { preferences.speechModes = [:] }
            preferences.speechModes?[speech.mode.rawValue] = speech
        }
        // Music saves its model only when the user picks one (`selectMusicModel`).
        rememberMusicDuration()
        if page != .music, let model = recipe.modelID { preferences.selectedModels[modelSelectionKey] = model }
        do {
            try library.savePreferences(preferences)
            if !isBusy && error == nil { status = AppStrings.localized("Saved in this profile") }
        }
        catch { fail(error) }
    }
    func selectPage(_ page: AudioWorkspacePage) {
        guard self.page != page else { return }
        flushPreferences()
        stopReferencePreview(); stopSystemVoice()
        let leaving = self.page
        self.page = page
        // Another page may change the shared duration; Music reapplies its own.
        musicDurationAlias = nil
        // Speech-to-Text and Record set sources differently; each gets its own back.
        if page == .transcribe || (page == .record && leaving == .transcribe) { restoreCaptureSources() }
        recipe.task = task.rawValue
        recipe.modelID = preferences.selectedModels[modelSelectionKey]
        if page != .advanced { recipe.experimentalBackend = nil }
        restoreModelSelection()
        normalizeModelOptions()
        if task == .textToSpeech, let mode = recipe.speech?.mode,
           let saved = preferences.speechModes?[mode.rawValue] { recipe.speech = saved }
    }
    func selectTask(_ value: String) {
        flushPreferences()
        recipe.task = value
        recipe.modelID = preferences.selectedModels[value]
        restoreModelSelection()
        normalizeModelOptions()
    }
    func restoreModelSelection() {
        // Music's models are listed before they are downloaded.
        if page == .music {
            restoreMusicSelection()
            return
        }
        // The choice follows what the menu lists (`pickerProfiles`), not the
        // catalog. A saved choice that was deleted, or whose drive is gone for good,
        // must not pin a row in the menu or come back on the next refresh; with no
        // model installed the choice is empty and the pane points at Discover.
        let listed = pickerProfiles
        let isListed = { (alias: String) in listed.contains { $0.identity.alias == alias } }
        if let id = recipe.modelID, isListed(id) { return }
        if let remembered = preferences.selectedModels[modelSelectionKey], isListed(remembered) {
            recipe.modelID = remembered
            return
        }
        if page == .transcribe,
           let shared = SpeechToTextModels.resolve(
               speechToTextMode, .final, profiles: profiles, selected: preferences.selectedModels, isInstalled: isInstalled),
           isListed(shared.identity.alias) {
            // A mode with no choice of its own starts from the shared one.
            recipe.modelID = shared.identity.alias
        } else if task == .speechToText {
            // Catalog order lists Whisper first; the preference order puts the
            // most accurate runnable transcriber first.
            // An installed model that cannot run here is never preselected.
            recipe.modelID = Self.preferredSpeechProfiles(listed).first(where: { AudioRuntimeProvider($0).canRun($0) })?.identity.alias
        } else if task == .music {
            recipe.modelID = Self.preferredMusicProfiles(listed).first?.identity.alias
        } else if task == .textToSpeech {
            // A new speech workspace should start with an executable provider.
            recipe.modelID = listed.first(where: { AudioRuntimeProvider($0).canRun($0) })?.identity.alias
        } else {
            recipe.modelID = listed.first?.identity.alias
        }
    }
    // Fluid Speech Pro ranks after Ultra until this repo measures its WER;
    // only its transcript parity with the CPU port is gated. Its CPU row
    // (the one with clean transcripts) is slower than any Core ML row.
    static let speechPreference = ["parakeet-ultra-coreml", "fluid-speech-pro-coreml", "parakeet-redux-coreml",
                                   "fluid-speech-pro-mlx-8bit", "whisper-base"]
    static func preferredMusicProfiles(_ profiles: [AudioProfile]) -> [AudioProfile] {
        profiles.enumerated().sorted { left, right in
            let leftIsDefault = left.element.identity.alias == defaultMusicProfileAlias
            let rightIsDefault = right.element.identity.alias == defaultMusicProfileAlias
            return leftIsDefault != rightIsDefault ? leftIsDefault : left.offset < right.offset
        }.map(\.element)
    }
    /// Runnable before not runnable, then the single-language final-pass model
    /// for the UI's language (`languageCode`, nil for none), then
    /// `speechPreference` order, then catalog order. Runnable is the provider's
    /// verdict: a FluidAudio row's Rust `canRun` is false by design.
    static func preferredSpeechProfiles(_ profiles: [AudioProfile],
                                        languageCode: String? = AudioModelLanguage.uiLanguageCode) -> [AudioProfile] {
        let rank = { (profile: AudioProfile) in speechPreference.firstIndex(of: profile.identity.alias) ?? speechPreference.count }
        let runs = { (profile: AudioProfile) in AudioRuntimeProvider(profile).canRun(profile) }
        let dedicated = { (profile: AudioProfile) in AudioModelLanguage.isDedicated(profile, to: languageCode) }
        return profiles.enumerated().sorted { a, b in
            if runs(a.element) != runs(b.element) { return runs(a.element) }
            if dedicated(a.element) != dedicated(b.element) { return dedicated(a.element) }
            let (left, right) = (rank(a.element), rank(b.element))
            return left != right ? left < right : a.offset < b.offset
        }.map(\.element)
    }
    func selectModel(_ alias: String?) {
        guard page != .music else { selectMusicModel(alias); return }
        recipe.modelID = alias
        normalizeModelOptions()
    }
    func normalizeModelOptions() {
        guard let profile = selectedProfile else { return }
        let capabilities = profile.capabilities
        if profile.family == "qwen3_tts" {
            var speech = recipe.speech ?? AudioSpeechSettings()
            speech.mode = Self.speechMode(for: profile)
            recipe.speech = speech
            if !speechSupportsStyle { recipe.speech?.instruction = "" }
        } else if profile.family == "breeze_tts" && page != .voiceover {
            // One Breeze profile serves both pages: an instruction designs a
            // voice there, and directs the reference voice on Voice Cloning.
            var speech = recipe.speech ?? AudioSpeechSettings()
            speech.mode = page == .voiceDesign ? .design : .clone
            if speech.cloneOptions == nil { speech.cloneOptions = AudioCloneOptions() }
            recipe.speech = speech
        } else if Self.clonesNatively(profile) && page != .voiceover {
            // Keep the reference across model switches; it is the voice.
            // Voiceover runs the same model without one (`runClonesNatively`).
            var speech = recipe.speech ?? AudioSpeechSettings()
            speech.mode = .clone
            speech.instruction = ""
            if speech.cloneOptions == nil { speech.cloneOptions = AudioCloneOptions() }
            recipe.speech = speech
        } else {
            recipe.speech = nil
        }
        if MusicModelDescriptor.of(profile.family).takesSongSettings {
            // The duration alone sizes these: no frame or context settings.
            applyAceStepDefaults()
        } else if task == .music || profile.identity.task == .music {
            let advice = musicMemoryAdvice
            if recipe.music == nil {
                recipe.music = AudioMusicSettings(
                    contextSize: capabilities.maxContextTokens ?? advice.maxModelContextTokens,
                    maxFrames: capabilities.maxAudioFrames ?? advice.maxSupportedFrames,
                    frameRate: Double(capabilities.frameRateHz ?? Int(advice.frameRate))
                )
                if advice.canSupportMaxContext && recipe.durationSeconds == 10 {
                    recipe.durationSeconds = advice.maxSupportedSeconds
                }
            } else {
                if let ctx = capabilities.maxContextTokens { recipe.music?.contextSize = ctx }
                if let frames = capabilities.maxAudioFrames { recipe.music?.maxFrames = frames }
                if let rate = capabilities.frameRateHz { recipe.music?.frameRate = Double(rate) }
            }
        }
        if !capabilities.languages.isEmpty, !capabilities.languages.contains(recipe.language) {
            recipe.language = task == .speechToText ? "auto" : capabilities.languages[0]
        }
        if !capabilities.voices.isEmpty, !capabilities.voices.contains(recipe.voice) {
            recipe.voice = capabilities.voices[0]
        }
    }
    func useDownloadedModel() {
        guard !isBusy, !hasRecordingActivity, let id = recipe.modelID,
              installedPaths[id] != nil else { return }
        preferences.localModels.removeValue(forKey: id)
        flushPreferences()
    }
    func select(_ item: AudioLibraryItem) {
        guard item.id != selectedID else { return }
        stopPlayback(); selectedID = item.id
        if page == .library { recipe = item.recipe }
    }
    func publish(_ item: AudioLibraryItem) {
        if let index = items.firstIndex(where: { $0.id == item.id }) { items[index] = item }
        else { items.insert(item, at: 0) }
        if !isBusy { status = AppStrings.localized("Saved in this profile") }
    }
    func refreshPendingPins() {
        let references = pendingSaves.values.flatMap(\.assetReferences) + (activeGeneration?.assetReferences ?? [])
        ManagedAssetPins.set(Set(references.compactMap(ManagedAssetStore.assetID(from:))), owner: pendingAssetOwner)
    }
    func save(_ item: AudioLibraryItem) throws {
        do {
            try library.save(item); pendingSaves.removeValue(forKey: item.id); refreshPendingPins(); publish(item)
            if activeGeneration?.id == item.id { activeGeneration = nil }
        }
        catch { pendingSaves[item.id] = item; refreshPendingPins(); throw error }
    }
    @discardableResult func persistMutation(_ id: UUID, _ mutation: (inout AudioLibraryItem) -> Void) throws -> AudioLibraryItem {
        if var pending = pendingSaves[id] {
            mutation(&pending); try save(pending); return pending
        }
        if var active = activeGeneration, active.id == id {
            mutation(&active); try save(active); return active
        }
        var candidate: AudioLibraryItem?
        do {
            let saved = try library.update(id) { mutation(&$0); candidate = $0 }
            pendingSaves.removeValue(forKey: id); refreshPendingPins(); publish(saved)
            return saved
        } catch {
            if let candidate { pendingSaves[id] = candidate; refreshPendingPins() }
            throw error
        }
    }
    func retryAutosave() {
        for item in Array(pendingSaves.values) {
            do { try save(item) } catch { fail(error); return }
        }
        for (id, segments) in pendingTranscriptEdits { _ = saveTranscript(segments, for: id) }
        for (id, notes) in pendingUserNotes { _ = saveUserNotes(notes, for: id) }
        flushPreferences()
        if pendingSaves.isEmpty && pendingTranscriptEdits.isEmpty && pendingUserNotes.isEmpty { error = nil }
    }
    func fail(_ failure: Error) {
        error = failure.localizedDescription
        status = AppStrings.localized("Not saved. Retry after checking available storage.")
    }
    func update(_ id: UUID, _ mutation: (inout AudioLibraryItem) -> Void) {
        do { try persistMutation(id, mutation) } catch { fail(error) }
    }
    func toggleFavorite(_ item: AudioLibraryItem) { update(item.id) { $0.favorite.toggle() } }
    func rename(_ item: AudioLibraryItem, title: String) {
        let title = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !title.isEmpty else { return }
        update(item.id) { $0.title = title; $0.updatedAt = Date() }
    }
    func organize(_ item: AudioLibraryItem, collection: String) { update(item.id) { $0.collection = collection } }
    func canDelete(_ item: AudioLibraryItem) -> Bool {
        !isShutDown && !hasRecordingActivity && !isExporting && item.id != activeRunID
            && item.id != recordingID && !(isBusy && item.status == .processing)
    }
    func delete(_ item: AudioLibraryItem) {
        // Recheck at confirmation time: the item may have started processing.
        guard canDelete(item) else { return }
        do {
            try library.delete(item.id); items.removeAll { $0.id == item.id }
            pendingSaves.removeValue(forKey: item.id); pendingTranscriptEdits.removeValue(forKey: item.id); refreshPendingPins()
            transcriptSaveTasks.removeValue(forKey: item.id)?.cancel()
            pendingUserNotes.removeValue(forKey: item.id); userNotesSaveTasks.removeValue(forKey: item.id)?.cancel()
            if selectedID == item.id { stopPlayback(); selectedID = nil }
            deletionCleanupTask?.cancel()
            deletionCleanupTask = Task { [weak self] in
                try? await Task.sleep(for: .seconds(61))
                guard !Task.isCancelled, let self, !self.isShutDown else { return }
                do { try self.library.collectUnusedAssets() } catch { self.fail(error) }
            }
        } catch { fail(error) }
    }
    func duplicateSelected() {
        guard var copy = selectedItem else { return }
        copy.sourceID = copy.id; copy.id = UUID(); copy.createdAt = Date(); copy.updatedAt = Date()
        copy.title += AppStrings.localized(" copy"); copy.recipe = recipe.droppingUnusedRestyle(for: task)
        copy.status = .draft; copy.failure = nil
        do { try save(copy); select(copy) } catch { fail(error) }
    }
    func saveDraft() {
        var draft = AudioLibraryItem(title: AppStrings.localized("Untitled audio project"), kind: kind)
        draft.status = .draft; draft.recipe = recipe.droppingUnusedRestyle(for: task); draft.sourceID = runSource?.id
        do { try save(draft); select(draft) } catch { fail(error) }
    }
    var kind: AudioLibraryItem.Kind {
        switch task {
        case .speechToText: return .transcription
        case .textToSpeech: return .voiceover
        case .music: return .music
        case .enhancement: return .enhancement
        case .separation: return .separation
        default: return .experiment
        }
    }
    func transcriptDraft(for id: UUID) -> [AudioLibrarySegment]? { pendingTranscriptEdits[id] }
    func stageTranscriptEdits(_ segments: [AudioLibrarySegment], for id: UUID) {
        guard !isShutDown else { return }
        pendingTranscriptEdits[id] = segments
        transcriptSaveTasks[id]?.cancel()
        let token = epoch
        transcriptSaveTasks[id] = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(500))
            guard !Task.isCancelled, let self, self.valid(token), let latest = self.pendingTranscriptEdits[id] else { return }
            _ = self.saveTranscript(latest, for: id)
        }
    }
    @discardableResult func saveTranscript(_ segments: [AudioLibrarySegment]) -> Bool {
        guard let id = selectedID else { return false }; return saveTranscript(segments, for: id)
    }
    @discardableResult func saveTranscript(_ segments: [AudioLibrarySegment], for itemID: UUID) -> Bool {
        guard !isShutDown else { return false }
        do {
            // Through `persistMutation`, so an earlier save of this item that
            // failed carries the edit too and Retry cannot write over it.
            try persistMutation(itemID) { item in
                guard item.preferredTranscript?.segments != segments else { return }
                item.addTranscript(segments, source: .user, language: item.preferredTranscript?.language)
            }
            pendingTranscriptEdits.removeValue(forKey: itemID)
            transcriptSaveTasks.removeValue(forKey: itemID)?.cancel()
            return true
        } catch { pendingTranscriptEdits[itemID] = segments; fail(error); return false }
    }
    @discardableResult func saveSummaryText(_ text: String, for itemID: UUID) -> Bool {
        guard !isShutDown else { return false }
        do {
            try persistMutation(itemID) { current in
                if current.summary != nil {
                    current.summary?.text = text
                } else if let rev = current.preferredTranscript?.id {
                    current.summary = AudioMeetingSummary(text: text, sourceTimes: [], transcriptRevisionID: rev)
                }
                current.updatedAt = Date()
            }
            return true
        } catch {
            fail(error)
            return false
        }
    }
    func savePreset(name: String) {
        guard !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        preferences.presets.append(AudioPreset(name: name, recipe: recipe.droppingUnusedRestyle(for: task))); flushPreferences()
    }
    func applyPreset(_ preset: AudioPreset) {
        restoreRecipe(preset.recipe)
    }
    func restoreRecipe(_ value: AudioRecipe, replaying: Bool = false) {
        recipe = value
        // The editor has no variation control, so a restored variation would
        // ride along unseen on every later take. runAgain carries it itself.
        recipe.aceSettings.variation = nil
        if recipe.experimentalBackend != nil { page = .advanced; return }
        switch AudioTask(rawValue: recipe.task) {
        case .textToSpeech: page = value.speech?.mode == .clone ? .voiceClone : value.speech?.mode == .design ? .voiceDesign : .voiceover
        case .music:
            // Exact replays retain their original checkpoint: either Music model
            // here, any other one in Advanced.
            if replaying, let alias = value.modelID, !Self.curatedMusicAliases.contains(alias) {
                page = .advanced
            } else {
                page = .music
                if let alias = value.modelID, Self.curatedMusicAliases.contains(alias) {
                    preferences.selectedModels[Self.musicSelectionKey] = alias
                }
                restoreModelSelection()
                if value.restyling == true {
                    // Its length is the source's, not a choice to remember.
                    musicDurationAlias = nil
                    restoreModelSelection()
                } else {
                    // A restored recipe keeps its own duration.
                    recipe.durationSeconds = value.durationSeconds
                    musicDurationAlias = recipe.modelID
                }
            }
        case .speechToText: page = .transcribe
        case .enhancement, .separation: page = .cleanup
        default: page = .advanced
        }
    }
    func runAgain(_ item: AudioLibraryItem, variation: AudioMusicVariation? = nil) {
        guard !isBusy, !hasRecordingActivity else { return }
        select(item)
        restoreRecipe(item.recipe, replaying: true)
        do {
            if let profile = selectedProfile, item.modelFamily != nil {
                preferences.localModels[profile.identity.alias] = try modelBookmark(for: profile, source: item)
            }
        } catch { fail(error); return }
        beginRun(Self.replayInputs(recipe, of: item, variation: variation))
    }
    func modelBookmark(for profile: AudioProfile, source: AudioLibraryItem? = nil) throws -> Data? {
        guard let source else { return preferences.localModels[profile.identity.alias] }
        if let family = source.modelFamily, family != profile.family {
            throw AudioWorkspaceError.message(AppStrings.localized("The saved model is unavailable. Choose a model and create a new take."))
        }
        if let identity = source.modelIdentity,
           try JSONDecoder().decode(AudioProfileIdentity.self, from: identity) != profile.identity {
            throw AudioWorkspaceError.message(AppStrings.localized("The saved model is unavailable. Choose a model and create a new take."))
        }
        return source.localModelBookmark
    }
    func refreshModels() {
        guard !isShutDown else { return }
        if isRefreshingModels {
            // A completed install may request a refresh while an older scan
            // is still reading receipts. Do not lose that newer snapshot.
            modelsRefreshPending = true
            return
        }
        isRefreshingModels = true
        modelCatalogError = nil
        let token = epoch
        let reader = catalogReader
        Task { [weak self] in
            let result = await Task.detached { Result { try reader() } }.value
            guard let self else { return }
            defer {
                self.isRefreshingModels = false
                if self.modelsRefreshPending {
                    self.modelsRefreshPending = false
                    self.refreshModels()
                }
            }
            guard !self.isShutDown, self.epoch == token else { return }
            switch result {
            case .success(let snapshot):
                let installed = snapshot.installed
                self.familyCapabilities = snapshot.capabilities
                // Built-in engines have no catalog row; they ride along here
                // so every picker and ranking sees them like any install.
                self.profiles = snapshot.profiles + Self.builtInAudioProfiles
                self.installedPaths = Dictionary(installed.installed.map { ($0.alias, $0.path) }, uniquingKeysWith: { first, _ in first })
                self.installedRecords = installed.installed
                self.needsAdoption = installed.needsAdoption
                self.incompatibleInstalls = installed.incompatible
                // Installs on a drive that is away: kept as their own state.
                self.notConnectedInstalls = installed.notConnected
                self.otherAudioInstalls = installed.otherAudio
                self.restoreModelSelection()
                self.normalizeModelOptions()
            case .failure(let error): self.modelCatalogError = error.localizedDescription
            }
        }
    }
    func chooseModelFolder() {
        if let profile = selectedProfile { chooseModelFolder(for: profile) }
    }
    /// Uses a checkpoint folder for `profile` instead of its managed install.
    func chooseModelFolder(for profile: AudioProfile) {
        guard AudioRuntimeProvider(profile).acceptsLocalFolder, !isBusy, !hasRecordingActivity else { return }
        let panel = NSOpenPanel(); panel.canChooseDirectories = true; panel.canChooseFiles = false
        panel.message = AppStrings.localized("Choose a checkpoint folder for the selected audio model.")
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            preferences.localModels[profile.identity.alias] = try url.bookmarkData(options: .withSecurityScope, includingResourceValuesForKeys: nil, relativeTo: nil)
            flushPreferences()
        } catch { fail(error) }
    }
    /// `acknowledged` lists the accepted ids of the profile's
    /// `requiredAcknowledgments`; the native installer refuses a missing one.
    /// `library` is where the model goes (nil is This Mac).
    func installSelectedModel(acknowledged: [String] = [], library: String? = nil) {
        if let profile = selectedProfile { install(profile, acknowledged: acknowledged, library: library) }
    }
    func install(_ profile: AudioProfile, acknowledged: [String] = [], library: String? = nil) {
        guard !profile.identity.repository.isEmpty, !isBusy else { return }
        // An install on a drive that is away is not a download to start: the
        // engine would refuse it as `alias_elsewhere`, and the picker offers the
        // statement instead of the button.
        if case .notConnected = installStatus(for: profile) { return }
        if let installHandler { _ = installHandler(profile, acknowledged, library); return }
        guard !isInstalling else { return }
        isInstalling = true; error = nil
        status = AppStrings.localized("Downloading audio model")
        let token = epoch
        let service = installService
        Task { [weak self] in
            let result = await Task.detached {
                Result {
                    try service.installAudio(
                        profile.identity, acknowledged: acknowledged,
                        library: AppModel.destinationLibrary(library), progress: { _ in })
                }
            }.value
            guard let self else { return }
            defer { self.isInstalling = false }
            guard self.valid(token) else { return }
            switch result {
            case .success(let record):
                self.installedPaths[record.alias] = record.path
                self.installedRecords.removeAll { $0.alias == record.alias }
                self.installedRecords.append(record)
                self.status = AppStrings.localized("Audio model installed")
            case .failure(let error): self.error = error.localizedDescription
            }
        }
    }
    func residentSession(for profile: AudioProfile, portable requestedPortable: Bool = false, experimentalMetal: Bool = false, source: AudioLibraryItem? = nil, vaePath: String? = nil, ditPath: String? = nil, plannerPath: String? = nil, loraPath: String? = nil) async throws -> AudioSession {
        // A row whose declared runtime is the CPU opens portable from every
        // caller (the Record final pass included), as `beginRun` does.
        let portable = requestedPortable || Self.runsOnDeclaredCPU(profile)
        idleTask?.cancel()
        var url: URL?
        let path: String
        if let bookmark = try modelBookmark(for: profile, source: source) {
            var stale = false
            let resolved = try URL(resolvingBookmarkData: bookmark, options: .withSecurityScope, relativeTo: nil, bookmarkDataIsStale: &stale)
            guard !stale else { throw AudioWorkspaceError.message(AppStrings.localized("The model folder moved. Choose it again.")) }
            _ = resolved.startAccessingSecurityScopedResource(); url = resolved; path = resolved.path
        } else if let installed = installedPaths[profile.identity.alias] { path = installed }
        else { throw AudioWorkspaceError.message(AppStrings.localized("Download this model or choose its checkpoint folder.")) }
        // **NOT A MODEL THAT IS BEING MOVED**: the engine removes the folder it is
        // opened from when the move ends. Checked on the resolved path, so a local
        // checkpoint bookmark that points into a moving install is covered too.
        if modelMoving?(path) == true {
            url?.stopAccessingSecurityScopedResource()
            throw AudioWorkspaceError.message(ModelMoveText.modelBeingMoved())
        }
        // The decoder, DiT, planner and LoRA are part of the loaded model: another one reopens it.
        let key = "\(profile.family):\(profile.identity.task.rawValue):\(path):\(portable):\(experimentalMetal):\(vaePath ?? ""):\(ditPath ?? ""):\(plannerPath ?? ""):\(loraPath ?? "")"
        if sessionKey == key, let session { url?.stopAccessingSecurityScopedResource(); return session }
        if let previous = session { await Task.detached { previous.close() }.value }
        modelAccessURL?.stopAccessingSecurityScopedResource(); modelAccessURL = nil
        session = nil; sessionKey = nil
        if qwenModel != nil || breezeModel != nil || voiceIsolatorModel != nil || liveVoiceIsolator != nil {
            qwenModel = nil; breezeModel = nil; voiceIsolatorModel = nil; liveVoiceIsolator = nil
            MLX.Memory.clearCache()
        }
        fluidTranscriber = nil
        loadedModelAlias = nil
        let token = epoch
        do {
            let opening = AudioModelOpening()
            opening.onProgress = { [weak self, weak opening] fraction in
                Task { @MainActor in
                    guard let self, let opening, self.valid(token), self.opening === opening else { return }
                    self.status = AppStrings.localized("Verifying")
                    self.progress = fraction
                }
            }
            self.opening = opening
            let opened = try await Task.detached { try opening.open(path: path, task: profile.identity.task, portable: portable, experimentalMetal: experimentalMetal, expectedFamily: profile.family, vaePath: vaePath, ditPath: ditPath, plannerPath: plannerPath, loraPath: loraPath) }.value
            self.opening = nil
            self.progress = nil
            guard valid(token), !Task.isCancelled else {
                await Task.detached { opened.close() }.value
                throw CancellationError()
            }
            sessionPath = path
            session = opened; sessionKey = key; loadedModelAlias = profile.identity.alias; modelAccessURL = url
            return opened
        } catch { opening = nil; progress = nil; url?.stopAccessingSecurityScopedResource(); throw error }
    }

    func residentQwenSession(for profile: AudioProfile, source: AudioLibraryItem? = nil) async throws -> Qwen3TTSModel {
        idleTask?.cancel()
        var url: URL?
        let directory: URL
        let path: String
        if let bookmark = try modelBookmark(for: profile, source: source) {
            var stale = false
            let resolved = try URL(resolvingBookmarkData: bookmark, options: .withSecurityScope, relativeTo: nil, bookmarkDataIsStale: &stale)
            guard !stale else { throw AudioWorkspaceError.message(AppStrings.localized("The model folder moved. Choose it again.")) }
            _ = resolved.startAccessingSecurityScopedResource(); url = resolved; directory = resolved; path = resolved.path
        } else if let installed = installedPaths[profile.identity.alias] {
            path = installed
            directory = URL(fileURLWithPath: installed, isDirectory: true)
        } else {
            throw AudioWorkspaceError.message(AppStrings.localized("Download this model or choose its checkpoint folder."))
        }
        let key = "qwen3_tts:\(path)"
        if sessionKey == key, let qwenModel {
            url?.stopAccessingSecurityScopedResource()
            return qwenModel
        }
        if let previous = session { await Task.detached { previous.close() }.value }
        session = nil
        modelAccessURL?.stopAccessingSecurityScopedResource(); modelAccessURL = nil
        qwenModel = nil; breezeModel = nil; voiceIsolatorModel = nil; liveVoiceIsolator = nil; fluidTranscriber = nil; sessionKey = nil; loadedModelAlias = nil
        MLX.Memory.clearCache()

        let token = epoch
        do {
            let weightBytes = try [directory, directory.appendingPathComponent("speech_tokenizer")].reduce(UInt64(0)) { sum, folder in
                guard FileManager.default.fileExists(atPath: folder.path) else { return sum }
                return try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.fileSizeKey])
                    .filter { $0.pathExtension == "safetensors" }.reduce(sum) { try $0 + UInt64($1.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0) }
            }
            let budget = min(ProcessInfo.processInfo.physicalMemory * 3 / 4, MTLCreateSystemDefaultDevice()?.recommendedMaxWorkingSetSize ?? 0)
            guard weightBytes > 0, weightBytes <= budget / 2 else {
                throw AudioWorkspaceError.message(AppStrings.localized("This checkpoint exceeds the available audio model memory budget."))
            }

            let opening = AudioModelOpening(token: qwenLoadDependencies.openToken())
            opening.onProgress = { [weak self, weak opening] fraction in
                Task { @MainActor in
                    guard let self, let opening, self.valid(token), self.opening === opening else { return }
                    self.status = AppStrings.localized("Verifying")
                    self.progress = fraction
                }
            }
            self.opening = opening

            // The verification runs in the opening's place, and so does its
            // absence for a chosen folder: either way the barrier ends, so a
            // shutdown drain never waits for an open that never comes.
            let verifies = url == nil
            let verify = qwenLoadDependencies.verify
            let verified = try await Task.detached {
                try opening.perform { () throws -> String in
                    guard verifies else { return path }
                    // A managed install loads only after its bytes verify, and
                    // a failed token creation leaves nothing to verify with.
                    // Refusing here, inside perform, still ends the barrier.
                    guard let openToken = opening.token else { throw CancellationError() }
                    return try verify(profile.identity, openToken) { progress in
                        guard let total = progress.total, total > 0 else { return }
                        opening.onProgress?(min(1, Double(progress.completed) / Double(total)))
                    }
                }
            }.value
            guard verified == path else { throw CancellationError() }

            self.status = AppStrings.localized("Loading model")
            let load = qwenLoadDependencies.load
            let loaded = try await Task.detached {
                try Task.checkCancellation()
                return try await load(directory)
            }.value

            self.opening = nil
            self.progress = nil
            guard valid(token), !Task.isCancelled else {
                throw CancellationError()
            }
            qwenModel = loaded
            sessionKey = key
            loadedModelAlias = profile.identity.alias
            modelAccessURL = url
            return loaded
        } catch {
            opening = nil
            progress = nil
            url?.stopAccessingSecurityScopedResource()
            throw error
        }
    }

    func isProfileLoaded(_ profile: AudioProfile) -> Bool {
        if let alias = loadedModelAlias {
            return alias == profile.identity.alias
        }
        return session != nil && selectedProfile?.identity.alias == profile.identity.alias
    }

    var isModelLoaded: Bool {
        guard let profile = selectedProfile else { return false }
        return isProfileLoaded(profile)
    }
    var isModelLoading: Bool { opening != nil }

    /// The built-in recognizer lives in a macOS process, so there is nothing
    /// for this app to load or unload.
    var canLoadModel: Bool {
        modelInstalled && selectedProfileIsRunnable && !isModelLoaded && opening == nil && !isBusy && !isInstalling
            && selectedProfile.map { AudioRuntimeProvider($0) != .appleSpeech } != false
    }

    /// Whether the model panel keeps Load and Unload in view: an installed model
    /// this app can hold in memory. Unlike `canLoadModel` it stays true while a
    /// job or a load runs, so the control is disabled instead of disappearing.
    var offersModelLoad: Bool {
        guard modelInstalled, let profile = selectedProfile else { return false }
        return isProfileLoaded(profile)
            || (selectedProfileIsRunnable && AudioRuntimeProvider(profile) != .appleSpeech)
    }

    /// Whether `profile` can be loaded now, outside the page's own picker.
    /// A streaming-only model opens per take and is never held loaded.
    func canLoad(_ profile: AudioProfile) -> Bool {
        let streamingOnly = profile.identity.task == .speechToText && !profile.capabilities.operations.contains("transcribe")
        return isInstalled(profile) && AudioRuntimeProvider(profile).canRun(profile) && profile.identity.task.isRunnable
            && AudioRuntimeProvider(profile) != .appleSpeech
            && !streamingOnly && !isProfileLoaded(profile) && opening == nil && !isBusy && !isInstalling
    }

    var canUnloadModel: Bool {
        (session != nil || qwenModel != nil || breezeModel != nil || voiceIsolatorModel != nil || liveVoiceIsolator != nil || loadedModelAlias != nil) && !isBusy && !isRecording
    }

    func loadModel() {
        guard let profile = selectedProfile, canLoadModel else { return }
        load(profile, portable: allowPortableExperiment, experimentalMetal: allowExperimentalMetal)
    }

    /// Makes `profile` the one resident audio model, replacing any other.
    func load(_ profile: AudioProfile) {
        guard canLoad(profile) else { return }
        load(profile, portable: false, experimentalMetal: false)
    }

    private func load(_ profile: AudioProfile, portable: Bool, experimentalMetal: Bool) {
        let token = epoch
        Task { [weak self] in
            guard let self, self.valid(token) else { return }
            do {
                switch AudioRuntimeProvider(profile) {
                case .qwenMLX:
                    _ = try await self.residentQwenSession(for: profile)
                case .breezeMLX:
                    _ = try await self.residentBreezeSession(for: profile)
                case .fluidAudio(let family):
                    _ = try await self.residentFluidTranscriber(for: profile, family: family)
                case .appleSpeech:
                    return
                case .rust, .unsupported:
                    if try await self.offlineVoiceIsolator(for: profile) == nil {
                        _ = try await self.residentSession(for: profile, portable: portable, experimentalMetal: experimentalMetal,
                                                           vaePath: self.aceStepVAEPath(for: profile),
                                                           ditPath: self.aceStepDiTPath(for: profile),
                                                           plannerPath: self.aceStepPlannerPath(for: profile),
                                                           loraPath: self.aceStepLoRAPath(for: profile))
                    }
                }
                self.status = AppStrings.localized("Loaded \(profile.displayName)")
            } catch {
                if !Task.isCancelled {
                    self.error = error.localizedDescription
                }
            }
            // A final pass queued during the load waited for it.
            self.startNextDraft()
        }
    }

    /// Closes the audio session and waits, so its memory is free for what
    /// comes next. Recording does not use it.
    func closeResidentSession() async {
        idleTask?.cancel()
        let old = session
        let access = modelAccessURL
        session = nil
        sessionKey = nil
        modelAccessURL = nil
        if old != nil { loadedModelAlias = nil }
        if let old { await Task.detached { old.close() }.value }
        access?.stopAccessingSecurityScopedResource()
    }

    func unloadModel() {
        guard canUnloadModel else { return }
        idleTask?.cancel()
        let old = session
        let oldAccess = modelAccessURL
        session = nil
        sessionKey = nil
        modelAccessURL = nil
        let oldQwen = qwenModel != nil || breezeModel != nil
        let oldIsolator = voiceIsolatorModel != nil || liveVoiceIsolator != nil
        qwenModel = nil; breezeModel = nil; voiceIsolatorModel = nil; liveVoiceIsolator = nil
        fluidTranscriber = nil
        loadedModelAlias = nil
        Task {
            if let old { await Task.detached { old.close() }.value }
            oldAccess?.stopAccessingSecurityScopedResource()
            if oldQwen || oldIsolator {
                MLX.Memory.clearCache()
            }
        }
        status = AppStrings.localized("Model unloaded")
    }

    func scheduleUnload() {
        idleTask?.cancel()
        idleTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(300))
            guard !Task.isCancelled, let self, !self.isBusy, !self.isRecording, !self.voiceCallHoldsModel else { return }
            let old = self.session; let oldAccess = self.modelAccessURL
            let oldQwen = self.qwenModel != nil || self.breezeModel != nil
            let oldIsolator = self.voiceIsolatorModel != nil || self.liveVoiceIsolator != nil
            self.session = nil; self.sessionKey = nil; self.modelAccessURL = nil
            self.qwenModel = nil; self.breezeModel = nil; self.voiceIsolatorModel = nil; self.liveVoiceIsolator = nil
            self.fluidTranscriber = nil
            self.loadedModelAlias = nil
            if let old { await Task.detached { old.close() }.value }
            oldAccess?.stopAccessingSecurityScopedResource()
            if oldQwen || oldIsolator {
                MLX.Memory.clearCache()
            }
        }
    }
    func cancel() { endMusicBatch(); jobTask?.cancel(); qwenSpeechJob?.cancel(); session?.cancel(); opening?.cancelOpen() }
    /// Takes the resident session out of this controller NOW, whatever is
    /// running on it: the eject of its drive is under way (requirement 6.1).
    /// The caller has already called `cancel()`. The same release
    /// `deleteSelectedModel` and the idle timer do, minus their guards. The
    /// returned closer closes it off the main actor (`close()` cancels and
    /// drains) and then ends the security-scoped access.
    ///
    /// **THE CLOSE IS SEPARATE BECAUSE IT CAN BLOCK WITHOUT LIMIT.**
    /// `AudioSession.close()` waits on the session's operation lock until the
    /// native job returns, so the caller bounds its wait and treats a close
    /// that is still running as the model still being held. Reads nothing from
    /// the drive.
    func detachResidentSession() -> DetachedSession? {
        idleTask?.cancel()
        let old = session; let oldAccess = modelAccessURL
        session = nil; sessionKey = nil; modelAccessURL = nil
        guard let old else {
            oldAccess?.stopAccessingSecurityScopedResource()
            return nil
        }
        return DetachedSession {
            await Task.detached { old.close() }.value
            oldAccess?.stopAccessingSecurityScopedResource()
        }
    }
    func shutdown() {
        guard !isShutDown else { return }
        preferencesTask?.cancel()
        transcriptSaveTasks.values.forEach { $0.cancel() }; transcriptSaveTasks.removeAll()
        userNotesSaveTasks.values.forEach { $0.cancel() }; userNotesSaveTasks.removeAll()
        // Saves staged transcript edits and typed notes before the vault locks.
        retryAutosave()
        recordingSetupTask?.cancel(); recordingSetupTask = nil
        recordingSetupAttempt = nil; recordingSetupStatus = nil
        // Drain durable capture before the vault gate invalidates its keys.
        if let capture { _ = capture.stopAcceptingAndDrain(); Task { _ = await capture.stop() } }
        live.transcriber?.stopAndDrain(); live.clear(); librarySearch.stopIndexing()
        if let id = recordingID { update(id) { $0.status = .interrupted; $0.updatedAt = Date() } }
        lifetime.end()
        isShutDown = true; epoch = UUID()
        timer?.invalidate(); timer = nil; idleTask?.cancel(); deletionCleanupTask?.cancel(); cancel(); importTask?.cancel(); exportTask?.cancel()
        capture = nil; recordingID = nil; pendingRefinementIDs.removeAll(); isRecording = false
        recordingLevels.removeAll()
        stopPlayback(); stopReferencePreview()
        qwenSpeechJob?.stopAndDrain(); qwenSpeechJob = nil
        if let opening { DispatchQueue.global(qos: .userInitiated).sync { opening.stopAndDrain() } }
        opening = nil
        if let old = session { DispatchQueue.global(qos: .userInitiated).sync { old.close() } }
        session = nil; sessionKey = nil; modelAccessURL?.stopAccessingSecurityScopedResource(); modelAccessURL = nil
        qwenModel = nil; breezeModel = nil; voiceIsolatorModel = nil; liveVoiceIsolator = nil; fluidTranscriber = nil; loadedModelAlias = nil
        MLX.Memory.clearCache()
        for url in scratchURLs { try? FileManager.default.removeItem(at: url) }
        scratchURLs.removeAll(); items.removeAll(); activeGeneration = nil; activeRunID = nil; generationProgress = nil
        speechRun = nil; voiceReferenceRecordingID = nil
        pendingTranscriptEdits.removeAll(); pendingUserNotes.removeAll(); ask.entries.removeAll(); summaryPreview = nil
        pendingSaves.removeAll(); ManagedAssetPins.clear(owner: pendingAssetOwner); recipe = AudioRecipe(); preferences = AudioWorkspacePreferences()
    }
}

/// The two slow steps of a resident Qwen3-TTS load and the token that stops
/// its verification. Tests replace them to hold a load in either step, or to
/// load without a token.
struct AudioQwenLoadDependencies {
    var openToken: @Sendable () -> AudioOpenToken? = { try? AudioOpenToken() }
    var verify: @Sendable (AudioProfileIdentity, AudioOpenToken, @escaping @Sendable (AudioProgress) -> Void) throws -> String = {
        try AudioCatalog.verify($0, token: $1, progress: $2)
    }
    var load: @Sendable (URL) async throws -> Qwen3TTSModel = { try await Qwen3TTSModel.fromModelDirectory($0) }
}

enum AudioWorkspaceError: LocalizedError {
    case message(String)
    var errorDescription: String? { if case .message(let text) = self { return text }; return nil }
}

/// Model construction cannot call back to MainActor: profile teardown waits on
/// this barrier before releasing old profile state, even while a load is pending.
final class AudioModelOpening: @unchecked Sendable {
    private let lock = NSLock()
    private let finished = DispatchGroup()
    private var stopped = false
    private var opened: AudioSession?
    /// Stops the byte verification an open of a managed model starts with. A
    /// multi-gigabyte model used to make Stop and shutdown wait it out.
    let token: AudioOpenToken?
    /// Fraction (0...1) of the verification done, called on the opening thread.
    var onProgress: (@Sendable (Double) -> Void)?
    init(token: AudioOpenToken?) { self.token = token; finished.enter() }
    convenience init() { self.init(token: try? AudioOpenToken()) }
    /// Stops an open in flight. Safe from any thread; does not wait.
    func cancelOpen() { token?.cancel() }
    func open(path: String, task: AudioTask, portable: Bool, experimentalMetal: Bool, expectedFamily: String, vaePath: String? = nil, ditPath: String? = nil, plannerPath: String? = nil, loraPath: String? = nil) throws -> AudioSession {
        defer { finished.leave() }
        lock.lock(); let cancelled = stopped; lock.unlock()
        guard !cancelled else { throw CancellationError() }
        let report = onProgress
        let session: AudioSession
        do {
            session = try AudioSession(
                modelPath: path, task: task, allowPortable: portable,
                allowExperimentalMetal: experimentalMetal, expectedFamily: expectedFamily,
                vaePath: vaePath, ditPath: ditPath, plannerPath: plannerPath, loraPath: loraPath, openToken: token,
                onProgress: { update in
                    guard let total = update.total, total > 0 else { return }
                    report?(min(1, Double(update.completed) / Double(total)))
                })
        } catch let error as TurboSparkError where error.code == .cancelled {
            // The caller's own stop, which every caller of this already treats
            // as a cancellation rather than a failure to show.
            throw CancellationError()
        }
        lock.lock(); let close = stopped
        if !close { opened = session }
        lock.unlock()
        if close { session.close(); throw CancellationError() }
        return session
    }
    /// Runs work that is not a Rust session open, such as a Swift-hosted
    /// model's verification, in this opening's place: Stop cancels it through
    /// `token`, and a drain waits for it. Without this a drain would wait for
    /// an open that never comes. Call it once, as `open` is.
    func perform<T>(_ work: () throws -> T) throws -> T {
        defer { finished.leave() }
        lock.lock(); let cancelled = stopped; lock.unlock()
        guard !cancelled else { throw CancellationError() }
        return try work()
    }
    func stopAndDrain() {
        lock.lock(); stopped = true; lock.unlock()
        // Before waiting: an open inside its verification now ends within a
        // chunk of hashing instead of after the whole model.
        token?.cancel()
        finished.wait()
        lock.lock(); let session = opened; opened = nil; lock.unlock()
        session?.close()
    }
}
