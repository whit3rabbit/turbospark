import Foundation

/// Configuration mode for Forge tool-call guardrails.
public enum AppGuardrailsMode: String, Codable, CaseIterable, Identifiable, Sendable {
    /// Always active for all tool generations.
    case alwaysOn = "alwaysOn"
    /// Disabled across all tool generations.
    case alwaysOff = "alwaysOff"
    /// Selectable per model / project (defaults to on for tool-calling capable LLMs).
    case select = "select"

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .alwaysOn: return "Always On"
        case .alwaysOff: return "Always Off"
        case .select: return "Select (Per Model / Project)"
        }
    }

    public var shortLabel: String {
        switch self {
        case .alwaysOn: return "Always On"
        case .alwaysOff: return "Always Off"
        case .select: return "Select"
        }
    }

    public var descriptionText: String {
        switch self {
        case .alwaysOn:
            return "Forge Guardrails are always active. Tool calls in any format are rescued, argument schemas are strictly checked, and malformed calls are automatically retried."
        case .alwaysOff:
            return "Forge Guardrails are turned off. Model tool calls pass directly without dialect rescue or argument schema validation."
        case .select:
            return "Automatically enabled for LLMs that support tool calling. Can be toggled per project or underneath the prompt composer."
        }
    }
}

/// Persistent model generation parameters, speculation settings, steering vectors, and directory paths for the macOS app.
public struct MacAppSettings: Codable, Equatable, Sendable {
    /// Context window limit in tokens (0 = auto / checkpoint trained context).
    public var contextTokens: Int
    /// Expert cache slot capacity override (0 = auto).
    public var expertCacheSlots: Int
    /// Sampling temperature (0.0 = deterministic greedy).
    public var temperature: Double
    /// Whether top-k sampling is active.
    public var topKEnabled: Bool
    /// Top-k token candidate count.
    public var topK: Int
    /// Whether nucleus top-p filtering is active.
    public var topPEnabled: Bool
    /// Nucleus top-p cumulative probability threshold.
    public var topP: Double
    /// Thinking / reasoning effort level ("off", "low", "medium", "high").
    public var reasoning: String
    /// Maximum number of output tokens generated per turn.
    public var maxNewTokens: Int
    /// Whether repetition penalty is applied.
    public var repetitionPenaltyEnabled: Bool
    /// Repetition penalty factor.
    public var repetitionPenalty: Double
    /// Whether a fixed random seed is specified.
    public var seedEnabled: Bool
    /// Explicit RNG seed for reproducible generation.
    public var seed: UInt64
    /// Comma-separated custom stop sequence tokens/strings.
    public var stopSequences: String
    /// Named sampling snapshots saved from the Inspector's Generation
    /// Sampling section. Applying one stamps its values into the scope being
    /// edited (a chat override or the app-wide defaults). Nothing ships a
    /// preset, so this is empty until the user saves one.
    public var samplingPresets: [AppSamplingPreset]
    /// GPU power profile setting ("auto", "low", "high").
    public var powerProfile: String
    /// Speculative decoding mode ("off", "auto", or integer token budget).
    public var speculation: String
    /// Speculative drafter engine ("auto", "mtp", "dflash").
    public var speculativeDrafter: String
    /// TurboQuant KV-cache quantization width ("auto", "off", "2", "3",
    /// "3.5", "4", or "6"). "auto" (the default) leaves the cache
    /// uncompressed.
    public var kvBits: String
    /// ANE+Steel prefill split mode ("auto", "on", "off").
    public var anePrefill: String
    /// Custom directory for compiled ANE Core ML prefill programs.
    public var anePrefillDir: String
    /// Expert cache locking ("auto", "on", "off").
    public var expertSlotsWiring: String
    /// INT4 weights rearranged in memory for DFlash2 ("auto", "on", "off").
    public var int4Strips: String
    public var moePrefillBank: Bool
    /// Expert residency ("auto", "streamed", "mapped").
    public var expertResidency: String
    /// Output generation rate cap in tokens/second (0 = uncapped).
    public var maxTokensPerSec: Double
    /// File path to steering vector tensor file.
    public var steeringPath: String
    /// Steering vector application mode ("ablate", "add", "project").
    public var steeringMode: String
    /// Scaling multiplier for directional steering.
    public var steeringScale: Double
    /// Layer index range for activation steering (e.g. "10..20").
    public var steeringLayers: String
    /// Target projection magnitude for steering.
    public var steeringTarget: Double
    /// Activation gate threshold for steering.
    public var steeringGate: Double
    /// Named steering directions the operator has registered.
    ///
    /// **NOTHING SHIPS A DIRECTION**, so this is empty until someone supplies
    /// a `.gguf` control vector of their own (`docs/OBLITERATION.md`,
    /// `scripts/extract_direction.py`). The six `steering*` keys above remain
    /// the implicit "Custom" preset the Inspector's raw knobs write to, so a
    /// configuration made before presets existed keeps working.
    public var steeringPresets: [AppSteeringPreset]
    /// `id` of the selected preset, or empty for the Inspector's raw knobs.
    public var activeSteeringPresetID: String
    /// Whether steering is applied at the next model open.
    ///
    /// **OFF BY DEFAULT AND NOT DERIVED FROM "is a path set".** A path is a
    /// configuration; running the edit is a decision, and separating them is
    /// what lets the A/B this feature exists for be one click rather than a
    /// re-typed path.
    public var steeringEnabled: Bool
    /// Whether auto-discovery of LM Studio model repositories is enabled.
    public var enableLMStudioDetection: Bool
    /// Custom path to LM Studio models folder if not in default location.
    public var lmStudioDirectory: String
    /// User-configured custom model storage folder paths.
    public var customModelDirectories: [String]
    /// Explicit TurboSpark store root. Empty keeps the environment default.
    public var turboSparkStoreRoot: String
    /// Whether the local command classifier may veto an ALLOWLISTED command,
    /// sending it to the approval sheet.
    ///
    /// Off by default and that is the measurement, not caution: held out by
    /// generator the model scores 0.7010 against 0.9972 in-distribution, and
    /// `python3 -m pytest tests/ -q` scores 1.000, so no threshold stops it
    /// prompting on a command `.auto` promises to run silently. The classifier's
    /// reason strings are shown regardless, since those only decorate a verdict
    /// that was already `.ask`.
    public var commandAdvisoryVeto: Bool
    /// Forge Tool-Call Guardrails global mode ("alwaysOn", "alwaysOff", "select").
    public var guardrailsMode: String
    /// Memory load guardrail tier ("off", "relaxed", "balanced", "strict",
    /// "custom"). Unrelated to `guardrailsMode` above, which is about TOOL
    /// CALLS; see `docs/LOAD_GUARD.md`.
    public var loadGuard: String
    /// The ceiling the "custom" tier applies, in bytes. 0 falls back to
    /// "relaxed" rather than to a ceiling of nothing.
    public var loadGuardCustomBytes: UInt64
    /// Minimum tokens an automatically-sized context window must reach, or 0
    /// for no floor. Does not constrain an explicit context length.
    public var minAutoContextTokens: UInt32
    /// Remembered reasoning effort setting per model alias or path.
    public var modelReasoningDefaults: [String: String]
    /// Last-used primary interaction mode ("chat" or "projects").
    public var interactionMode: String
    /// Chat sidebar grouping ("chats" or "inbox", OC-03). Unknown values load
    /// as "chats".
    public var chatSidebarMode: String
    /// Out-of-app notification toggles and sounds per event (OC-02). Empty
    /// means every event is off, which is the default.
    var attentionEvents: AttentionPreferences
    /// Whether voice call mode is offered (OC-08). Off by default.
    public var voiceCallEnabled: Bool
    /// Whether a final voice utterance may be sent without pressing Send,
    /// after a local decider says allow (OC-08). Off by default.
    public var voiceCallAutoSendEnabled: Bool
    /// The installed model that answers the auto-send check (`installId`), or
    /// nil for Automatic (the loaded chat model). An id that no longer
    /// resolves behaves as Automatic and the setting says so.
    public var voiceCallDeciderModelID: String?
    /// The Core Audio UID of the call's microphone, or nil for the system
    /// default. A UID that is not connected uses the default and the
    /// setting says so (`MicrophoneSelection`).
    public var voiceCallMicrophoneUID: String?
    /// The call's voice, echo cancellation and persona mode (OC-08 follow-up).
    var voiceCallVoice: VoiceCallVoiceSettings
    /// Whether the app opens a temporary (Ghost Mode) chat on launch.
    public var alwaysStartInGhostMode: Bool
    /// Whether queued off-peak tasks may run (admission gate). Off by default.
    public var offPeakEnabled: Bool
    /// `AppPermissionMode` raw value for chats with no project. An unknown
    /// value loads as Auto, the default it had before it was stored.
    public var rootlessPermissionMode: String
    /// Whether older turns are summarized automatically as the prompt
    /// approaches the context window (context compaction).
    public var autoCompact: Bool
    /// Native agent efficiency defaults, each independently reversible.
    public var actionFusion: Bool
    public var observationPack: Bool
    public var evidenceReducer: Bool
    public var todoBoundaryCompaction: Bool
    /// How many trailing message rows stay verbatim after a compaction.
    public var compactionKeepRecentTurns: Int
    /// Whether old tool-result bodies may be compacted in request history.
    public var microcompactEnabled: Bool
    /// Whether output-limit responses may continue automatically.
    public var autoContinuationEnabled: Bool
    /// Whether tools are offered by default in conversational Chat mode.
    public var chatToolsEnabled: Bool
    /// Whether web search tools are enabled.
    public var webSearchEnabled: Bool
    /// The user's own tool profiles. The built-ins live in code
    /// (`AppToolProfile.builtIns`) and are never stored, so an update can change
    /// them and a corrupt file cannot lose them.
    public var toolProfiles: [AppToolProfile]
    /// UUID string of the selected profile. Empty, or an ID that no longer
    /// resolves, means Default.
    public var activeToolProfileID: String
    /// Offer tools through the engine's native tool calling when the loaded
    /// checkpoint supports it. Off keeps the prompt-described text lane.
    public var nativeToolCallingEnabled: Bool
    /// Accept a slow first turn for native tool calling (skips the prefill-time
    /// limit; the context-window limit still applies).
    public var nativeToolCallingIgnoresSpeed: Bool
    /// Whether pinned standing instructions may be injected into requests.
    public var instructionPinningEnabled: Bool
    /// Minimum token savings required before microcompact changes a request.
    public var microcompactMinimumSavingsTokens: Int
    /// Maximum tokens of pinned instructions injected into a request; zero disables injection.
    public var instructionPinTokenCeiling: Int
    /// Fixed follow-up chips under the newest reply (`FollowUpSuggestions`).
    /// Off by default: opt-in, and never generated by the model.
    public var followUpSuggestionsEnabled: Bool
    /// Teach the model OpenUI Lang so a reply can carry an interactive card
    /// (`GenUi`). On by default. The prompt section costs context tokens, so
    /// `AppModel.offersGenUiCards` leaves it out of a window too small for it.
    public var genUiCardsEnabled: Bool
    /// Marks a file written since cards became on by default. Every file
    /// written before that holds an explicit `false` that nobody chose (the
    /// encoder writes every field), so without this mark the new default would
    /// reach fresh installs only. Always true once loaded, so a later Off stays.
    public private(set) var genUiCardsDefaultOnApplied = true

    public static let microcompactMinimumSavingsTokenRange = 64...4_096
    public static let instructionPinTokenCeilingRange = 0...2_048

    static func clampMicrocompactMinimumSavingsTokens(_ value: Int) -> Int {
        min(max(value, microcompactMinimumSavingsTokenRange.lowerBound),
            microcompactMinimumSavingsTokenRange.upperBound)
    }

    static func clampInstructionPinTokenCeiling(_ value: Int) -> Int {
        min(max(value, instructionPinTokenCeilingRange.lowerBound),
            instructionPinTokenCeilingRange.upperBound)
    }

    /// Port the in-process server pins to, 0 = first free port. Persisted
    /// because the field had a settings UI that reset every launch; the
    /// server API key deliberately does NOT live here (see
    /// `ServerKeychain`).
    public var serverHost: String
    public var serverFavorites: [ServerFavorite]
    public var serverPinnedPort: UInt16
    /// Compatibility mirror of the currently selected reusable system prompt.
    /// The prompt library and its selection are the source of truth. Empty by
    /// default: a fresh install ships with the built-in library but nothing
    /// selected, so no system prompt is sent until the user picks one.
    public var defaultSystemPrompt: String
    /// Reusable app-wide system prompts. A fresh settings file starts with a
    /// compact starter library and NOTHING selected. An encoded empty array
    /// is an intentional user choice and remains empty.
    public var systemPrompts: [AppSystemPrompt]
    /// UUID string of the selected app-wide system prompt, or empty for none.
    /// Empty is the fresh-install default.
    public var activeSystemPromptID: String
    /// App-wide response-style prompts. A newly initialized settings file
    /// starts with the compact built-in library, while an empty array means
    /// the user deliberately removed every entry.
    public var personalities: [AppPersonality]
    /// UUID string of the selected personality, or empty for none. A string
    /// mirrors `activeSteeringPresetID` and leaves malformed hand edits
    /// harmless at decode time.
    public var activePersonalityID: String
    /// Legacy pre-library SOUL fallback, kept only as the decode-migration
    /// input: a non-empty value is moved into `soulPrompts` once and the
    /// field is written back empty. Nothing reads it at runtime.
    public var soulPrompt: String
    /// Whether the selected SOUL entry is injected into the system prompt at
    /// all. Disabled is the intentional default: detected external SOUL.md
    /// files (Hermes, OpenClaw) are import sources only and are never
    /// consumed on their own.
    public var soulPromptEnabled: Bool
    /// Saved SOUL.md entries. The selected row is used while
    /// `soulPromptEnabled` is on. Empty is the intentional default; nothing
    /// ships a soul.
    public var soulPrompts: [AppSoulPrompt]
    /// UUID string of the selected SOUL entry, or empty for none.
    public var activeSoulPromptID: String
    /// User-scope plugin enable state, keyed `<plugin>@<origin>`
    /// (`swift/docs/SWIFT_PLUGINS.md`). Absent means enabled: an installed plugin
    /// that nothing disabled runs. Claude Code's own setting is consulted
    /// only for its interop plugins and only when neither this nor a
    /// project's map answers.
    public var enabledPlugins: [String: Bool]
    /// Whether user-global skills, agents, plugins, and hooks are discovered
    /// LIVE from other agent tools' home folders (Claude, Cursor, Codex, ...)
    /// without an explicit import. Off by default: other agents' content
    /// appears only after the Import wizard copies it into TurboSpark's own
    /// folders, or after the user opts into live discovery here. Project
    /// directories inside the open repository are unaffected.
    public var autoLoadExternalAgentContent: Bool
    /// Whether to display the menu bar status extra icon in macOS menu bar.
    public var showMenuBarItem: Bool
    /// Whether fans pinned through the status bar's ThermalForge control
    /// stay pinned when the app quits. Default false, i.e. quitting restores
    /// the machine's own fan curve: a daemon-set hold survives this
    /// process's death, so the restore is the safe default, not the pin.
    public var keepFansPinnedOnQuit: Bool
    /// Whether the server automatically starts when the app launches.
    public var serverAutoStartOnLaunch: Bool
    /// Whether the server keeps running in the background when the main window is closed.
    public var keepServerRunningInBackground: Bool
    /// Optional embedding model (.safetensors directory or alias) served for vector endpoints.
    public var serverEmbeddingModel: String
    /// Hugging Face mirror endpoint override ($HF_ENDPOINT), e.g. https://hf-mirror.com.
    public var hfEndpoint: String
    /// Whether the model sees the auto-memory section and the `memory` tool.
    public var memoryEnabled: Bool
    /// Profile-local encoder model used for semantic memory recall.
    public var memoryEmbeddingModel: String
    /// Background memory extraction is opt-in independently of prompt recall.
    public var memoryAutoCaptureEnabled: Bool
    /// Natural-language classifier steering for Agent mode
    /// (`swift/docs/SWIFT_AGENT_MODE.md`): allow / softDeny / hardDeny /
    /// environment sentences embedded in the classifier's policy text.
    /// Caps are applied at prompt time (`AgentModeHints.normalized`), not
    /// here, so a hand-edited file keeps its text on disk.
    public var agentModeHints: AgentModeHints
    /// Whether Syntext code search and project indexing is enabled globally.
    public var syntextIndexingEnabled: Bool
    /// Whether long chats recall earlier turns that left the model's window
    /// (`ChatRecallStore`). On by default; never for Ghost chats or a
    /// passphrase-protected profile, whatever this says.
    public var conversationRecallEnabled: Bool
    /// Whether each chat keeps a local call-by-call trajectory log
    /// (`RolloutStore`, ZP-03). Off by default: the log holds model output
    /// and tool arguments and results. Never for Ghost chats or a
    /// passphrase-protected profile, whatever this says.
    public var trajectoryLoggingEnabled: Bool
    /// Global browser preferences. Project permissions and origin grants are stored separately.
    public var browser: BrowserSettings
    /// Global computer-use preferences. Per-app grants live only in memory.
    public var computerUse: ComputerUseSettings
    /// App-wide network policy for tool calls (Settings > Network).
    public var networkPolicy: AppNetworkPolicy

    public init(
        contextTokens: Int = 0,
        expertCacheSlots: Int = 0,
        temperature: Double = 0.2,
        topKEnabled: Bool = true,
        topK: Int = 64,
        topPEnabled: Bool = true,
        topP: Double = 0.95,
        reasoning: String = "off",
        maxNewTokens: Int = 2048,
        repetitionPenaltyEnabled: Bool = false,
        repetitionPenalty: Double = 1.0,
        seedEnabled: Bool = false,
        seed: UInt64 = 0,
        stopSequences: String = "",
        samplingPresets: [AppSamplingPreset] = [],
        powerProfile: String = "auto",
        loadGuard: String = "relaxed",
        loadGuardCustomBytes: UInt64 = 0,
        minAutoContextTokens: UInt32 = 0,
        speculation: String = "auto",
        speculativeDrafter: String = "auto",
        kvBits: String = "auto",
        anePrefill: String = "auto",
        anePrefillDir: String = "",
        expertSlotsWiring: String = "auto",
        int4Strips: String = "auto",
        moePrefillBank: Bool = false,
        expertResidency: String = "auto",
        maxTokensPerSec: Double = 0,
        steeringPath: String = "",
        steeringMode: String = "ablate",
        steeringScale: Double = 1.0,
        steeringLayers: String = "",
        steeringTarget: Double = 0.0,
        steeringGate: Double = 0.0,
        steeringPresets: [AppSteeringPreset] = [],
        activeSteeringPresetID: String = "",
        steeringEnabled: Bool = false,
        enableLMStudioDetection: Bool = true,
        lmStudioDirectory: String = "",
        customModelDirectories: [String] = [],
        turboSparkStoreRoot: String = "",
        commandAdvisoryVeto: Bool = false,
        guardrailsMode: String = "select",
        modelReasoningDefaults: [String: String] = [:],
        interactionMode: String = "chat",
        chatSidebarMode: String = "chats",
        attentionEvents: AttentionPreferences = AttentionPreferences(),
        voiceCallEnabled: Bool = false,
        voiceCallAutoSendEnabled: Bool = false,
        voiceCallDeciderModelID: String? = nil,
        voiceCallMicrophoneUID: String? = nil,
        voiceCallVoice: VoiceCallVoiceSettings = VoiceCallVoiceSettings(),
        alwaysStartInGhostMode: Bool = false,
        offPeakEnabled: Bool = false,
        rootlessPermissionMode: String = "auto",
        autoCompact: Bool = true,
        actionFusion: Bool = true,
        observationPack: Bool = true,
        evidenceReducer: Bool = true,
        todoBoundaryCompaction: Bool = true,
        compactionKeepRecentTurns: Int = 2,
        chatToolsEnabled: Bool = true,
        webSearchEnabled: Bool = false,
        toolProfiles: [AppToolProfile] = [],
        activeToolProfileID: String = "",
        microcompactEnabled: Bool = true,
        autoContinuationEnabled: Bool = true,
        nativeToolCallingEnabled: Bool = true,
        nativeToolCallingIgnoresSpeed: Bool = false,
        instructionPinningEnabled: Bool = true,
        microcompactMinimumSavingsTokens: Int = 512,
        instructionPinTokenCeiling: Int = 512,
        followUpSuggestionsEnabled: Bool = false,
        genUiCardsEnabled: Bool = true,
        serverHost: String = "127.0.0.1",
        serverFavorites: [ServerFavorite] = [],
        serverPinnedPort: UInt16 = 0,
        defaultSystemPrompt: String = "",
        systemPrompts: [AppSystemPrompt] = AppSystemPrompt.builtIns,
        activeSystemPromptID: String = "",
        personalities: [AppPersonality] = AppPersonality.builtIns,
        activePersonalityID: String = "",
        soulPrompt: String = "",
        soulPromptEnabled: Bool = false,
        soulPrompts: [AppSoulPrompt] = [],
        activeSoulPromptID: String = "",
        enabledPlugins: [String: Bool] = [:],
        autoLoadExternalAgentContent: Bool = false,
        showMenuBarItem: Bool = true,
        keepFansPinnedOnQuit: Bool = false,
        serverAutoStartOnLaunch: Bool = false,
        keepServerRunningInBackground: Bool = true,
        serverEmbeddingModel: String = "",
        hfEndpoint: String = "",
        memoryEnabled: Bool = false,
        memoryEmbeddingModel: String = "",
        memoryAutoCaptureEnabled: Bool = false,
        agentModeHints: AgentModeHints = AgentModeHints(),
        syntextIndexingEnabled: Bool = true,
        conversationRecallEnabled: Bool = true,
        trajectoryLoggingEnabled: Bool = false,
        browser: BrowserSettings = BrowserSettings(),
        computerUse: ComputerUseSettings = ComputerUseSettings(),
        networkPolicy: AppNetworkPolicy = AppNetworkPolicy()
    ) {
        self.contextTokens = contextTokens
        self.expertCacheSlots = expertCacheSlots
        self.temperature = temperature
        self.topKEnabled = topKEnabled
        self.topK = topK
        self.topPEnabled = topPEnabled
        self.topP = topP
        self.reasoning = reasoning
        self.maxNewTokens = maxNewTokens
        self.repetitionPenaltyEnabled = repetitionPenaltyEnabled
        self.repetitionPenalty = repetitionPenalty
        self.seedEnabled = seedEnabled
        self.seed = seed
        self.stopSequences = stopSequences
        self.samplingPresets = samplingPresets
        self.powerProfile = powerProfile
        self.speculation = speculation
        self.speculativeDrafter = speculativeDrafter
        self.kvBits = kvBits
        self.anePrefill = anePrefill
        self.anePrefillDir = anePrefillDir
        self.expertSlotsWiring = expertSlotsWiring
        self.int4Strips = int4Strips
        self.moePrefillBank = moePrefillBank
        self.expertResidency = expertResidency
        self.maxTokensPerSec = maxTokensPerSec
        self.steeringPath = steeringPath
        self.steeringMode = steeringMode
        self.steeringScale = steeringScale
        self.steeringLayers = steeringLayers
        self.steeringTarget = steeringTarget
        self.steeringGate = steeringGate
        self.steeringPresets = steeringPresets
        self.activeSteeringPresetID = activeSteeringPresetID
        self.steeringEnabled = steeringEnabled
        self.enableLMStudioDetection = enableLMStudioDetection
        self.lmStudioDirectory = lmStudioDirectory
        self.customModelDirectories = customModelDirectories
        self.turboSparkStoreRoot = turboSparkStoreRoot
        self.commandAdvisoryVeto = commandAdvisoryVeto
        self.guardrailsMode = guardrailsMode
        self.loadGuard = loadGuard
        self.loadGuardCustomBytes = loadGuardCustomBytes
        self.minAutoContextTokens = minAutoContextTokens
        self.modelReasoningDefaults = modelReasoningDefaults
        self.interactionMode = interactionMode
        self.chatSidebarMode = chatSidebarMode
        self.attentionEvents = attentionEvents
        self.voiceCallEnabled = voiceCallEnabled
        self.voiceCallAutoSendEnabled = voiceCallAutoSendEnabled
        self.voiceCallDeciderModelID = voiceCallDeciderModelID
        self.voiceCallMicrophoneUID = voiceCallMicrophoneUID
        self.voiceCallVoice = voiceCallVoice
        self.alwaysStartInGhostMode = alwaysStartInGhostMode
        self.offPeakEnabled = offPeakEnabled
        self.rootlessPermissionMode = rootlessPermissionMode
        self.autoCompact = autoCompact
        self.actionFusion = actionFusion
        self.observationPack = observationPack
        self.evidenceReducer = evidenceReducer
        self.todoBoundaryCompaction = todoBoundaryCompaction
        self.compactionKeepRecentTurns = compactionKeepRecentTurns
        self.chatToolsEnabled = chatToolsEnabled
        self.webSearchEnabled = webSearchEnabled
        self.toolProfiles = toolProfiles
        self.activeToolProfileID = activeToolProfileID
        self.microcompactEnabled = microcompactEnabled
        self.autoContinuationEnabled = autoContinuationEnabled
        self.nativeToolCallingEnabled = nativeToolCallingEnabled
        self.nativeToolCallingIgnoresSpeed = nativeToolCallingIgnoresSpeed
        self.instructionPinningEnabled = instructionPinningEnabled
        self.microcompactMinimumSavingsTokens = microcompactMinimumSavingsTokens
        self.instructionPinTokenCeiling = instructionPinTokenCeiling
        self.followUpSuggestionsEnabled = followUpSuggestionsEnabled
        self.genUiCardsEnabled = genUiCardsEnabled
        self.serverHost = serverHost
        self.serverFavorites = serverFavorites
        self.serverPinnedPort = serverPinnedPort
        let starterPrompts = AppSystemPrompt.builtIns
        // The memberwise default for `activeSystemPromptID` changed from the
        // first starter row to none, so both spellings mean "the caller did
        // not touch the library": old callers selected the starter by default,
        // new callers select nothing.
        let starterLibraryPassed = systemPrompts == starterPrompts
        let starterSelectionPassed = starterLibraryPassed
            && activeSystemPromptID == starterPrompts[0].id.uuidString
        let noSelectionPassed = starterLibraryPassed && activeSystemPromptID.isEmpty
        let trimmedDefaultPrompt = defaultSystemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if (starterSelectionPassed || noSelectionPassed)
            && trimmedDefaultPrompt != starterPrompts[0].instructions {
            // Preserve the historical initializer's `defaultSystemPrompt:`
            // contract for callers and old tests that construct settings
            // without knowing about the new library fields.
            if trimmedDefaultPrompt.isEmpty {
                self.systemPrompts = starterPrompts
                self.activeSystemPromptID = ""
                self.defaultSystemPrompt = ""
            } else {
                let imported = AppSystemPrompt(
                    name: "Imported Default", instructions: trimmedDefaultPrompt)
                self.systemPrompts = [imported]
                self.activeSystemPromptID = imported.id.uuidString
                self.defaultSystemPrompt = imported.instructions
            }
        } else if starterSelectionPassed {
            // Only `activeSystemPromptID` was passed: the starter row stays
            // selected with its compatibility mirror.
            self.systemPrompts = starterPrompts
            self.activeSystemPromptID = starterPrompts[0].id.uuidString
            self.defaultSystemPrompt = starterPrompts[0].instructions
        } else {
            self.defaultSystemPrompt = defaultSystemPrompt
            self.systemPrompts = systemPrompts
            self.activeSystemPromptID = activeSystemPromptID
        }
        self.personalities = personalities
        self.activePersonalityID = activePersonalityID
        self.soulPrompt = soulPrompt
        self.soulPromptEnabled = soulPromptEnabled
        self.soulPrompts = soulPrompts
        self.activeSoulPromptID = activeSoulPromptID
        self.enabledPlugins = enabledPlugins
        self.autoLoadExternalAgentContent = autoLoadExternalAgentContent
        self.showMenuBarItem = showMenuBarItem
        self.keepFansPinnedOnQuit = keepFansPinnedOnQuit
        self.serverAutoStartOnLaunch = serverAutoStartOnLaunch
        self.keepServerRunningInBackground = keepServerRunningInBackground
        self.serverEmbeddingModel = serverEmbeddingModel
        self.hfEndpoint = hfEndpoint
        self.memoryEnabled = memoryEnabled
        self.memoryEmbeddingModel = memoryEmbeddingModel
        self.memoryAutoCaptureEnabled = memoryAutoCaptureEnabled
        self.agentModeHints = agentModeHints
        self.syntextIndexingEnabled = syntextIndexingEnabled
        self.conversationRecallEnabled = conversationRecallEnabled
        self.trajectoryLoggingEnabled = trajectoryLoggingEnabled
        self.browser = browser
        self.computerUse = computerUse
        self.networkPolicy = networkPolicy
    }

    /// Tolerant of a wrong TYPE as well as an absent key (state#59).
    ///
    /// The doc on `MacAppSettingsFileStore.load` used to say a failure here
    /// "means genuinely corrupt JSON rather than an added field". That was
    /// true of an added field and false of an edited value: `decodeIfPresent`
    /// throws `typeMismatch` on `"seed": -1` or `"topK": "64"`, so a single
    /// hand-edited character quarantined the file and reset every preference
    /// the user had.
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self) 
        self.contextTokens = c.decodeLenient(Int.self, forKey: .contextTokens, fallback: 0)
        self.expertCacheSlots = c.decodeLenient(Int.self, forKey: .expertCacheSlots, fallback: 0)
        self.temperature = c.decodeLenient(Double.self, forKey: .temperature, fallback: 0.2)
        self.topKEnabled = c.decodeLenient(Bool.self, forKey: .topKEnabled, fallback: true)
        self.topK = c.decodeLenient(Int.self, forKey: .topK, fallback: 64)
        self.topPEnabled = c.decodeLenient(Bool.self, forKey: .topPEnabled, fallback: true)
        self.topP = c.decodeLenient(Double.self, forKey: .topP, fallback: 0.95)
        self.reasoning = c.decodeLenient(String.self, forKey: .reasoning, fallback: "off")
        self.maxNewTokens = c.decodeLenient(Int.self, forKey: .maxNewTokens, fallback: 2048)
        self.repetitionPenaltyEnabled = c.decodeLenient(Bool.self, forKey: .repetitionPenaltyEnabled, fallback: false)
        self.repetitionPenalty = c.decodeLenient(Double.self, forKey: .repetitionPenalty, fallback: 1.0)
        self.seedEnabled = c.decodeLenient(Bool.self, forKey: .seedEnabled, fallback: false)
        self.seed = c.decodeLenient(UInt64.self, forKey: .seed, fallback: 0)
        self.stopSequences = c.decodeLenient(String.self, forKey: .stopSequences, fallback: "")
        // ELEMENT-level tolerance like `steeringPresets` below (state#45):
        // one bad preset must not fall the whole list back to `[]`.
        self.samplingPresets = c.decodeLenientElements(
            AppSamplingPreset.self, forKey: .samplingPresets)
        self.powerProfile = c.decodeLenient(String.self, forKey: .powerProfile, fallback: "auto")
        self.speculation = c.decodeLenient(String.self, forKey: .speculation, fallback: "auto")
        self.speculativeDrafter = c.decodeLenient(String.self, forKey: .speculativeDrafter, fallback: "auto")
        self.kvBits = c.decodeLenient(String.self, forKey: .kvBits, fallback: "auto")
        self.anePrefill = c.decodeLenient(String.self, forKey: .anePrefill, fallback: "auto")
        self.anePrefillDir = c.decodeLenient(String.self, forKey: .anePrefillDir, fallback: "")
        self.expertSlotsWiring = c.decodeLenient(String.self, forKey: .expertSlotsWiring, fallback: "auto")
        self.int4Strips = c.decodeLenient(String.self, forKey: .int4Strips, fallback: "auto")
        self.moePrefillBank = c.decodeLenient(Bool.self, forKey: .moePrefillBank, fallback: false)
        self.expertResidency = c.decodeLenient(String.self, forKey: .expertResidency, fallback: "auto")
        self.maxTokensPerSec = c.decodeLenient(Double.self, forKey: .maxTokensPerSec, fallback: 0)
        self.steeringPath = c.decodeLenient(String.self, forKey: .steeringPath, fallback: "")
        self.steeringMode = c.decodeLenient(String.self, forKey: .steeringMode, fallback: "ablate")
        self.steeringScale = c.decodeLenient(Double.self, forKey: .steeringScale, fallback: 1.0)
        self.steeringLayers = c.decodeLenient(String.self, forKey: .steeringLayers, fallback: "")
        self.steeringTarget = c.decodeLenient(Double.self, forKey: .steeringTarget, fallback: 0.0)
        self.steeringGate = c.decodeLenient(Double.self, forKey: .steeringGate, fallback: 0.0)
        // ELEMENT-LEVEL tolerance, not just key-level (state#45). Decoding
        // the array whole would throw on ONE bad preset and `decodeLenient`
        // would then fall back to `[]`, discarding every good one -- the same
        // shape as the archive loss `swift/CLAUDE.md` Gotcha 13 records.
        self.steeringPresets = c.decodeLenientElements(AppSteeringPreset.self, forKey: .steeringPresets)
        self.activeSteeringPresetID = c.decodeLenient(
            String.self, forKey: .activeSteeringPresetID, fallback: "")
        self.steeringEnabled = c.decodeLenient(
            Bool.self, forKey: .steeringEnabled, fallback: false)
        self.enableLMStudioDetection = c.decodeLenient(Bool.self, forKey: .enableLMStudioDetection, fallback: true)
        self.lmStudioDirectory = c.decodeLenient(String.self, forKey: .lmStudioDirectory, fallback: "")
        self.customModelDirectories = c.decodeLenient([String].self, forKey: .customModelDirectories, fallback: [])
        self.turboSparkStoreRoot = c.decodeLenient(String.self, forKey: .turboSparkStoreRoot, fallback: "")
        self.commandAdvisoryVeto = c.decodeLenient(Bool.self, forKey: .commandAdvisoryVeto, fallback: false)
        self.guardrailsMode = c.decodeLenient(String.self, forKey: .guardrailsMode, fallback: "select")
        self.loadGuard = c.decodeLenient(String.self, forKey: .loadGuard, fallback: "relaxed")
        self.loadGuardCustomBytes = c.decodeLenient(UInt64.self, forKey: .loadGuardCustomBytes, fallback: 0)
        self.minAutoContextTokens = c.decodeLenient(UInt32.self, forKey: .minAutoContextTokens, fallback: 0)
        self.modelReasoningDefaults = c.decodeLenient([String: String].self, forKey: .modelReasoningDefaults, fallback: [:])
        self.interactionMode = c.decodeLenient(String.self, forKey: .interactionMode, fallback: "chat")
        self.chatSidebarMode = c.decodeLenient(
            String.self, forKey: .chatSidebarMode, fallback: "chats")
        self.attentionEvents = c.decodeLenient(
            AttentionPreferences.self, forKey: .attentionEvents, fallback: AttentionPreferences())
        self.voiceCallEnabled = c.decodeLenient(
            Bool.self, forKey: .voiceCallEnabled, fallback: false)
        self.voiceCallAutoSendEnabled = c.decodeLenient(
            Bool.self, forKey: .voiceCallAutoSendEnabled, fallback: false)
        // A wrong-typed value decodes as Automatic, never fails the file.
        self.voiceCallDeciderModelID = c.decodeLenient(
            String?.self, forKey: .voiceCallDeciderModelID, fallback: nil)
        // New optional key: files written before it load as the default.
        self.voiceCallMicrophoneUID = c.decodeLenient(
            String?.self, forKey: .voiceCallMicrophoneUID, fallback: nil)
        self.voiceCallVoice = c.decodeLenient(
            VoiceCallVoiceSettings.self, forKey: .voiceCallVoice, fallback: VoiceCallVoiceSettings())
        self.alwaysStartInGhostMode = c.decodeLenient(
            Bool.self, forKey: .alwaysStartInGhostMode, fallback: false)
        self.offPeakEnabled = c.decodeLenient(
            Bool.self, forKey: .offPeakEnabled, fallback: false)
        self.rootlessPermissionMode = c.decodeLenient(
            String.self, forKey: .rootlessPermissionMode, fallback: "auto")
        self.autoCompact = c.decodeLenient(Bool.self, forKey: .autoCompact, fallback: true)
        self.actionFusion = c.decodeLenient(Bool.self, forKey: .actionFusion, fallback: true)
        self.observationPack = c.decodeLenient(Bool.self, forKey: .observationPack, fallback: true)
        self.evidenceReducer = c.decodeLenient(Bool.self, forKey: .evidenceReducer, fallback: true)
        self.todoBoundaryCompaction = c.decodeLenient(
            Bool.self, forKey: .todoBoundaryCompaction, fallback: true)
        self.compactionKeepRecentTurns = c.decodeLenient(
            Int.self, forKey: .compactionKeepRecentTurns, fallback: 2)
        self.chatToolsEnabled = c.decodeLenient(
            Bool.self, forKey: .chatToolsEnabled, fallback: true)
        self.webSearchEnabled = c.decodeLenient(
            Bool.self, forKey: .webSearchEnabled, fallback: false)
        self.toolProfiles = c.decodeLenientElements(AppToolProfile.self, forKey: .toolProfiles)
        self.activeToolProfileID = c.decodeLenient(
            String.self, forKey: .activeToolProfileID, fallback: "")
        self.microcompactEnabled = c.decodeLenient(
            Bool.self, forKey: .microcompactEnabled, fallback: true)
        self.autoContinuationEnabled = c.decodeLenient(
            Bool.self, forKey: .autoContinuationEnabled, fallback: true)
        self.nativeToolCallingEnabled = c.decodeLenient(
            Bool.self, forKey: .nativeToolCallingEnabled, fallback: true)
        self.nativeToolCallingIgnoresSpeed = c.decodeLenient(
            Bool.self, forKey: .nativeToolCallingIgnoresSpeed, fallback: false)
        self.instructionPinningEnabled = c.decodeLenient(
            Bool.self, forKey: .instructionPinningEnabled, fallback: true)
        self.microcompactMinimumSavingsTokens = c.decodeLenient(
            Int.self, forKey: .microcompactMinimumSavingsTokens, fallback: 512)
        self.instructionPinTokenCeiling = c.decodeLenient(
            Int.self, forKey: .instructionPinTokenCeiling, fallback: 512)
        // New optional key: files written before it load as off.
        self.followUpSuggestionsEnabled = c.decodeLenient(
            Bool.self, forKey: .followUpSuggestionsEnabled, fallback: false)
        // A value saved before cards were on by default is not a choice; see
        // `genUiCardsDefaultOnApplied`.
        let cardsChoiceCounts = c.decodeLenient(
            Bool.self, forKey: .genUiCardsDefaultOnApplied, fallback: false)
        self.genUiCardsEnabled = !cardsChoiceCounts || c.decodeLenient(
            Bool.self, forKey: .genUiCardsEnabled, fallback: true)
        self.serverHost = c.decodeLenient(String.self, forKey: .serverHost, fallback: "127.0.0.1")
        self.serverFavorites = c.decodeLenient([ServerFavorite].self, forKey: .serverFavorites, fallback: [])
        self.serverPinnedPort = c.decodeLenient(UInt16.self, forKey: .serverPinnedPort, fallback: 0)
        let legacyDefaultSystemPrompt = c.decodeLenient(
            String.self, forKey: .defaultSystemPrompt, fallback: "")
        if c.contains(.systemPrompts) {
            // An encoded empty library is intentional removal. A stale or
            // malformed selection becomes None rather than another prompt.
            let decodedPrompts = c.decodeLenientElements(
                AppSystemPrompt.self, forKey: .systemPrompts)
            let selectedID = c.decodeLenient(
                String.self, forKey: .activeSystemPromptID, fallback: "")
            let activeID = UUID(uuidString: selectedID)
                .flatMap { id in decodedPrompts.contains(where: { $0.id == id }) ? id : nil }
            self.systemPrompts = decodedPrompts
            self.activeSystemPromptID = activeID?.uuidString
                ?? ""
            self.defaultSystemPrompt = activeID
                .flatMap { id in decodedPrompts.first(where: { $0.id == id })?.instructions }
                ?? ""
        } else {
            // A pre-library settings file can hold a meaningful custom
            // default. Preserve it as a named row instead of replacing it
            // with the new starter prompt during migration. A value equal to
            // the old shipped starter text was never an explicit choice, so
            // it migrates to the seeded library with NOTHING selected, the
            // same fresh-install default.
            let trimmedLegacyPrompt = legacyDefaultSystemPrompt
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let starterText = AppSystemPrompt.builtIns[0].instructions
            let migratedPrompts: [AppSystemPrompt]
            let migratedSelection: AppSystemPrompt?
            if trimmedLegacyPrompt.isEmpty || trimmedLegacyPrompt == starterText {
                migratedPrompts = AppSystemPrompt.builtIns
                migratedSelection = nil
            } else {
                let imported = AppSystemPrompt(
                    name: "Imported Default", instructions: trimmedLegacyPrompt)
                migratedPrompts = [imported]
                migratedSelection = imported
            }
            self.systemPrompts = migratedPrompts
            self.activeSystemPromptID = migratedSelection?.id.uuidString ?? ""
            self.defaultSystemPrompt = migratedSelection?.instructions ?? ""
        }
        // Missing means this settings file predates personalities, so seed the
        // initial library. An encoded empty array is intentional removal and
        // must remain empty rather than repopulating itself on every launch.
        self.personalities = c.contains(.personalities)
            ? c.decodeLenientElements(AppPersonality.self, forKey: .personalities)
            : AppPersonality.builtIns
        self.activePersonalityID = c.decodeLenient(
            String.self, forKey: .activePersonalityID, fallback: "")
        let legacySoulPrompt = c.decodeLenient(
            String.self, forKey: .soulPrompt, fallback: "")
        if c.contains(.soulPrompts) {
            // An encoded empty library is intentional removal. A stale or
            // malformed selection becomes none rather than another entry.
            let decodedSouls = c.decodeLenientElements(
                AppSoulPrompt.self, forKey: .soulPrompts)
            let selectedSoulID = c.decodeLenient(
                String.self, forKey: .activeSoulPromptID, fallback: "")
            let activeSoulID = UUID(uuidString: selectedSoulID)
                .flatMap { id in decodedSouls.contains(where: { $0.id == id }) ? id : nil }
            self.soulPrompts = decodedSouls
            self.activeSoulPromptID = activeSoulID?.uuidString ?? ""
            self.soulPromptEnabled = c.decodeLenient(
                Bool.self, forKey: .soulPromptEnabled, fallback: false)
        } else {
            // A pre-library file kept one SOUL string. Non-empty content was
            // an explicit authorship, so it migrates to one selected entry
            // with SOUL enabled; blank migrates to the fresh-install default
            // (disabled, empty library).
            let trimmedLegacySoul = legacySoulPrompt
                .trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmedLegacySoul.isEmpty {
                self.soulPrompts = []
                self.activeSoulPromptID = ""
                self.soulPromptEnabled = false
            } else {
                let imported = AppSoulPrompt(name: "Imported Soul", content: trimmedLegacySoul)
                self.soulPrompts = [imported]
                self.activeSoulPromptID = imported.id.uuidString
                self.soulPromptEnabled = true
            }
        }
        // The legacy field is retired the moment it has been consumed; every
        // later save writes it back empty so the migration never re-fires.
        self.soulPrompt = ""
        self.enabledPlugins = c.decodeLenient(
            [String: Bool].self, forKey: .enabledPlugins, fallback: [:])
        self.autoLoadExternalAgentContent = c.decodeLenient(
            Bool.self, forKey: .autoLoadExternalAgentContent, fallback: false)
        self.showMenuBarItem = c.decodeLenient(
            Bool.self, forKey: .showMenuBarItem, fallback: true)
        self.keepFansPinnedOnQuit = c.decodeLenient(
            Bool.self, forKey: .keepFansPinnedOnQuit, fallback: false)
        self.serverAutoStartOnLaunch = c.decodeLenient(
            Bool.self, forKey: .serverAutoStartOnLaunch, fallback: false)
        self.keepServerRunningInBackground = c.decodeLenient(
            Bool.self, forKey: .keepServerRunningInBackground, fallback: true)
        self.serverEmbeddingModel = c.decodeLenient(
            String.self, forKey: .serverEmbeddingModel, fallback: "")
        self.hfEndpoint = c.decodeLenient(
            String.self, forKey: .hfEndpoint, fallback: "")
        self.memoryEnabled = c.decodeLenient(
            Bool.self, forKey: .memoryEnabled, fallback: false)
        self.memoryEmbeddingModel = c.decodeLenient(
            String.self, forKey: .memoryEmbeddingModel, fallback: "")
        self.memoryAutoCaptureEnabled = c.decodeLenient(
            Bool.self, forKey: .memoryAutoCaptureEnabled, fallback: false)
        self.agentModeHints = c.decodeLenient(
            AgentModeHints.self, forKey: .agentModeHints, fallback: AgentModeHints())
        self.syntextIndexingEnabled = c.decodeLenient(
            Bool.self, forKey: .syntextIndexingEnabled, fallback: true)
        self.conversationRecallEnabled = c.decodeLenient(
            Bool.self, forKey: .conversationRecallEnabled, fallback: true)
        self.trajectoryLoggingEnabled = c.decodeLenient(
            Bool.self, forKey: .trajectoryLoggingEnabled, fallback: false)
        self.browser = c.decodeLenient(
            BrowserSettings.self, forKey: .browser, fallback: BrowserSettings())
        self.computerUse = c.decodeLenient(
            ComputerUseSettings.self, forKey: .computerUse, fallback: ComputerUseSettings())
        self.networkPolicy = c.decodeLenient(
            AppNetworkPolicy.self, forKey: .networkPolicy, fallback: AppNetworkPolicy())
    }

    /// Normalizes persisted chat-runtime controls without changing their
    /// independent toggle semantics. Returns whether a value changed.
    @discardableResult
    mutating func normalizeChatRuntimeSettings() -> Bool {
        let originalMinimumSavings = microcompactMinimumSavingsTokens
        let originalPinCeiling = instructionPinTokenCeiling
        microcompactMinimumSavingsTokens = Self.clampMicrocompactMinimumSavingsTokens(
            originalMinimumSavings)
        instructionPinTokenCeiling = Self.clampInstructionPinTokenCeiling(originalPinCeiling)
        return microcompactMinimumSavingsTokens != originalMinimumSavings
            || instructionPinTokenCeiling != originalPinCeiling
    }
}

/// JSON persistence storage provider for `MacAppSettings` under `~/Library/Application Support/TurboSpark/settings.json`.
public enum MacAppSettingsFileStore {
    private static var settingsDirectory: URL {
        AppStorageRoot.directory
    }

    private static var settingsFileURL: URL {
        settingsDirectory.appendingPathComponent("settings.json")
    }

    /// Loads application settings from disk or returns defaults if uninitialized.
    ///
    /// `MacAppSettings` decodes every field leniently (state#59), so a
    /// failure here means the JSON itself will not parse -- not an added
    /// field and not one edited to the wrong type. The file is quarantined
    /// rather than overwritten, since every preference would otherwise be
    /// silently reset by the next write.
    public static func load() -> MacAppSettings {
        guard var settings = AppJSONStore.load(
            MacAppSettings.self, from: settingsFileURL, label: "Settings") else {
            return MacAppSettings()
        }
        if settings.normalizeChatRuntimeSettings() {
            save(settings)
        }
        return settings
    }

    /// Writes application settings to disk atomically as JSON.
    public static func save(_ settings: MacAppSettings) {
        var normalized = settings
        normalized.normalizeChatRuntimeSettings()
        AppJSONStore.save(normalized, to: settingsFileURL, label: "Settings")
    }
}
