import Foundation

/// How a session is opened. `nil` everywhere means fully automatic, which is
/// what the CLI and the server default to.
public struct OpenOptions: Encodable, Sendable {
    /// Sizing mode for context window or expert slot caching.
    public enum Sizing: Encodable, Sendable {
        /// Automatic sizing resolved by the engine.
        case auto
        /// Fixed capacity in slots or tokens.
        case fixed(UInt32)

        public func encode(to encoder: Encoder) throws {
            var c = encoder.singleValueContainer()
            switch self {
            case .auto: try c.encode("auto")
            case .fixed(let n): try c.encode(n)
            }
        }
    }

    /// Power and thermal management profile.
    public enum PowerProfile: String, Encodable, Sendable {
        /// Maximum GPU performance and frequency.
        case performance
        /// Balanced power and thermal profile.
        case balanced
        /// Energy-saving efficiency profile.
        case efficiency
    }

    /// Routed-expert storage policy. `auto` maps only when the minimum
    /// streamed cache cannot fit the measured memory headroom, and picks
    /// `resident` on a family with a resident flow when it fits Metal's
    /// working set with the reserve.
    public enum ExpertResidency: String, Encodable, Sendable {
        case auto
        case streamed
        case mapped
        /// Every expert copied into GPU memory and routed on the GPU.
        case resident
    }

    /// Whether and how far this session drafts ahead.
    ///
    /// Settled when the model is OPENED, because that is where the
    /// drafter's state is allocated, and not per turn. `.block` throws from
    /// `TurboSparkSession.init` when the install cannot serve it, while
    /// `.auto` opens and explains itself in
    /// `SessionInfo.speculation.reason`.
    public enum Speculation: Encodable, Sendable {
        /// Automatic block size resolution.
        case auto
        /// Speculative decoding disabled.
        case off
        /// A named block size. The engine accepts 1 through 15; anything
        /// else throws, naming the range.
        case block(UInt32)
        /// **Experimental.** Draft between a floor of 2 and `cap`, moving
        /// with the acceptance each round saw. Step drafter (MTP) only, and
        /// like `.block` it throws from `TurboSparkSession.init` when the
        /// install cannot serve it. `cap` is 3 through 15; nil takes the
        /// engine's default (4). The head is allocated at the cap, and
        /// `SessionInfo.speculation.block` reports the cap with
        /// `adaptive == true`. `.auto` never picks it.
        case adaptive(cap: UInt32? = nil)

        public func encode(to encoder: Encoder) throws {
            var c = encoder.singleValueContainer()
            switch self {
            case .auto: try c.encode("auto")
            case .off: try c.encode("off")
            case .block(let n): try c.encode(n)
            case .adaptive(let cap):
                try c.encode(cap.map { "adaptive:\($0)" } ?? "adaptive")
            }
        }
    }

    /// Which drafter `speculation` drives. The two are ALTERNATIVES rather
    /// than a spectrum: the checkpoint's own MTP head drafts a token at a
    /// time, DFlash2 proposes a whole block in one pass.
    public enum SpeculativeDrafter: String, Encodable, Sendable {
        /// Whichever the install carries -- but `auto` ENABLES an MTP head
        /// and only REPORTS a DFlash2 one, which is measured rather than
        /// stylistic: DFlash2 reads 1.43-1.50x on code and math and 0.96x
        /// throughput at +17.4% J/token on PROSE.
        case auto
        /// Multi-token prediction head drafter.
        case mtp
        /// The family's block drafter: DFlash2, or on Inkling 2 its DSpark
        /// drafter when the install has one.
        case dflash
        /// DFlash2 by name.
        case dflash2
    }

    /// How much of the machine may be committed to loading a model.
    ///
    /// `relaxed` is the default and is what this binding did before the
    /// option existed -- every published footprint figure for this engine was
    /// measured under it. See `docs/LOAD_GUARD.md`.
    ///
    /// **If you also call `TurboSparkCatalog.recommend`, pass it the SAME
    /// value.** The ranking and the loader's refusal share one memory budget
    /// by construction; recommending under one tier while opening under
    /// another promises a fit the loader then refuses.
    public enum LoadGuard: Encodable, Sendable {
        /// No memory precautions: reserves nothing and, more importantly,
        /// declines to REFUSE. A window too large for the machine becomes the
        /// Metal allocation failure you asked for rather than an error.
        case off
        /// The shipped behaviour: a 4 GiB reserve and a quarter of the rest.
        case relaxed
        /// A larger reserve and a smaller share, so a model and a browser can
        /// share the machine.
        case balanced
        /// Larger still, for a machine running work that must not be
        /// interrupted.
        case strict
        /// `relaxed`'s shares plus an absolute ceiling, in BYTES, on what the
        /// engine ALLOCATES (slot cache plus KV).
        ///
        /// Not on the install's size: a large model streaming its experts
        /// from disk is what this engine is for, and a cap read against the
        /// install would refuse a 13 GB model on a 16 GB machine that runs it
        /// fine.
        case custom(UInt64)

        public func encode(to encoder: Encoder) throws {
            var c = encoder.singleValueContainer()
            switch self {
            case .off: try c.encode("off")
            case .relaxed: try c.encode("relaxed")
            case .balanced: try c.encode("balanced")
            case .strict: try c.encode("strict")
            case .custom(let bytes): try c.encode(bytes)
            }
        }
    }

    /// TurboQuant KV-cache quantization width. `nil` (the default) is `off`,
    /// which is what every release before this option existed produced byte
    /// for byte. An unsupported family or `head_dim` throws from
    /// `TurboSparkSession.init` by name rather than silently opening at
    /// FP16 -- see `docs/TRUBOQUANT.md`.
    public enum KvBits: Encodable, Sendable {
        /// FP16 everywhere. The default.
        case off
        /// K2/V2.
        case two
        /// K3/V3.
        case three
        /// K3/V4, mlx-vlm's own split for its one fractional width.
        case threePointFive
        /// K4/V4.
        case four
        /// K6/V6.
        case six

        public func encode(to encoder: Encoder) throws {
            var c = encoder.singleValueContainer()
            switch self {
            case .off: try c.encode("off")
            case .two: try c.encode("2")
            case .three: try c.encode("3")
            case .threePointFive: try c.encode("3.5")
            case .four: try c.encode("4")
            case .six: try c.encode("6")
            }
        }
    }

    /// The edit applied along a control vector.
    public enum SteeringMode: String, Encodable, Sendable {
        /// Suppress activations along the control vector.
        case ablate
        /// Additive vector injection.
        case add
        /// Clamp activations along the control vector.
        case clamp
        /// Renormalize activations following modification.
        case renorm
    }

    /// Maximum context window sizing.
    public var maxContext: Sizing?
    /// Expert cache slot sizing for MoE models.
    public var expertCacheSlots: Sizing?
    /// Routed-expert storage mode; `nil` means `.auto`.
    public var expertResidency: ExpertResidency?
    /// `nil` ASKS THE OS, so Low Power Mode selects efficiency. Name one
    /// explicitly when measuring anything.
    public var powerProfile: PowerProfile?
    /// Maximum throughput generation rate cap in tokens per second.
    public var maxTokensPerSec: Double?
    /// `nil` means `.relaxed`, which is what shipped before this existed.
    public var loadGuard: LoadGuard?
    /// Refuse to open when `maxContext` is `.auto` and resolves below this
    /// many tokens. `nil` and 0 both mean no floor.
    ///
    /// **Constrains AUTOMATIC sizing only.** It says nothing about an
    /// explicit `.fixed(2048)`: a caller naming a number has decided how to
    /// spend their own machine.
    public var minAutoContext: UInt32?
    /// `nil` means `.auto`, which is what the CLI and the server default to.
    public var speculation: Speculation?
    /// `nil` means `.auto`.
    public var speculativeDrafter: SpeculativeDrafter?
    /// Path to a .gguf control vector (llama.cpp layout). `nil` disables steering.
    public var steering: String?
    /// `nil` uses the vector's declared mode or `.ablate`.
    public var steeringMode: SteeringMode?
    /// Multiplier on edit strength (default 1.0; 0.0 is identity).
    public var steeringScale: Double?
    /// Layer range to steer, "START:END" inclusive and 0-based (default all).
    public var steeringLayers: String?
    /// Target coefficient for `.clamp` mode (default 0.0).
    public var steeringTarget: Double?
    /// Activation magnitude threshold to trigger the edit (default 0.0).
    public var steeringGate: Double?
    /// Path to a standalone vision-tower directory (.gturbo-vision). nil for default.
    public var visionSidecar: String?
    /// TurboQuant KV-cache quantization. `nil` means `.off`.
    public var kvBits: KvBits?
    /// Continue each turn from the previous turn's KV wherever the new render
    /// shares a prefix with the old one. `nil` means on, which is what every
    /// release did. Set `false` for a session you will attach to the
    /// in-process HTTP server (`turbospark-server` itself defaults reuse off,
    /// because one engine's cache is shared by every client of that server),
    /// or when measuring a cold prefill.
    ///
    /// `ServerOptions.prefixReuse` now does that job on its own: a host that
    /// starts a server can set the posture there instead of having to open
    /// its session with the right value up front. Setting both is not a
    /// conflict -- the server's answer wins, applied at attach.
    public var prefixReuse: Bool?
    /// ANE+Steel prefill split configuration.
    public enum AnePrefill: String, Encodable, Sendable {
        /// Automatic: enabled on Apple Silicon M4+ for dense Qwen.
        case auto
        /// Split dense projections between ANE and Steel.
        case split
        /// Force Steel only.
        case off
        /// Diagnostic mode breaking micro-batches at split points without ANE compute.
        case breakMode = "break"
    }

    /// ANE+Steel prefill split mode (`nil` means `.auto`).
    public var anePrefill: AnePrefill?
    /// Custom directory for compiled ANE Core ML prefill programs.
    public var anePrefillDir: String?

    /// Whether the streamed expert slot cache is wired (locked in memory).
    public enum ExpertSlotsWiring: String, Encodable, Sendable {
        /// Wired, at twice the slot budget, on the families measured to gain
        /// (qwen4_exp); unwired elsewhere. Falls back to an unwired cache
        /// when the OS will not lock it.
        case auto
        /// Wired on every streamed family; the open fails if the lock does.
        case on
        /// Never wired.
        case off
    }

    /// Expert slot cache wiring (`nil` means `.auto`).
    public var expertSlotsWiring: ExpertSlotsWiring?

    /// Whether a dense Qwen install with a DFlash2 drafter holds its INT4
    /// weights rearranged in memory, which makes DFlash2 replies faster.
    public enum Int4Strips: String, Encodable, Sendable {
        /// When memory measured at open leaves room for the weights and no
        /// rate cap keeps DFlash2 from running.
        case auto
        /// Whenever the open can use them and the Mac could hold them.
        case on
        /// Never.
        case off
    }

    /// Rearranged INT4 weights (`nil` means `.off`). DFlash2 runs at
    /// temperature 0 only, so leave this off for sampled turns: they pay the
    /// memory and gain nothing.
    public var int4Strips: Int4Strips?
    /// Enable the experimental shared expert bank for supported text prefill.
    /// Nil preserves the engine's environment configuration.
    public var moePrefillBank: Bool?

    /// Creates options for opening a model session.
    public init(
        maxContext: Sizing? = nil,
        expertCacheSlots: Sizing? = nil,
        expertResidency: ExpertResidency? = nil,
        powerProfile: PowerProfile? = nil,
        maxTokensPerSec: Double? = nil,
        loadGuard: LoadGuard? = nil,
        minAutoContext: UInt32? = nil,
        speculation: Speculation? = nil,
        speculativeDrafter: SpeculativeDrafter? = nil,
        steering: String? = nil,
        steeringMode: SteeringMode? = nil,
        steeringScale: Double? = nil,
        steeringLayers: String? = nil,
        steeringTarget: Double? = nil,
        steeringGate: Double? = nil,
        visionSidecar: String? = nil,
        kvBits: KvBits? = nil,
        prefixReuse: Bool? = nil,
        anePrefill: AnePrefill? = nil,
        anePrefillDir: String? = nil,
        expertSlotsWiring: ExpertSlotsWiring? = nil,
        int4Strips: Int4Strips? = nil,
        moePrefillBank: Bool? = nil
    ) {
        self.maxContext = maxContext
        self.expertCacheSlots = expertCacheSlots
        self.expertResidency = expertResidency
        self.powerProfile = powerProfile
        self.maxTokensPerSec = maxTokensPerSec
        self.loadGuard = loadGuard
        self.minAutoContext = minAutoContext
        self.speculation = speculation
        self.speculativeDrafter = speculativeDrafter
        self.steering = steering
        self.steeringMode = steeringMode
        self.steeringScale = steeringScale
        self.steeringLayers = steeringLayers
        self.steeringTarget = steeringTarget
        self.steeringGate = steeringGate
        self.visionSidecar = visionSidecar
        self.kvBits = kvBits
        self.prefixReuse = prefixReuse
        self.anePrefill = anePrefill
        self.anePrefillDir = anePrefillDir
        self.expertSlotsWiring = expertSlotsWiring
        self.int4Strips = int4Strips
        self.moePrefillBank = moePrefillBank
    }
}

/// How one turn is generated. The defaults are the CLI's.
public struct GenerateOptions: Encodable, Sendable {
    /// The accepted set is the CHECKPOINT'S, not this library's. Qwen 3.8
    /// rejects `.high` and its top setting is `.xhigh`; Harmony and Muse
    /// Glimmer accept `.high`. A level a template rejects throws, naming it.
    public enum Reasoning: String, Codable, Sendable, CaseIterable, Identifiable {
        /// Reasoning turned off.
        case off
        /// Low reasoning effort.
        case low
        /// Medium reasoning effort.
        case medium
        /// High reasoning effort.
        case high
        /// Extra high reasoning effort.
        case xhigh

        public var id: String { rawValue }

        public var label: String {
            switch self {
            case .off: return "Off"
            case .low: return "Low"
            case .medium: return "Medium"
            case .high: return "High"
            case .xhigh: return "Extra High"
            }
        }

        public var descriptionText: String {
            switch self {
            case .off: return "No internal reasoning (fastest)"
            case .low: return "Brief, focused thinking"
            case .medium: return "Standard balanced reasoning"
            case .high: return "Deep multi-step reasoning"
            case .xhigh: return "Maximum thorough reasoning"
            }
        }
    }

    /// Maximum new tokens to emit.
    public var maxNewTokens: UInt32 = 512
    /// Sampling temperature (0 for greedy).
    public var temperature: Double = 0.2
    /// Top-K sampling cutoff.
    public var topK: UInt32 = 64
    /// Nucleus top-P probability cutoff.
    public var topP: Double = 0.95
    /// Multiplicative repetition penalty.
    public var repetitionPenalty: Double = 1.0
    /// Min-p truncation: a candidate survives only if its score is at least
    /// this fraction of the top candidate's. In `[0, 1)`; 0 disables it.
    public var minP: Double = 0.0
    /// Flat subtraction applied once per distinct generated token, in
    /// `[-2, 2]`. Counts the generated suffix only, never the prompt.
    public var presencePenalty: Double = 0.0
    /// Subtraction scaled by how often a token was generated, in `[-2, 2]`.
    public var frequencyPenalty: Double = 0.0
    /// Deterministic RNG seed.
    public var seed: UInt64?
    /// Custom stop sequence strings.
    public var stop: [String] = []
    /// Explicit stop token IDs.
    public var stopTokens: [UInt32] = []
    /// Reasoning effort level.
    public var reasoning: Reasoning = .off
    /// Functions the model may call this turn. Empty (the default) renders
    /// and decodes exactly as before.
    ///
    /// Offering tools renders through the checkpoint's own chat template, so
    /// a checkpoint that ships none refuses the turn by name. Calls are parsed
    /// only in the checkpoint's native markup (`info.toolCalling.native`) and
    /// only for a function offered here; the parsed calls arrive as
    /// `.toolCall` events and in `GenerationResult.toolCalls`, with
    /// `stopReason == .toolCalls`. The definitions count toward the prompt,
    /// and `estimateTokens`/`fitWindow` do not see them: leave extra room.
    public var tools: [ToolSpec] = []

    /// Creates default generation options.
    public init() {}
}
