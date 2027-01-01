import CTurboSpark
import Foundation

/// What port and auth an in-process server starts with. `{}` (every field
/// default) asks the OS to choose a port and starts unauthenticated.
///
/// **UNAUTHENTICATED DOES NOT MEAN PRIVATE TO THIS PROCESS.** The socket is
/// bound on loopback by default, which keeps it off the network and reachable by EVERY
/// process on this machine -- any local program that can guess or read the
/// port can drive the model. `apiKey` is the only access control this server
/// has; there is no second gate behind it. This comment used to say the
/// server was "reachable only from inside this process", which is not a
/// property a TCP socket can have and is the wrong basis for deciding
/// against setting a key.
public struct ServerOptions: Encodable, Sendable {
    /// 0 (the default) asks the OS for an ephemeral port; read the port
    /// ACTUALLY bound back from `TurboSparkServer.info()`.
    public var port: UInt16
    /// Loopback or Tailscale IPv4 bind address. Nil keeps loopback;
    /// Tailscale requires a key.
    public var host: String?
    /// Optional bounded raw HTTP previews, retained only for this server lifetime.
    public var captureText: Bool
    /// Require this key on every request except `GET /health`, matching
    /// `turbospark-server --api-key`. `nil` (the default) leaves the server
    /// unauthenticated.
    public var apiKey: String?
    /// Tool-call guardrails for everything this server serves, or `nil` for
    /// the engine default (on).
    ///
    /// **PROCESS-LEVEL, matching `turbospark-server --guardrails`**: a
    /// per-request field would let any client opt its own traffic out of the
    /// repair this deployment chose. It applies to every model attached to
    /// this server, including ones attached later.
    ///
    /// A host with its own guardrails setting has to pass it HERE as well.
    /// The two enforcement points are different code: an in-process
    /// guardrail a host applies to a reply it read itself covers only that
    /// path, and every HTTP client of this server bypasses it.
    public var guardrails: Guardrails?
    /// Whether a request continues from the previous request's KV cache
    /// wherever the prompts agree, instead of re-prefilling the transcript.
    /// `nil` (the default) leaves each attached session's own open-time
    /// decision alone -- a bare session resolves to on.
    ///
    /// **PROCESS-LEVEL, matching `turbospark-server --prefix-reuse`**, which
    /// defaults OFF and is worth reading before choosing here. Once a server
    /// is attached, one engine's KV cache is reachable by every client of
    /// that server and is not partitioned by API key, so reuse can make a
    /// match against another client's prompt observable through response
    /// timing. Pass `false` for a server with more than one client; pass
    /// `true` for a single trusted client, which is the multi-turn shape
    /// this optimization is for.
    ///
    /// Applied to every session attached to this server, including ones
    /// attached later, so two models cannot end up served under different
    /// postures.
    public var prefixReuse: Bool?
    /// Optional embedding model (.safetensors directory or alias) to attach at startup.
    public var embeddingModel: String?
    /// Optional Hugging Face mirror endpoint (e.g. https://hf-mirror.com).
    public var hfEndpoint: String?
    /// Deployment-wide default system prompt for requests that carry no system or
    /// developer message of their own (turbospark-server --system).
    public var defaultSystem: String?
    /// Default reasoning effort when a request omits reasoning_effort (turbospark-server --reasoning).
    public var defaultReasoning: GenerateOptions.Reasoning?
    /// Speech-to-text models to attach at startup.
    public var sttModels: [String]
    /// Text-to-speech models to attach at startup.
    public var ttsModels: [String]
    /// Music models to attach at startup.
    public var musicModels: [String]
    /// Detach a model after it has served no request for this many seconds,
    /// releasing its weights. Nil or 0 keeps every host-attached model resident
    /// until `detach` or `stop`, which is the default; a model an HTTP request
    /// opened is still released after 30 idle minutes. A model with a request
    /// in flight is never detached. See `TurboSparkServer.setIdleUnload`.
    public var idleUnloadSeconds: UInt64?
    /// Let an HTTP request that names an unattached model open and attach it
    /// on demand. Absent or `false` (the default) serves only host-attached models.
    public var allowRequestModelLoad: Bool?
    /// Ceiling on concurrently attached models (default 8).
    public var maxAttachedModels: Int?
    /// Cumulative memory ceiling in bytes across all attached models.
    public var maxAttachedModelBytes: UInt64?

    /// The server's own `on` | `off` spelling, matching the CLI flag. Anything
    /// else is refused by the engine rather than silently defaulted.
    public enum Guardrails: String, Encodable, Sendable {
        case on
        case off
    }

    public init(
        port: UInt16 = 0,
        host: String? = nil,
        captureText: Bool = false,
        apiKey: String? = nil,
        guardrails: Guardrails? = nil,
        prefixReuse: Bool? = nil,
        embeddingModel: String? = nil,
        hfEndpoint: String? = nil,
        defaultSystem: String? = nil,
        defaultReasoning: GenerateOptions.Reasoning? = nil,
        sttModels: [String] = [],
        ttsModels: [String] = [],
        musicModels: [String] = [],
        idleUnloadSeconds: UInt64? = nil,
        allowRequestModelLoad: Bool? = nil,
        maxAttachedModels: Int? = nil,
        maxAttachedModelBytes: UInt64? = nil
    ) {
        self.host = host
        self.captureText = captureText
        self.port = port
        self.apiKey = apiKey
        self.guardrails = guardrails
        self.prefixReuse = prefixReuse
        self.embeddingModel = embeddingModel
        self.hfEndpoint = hfEndpoint
        self.defaultSystem = defaultSystem
        self.defaultReasoning = defaultReasoning
        self.sttModels = sttModels
        self.ttsModels = ttsModels
        self.musicModels = musicModels
        self.idleUnloadSeconds = idleUnloadSeconds
        self.allowRequestModelLoad = allowRequestModelLoad
        self.maxAttachedModels = maxAttachedModels
        self.maxAttachedModelBytes = maxAttachedModelBytes
    }
}

/// What `TurboSparkServer.info()` reports.
public struct ServerInfo: Decodable, Sendable, Equatable {
    /// Absent when linked to an older engine without transport counters.
    public let traffic: ServerTraffic?
    /// The port ACTUALLY bound, never the one requested: `ServerOptions.port
    /// == 0` asks the OS to choose one, so this is the only place that
    /// number is knowable.
    public let port: UInt16
    /// The IP ACTUALLY bound, from the same `local_addr` read the port comes
    /// from. Build a URL out of this rather than restating `127.0.0.1`: the
    /// literal is what this library binds TODAY, and a caller spelling it by
    /// hand has no way to notice the day that changes.
    public let host: String
    /// The FIRST attached model, or `""` when none is.
    ///
    /// **Show `models` instead.** This field exists for a reader written when
    /// a server could serve only one, and on a two-model server it is half
    /// the truth. It is kept rather than removed because removing it would
    /// break that reader silently, which is the failure it is here to avoid.
    public let modelId: String
    /// Every attached canonical model id, in attachment order.
    ///
    /// `GET /v1/models` also advertises a
    /// `claude-turbospark-<canonical-id>` alias for each generative backend.
    /// Aliases stay out of this field so a host can use an attach result to
    /// identify and detach exactly one session.
    public let models: [String]
    /// The ids in `models` that serve `/v1/embeddings`. They stay in
    /// `models` too, since a host detaches by those ids.
    public let embeddingModels: [String]
    public let imageModels: [String]
    public let audioModels: [String]
    public let authEnabled: Bool
    /// Seconds since the server started, from a monotonic clock.
    public let uptimeSeconds: UInt64

    /// Spelled out because a hand-written `init(from:)` suppresses the
    /// synthesized one.
    private enum CodingKeys: String, CodingKey {
        case port, host, modelId, models, embeddingModels, imageModels, audioModels, authEnabled
        case uptimeSeconds, traffic
    }

    /// Decoded tolerantly for the two fields added after this struct
    /// shipped, so a binding built against a newer engine and run against an
    /// older archive still decodes rather than throwing and losing the whole
    /// struct (`swift/CLAUDE.md` Gotcha 13's rule, applied at the ABI rather
    /// than at the on-disk store).
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        traffic = try c.decodeIfPresent(ServerTraffic.self, forKey: .traffic)
        port = try c.decode(UInt16.self, forKey: .port)
        host = try c.decode(String.self, forKey: .host)
        modelId = try c.decode(String.self, forKey: .modelId)
        models = try c.decodeIfPresent([String].self, forKey: .models)
            ?? (modelId.isEmpty ? [] : [modelId])
        embeddingModels = try c.decodeIfPresent([String].self, forKey: .embeddingModels) ?? []
        imageModels = try c.decodeIfPresent([String].self, forKey: .imageModels) ?? []
        audioModels = try c.decodeIfPresent([String].self, forKey: .audioModels) ?? []
        authEnabled = try c.decode(Bool.self, forKey: .authEnabled)
        uptimeSeconds = try c.decodeIfPresent(UInt64.self, forKey: .uptimeSeconds) ?? 0
    }

    /// `http://host:port`, the address a client should actually call.
    ///
    /// Bracket IPv6 loopback literals.
    public var baseURL: URL? {
        let clientHost = host == "0.0.0.0" ? "127.0.0.1" : (host == "::" ? "::1" : host)
        let literal = clientHost.contains(":") ? "[\(clientHost)]" : clientHost
        return URL(string: "http://\(literal):\(port)")
    }
}

/// Something a running server did, drained through `TurboSparkServer.poll`.
///
/// **`requested` AND `served` DIFFER WHENEVER THE SINGLE-MODEL FALLBACK
/// FIRED**, which is the common case rather than an edge one: a client
/// sending its own default model name (Claude Code sends
/// `claude-sonnet-4-6`) is served by whatever single model is attached. A
/// console that showed one of them would hide the fact somebody debugging
/// routing is looking for.
public enum ServerEvent: Decodable, Sendable, Equatable {
    case requestStarted(id: UInt64, atMs: UInt64, method: String, path: String)
    case requestRouted(id: UInt64, requested: String?, served: String, stream: Bool)
    case generated(
        id: UInt64, model: String, promptTokens: UInt32, newTokens: UInt32,
        prefillSeconds: Double, decodeSeconds: Double, stopReason: String,
        reusedPrefixTokens: UInt32 = 0, sessionSlotEvicted: Bool = false)
    case requestFinished(id: UInt64, status: UInt16, durationMs: UInt32, error: String? = nil)
    case modelAttached(atMs: UInt64, model: String)
    case modelDetached(atMs: UInt64, model: String)
    /// A `kind` this binding does not know, carried rather than thrown.
    ///
    /// A newer engine adding an event kind must not make a whole poll fail
    /// to decode and take the KNOWN events down with it -- the console would
    /// go blank rather than showing one unrecognized row.
    case unknown(kind: String)

    /// The request these events belong to, when they belong to one.
    /// `modelAttached` and `modelDetached` are properties of the server
    /// rather than of any request, and carry none.
    public var requestID: UInt64? {
        switch self {
        case let .requestStarted(id, _, _, _): return id
        case let .requestRouted(id, _, _, _): return id
        case let .generated(id, _, _, _, _, _, _, _, _): return id
        case let .requestFinished(id, _, _, _): return id
        case .modelAttached, .modelDetached, .unknown: return nil
        }
    }

    private enum CodingKeys: String, CodingKey {
        case kind, id, atMs, method, path, requested, served, stream
        case model, promptTokens, newTokens, prefillSeconds, decodeSeconds, stopReason
        case reusedPrefixTokens, sessionSlotEvicted
        case status, durationMs, error
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try c.decode(String.self, forKey: .kind)
        switch kind {
        case "requestStarted":
            self = .requestStarted(
                id: try c.decode(UInt64.self, forKey: .id),
                atMs: try c.decode(UInt64.self, forKey: .atMs),
                method: try c.decode(String.self, forKey: .method),
                path: try c.decode(String.self, forKey: .path))
        case "requestRouted":
            self = .requestRouted(
                id: try c.decode(UInt64.self, forKey: .id),
                requested: try c.decodeIfPresent(String.self, forKey: .requested),
                served: try c.decode(String.self, forKey: .served),
                stream: try c.decode(Bool.self, forKey: .stream))
        case "generated":
            self = .generated(
                id: try c.decode(UInt64.self, forKey: .id),
                model: try c.decode(String.self, forKey: .model),
                promptTokens: try c.decode(UInt32.self, forKey: .promptTokens),
                newTokens: try c.decode(UInt32.self, forKey: .newTokens),
                prefillSeconds: try c.decode(Double.self, forKey: .prefillSeconds),
                decodeSeconds: try c.decode(Double.self, forKey: .decodeSeconds),
                stopReason: try c.decode(String.self, forKey: .stopReason),
                reusedPrefixTokens: try c.decodeIfPresent(UInt32.self, forKey: .reusedPrefixTokens) ?? 0,
                sessionSlotEvicted: try c.decodeIfPresent(Bool.self, forKey: .sessionSlotEvicted) ?? false)
        case "requestFinished":
            self = .requestFinished(
                id: try c.decode(UInt64.self, forKey: .id),
                status: try c.decode(UInt16.self, forKey: .status),
                durationMs: try c.decode(UInt32.self, forKey: .durationMs),
                error: try c.decodeIfPresent(String.self, forKey: .error))
        case "modelAttached":
            self = .modelAttached(
                atMs: try c.decode(UInt64.self, forKey: .atMs),
                model: try c.decode(String.self, forKey: .model))
        case "modelDetached":
            self = .modelDetached(
                atMs: try c.decode(UInt64.self, forKey: .atMs),
                model: try c.decode(String.self, forKey: .model))
        default:
            self = .unknown(kind: kind)
        }
    }
}

/// One drain: what happened, and what was lost.
public struct ServerEventBatch: Decodable, Sendable, Equatable {
    public let events: [ServerEvent]
    /// Events the engine's ring discarded since the PREVIOUS poll, oldest
    /// first. Zero for any host polling on a timer.
    ///
    /// **SHOW IT.** A console that quietly drops rows reads as "nothing
    /// happened in that window", which is the same thing it reads as when
    /// the server genuinely was idle -- and those are the two states someone
    /// watching it is trying to tell apart.
    public let dropped: UInt64

    /// Public so a consumer can build one, which is what lets a host's own
    /// aggregation be tested against synthetic traffic rather than only
    /// against a real bound socket. The synthesized memberwise init is
    /// internal to this module and would not cross the package boundary.
    public init(events: [ServerEvent], dropped: UInt64) {
        self.events = events
        self.dropped = dropped
    }
}

/// A background in-process HTTP server, started from `TurboSparkSession
/// .startServer(options:)` or `TurboSparkServer.start(options:)`.
///
/// **THE MODEL SET IS MUTABLE WHILE IT RUNS.** A server can start with
/// nothing attached and gain models through `attach(_:)`, which is what a
/// GUI does: the socket binds before its user has chosen anything to load.
/// Attaching and detaching take effect immediately, with no rebind and no
/// interruption to a request already in flight on another model.
///
/// **DETACHING IS WHAT RELEASES A MODEL.** Every attached entry holds the
/// engine alive independently of the `TurboSparkSession` it came from, so
/// letting that session go does NOT free the weights, the KV cache or the
/// compiled pipelines -- `detach(modelId:)` or `stop()` does. A host that
/// clears a session without one of those has a multi-gigabyte mapping
/// resident with nothing in its own UI still showing the model as loaded.
///
/// **A CLASS WITH A LOCK RATHER THAN AN `actor`**, for the same reason
/// `TurboSparkSession` is: `stop()` has to be callable from any thread
/// without suspending behind whatever request the server is mid-way through
/// serving, and it has to be safe to call more than once (from a caller AND
/// from `deinit`) without double-freeing the underlying C handle -- the C
/// layer itself has no way to tell a second `ts_server_stop` on the same
/// pointer apart from the first, so this type is what keeps that invariant.
public struct ServerImageRequest: Decodable, Sendable {
    public let model: String
    public let prompt: String
    public let width: UInt32
    public let height: UInt32
    public let seed: UInt64
    /// Names, never paths. Nil from a library built before LoRAs.
    public let loras: [ImageLoRA]?
}

public enum ServerImageEvent: Decodable, Sendable {
    case start(id: UInt64, request: ServerImageRequest)
    case cancel(id: UInt64)

    private enum CodingKeys: String, CodingKey { case kind, id, request }

    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try values.decode(String.self, forKey: .kind)
        let id = try values.decode(UInt64.self, forKey: .id)
        switch kind {
        case "start": self = .start(id: id, request: try values.decode(ServerImageRequest.self, forKey: .request))
        case "cancel": self = .cancel(id: id)
        default: throw DecodingError.dataCorruptedError(
            forKey: .kind, in: values, debugDescription: "unknown image event")
        }
    }
}

public struct ServerSpeechRequest: Decodable, Sendable {
    public let model: String
    public let text: String
    public let voice: String
    public let speed: Float
    public let language: String?
    public let referenceAudio: String?
    public let referenceText: String?
    public let instruction: String?
}

public enum ServerSpeechEvent: Decodable, Sendable {
    case start(id: UInt64, request: ServerSpeechRequest)
    case cancel(id: UInt64)

    private enum CodingKeys: String, CodingKey { case kind, id, request }

    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try values.decode(String.self, forKey: .kind)
        let id = try values.decode(UInt64.self, forKey: .id)
        switch kind {
        case "start": self = .start(id: id, request: try values.decode(ServerSpeechRequest.self, forKey: .request))
        case "cancel": self = .cancel(id: id)
        default: throw DecodingError.dataCorruptedError(
            forKey: .kind, in: values, debugDescription: "unknown speech event")
        }
    }
}

public final class TurboSparkServer: @unchecked Sendable {
    private struct Handle: @unchecked Sendable { let raw: OpaquePointer }
    private let handle: Handle
    private let lock = NSLock()
    private var stopped = false

    init(raw: OpaquePointer) {
        self.handle = Handle(raw: raw)
    }

    /// Starts a server with NO model attached.
    ///
    /// The socket binds and `GET /health` answers (reporting
    /// `"state": "empty"`); every generation route returns 503 until
    /// `attach(_:)` adds one. That is the order a GUI wants -- the address
    /// exists, and can be shown and copied, before the user has decided what
    /// to load.
    public static func start(options: ServerOptions = ServerOptions()) throws -> TurboSparkServer {
        try TurboSparkRuntime.verifyABIOnce()
        let optionsJSON = try JSONEncoder().encode(options)
        let json = String(decoding: optionsJSON, as: UTF8.self)
        var out: OpaquePointer?
        let status = json.withCString { opts in
            ts_server_start(nil, opts, &out)
        }
        guard status == 0, let out else {
            throw TurboSparkError.fromLastError(status)
        }
        return TurboSparkServer(raw: out)
    }

    /// Adds an open session's model, returning the id clients address it by
    /// (the install directory's own name).
    ///
    /// Throws if a model with that id is already attached. That refusal is
    /// deliberate rather than a limitation: the id is what a request's
    /// `model` field names and what `detach(modelId:)` keys on, so a
    /// silently renamed second copy would be reachable under a name the
    /// caller never learned.
    ///
    /// From here the server holds the engine alive on its own; see the
    /// type's own note on what that obliges a host to do.
    @discardableResult
    public func attach(_ session: TurboSparkSession) throws -> String {
        lock.lock()
        defer { lock.unlock() }
        try checkRunning()
        return try session.withRawHandle { sessionHandle in
            try takeString { ts_server_attach_session(handle.raw, sessionHandle, $0) }
        }
    }

    /// Adds an embedding model to this running server, enabling `/v1/embeddings`,
    /// `/api/embeddings`, and `/api/embed`.
    ///
    /// The model path can be a directory containing `config.json`, `model.safetensors`,
    /// and `tokenizer.json`, or a catalog alias.
    @discardableResult
    public func attachEmbeddingModel(_ modelPath: String) throws -> String {
        lock.lock()
        defer { lock.unlock() }
        try checkRunning()
        return try modelPath.withCString { path in
            try takeString { ts_server_attach_embedding_model(handle.raw, path, $0) }
        }
    }

    public func attachImageModel(id: String) throws {
        lock.lock()
        defer { lock.unlock() }
        try checkRunning()
        try id.withCString { try check(ts_server_attach_image_model(handle.raw, $0)) }
    }

    public func detachImageModel() throws {
        lock.lock()
        defer { lock.unlock() }
        try checkRunning()
        try check(ts_server_detach_image_model(handle.raw))
    }

    public func pollImageEvents(max: UInt32 = 32) -> [ServerImageEvent] {
        lock.lock()
        defer { lock.unlock() }
        guard !stopped,
              let json = try? takeString({ ts_server_poll_image_events_json(handle.raw, max, $0) }),
              let rows = try? decode([LossyImageEvent].self, from: json)
        else { return [] }
        // An undecodable row (a kind this binding predates) is skipped alone;
        // decoding the array strictly would drop a cancel in the same batch.
        return rows.compactMap(\.event)
    }

    /// Internal rather than private so the skip behavior is testable without
    /// a bound socket.
    struct LossyImageEvent: Decodable {
        let event: ServerImageEvent?
        init(from decoder: Decoder) throws {
            event = try? ServerImageEvent(from: decoder)
        }
    }

    public func completeImageRequest(id: UInt64, png: Data?, error: String? = nil) throws {
        lock.lock()
        defer { lock.unlock() }
        try checkRunning()
        if let error {
            try error.withCString {
                try check(ts_server_complete_image_request(handle.raw, id, nil, 0, $0))
            }
        } else if let png {
            try png.withUnsafeBytes { bytes in
                try check(ts_server_complete_image_request(
                    handle.raw, id, bytes.bindMemory(to: UInt8.self).baseAddress, png.count, nil))
            }
        } else {
            throw TurboSparkError(code: .invalidArgument, message: "image result is empty")
        }
    }

    public func attachAudioSpeechModel(id: String) throws {
        lock.lock()
        defer { lock.unlock() }
        try checkRunning()
        try id.withCString { try check(ts_server_attach_audio_speech_model(handle.raw, $0)) }
    }

    public func detachAudioSpeechModel() throws {
        lock.lock()
        defer { lock.unlock() }
        try checkRunning()
        try check(ts_server_detach_audio_speech_model(handle.raw))
    }

    public func pollAudioSpeechEvents(max: UInt32 = 32) -> [ServerSpeechEvent] {
        lock.lock()
        defer { lock.unlock() }
        guard !stopped,
              let json = try? takeString({ ts_server_poll_audio_speech_events_json(handle.raw, max, $0) }),
              let rows = try? decode([LossySpeechEvent].self, from: json)
        else { return [] }
        return rows.compactMap(\.event)
    }

    struct LossySpeechEvent: Decodable {
        let event: ServerSpeechEvent?
        init(from decoder: Decoder) throws {
            event = try? ServerSpeechEvent(from: decoder)
        }
    }

    public func completeAudioSpeechRequest(
        id: UInt64, samples: [Float]?, sampleRate: UInt32 = 24_000, error: String? = nil
    ) throws {
        lock.lock()
        defer { lock.unlock() }
        try checkRunning()
        if let error {
            try error.withCString {
                try check(ts_server_complete_audio_speech_request(handle.raw, id, nil, 0, sampleRate, $0))
            }
        } else if let samples {
            try samples.withUnsafeBufferPointer { buf in
                try check(ts_server_complete_audio_speech_request(
                    handle.raw, id, buf.baseAddress, samples.count, sampleRate, nil))
            }
        } else {
            throw TurboSparkError(code: .invalidArgument, message: "audio speech result is empty")
        }
    }

    /// Adds an audio model (STT, TTS, or music) to this running server.
    ///
    /// The model path can be a directory or catalog alias.
    /// `task` is "stt", "tts", "music", or empty for automatic detection.
    @discardableResult
    public func attachAudioModel(_ modelPath: String, task: String = "") throws -> String {
        lock.lock()
        defer { lock.unlock() }
        try checkRunning()
        return try modelPath.withCString { path in
            try task.withCString { t in
                try takeString { ts_server_attach_audio_model(handle.raw, path, t, $0) }
            }
        }
    }

    /// Detaches an audio model from this running server by id.
    public func detachAudioModel(id: String) throws {
        lock.lock()
        defer { lock.unlock() }
        try checkRunning()
        try id.withCString { path in
            try check(ts_server_detach_audio_model(handle.raw, path))
        }
    }

    /// Removes a model by id, releasing this server's reference to its
    /// engine. Throws if nothing was attached under that id.
    ///
    /// **THIS IS WHAT ACTUALLY FREES THE MODEL.** Releasing the
    /// `TurboSparkSession` does not: the server holds its own reference.
    public func detach(modelId: String) throws {
        lock.lock()
        defer { lock.unlock() }
        try checkRunning()
        try modelId.withCString { id in
            try check(ts_server_detach_model(handle.raw, id))
        }
    }

    /// Changes the idle-unload window on a running server. `nil` or 0 turns
    /// it off for host-attached models (request-loaded ones are still released
    /// after 30 idle minutes). The next sweep (every 30 s) applies it to every attached model,
    /// including ones attached later, and a detach it performs arrives as a
    /// `.modelDetached` event like an explicit one.
    public func setIdleUnload(after seconds: TimeInterval?) throws {
        lock.lock()
        defer { lock.unlock() }
        try checkRunning()
        let whole = seconds.map { UInt64(max(0, $0.rounded(.up))) } ?? 0
        try check(ts_server_set_idle_unload(handle.raw, whole))
    }

    /// Takes up to `max` buffered events. Each is returned exactly once, so
    /// a caller polling on a timer appends what it gets.
    ///
    /// `max: 0` means no bound, which is what a final drain before shutdown
    /// wants. Anything over the bound stays queued rather than being
    /// discarded, so a burst arrives late and never silently short.
    ///
    /// Returns an empty batch rather than throwing once the server has been
    /// stopped: a poll timer and a Stop button race by nature, and a host
    /// should not have to catch an error for the ordinary case of one
    /// arriving a tick late.
    public func poll(max: UInt32 = 256) -> ServerEventBatch {
        lock.lock()
        defer { lock.unlock() }
        guard !stopped else { return ServerEventBatch(events: [], dropped: 0) }
        guard
            let json = try? takeString({ ts_server_poll_events_json(handle.raw, max, $0) }),
            let batch = try? decode(ServerEventBatch.self, from: json)
        else {
            return ServerEventBatch(events: [], dropped: 0)
        }
        return batch
    }

    /// Callers hold `lock` already.
    private func checkRunning() throws {
        guard !stopped else {
            throw TurboSparkError(
                code: .invalidArgument,
                message: "this server has already been stopped"
            )
        }
    }

    deinit {
        stopLocked()
    }

    /// Signals the server to stop and blocks until its background thread has
    /// actually exited. Idempotent and safe from any thread; a second call
    /// (or a call after `deinit` would have run anyway) is a no-op.
    public func stop() {
        stopLocked()
    }

    private func stopLocked() {
        lock.lock()
        defer { lock.unlock() }
        guard !stopped else { return }
        stopped = true
        ts_server_stop(handle.raw)
    }

    /// The bound address, attached model ids (text, image and audio), whether a key
    /// is required, uptime and transport counters (`ServerInfo`), read fresh on every call.
    ///
    /// **The lock is held ACROSS the C call, not just across the `stopped`
    /// check.** `ts_server_stop` frees the handle, so releasing the lock
    /// between reading the flag and using the pointer leaves a window in
    /// which another thread's `stop()` (or a `deinit` on any thread) frees
    /// what this call is about to dereference. That window is exactly what
    /// this type exists to close, and checking-then-unlocking reads as
    /// careful while reintroducing it. The call is a JSON snapshot of three
    /// fields, so holding the lock costs a caller nothing.
    public func info() throws -> ServerInfo {
        lock.lock()
        defer { lock.unlock() }
        try checkRunning()
        return try decode(
            ServerInfo.self,
            from: try takeString { ts_server_info_json(handle.raw, $0) }
        )
    }
}

/// HTTP body bytes, excluding headers/TCP overhead, and optional raw previews.
public struct ServerTraffic: Decodable, Sendable, Equatable {
    public let receivedBytes: UInt64
    public let sentBytes: UInt64
    public let captureText: Bool
    public let previews: [String]
}
