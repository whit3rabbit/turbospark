import CTurboSpark
import Foundation

public enum AudioTask: String, Codable, Sendable, CaseIterable {
    case speechToText = "speech_to_text", textToSpeech = "text_to_speech", music
    case enhancement, separation, alignment, diarization, speechDetection = "speech_detection"
    case codec, languageIdentification = "language_identification"
}
extension AudioTask {
    /// Whether the native runtime can open a session for this task.
    ///
    /// `ts_audio_session_open` deserializes the runtime's own task enum
    /// (`crates/runtime/src/native_audio.rs`), which has exactly these six
    /// variants. Diarization returns speaker turns as transcript segments
    /// with empty text and speakers `S1`, `S2`, ... Enhancement takes mono
    /// PCM at the request's `inputSampleRate` and returns the cleaned voice
    /// as 48 kHz mono PCM of the input's resampled length. Separation takes
    /// `inputChannels` (1 or 2, interleaved) at `inputSampleRate` and returns
    /// the vocals as interleaved 44.1 kHz stereo; the instrumental is the
    /// input at that rate minus the vocals. The other cases exist in Swift for catalog and capability
    /// rows that describe model families the engine has code for but no
    /// session entry point yet; opening one is refused by name. A host should
    /// not offer a control for a task that is not runnable.
    public var isRunnable: Bool {
        switch self {
        case .speechToText, .textToSpeech, .music, .diarization, .enhancement, .separation: return true
        case .alignment, .speechDetection,
            .codec, .languageIdentification:
            return false
        }
    }

    /// The tasks `isRunnable` allows, in declaration order.
    public static var runnable: [AudioTask] { allCases.filter(\.isRunnable) }
}
public struct AudioProfileIdentity: Codable, Sendable, Hashable {
    public let task: AudioTask
    public let alias: String
    public let repository: String
    public let revision: String
    public let assetFingerprint: String
    public init(task: AudioTask, alias: String, repository: String, revision: String, assetFingerprint: String) {
        self.task = task; self.alias = alias; self.repository = repository
        self.revision = revision; self.assetFingerprint = assetFingerprint
    }
}
public struct AudioCapabilities: Codable, Sendable, Equatable {
    public let languages: [String]
    public let voices: [String]
    public let maxInputSeconds: Int?
    public let supportsLyrics: Bool
    public let operations: [String]
    public let timing: String?
    public let backend: String
    public let cancellation: String
    public let canRun: Bool
    public let unavailableReason: String?
    /// Measured Core ML placement at the pinned revision: `ane`, `gpu`,
    /// `cpu`, or `mixed`. Nil off Core ML and in older payloads.
    public let compute: String?
    /// False when only this app can run the profile, so the HTTP server
    /// refuses it. Nil in older payloads, which predate app-only profiles.
    public let httpApi: Bool?
    public let maxContextTokens: Int?
    public let maxAudioFrames: Int?
    public let frameRateHz: Int?
    public init(languages: [String] = [], voices: [String] = [], maxInputSeconds: Int? = nil,
                supportsLyrics: Bool = false, operations: [String], timing: String? = nil,
                backend: String, cancellation: String, canRun: Bool, unavailableReason: String? = nil,
                compute: String? = nil, httpApi: Bool? = nil,
                maxContextTokens: Int? = nil, maxAudioFrames: Int? = nil, frameRateHz: Int? = nil) {
        self.languages = languages; self.voices = voices; self.maxInputSeconds = maxInputSeconds
        self.supportsLyrics = supportsLyrics; self.operations = operations; self.timing = timing
        self.backend = backend; self.cancellation = cancellation; self.canRun = canRun
        self.unavailableReason = unavailableReason; self.compute = compute; self.httpApi = httpApi
        self.maxContextTokens = maxContextTokens; self.maxAudioFrames = maxAudioFrames; self.frameRateHz = frameRateHz
    }
    /// The engine clones a voice from reference audio carried as the job's PCM.
    public var supportsVoiceClone: Bool { operations.contains("voice_clone") }
}
/// Terms a profile requires the user to accept before it downloads. Show
/// `summary` (or a localized text for a known `id`) and pass accepted ids to
/// `AudioCatalog.install(_:acknowledged:progress:)`.
public struct AudioAcknowledgment: Codable, Sendable, Equatable, Hashable {
    public let id: String
    public let summary: String
    public init(id: String, summary: String) { self.id = id; self.summary = summary }
}
public struct AudioPCMFormat: Codable, Sendable, Equatable {
    public let sampleRate: UInt32
    public let channels: UInt32
    public let interleaved: Bool
    public init(sampleRate: UInt32, channels: UInt32, interleaved: Bool = true) {
        self.sampleRate = sampleRate; self.channels = channels; self.interleaved = interleaved
    }
}
/// An install that converts part of its download on this Mac.
public struct AudioDerivedInstall: Codable, Sendable, Equatable {
    /// Free space the install needs while it runs.
    public let workingBytes: UInt64
    /// What the finished install occupies.
    public let installBytes: UInt64
    public init(workingBytes: UInt64, installBytes: UInt64) {
        self.workingBytes = workingBytes; self.installBytes = installBytes
    }
}
public struct AudioProfile: Codable, Sendable, Identifiable, Equatable {
    public var id: AudioProfileIdentity { identity }
    public let identity: AudioProfileIdentity
    public let family: String
    public let displayName: String
    public let capabilities: AudioCapabilities
    public let pcmFormat: AudioPCMFormat
    public let downloadBytes: UInt64
    public let residentMemoryBytes: UInt64
    public let residentMemoryEvidence: String
    public let readiness: String
    public let evidence: [String]
    /// Absent from older payloads; `requiredAcknowledgments` reads it.
    public let acknowledgments: [AudioAcknowledgment]?
    public var requiredAcknowledgments: [AudioAcknowledgment] { acknowledgments ?? [] }
    /// Folder under the install root that holds the assets, for loaders that
    /// read a fixed layout. Nil when the assets sit at the install root.
    public let installSubdir: String?
    /// Nil for an install that keeps its files as they were downloaded.
    public let derived: AudioDerivedInstall?
    /// Free space to ask for before installing.
    public var installSpaceBytes: UInt64 { max(downloadBytes, derived?.workingBytes ?? 0) }
    /// Local-only descriptions need no invented repository revision or install plan.
    /// Use empty identity source fields and do not pass them to catalog mutation APIs.
    public init(identity: AudioProfileIdentity, family: String, displayName: String,
                capabilities: AudioCapabilities, pcmFormat: AudioPCMFormat,
                downloadBytes: UInt64 = 0, residentMemoryBytes: UInt64 = 0,
                residentMemoryEvidence: String = "unknown", readiness: String, evidence: [String] = [],
                acknowledgments: [AudioAcknowledgment] = [], installSubdir: String? = nil,
                derived: AudioDerivedInstall? = nil) {
        self.identity = identity; self.family = family; self.displayName = displayName
        self.capabilities = capabilities; self.pcmFormat = pcmFormat; self.downloadBytes = downloadBytes
        self.residentMemoryBytes = residentMemoryBytes; self.residentMemoryEvidence = residentMemoryEvidence
        self.readiness = readiness; self.evidence = evidence; self.acknowledgments = acknowledgments
        self.installSubdir = installSubdir; self.derived = derived
    }
}
public struct AudioInstalledRecord: Codable, Sendable, Equatable, Identifiable {
    public var id: String { alias }
    public let alias: String
    public let path: String
    public let family: String
    public let status: String
    public let installBytes: UInt64
    /// The holding library's id. Absent for a This Mac row an older engine
    /// wrote, and for a row the registry keeps without one.
    public let library: String?
    /// The library's name, raw and untrusted. Only an install result carries
    /// it; a report row names its library through `AudioNotConnectedInstall`.
    public let libraryName: String?
    /// `<library>:audio/<alias>`. Only an install result carries it.
    public let installId: String?
}
public struct AudioLegacyInstall: Codable, Sendable, Equatable {
    public let record: AudioInstalledRecord
    public let identity: AudioProfileIdentity
}
public struct AudioIncompatibleInstall: Codable, Sendable, Equatable {
    public let record: AudioInstalledRecord
    public let identity: AudioProfileIdentity?
    /// An engine message that can echo a library name and a mount path from a
    /// drive: show it through `UntrustedText.display`.
    public let error: String
}
/// An audio install whose library's drive is not connected. It is a state to
/// show ("Not connected", naming the drive), never an error, and it is not in
/// `incompatible`.
public struct AudioNotConnectedInstall: Codable, Sendable, Equatable {
    /// The registry row as recorded. Its `path` is where the install was last
    /// found, under the drive's mount point at that time.
    public let record: AudioInstalledRecord
    public let identity: AudioProfileIdentity?
    /// The library to connect. Raw and untrusted; the engine's resolve
    /// sentence can lose its call to action when this is very long, so build
    /// your own statement from this name rather than showing that sentence.
    public let libraryName: String
}
public struct AudioInstalledReport: Codable, Sendable, Equatable {
    public let installed: [AudioInstalledRecord]
    public let needsAdoption: [AudioLegacyInstall]
    public let incompatible: [AudioIncompatibleInstall]
    public let otherAudio: [AudioInstalledRecord]
    /// Installs in a library that is not connected. Empty from an engine
    /// that predates model libraries.
    public let notConnected: [AudioNotConnectedInstall]

    private enum CodingKeys: String, CodingKey {
        case installed, needsAdoption, incompatible, otherAudio, notConnected
    }

    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        installed = try values.decode([AudioInstalledRecord].self, forKey: .installed)
        needsAdoption = try values.decode([AudioLegacyInstall].self, forKey: .needsAdoption)
        incompatible = try values.decode([AudioIncompatibleInstall].self, forKey: .incompatible)
        otherAudio = try values.decode([AudioInstalledRecord].self, forKey: .otherAudio)
        notConnected = try values.decodeIfPresent(
            [AudioNotConnectedInstall].self, forKey: .notConnected) ?? []
    }
}
public struct AudioFamilyCapability: Codable, Sendable, Identifiable, Equatable {
    public var id: String { family }
    public let family: String
    public let task: AudioTask
    public let operations: [String]
    public let backend: String
    public let canRun: Bool
    public let component: Bool
    public let unavailableReason: String?
    public let source: String
    public let evidence: String
}
public enum AudioCatalog {
    public static func capabilities() throws -> [AudioFamilyCapability] {
        try audioDecode([AudioFamilyCapability].self, try takeString { ts_audio_capabilities_json($0) })
    }
    public static func profiles() throws -> [AudioProfile] {
        try audioDecode([AudioProfile].self, try takeString { ts_audio_catalog_json($0) })
    }
    public static func installed() throws -> AudioInstalledReport {
        try audioDecode(AudioInstalledReport.self, try takeString { ts_audio_installed_json($0) })
    }
    public static func resolve(_ identity: AudioProfileIdentity) throws -> String {
        let json = try audioEncode(identity)
        return try takeString { out in json.withCString { ts_audio_resolve($0, out) } }
    }
    /// Full cancellable byte verification for a Swift-owned MLX provider.
    public static func verify(_ identity: AudioProfileIdentity, token: AudioOpenToken,
                              progress: @escaping @Sendable (AudioProgress) -> Void = { _ in }) throws -> String {
        let json = try audioEncode(identity)
        let box = AudioCallbackBox(progress: progress)
        let context = Unmanaged.passUnretained(box).toOpaque()
        defer { withExtendedLifetime(box) {} }
        return try token.withRaw { handle in
            try takeString { out in json.withCString { ts_audio_verify($0, handle, audioProgressTrampoline, context, out) } }
        }
    }
    public static func delete(_ identity: AudioProfileIdentity) throws {
        let json = try audioEncode(identity)
        let status = json.withCString { ts_audio_delete($0) }
        if status != 0 { throw TurboSparkError.fromLastError(status) }
    }
    /// Removes an install that has no receipt (one `installed()` lists under
    /// `needsAdoption`), including a damaged one. A receipt-backed install is
    /// refused: use `delete`. Close any resident session on it first.
    public static func deleteLegacy(_ identity: AudioProfileIdentity) throws {
        let json = try audioEncode(identity)
        let status = json.withCString { ts_audio_delete_legacy($0) }
        if status != 0 { throw TurboSparkError.fromLastError(status) }
    }
    public static func adopt(_ identity: AudioProfileIdentity) throws -> AudioInstalledRecord {
        let json = try audioEncode(identity)
        return try audioDecode(AudioInstalledRecord.self, takeString { out in json.withCString { ts_audio_adopt($0, out) } })
    }
    /// Blocking transfer; call off the main actor. Existing Catalog install controls apply.
    /// `acknowledged` lists the ids of the profile's `requiredAcknowledgments`
    /// the user accepted; a missing one is refused before any download.
    /// `library` is the `ModelLibrary.id` to install into (nil or `internal`
    /// is This Mac). A destination the engine refuses fails before the first
    /// request with a `TurboSparkError` whose `libraryFault` is `notConnected`,
    /// `libraryReadOnly`, `unknownLibrary` or `aliasElsewhere`, or `busy` while
    /// a move runs. The result carries `library`, `libraryName` and `installId`.
    public static func install(_ identity: AudioProfileIdentity, acknowledged: [String] = [],
                               library: String? = nil,
                               progress: @escaping @Sendable (AudioDownloadProgress) -> Void = { _ in }) throws -> AudioInstalledRecord {
        let json = try audioEncode(identity)
        let options = try audioEncode(AudioInstallOptions(acknowledged: acknowledged, library: library))
        let box = AudioDownloadBox(progress)
        let context = Unmanaged.passUnretained(box).toOpaque()
        return try audioDecode(AudioInstalledRecord.self, takeString { out in json.withCString { identity in options.withCString { options in
            ts_audio_install_with_options(identity, options, { userdata, _, path, length, completed, total in
                guard let userdata else { return }
                let box = Unmanaged<AudioDownloadBox>.fromOpaque(userdata).takeUnretainedValue()
                let name = path.map { String(decoding: UnsafeBufferPointer(start: UnsafeRawPointer($0).assumingMemoryBound(to: UInt8.self), count: length), as: UTF8.self) }
                box.callback(AudioDownloadProgress(path: name, completedBytes: completed, totalBytes: total))
            }, context, out)
        } } })
    }
}
/// Internal rather than private so a test can pin the wire keys. `library` is
/// omitted when nil, so a call with no destination sends the bytes it sent
/// before libraries.
struct AudioInstallOptions: Encodable {
    let acknowledged: [String]
    let library: String?
}
public struct AudioDownloadProgress: Sendable {
    public let path: String?
    public let completedBytes: UInt64
    public let totalBytes: UInt64
}
private final class AudioDownloadBox {
    let callback: @Sendable (AudioDownloadProgress) -> Void
    init(_ callback: @escaping @Sendable (AudioDownloadProgress) -> Void) { self.callback = callback }
}
public struct VoiceCloneRequest: Codable, Sendable, Equatable {
    public var text: String
    public var referenceAudio: [Float]?
    public var referenceText: String?
    public var instruction: String?
    public var language: String?
    public var voice: String?
    public var speed: Float
    public var temperature: Float
    public var maxTokens: Int
    public var seed: UInt64
    public var embeddingOnly: Bool

    public init(
        text: String = "",
        referenceAudio: [Float]? = nil,
        referenceText: String? = nil,
        instruction: String? = nil,
        language: String? = nil,
        voice: String? = nil,
        speed: Float = 1.0,
        temperature: Float = 0.7,
        maxTokens: Int = 2048,
        seed: UInt64 = 0,
        embeddingOnly: Bool = false
    ) {
        self.text = text
        self.referenceAudio = referenceAudio
        self.referenceText = referenceText
        self.instruction = instruction
        self.language = language
        self.voice = voice
        self.speed = speed
        self.temperature = temperature
        self.maxTokens = maxTokens
        self.seed = seed
        self.embeddingOnly = embeddingOnly
    }
}

public struct AudioRequest: Codable, Sendable, Equatable {
    public var task: AudioTask
    public var language: String?
    public var text = ""
    public var voice = "af_heart"
    public var speed: Float = 1
    public var caption = ""
    public var lyrics = ""
    public var durationSeconds: Double? = 10
    public var maxFrames: Int?
    public var contextSize: Int?
    /// For Music 3, nil lets checkpoint metadata choose its recommended steps.
    public var steps: Int?
    public var seed: UInt64? = 0
    public var instruction: String?
    public var referenceText: String?
    /// Voice cloning: intelligibility guidance weight (MegaTTS3 `p_w`).
    public var pW: Float?
    /// Voice cloning: similarity guidance weight (MegaTTS3 `t_w`).
    public var tW: Float?
    /// Rate of the reference voice passed as the job's PCM when cloning.
    public var referenceSampleRate: UInt32?
    /// Enhancement and separation: rate of the job's PCM; the engine
    /// resamples it.
    public var inputSampleRate: UInt32?
    /// Separation: channels of the job's interleaved PCM, 1 or 2.
    public var inputChannels: UInt8?
    /// The user confirmed the right to use the reference voice. Required to clone.
    public var consent = false
    /// Fluid Speech Pro on the CPU only: "verbatim" (nil) or "clean", which
    /// drops fillers and repeated words. Other models refuse it.
    public var transcriptStyle: String?
    /// ACE-Step 1.5 only, like the four below: tempo, 30 through 300. Nil
    /// leaves each at the model's turbo recipe; other models refuse them.
    public var bpm: Int?
    /// Key and mode such as "C major", at most 32 bytes.
    public var keyScale: String?
    /// "2", "3", "4" or "6".
    public var timeSignature: String?
    /// Schedule shift (nil: 3): 1, 2 or 3 for turbo, 1 through 5 for the
    /// SFT and base DiTs (a session opened with `ditPath`).
    public var shift: Double?
    /// The DCW sampler correction (nil: on for turbo, off for SFT and base).
    public var dcw: Bool?
    /// ACE-Step SFT and base only, like the two below: classifier-free
    /// guidance, 1 through 15 (nil: 7; 1 is off). A guided step runs the DiT
    /// twice. A turbo session refuses all three.
    public var guidanceScale: Double?
    /// Guidance applies at schedule timesteps from this one through
    /// `guidanceIntervalEnd`, each 0 through 1 (nil: 0 and 1; 1 is the noisy
    /// end).
    public var guidanceIntervalStart: Double?
    public var guidanceIntervalEnd: Double?
    /// ACE-Step restyle, whose source song is the job's PCM at
    /// `inputSampleRate` and `inputChannels`: the share of steps that follow
    /// the source's structure, 0 through 1 (nil: 0.5).
    public var coverStrength: Double?
    /// ACE-Step restyle: how much the song starts from the source instead of
    /// noise, 0 through 1 (nil: 0).
    public var coverNoiseStrength: Double?
    /// ACE-Step 1.5 variation, set together with `variationStrength`: a
    /// second noise seed mixed into `seed`'s noise (upstream retake).
    public var variationSeed: UInt64?
    /// How far a variation moves from `seed`'s take, 0 through 1 (0 repeats
    /// it). Other models refuse both.
    public var variationStrength: Double?
    /// ACE-Step repaint, set together with `repaintEndSeconds`: regenerate the
    /// job's PCM (the source song, as for a restyle) from this second and keep
    /// the rest. The cover strengths are refused with it.
    public var repaintStartSeconds: Double?
    /// Where the repainted region ends; past the source's end extends the song,
    /// up to 600 s.
    public var repaintEndSeconds: Double?
    /// How much of the source the region's edges keep, 0 (most) through 1
    /// (nil: 0.5). Other models refuse all three.
    public var repaintStrength: Double?
    /// ACE-Step text2music on a session opened with `plannerPath`: write
    /// audio codes with the 5 Hz LM first (from the caption, lyrics,
    /// duration, bpm, key and meter), then render the song from them. The
    /// planner takes a key such as "F# minor" or "Bb major". Refused with a
    /// source and by other models. (`Lm`, not `LM`, so the snake-case wire
    /// key `plan_with_lm` decodes back.)
    public var planWithLm: Bool?
    /// ACE-Step on a session opened with `loraPath`: the LoRA's strength,
    /// 0 (the DiT alone) through 1 (nil: 1). Refused by a session without
    /// a LoRA and by other models.
    public var loraStrength: Double?

    public init(task: AudioTask, language: String? = nil) {
        self.task = task
        self.language = language
    }

    public init(voiceClone: VoiceCloneRequest) {
        self.task = .textToSpeech
        self.text = voiceClone.text
        self.language = voiceClone.language
        self.voice = voiceClone.voice ?? "clone"
        self.speed = voiceClone.speed
        self.instruction = voiceClone.instruction
        self.referenceText = voiceClone.referenceText
        self.seed = voiceClone.seed
    }
}
public struct AudioWord: Codable, Sendable, Equatable {
    public var text: String
    public let startSeconds: Double
    public let endSeconds: Double
    public init(text: String, startSeconds: Double, endSeconds: Double) { self.text = text; self.startSeconds = startSeconds; self.endSeconds = endSeconds }
}
public struct AudioSegment: Codable, Sendable, Equatable {
    public let startSeconds: Double?
    public let endSeconds: Double?
    public var text: String
    /// "window" and "clip" are extents, not measured word alignment.
    public let timing: String
    public var speaker: String?
    public let words: [AudioWord]?
    public init(startSeconds: Double?, endSeconds: Double?, text: String, timing: String, speaker: String? = nil, words: [AudioWord]? = nil) {
        self.startSeconds = startSeconds; self.endSeconds = endSeconds; self.text = text; self.timing = timing; self.speaker = speaker; self.words = words
    }
}
public struct AudioTranscript: Codable, Sendable, Equatable {
    public var text: String
    public let language: String?
    public var segments: [AudioSegment]
    public let tags: [String]?
    public let tokenLogprobs: [Float]?
    public init(text: String, language: String? = nil, segments: [AudioSegment], tags: [String]? = nil, tokenLogprobs: [Float]? = nil) {
        self.text = text; self.language = language; self.segments = segments; self.tags = tags; self.tokenLogprobs = tokenLogprobs
    }
}
public struct AudioPCM: Codable, Sendable, Equatable {
    public let format: AudioPCMFormat
    public let samples: [Float]
    public init(format: AudioPCMFormat, samples: [Float]) { self.format = format; self.samples = samples }
    public var durationSeconds: Double { Double(samples.count) / Double(max(1, format.channels)) / Double(max(1, format.sampleRate)) }
}
public struct AudioResult: Codable, Sendable, Equatable {
    public let transcript: AudioTranscript?
    public let pcm: AudioPCM?
    public let seed: UInt64?
    /// Drama 3: the take likely stopped speaking before its text ended (a
    /// chunk hit its frame cap, or a silence no completed take has). The
    /// words were never generated, so another seed is the remedy. False for
    /// every other model.
    public let stoppedEarly: Bool
    /// ACE-Step 1.5: the caption or lyrics were cut to the model's token
    /// limit, so the song does not reflect all of the text. False otherwise.
    public let captionTruncated: Bool
    public let lyricsTruncated: Bool
    public init(transcript: AudioTranscript? = nil, pcm: AudioPCM? = nil, seed: UInt64? = nil, stoppedEarly: Bool = false,
                captionTruncated: Bool = false, lyricsTruncated: Bool = false) {
        self.transcript = transcript; self.pcm = pcm; self.seed = seed; self.stoppedEarly = stoppedEarly
        self.captionTruncated = captionTruncated; self.lyricsTruncated = lyricsTruncated
    }
    private enum CodingKeys: String, CodingKey { case transcript, pcm, seed, stoppedEarly, captionTruncated, lyricsTruncated }
    /// A result encoded before a flag existed decodes it as false.
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        transcript = try c.decodeIfPresent(AudioTranscript.self, forKey: .transcript)
        pcm = try c.decodeIfPresent(AudioPCM.self, forKey: .pcm)
        seed = try c.decodeIfPresent(UInt64.self, forKey: .seed)
        stoppedEarly = try c.decodeIfPresent(Bool.self, forKey: .stoppedEarly) ?? false
        captionTruncated = try c.decodeIfPresent(Bool.self, forKey: .captionTruncated) ?? false
        lyricsTruncated = try c.decodeIfPresent(Bool.self, forKey: .lyricsTruncated) ?? false
    }
}
public struct AudioProgress: Codable, Sendable, Equatable {
    public let stage: String
    public let completed: Int
    public let total: Int?
    public init(stage: String, completed: Int, total: Int? = nil) {
        self.stage = stage; self.completed = completed; self.total = total
    }
}
func audioEncode<T: Encodable>(_ value: T) throws -> String {
    let encoder = JSONEncoder(); encoder.keyEncodingStrategy = .convertToSnakeCase
    return String(decoding: try encoder.encode(value), as: UTF8.self)
}
func audioDecode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
    let decoder = JSONDecoder(); decoder.keyDecodingStrategy = .convertFromSnakeCase
    return try decoder.decode(type, from: Data(json.utf8))
}
private struct AudioWireResult: Decodable {
    let transcript: AudioTranscript?
    let pcmFormat: AudioPCMFormat?
    let sampleCount: Int
    let seed: UInt64?
    /// The flags are absent from a library older than each field.
    let stoppedEarly: Bool?
    let captionTruncated: Bool?
    let lyricsTruncated: Bool?
}
final class AudioCallbackBox {
    var samples: [Float] = []
    let progress: @Sendable (AudioProgress) -> Void
    let onPCM: (@Sendable ([Float]) -> Void)?
    init(progress: @escaping @Sendable (AudioProgress) -> Void, onPCM: (@Sendable ([Float]) -> Void)? = nil) {
        self.progress = progress; self.onPCM = onPCM
    }
    /// One native kind-2 chunk (at most 32,000 samples): retained for the final
    /// result and handed to the live handler in arrival order.
    func receive(_ chunk: UnsafeBufferPointer<Float>) {
        samples.append(contentsOf: chunk)
        onPCM?(Array(chunk))
    }
}
#if DEBUG
/// Test seam for the chunk path, which otherwise needs a real audio model.
func audioDeliverChunksForTesting(
    _ chunks: [[Float]], onPCM: (@Sendable ([Float]) -> Void)?
) -> [Float] {
    let box = AudioCallbackBox(progress: { _ in }, onPCM: onPCM)
    for chunk in chunks { chunk.withUnsafeBufferPointer { box.receive($0) } }
    return box.samples
}
#endif
public struct AudioJobStatus: Codable, Sendable, Equatable {
    public let state: String
    public let cancellationRequested: Bool
}
/// One job owns its native cancellation handle until its execution has drained.
public final class AudioJob: @unchecked Sendable {
    private let lock = NSLock()
    private var handle: OpaquePointer?
    init(_ handle: OpaquePointer) { self.handle = handle }
    public func cancel() { lock.lock(); defer { lock.unlock() }; if let handle { _ = ts_audio_job_cancel(handle) } }
    public func status() throws -> AudioJobStatus {
        lock.lock(); defer { lock.unlock() }
        guard let handle else { throw TurboSparkError(code: .invalidArgument, message: "Audio job is closed") }
        return try audioDecode(AudioJobStatus.self, takeString { ts_audio_job_status_json(handle, $0) })
    }
    func close() { lock.lock(); defer { lock.unlock() }; if let handle { _ = ts_audio_job_close(handle); self.handle = nil } }
}
/// A stop request for one `AudioSession` open.
///
/// Opening a managed model first SHA-256 verifies every byte of its files,
/// which on a multi-gigabyte model takes a while and used to be neither
/// stoppable nor observable. Create a token, pass it to
/// `AudioSession.init(modelPath:task:...openToken:onProgress:)`, and call
/// `cancel()` from any thread (it never blocks) to stop the open.
///
/// Honoured within about 1 MiB of hashing during verification, and once more
/// just before the engine loads. The load itself is not interruptible. The
/// open then throws a `TurboSparkError` whose code is `.cancelled`; a stop
/// never reports success, and a hash mismatch is still refused as before.
public final class AudioOpenToken: @unchecked Sendable {
    private let lock = NSLock()
    private var raw: OpaquePointer?
    public init() throws {
        var out: OpaquePointer?
        let status = ts_audio_open_token_new(&out)
        guard status == 0, let out else { throw TurboSparkError.fromLastError(status) }
        raw = out
    }
    deinit {
        lock.lock(); defer { lock.unlock() }
        if let raw { _ = ts_audio_open_token_free(raw) }
    }
    /// Asks the open this token was passed to to stop. Idempotent.
    public func cancel() {
        lock.lock(); defer { lock.unlock() }
        if let raw { _ = ts_audio_open_token_cancel(raw) }
    }
    /// Runs `body` with the native token, holding the lock so `deinit` cannot
    /// free it underneath. Cancellation does not take this lock for the
    /// duration of the call (see `cancel`), so it works while an open runs.
    func withRaw<T>(_ body: (OpaquePointer?) throws -> T) rethrows -> T {
        lock.lock(); let handle = raw; lock.unlock()
        return try withExtendedLifetime(self) { try body(handle) }
    }
}
/// A serial facade over a dedicated native worker. Cancellation never waits for the operation lock.
public final class AudioSession: @unchecked Sendable {
    private let operation = NSLock()
    private let control = NSLock()
    private var handle: OpaquePointer?
    private var job: AudioJob?
    private var stopping = false
    public convenience init(modelPath: String, task: AudioTask, allowPortable: Bool = false, allowExperimentalMetal: Bool = false, expectedFamily: String? = nil, vaePath: String? = nil, ditPath: String? = nil, plannerPath: String? = nil, loraPath: String? = nil) throws {
        try self.init(modelPath: modelPath, task: task, allowPortable: allowPortable, allowExperimentalMetal: allowExperimentalMetal, expectedFamily: expectedFamily, vaePath: vaePath, ditPath: ditPath, plannerPath: plannerPath, loraPath: loraPath, openToken: nil, onProgress: nil)
    }
    /// Opens with a stop request and progress.
    ///
    /// `onProgress` receives `AudioProgress(stage: "verifying", completed:, total:)`
    /// in BYTES while a managed model's files are verified (about every 16 MiB),
    /// on the opening thread. Block the main actor on nothing in it. A folder
    /// you chose yourself is not verified, so it reports nothing. See
    /// `AudioOpenToken` for what a stop does and does not interrupt.
    ///
    /// `vaePath` replaces an ACE-Step 1.5 checkpoint's VAE (the ScragVAE
    /// install, say); a managed one is verified too. Other models refuse it.
    /// `ditPath` likewise replaces its turbo DiT with the SFT or base DiT,
    /// whose requests take steps and the guidance fields. `plannerPath`
    /// loads the 5 Hz LM planner (the "ace-step15-lm-06b" install) for
    /// requests with `planWithLm`. `loraPath` is a PEFT LoRA folder
    /// (adapter_config.json, adapter_model.safetensors) the DiT runs
    /// beside it; requests set its `loraStrength`. It is never a managed
    /// install, and the runtime refuses any adapter that is not plain LoRA.
    public init(modelPath: String, task: AudioTask, allowPortable: Bool = false, allowExperimentalMetal: Bool = false, expectedFamily: String? = nil, vaePath: String? = nil, ditPath: String? = nil, plannerPath: String? = nil, loraPath: String? = nil, openToken: AudioOpenToken?, onProgress: (@Sendable (AudioProgress) -> Void)?) throws {
        struct Options: Encodable { let task: AudioTask; let allowPortable: Bool; let allowExperimentalMetal: Bool; let expectedFamily: String?; let vae: String?; let dit: String?; let planner: String?; let lora: String? }
        let vae = vaePath.map { NSString(string: $0).expandingTildeInPath }
        let dit = ditPath.map { NSString(string: $0).expandingTildeInPath }
        let planner = plannerPath.map { NSString(string: $0).expandingTildeInPath }
        let lora = loraPath.map { NSString(string: $0).expandingTildeInPath }
        let json = try audioEncode(Options(task: task, allowPortable: allowPortable, allowExperimentalMetal: allowExperimentalMetal, expectedFamily: expectedFamily, vae: vae, dit: dit, planner: planner, lora: lora))
        let path = NSString(string: modelPath).expandingTildeInPath
        var native: OpaquePointer?
        let status: Int32
        if openToken == nil && onProgress == nil {
            status = path.withCString { path in json.withCString { ts_audio_session_open(path, $0, &native) } }
        } else {
            let box = AudioCallbackBox(progress: onProgress ?? { _ in })
            let context = Unmanaged.passUnretained(box).toOpaque()
            let call: (OpaquePointer?) -> Int32 = { token in
                path.withCString { path in
                    json.withCString { options in
                        ts_audio_session_open_cancellable(path, options, token, audioProgressTrampoline, context, &native)
                    }
                }
            }
            if let openToken { status = openToken.withRaw(call) } else { status = call(nil) }
            withExtendedLifetime(box) {}
        }
        guard status == 0, let native else { throw TurboSparkError.fromLastError(status) }
        handle = native
    }
    deinit { close() }
    public func cancel() { control.lock(); let active = job; control.unlock(); active?.cancel() }
    /// Cancels and drains synchronously. Call off MainActor; progress must not wait on MainActor.
    public func close() {
        control.lock(); stopping = true; let active = job; control.unlock(); active?.cancel()
        operation.lock(); defer { operation.unlock() }
        if let handle { _ = ts_audio_session_close(handle); self.handle = nil }
    }
    /// Runs one job and returns the whole result.
    ///
    /// Deliberately has no PCM handler: a second closure parameter here would
    /// capture an existing caller's trailing closure (Swift 5 mode binds it to
    /// the LAST closure parameter), silently turning a progress callback into
    /// a PCM one. Use `executeStreaming` for live output.
    public func execute(_ request: AudioRequest, pcm: [Float] = [], progress: @escaping @Sendable (AudioProgress) -> Void = { _ in }) async throws -> AudioResult {
        try await executeStreaming(request, pcm: pcm, progress: progress, onPCM: nil)
    }
    /// Like `execute`, but `onPCM` receives each output chunk (at most 32,000
    /// samples, interleaved in the result's `format`) as the engine produces
    /// it, on the worker thread and before this call returns, so a host can
    /// start playback early. The full audio is still returned in the result.
    /// The handler must not block on the main actor.
    public func executeStreaming(_ request: AudioRequest, pcm: [Float] = [], progress: @escaping @Sendable (AudioProgress) -> Void = { _ in }, onPCM: (@Sendable ([Float]) -> Void)?) async throws -> AudioResult {
        let cancellation = AudioCancellationSlot()
        return try await withTaskCancellationHandler {
            try await Task.detached { [self] in try executeBlocking(request, pcm: pcm, progress: progress, onPCM: onPCM, cancellation: cancellation) }.value
        } onCancel: { cancellation.cancel() }
    }
    /// One event of `stream(_:pcm:)`.
    public enum StreamEvent: Sendable {
        case progress(AudioProgress)
        case pcm([Float])
        case finished(AudioResult)
    }
    /// `execute` as an `AsyncThrowingStream`: progress and PCM chunks as they
    /// arrive, then `.finished`. Cancelling the consuming task cancels the job.
    public func stream(_ request: AudioRequest, pcm: [Float] = []) -> AsyncThrowingStream<StreamEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let result = try await self.executeStreaming(
                        request, pcm: pcm,
                        progress: { continuation.yield(.progress($0)) },
                        onPCM: { continuation.yield(.pcm($0)) })
                    continuation.yield(.finished(result))
                    continuation.finish()
                } catch { continuation.finish(throwing: error) }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
    private func executeBlocking(_ request: AudioRequest, pcm: [Float], progress: @escaping @Sendable (AudioProgress) -> Void, onPCM: (@Sendable ([Float]) -> Void)?, cancellation: AudioCancellationSlot) throws -> AudioResult {
        operation.lock(); defer { operation.unlock() }
        control.lock(); let closed = stopping; control.unlock()
        guard !closed, let handle else { throw TurboSparkError(code: .invalidArgument, message: "Audio session is closed") }
        guard pcm.count <= 16_000 * 1800, pcm.allSatisfy(\.isFinite) else { throw TurboSparkError(code: .invalidArgument, message: "Audio input must be finite and no longer than 30 minutes") }
        let json = try audioEncode(request)
        var raw: OpaquePointer?
        let status = json.withCString { ts_audio_job_open(handle, $0, &raw) }
        guard status == 0, let raw else { throw TurboSparkError.fromLastError(status) }
        let active = AudioJob(raw)
        control.lock(); job = active; let stopNow = stopping; control.unlock()
        cancellation.install(active)
        if stopNow { active.cancel() }
        defer { cancellation.clear(); control.lock(); job = nil; control.unlock(); active.close() }
        for start in stride(from: 0, to: pcm.count, by: 32_000) {
            let count = min(32_000, pcm.count - start)
            let status = pcm.withUnsafeBufferPointer { ts_audio_job_append(raw, $0.baseAddress!.advanced(by: start), count) }
            if status != 0 { throw TurboSparkError.fromLastError(status) }
        }
        let box = AudioCallbackBox(progress: progress, onPCM: onPCM)
        let context = Unmanaged.passUnretained(box).toOpaque()
        let result = try takeString { out in
            ts_audio_job_run(raw, audioProgressTrampoline, context, out)
        }
        let wire = try audioDecode(AudioWireResult.self, result)
        guard wire.sampleCount == box.samples.count else { throw TurboSparkError(code: .invalidArgument, message: "Native audio output count mismatch") }
        return AudioResult(transcript: wire.transcript, pcm: wire.pcmFormat.map { AudioPCM(format: $0, samples: box.samples) }, seed: wire.seed, stoppedEarly: wire.stoppedEarly ?? false,
                           captionTruncated: wire.captionTruncated ?? false, lyricsTruncated: wire.lyricsTruncated ?? false)
    }
}
/// The one C callback for audio jobs and cancellable opens: kind 1 is
/// progress JSON, kind 2 is borrowed PCM (copied before this returns).
let audioProgressTrampoline: @convention(c) (
    UnsafeMutableRawPointer?, Int32, UnsafePointer<CChar>?, Int, UnsafePointer<Float>?, Int
) -> Void = { userdata, kind, json, length, samples, count in
    guard let userdata else { return }
    let box = Unmanaged<AudioCallbackBox>.fromOpaque(userdata).takeUnretainedValue()
    if kind == 1, let json, let update = try? audioDecode(AudioProgress.self, String(decoding: UnsafeBufferPointer(start: UnsafeRawPointer(json).assumingMemoryBound(to: UInt8.self), count: length), as: UTF8.self)) { box.progress(update) }
    if kind == 2, let samples { box.receive(UnsafeBufferPointer(start: samples, count: count)) }
}
private final class AudioCancellationSlot: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    private var job: AudioJob?
    func cancel() { lock.lock(); cancelled = true; let active = job; lock.unlock(); active?.cancel() }
    func install(_ job: AudioJob) { lock.lock(); self.job = job; let cancelNow = cancelled; lock.unlock(); if cancelNow { job.cancel() } }
    func clear() { lock.lock(); job = nil; lock.unlock() }
}

/// Reserve native heavyweight execution for external MLX work. Do not wrap Rust generation.
public final class NativeHeavyWorkPermit: @unchecked Sendable {
    private let lock = NSLock()
    private var handle: OpaquePointer?
    private init(_ handle: OpaquePointer) { self.handle = handle }
    public static func tryAcquire() throws -> NativeHeavyWorkPermit? {
        var handle: OpaquePointer?
        let status = ts_heavy_work_try_acquire(&handle)
        guard status == 0 else { throw TurboSparkError.fromLastError(status) }
        return handle.map(NativeHeavyWorkPermit.init)
    }
    public func release() {
        lock.lock(); defer { lock.unlock() }
        if let handle { _ = ts_heavy_work_release(handle); self.handle = nil }
    }
    deinit { release() }
}
