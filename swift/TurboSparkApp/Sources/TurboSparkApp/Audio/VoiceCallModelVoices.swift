import Foundation
import MLX
import Qwen3TTS
import TurboSpark

// MARK: Settings

/// Which voice reads call replies.
public enum VoiceCallVoiceEngine: String, Codable, CaseIterable, Sendable {
    /// The macOS system voice. Always available.
    case system
    /// A Qwen3-TTS CustomVoice preset voice (Apache-2.0).
    case qwen3
    /// A Breeze TTS 2 preset speaker (BreezeBlue research and
    /// non-commercial licence). Preset speakers only: a cloned voice needs
    /// consent for one exact reference region, which a call has no place for.
    case breeze
}

/// The call's speech settings, stored as one `MacAppSettings` field so an old
/// settings file decodes and a wrong value never fails the file.
public struct VoiceCallVoiceSettings: Codable, Equatable, Sendable {
    /// macOS voice processing on the call's own engine. Off restores the
    /// raw microphone and the higher barge-in threshold.
    public var echoCancellation = true
    public var engine: VoiceCallVoiceEngine = .system
    /// The Qwen3-TTS preset voice name; empty is the model's first voice.
    public var qwenVoice = ""
    /// The Breeze preset speaker, 0...9.
    public var breezeSpeaker = 1
    /// Persona call mode: tools off, short spoken replies, no Send press.
    public var persona = false

    public init() {}

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let defaults = VoiceCallVoiceSettings()
        echoCancellation = c.decodeLenient(Bool.self, forKey: .echoCancellation, fallback: defaults.echoCancellation)
        engine = c.decodeLenient(VoiceCallVoiceEngine.self, forKey: .engine, fallback: defaults.engine)
        qwenVoice = c.decodeLenient(String.self, forKey: .qwenVoice, fallback: defaults.qwenVoice)
        let speaker = c.decodeLenient(Int.self, forKey: .breezeSpeaker, fallback: defaults.breezeSpeaker)
        breezeSpeaker = (0...9).contains(speaker) ? speaker : defaults.breezeSpeaker
        persona = c.decodeLenient(Bool.self, forKey: .persona, fallback: defaults.persona)
    }
}

// MARK: Model voices

/// Holds the process-wide heavy-work permit for one sentence. Chat
/// generation holds the same permit for a whole reply, so a model voice
/// speaks after the reply finishes and never runs beside it; releasing per
/// sentence keeps the next chat turn from waiting behind a long reply.
enum VoiceCallPermit {
    static func acquire() async throws -> NativeHeavyWorkPermit {
        while true {
            try Task.checkCancellation()
            if let permit = try NativeHeavyWorkPermit.tryAcquire() { return permit }
            try await Task.sleep(for: .milliseconds(50))
        }
    }
}

/// A Qwen3-TTS CustomVoice preset voice, streamed in short chunks.
final class Qwen3SentenceSynth: VoiceCallSentenceSynth, @unchecked Sendable {
    /// Shorter than the 2 s default so the first audio of a sentence comes
    /// sooner; each chunk is decoded separately, so not much shorter.
    static let streamingInterval = 0.5
    private let model: Qwen3TTSModel
    private let voice: String

    init(model: Qwen3TTSModel, voice: String) {
        self.model = model
        self.voice = voice
    }

    func stream(_ sentence: String) -> AsyncThrowingStream<VoiceCallAudioChunk, Error> {
        let model = self.model
        let voice = self.voice
        return AsyncThrowingStream { continuation in
            let task = Task.detached(priority: .userInitiated) {
                do {
                    let permit = try await VoiceCallPermit.acquire()
                    defer { permit.release() }
                    let events = model.generateStream(
                        text: sentence, voice: voice, refAudio: nil, refText: nil,
                        // Calls transcribe English only (`VoiceCallSpeechModel`).
                        language: Qwen3TTSCheckpoint.languageName("en"),
                        generationParameters: GenerateParameters(maxTokens: 1_024),
                        streamingInterval: Self.streamingInterval)
                    for try await event in events {
                        try Task.checkCancellation()
                        if case .audio(let chunk) = event {
                            continuation.yield(VoiceCallAudioChunk(samples: chunk.asArray(Float.self), sampleRate: 24_000))
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}

/// A Breeze TTS 2 preset speaker. The model hands decoded audio to `onAudio`
/// in about 2 s pieces and checks cancellation every frame.
final class BreezeSentenceSynth: VoiceCallSentenceSynth, @unchecked Sendable {
    private let model: BreezeTTSModel
    private let speaker: Int

    init(model: BreezeTTSModel, speaker: Int) {
        self.model = model
        self.speaker = speaker
    }

    func stream(_ sentence: String) -> AsyncThrowingStream<VoiceCallAudioChunk, Error> {
        let model = self.model
        let speaker = self.speaker
        return AsyncThrowingStream { continuation in
            let task = Task.detached(priority: .userInitiated) {
                do {
                    let permit = try await VoiceCallPermit.acquire()
                    defer { permit.release() }
                    let rate = Double(model.sampleRate)
                    // No reference audio: a preset speaker, never a clone.
                    _ = try model.generate(BreezeTTSRequest(text: sentence, speaker: speaker), onAudio: { samples in
                        continuation.yield(VoiceCallAudioChunk(samples: samples, sampleRate: rate))
                    })
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}

// MARK: Choosing the voice

enum VoiceCallVoiceChoice {
    /// The installed profile a call voice runs on, or nil when none is.
    /// Qwen3-TTS prefers the 0.6B CustomVoice build: a call wants the
    /// shortest time to first audio.
    static func profile(for engine: VoiceCallVoiceEngine, profiles: [AudioProfile],
                        installed: [String: String]) -> AudioProfile? {
        let candidates = profiles.filter { installed[$0.identity.alias] != nil }
        switch engine {
        case .system:
            return nil
        case .qwen3:
            return candidates
                .filter { $0.family == "qwen3_tts" && $0.identity.repository.contains("CustomVoice") }
                .min { rank($0) < rank($1) }
        case .breeze:
            return candidates.first { $0.family == "breeze_tts" }
        }
    }

    private static func rank(_ profile: AudioProfile) -> Int {
        profile.identity.repository.contains("-0.6B-") ? 0 : 1
    }

    /// The saved preset when the model lists it, else the model's first.
    static func qwenVoice(saved: String, available: [String]) -> String? {
        if !saved.isEmpty, available.contains(saved) { return saved }
        return available.first
    }

    /// A voice model must fit beside the loaded chat model. A conservative
    /// estimate from weight bytes against three quarters of memory, not a
    /// measured peak.
    static func fits(voiceBytes: UInt64, chatBytes: UInt64, physicalMemory: UInt64) -> Bool {
        voiceBytes > 0 && voiceBytes + chatBytes <= physicalMemory / 4 * 3
    }

    /// Safetensors bytes in a model folder and its direct subfolders.
    static func weightBytes(at path: String) -> UInt64 {
        let root = URL(fileURLWithPath: path, isDirectory: true)
        let manager = FileManager.default
        var folders = [root]
        if let children = try? manager.contentsOfDirectory(at: root, includingPropertiesForKeys: [.isDirectoryKey]) {
            folders += children.filter { (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true }
        }
        return folders.reduce(UInt64(0)) { sum, folder in
            let files = (try? manager.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.fileSizeKey])) ?? []
            return files.filter { $0.pathExtension == "safetensors" }.reduce(sum) {
                $0 + UInt64((try? $1.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
            }
        }
    }
}
