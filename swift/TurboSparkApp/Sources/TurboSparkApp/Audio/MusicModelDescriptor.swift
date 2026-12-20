import Foundation

/// What the music controls offer for one engine family. Views and request
/// shaping read this, so neither compares catalog aliases.
struct MusicModelDescriptor: Equatable, Sendable {
    enum Engine: Equatable, Sendable { case miniMax, aceStep, flash }

    /// The catalog families of ACE-Step 1.5 Turbo and ACE Music V1 Flash. Every
    /// other music family is MiniMax Music 3.
    static let aceStepFamily = "ace_step15"
    static let flashFamily = "ace_flash"

    /// Source lengths ACE-Step restyles, in seconds. Mirrors the runtime.
    static let restyleDurations: ClosedRange<Double> = 6...300

    let engine: Engine
    var isAceStep: Bool { engine == .aceStep }
    /// ACE-Step and Flash take tempo, key, meter and vocal language as settings
    /// of their own, read capitalized section tags, and make a song as long as
    /// the duration asks for. MiniMax reads all of it from the description.
    var takesSongSettings: Bool { engine != .miniMax }
    /// The lyric text that asks for no vocals. The engines spell it differently.
    let instrumentalToken: String
    /// Short choices beside the duration field, in seconds.
    let durationPresets: [Double]
    /// What a model that was never picked before starts at.
    let defaultDuration: Double
    /// Section tags the model reads. Literal tokens, so never localized.
    let sectionTags: [String]
    /// Common layouts as tag sequences.
    let layouts: [[String]]

    static let miniMax = MusicModelDescriptor(
        engine: .miniMax,
        instrumentalToken: "[instrumental]",
        durationPresets: [15, 30, 60],
        defaultDuration: 30,
        sectionTags: ["intro", "verse", "pre-chorus", "chorus", "post-chorus", "bridge", "instrumental", "solo", "outro"],
        layouts: [
            ["verse", "chorus", "verse", "chorus", "outro"],
            ["intro", "verse", "pre-chorus", "chorus", "verse", "pre-chorus", "chorus", "bridge", "chorus", "outro"],
            ["intro", "verse", "chorus", "verse", "chorus", "solo", "chorus", "outro"],
            ["intro", "instrumental", "solo", "instrumental", "outro"]
        ])

    static let aceStep = MusicModelDescriptor(
        engine: .aceStep,
        instrumentalToken: "[Instrumental]",
        durationPresets: [30, 60, 120],
        defaultDuration: 30,
        sectionTags: ["Intro", "Verse", "Pre-Chorus", "Chorus", "Bridge", "Instrumental", "Guitar Solo", "Outro"],
        layouts: [
            ["Verse", "Chorus", "Verse", "Chorus", "Outro"],
            ["Intro", "Verse", "Pre-Chorus", "Chorus", "Verse", "Pre-Chorus", "Chorus", "Bridge", "Chorus", "Outro"],
            ["Intro", "Verse", "Chorus", "Verse", "Chorus", "Guitar Solo", "Chorus", "Outro"],
            ["Intro", "Instrumental", "Guitar Solo", "Instrumental", "Outro"]
        ])

    /// Section names from upstream's own examples.
    static let flash = MusicModelDescriptor(
        engine: .flash,
        instrumentalToken: "[Instrumental]",
        durationPresets: aceStep.durationPresets,
        defaultDuration: aceStep.defaultDuration,
        sectionTags: aceStep.sectionTags,
        layouts: aceStep.layouts)

    static func of(_ family: String?) -> MusicModelDescriptor {
        switch family {
        case aceStepFamily: return aceStep
        case flashFamily: return flash
        default: return miniMax
        }
    }
}

/// ACE-Step's own request settings. Every member is optional: nil leaves the
/// model's default, and recipes saved before a setting existed still decode.
/// A take near another one: the same seed's noise mixed with a second seed's
/// (upstream ACE-Step `retake_variance`). Strength 0 repeats the take.
struct AudioMusicVariation: Codable, Equatable, Sendable {
    var seed: UInt64
    var strength: Double

    /// Upstream's retake control calls 0.05 to 0.15 subtle and 0.5 up strong.
    static let subtle = 0.1
    static let strong = 0.5
}

/// ACE Music V1 Flash shares the first four; `musicRequest` sends it no other.
struct AudioAceStepSettings: Codable, Equatable, Sendable {
    var bpm: Int? = nil
    /// "C major", "F# minor". Written into the prompt as is.
    var keyScale: String? = nil
    /// Beats per bar: "2", "3", "4" or "6".
    var timeSignature: String? = nil
    /// Lyric language code. Nil is English, the model's default.
    var vocalLanguage: String? = nil
    /// Timestep shift: 1, 2 or 3 for turbo, up to 5 for SFT and base. Nil is 3.
    var shift: Int? = nil
    /// The sampler correction upstream enables for turbo. Nil is on for
    /// turbo and off for SFT and base, as upstream defaults them.
    var dcw: Bool? = nil
    /// Set only by Make a variation, on the take it produces. The editor has
    /// no control for it, so restoring a recipe drops it.
    var variation: AudioMusicVariation? = nil
    /// The VAE add-on install that encodes sources and decodes the song
    /// (`ace-step15-scragvae`). Nil is the checkpoint's own, the official one.
    /// Kept on the take, so Run again and Use these settings decode the same way.
    var vae: String? = nil
    /// The DiT add-on install that samples in place of turbo
    /// (`ace-step15-sft`, `ace-step15-base`, `ace-step15-xl-turbo`,
    /// `ace-step15-xl-sft`). Nil is turbo. Kept on the take.
    var dit: String? = nil
    /// Guided DiTs only (SFT and base, not XL turbo), like the three below:
    /// the step count (nil is the variant's default, `defaultSteps(dit:)`).
    var steps: Int? = nil
    /// Classifier-free guidance scale (nil is 7; 1 is off).
    var guidance: Double? = nil
    /// Guidance applies at schedule timesteps from this one to `guidanceEnd`,
    /// 0 to 1, 1 being the start of the run (nil is 0 and 1).
    var guidanceStart: Double? = nil
    var guidanceEnd: Double? = nil
    /// Plan with LM: the 5 Hz LM planner add-on (`ace-step15-lm-06b`)
    /// writes the song's audio codes first and the DiT renders them. Nil is
    /// off. Kept on the take; a restyle or repaint never plans.
    var plan: Bool? = nil
    /// A PEFT LoRA folder the user chose, run beside the DiT
    /// (`MusicLoRA.swift`). Nil is none. Kept on the take, with its strength
    /// (nil is 1, 0 through 1); a folder that is later gone stops the run.
    var lora: String? = nil
    var loraStrength: Double? = nil

    static let bpmRange = 30...300
    static let defaultShift = 3
    static let shifts = [1, 2, 3]
    static let timeSignatures = ["2", "3", "4", "6"]
    static let keys: [String] = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
        .flatMap { ["\($0) major", "\($0) minor"] }
    static let defaultVocalLanguage = "en"
    /// Upstream's `VALID_LANGUAGES`; "unknown" lets the model decide.
    static let unknownVocalLanguage = "unknown"
    static let vocalLanguages = [
        "ar", "az", "bg", "bn", "ca", "cs", "da", "de", "el", "en",
        "es", "fa", "fi", "fr", "he", "hi", "hr", "ht", "hu", "id",
        "is", "it", "ja", "ko", "la", "lt", "ms", "ne", "nl", "no",
        "pa", "pl", "pt", "ro", "ru", "sa", "sk", "sr", "sv", "sw",
        "ta", "te", "th", "tl", "tr", "uk", "ur", "vi", "yue", "zh"
    ]
}
