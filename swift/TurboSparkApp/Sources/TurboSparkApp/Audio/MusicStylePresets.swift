import Foundation

/// A starting point for a song: a description with its musical settings, and
/// for an example, lyrics too. The names and wording are model text written
/// for this app, so they are not localized (as the prompt generator's
/// vocabulary is not).
struct MusicStylePreset: Identifiable, Equatable, Sendable {
    let name: String
    let description: String
    let bpm: Int
    let key: String
    var timeSignature = "4"
    var instrumental = false
    /// Present only on examples. Section tags are capitalized, ACE-Step's way.
    var lyrics: String? = nil

    var id: String { name }
}

enum MusicStyleCatalog {
    static let styles: [MusicStylePreset] = [
        MusicStylePreset(
            name: "Synthwave",
            description: "Synthwave with warm analog pads, a pulsing bass arpeggio and gated drums. Nostalgic night-drive mood, wide polished mix.",
            bpm: 100, key: "A minor"),
        MusicStylePreset(
            name: "Lo-fi hip hop",
            description: "Lo-fi hip hop beat with dusty drums, mellow electric piano chords, soft bass and vinyl crackle. Relaxed, warm and unhurried.",
            bpm: 82, key: "D minor", instrumental: true),
        MusicStylePreset(
            name: "Solo piano waltz",
            description: "Gentle classical solo piano with a flowing left hand and a singing melody. Intimate room sound, expressive dynamics.",
            bpm: 90, key: "C major", timeSignature: "3", instrumental: true),
        MusicStylePreset(
            name: "Acoustic folk ballad",
            description: "Acoustic folk ballad with fingerpicked guitar, soft strings and a close, tender voice. Quiet verses that open up in the chorus.",
            bpm: 72, key: "G major"),
        MusicStylePreset(
            name: "Pop anthem",
            description: "Bright modern pop with punchy drums, layered synths and a big singalong chorus. Confident lead vocal, glossy radio-ready mix.",
            bpm: 118, key: "E major"),
        MusicStylePreset(
            name: "Indie rock",
            description: "Indie rock with jangly electric guitars, driving bass and live drums. Energetic and slightly raw, with an earnest vocal.",
            bpm: 128, key: "D major"),
        MusicStylePreset(
            name: "Cinematic orchestra",
            description: "Cinematic orchestral score with low strings, French horns and building percussion. Starts hushed and grows into a heroic climax.",
            bpm: 90, key: "D minor", instrumental: true),
        MusicStylePreset(
            name: "Jazz trio",
            description: "Late-night jazz trio with brushed drums, walking double bass and a lyrical piano. Warm, swinging and spacious.",
            bpm: 110, key: "Bb major", instrumental: true),
        MusicStylePreset(
            name: "Deep house",
            description: "Deep house with a four-on-the-floor kick, rolling bassline, airy chords and a filtered vocal chop. Hypnotic club energy.",
            bpm: 124, key: "F minor"),
        MusicStylePreset(
            name: "Heavy metal",
            description: "Heavy metal with tight palm-muted riffs, double kick drums and a soaring, powerful vocal. Aggressive and precise.",
            bpm: 170, key: "E minor"),
    ]

    static let examples: [MusicStylePreset] = [
        example(
            "Night drive", style: "Synthwave",
            lyrics: """
            [Verse]
            Streetlights slide across the glass
            The radio hums an older song
            Nothing to prove and nowhere to be
            Just the road that rolls along

            [Chorus]
            Drive on, drive on into the blue
            Every mile is something new
            """),
        example(
            "Porch light", style: "Acoustic folk ballad",
            lyrics: """
            [Verse]
            You left the porch light burning low
            In case the dark got in my way
            I walked the long road home alone
            With all the things I meant to say

            [Chorus]
            Keep it on, keep it on for me
            I am closer than I seem
            """),
        example(
            "Better days", style: "Pop anthem",
            lyrics: """
            [Verse]
            We counted all the rainy mornings
            We folded up the plans we made

            [Pre-Chorus]
            But I can feel the weather turning

            [Chorus]
            Here come the better days
            Open the windows and let them in
            Here come the better days
            We get to start again
            """),
        example(
            "Paper boats", style: "Indie rock",
            lyrics: """
            [Verse]
            We raced our paper boats downstream
            Soaked to the knees and out of breath
            You swore that yours would reach the sea
            I never saw it, I believe it yet

            [Chorus]
            Let it float, let it go
            Where the water wants to flow
            """),
    ]

    private static func example(_ name: String, style: String, lyrics: String) -> MusicStylePreset {
        let base = styles.first { $0.name == style } ?? styles[0]
        return MusicStylePreset(
            name: name, description: base.description, bpm: base.bpm, key: base.key,
            timeSignature: base.timeSignature, lyrics: lyrics)
    }
}

extension AudioRecipe {
    /// Writes `preset` into a music recipe for the model of `family`. A style
    /// leaves the lyrics draft alone; an example replaces it.
    mutating func apply(_ preset: MusicStylePreset, family: String?) {
        let takesSongSettings = MusicModelDescriptor.of(family).takesSongSettings
        if takesSongSettings {
            caption = preset.description
            aceSettings.bpm = preset.bpm
            aceSettings.keyScale = preset.key
            aceSettings.timeSignature = preset.timeSignature
        } else {
            // MiniMax has no tempo setting and reads it from the description.
            caption = "\(preset.description) Around \(preset.bpm) BPM."
        }
        instrumental = preset.instrumental ? true : nil
        if let words = preset.lyrics {
            // The preset tags are single capitalized lines; MiniMax's are lowercase.
            lyrics = takesSongSettings ? words : words
                .split(separator: "\n", omittingEmptySubsequences: false)
                .map { $0.hasPrefix("[") ? $0.lowercased() : String($0) }
                .joined(separator: "\n")
            aceSettings.vocalLanguage = nil
        }
    }

    /// Whether applying an example would throw away words the user wrote.
    func wouldLoseLyrics(applying preset: MusicStylePreset) -> Bool {
        guard let words = preset.lyrics else { return false }
        return !AudioWorkspaceController.isInstrumental(lyrics) && lyrics.lowercased() != words.lowercased()
    }
}
