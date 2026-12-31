import SwiftUI
import TurboSpark

/// What sets one curated audio model apart from the others on its page, and
/// when its makers released it. Kept in the app, not the catalog, because the
/// text ships in every app language. Summaries are catalog keys, listed in
/// `LocalizationParityTests`.
///
/// `released` is the month the original model came out, not the month of the
/// conversion this app downloads.
struct AudioModelDescription: Equatable {
    let summary: String
    let year: Int
    let month: Int

    static func of(_ alias: String?) -> AudioModelDescription? { alias.flatMap { all[$0] } }

    func released(locale: Locale) -> String {
        // Local midnight, not UTC: a UTC date on the 1st shows the previous
        // month west of UTC.
        let date = Calendar(identifier: .gregorian).date(from: DateComponents(year: year, month: month, day: 1))
        return date?.formatted(.dateTime.month(.wide).year().locale(locale)) ?? "\(year)"
    }

    static let all: [String: AudioModelDescription] = [
        // Music
        AudioWorkspaceController.aceStepMusicAlias: .init(
            summary: "The fastest music model here. Turbo means it makes a song in 8 steps. In TurboSpark it is also the only one that can restyle, repaint or extend a song, make variations, and use LoRAs.",
            year: 2026, month: 2),
        AudioWorkspaceController.flashMusicAlias: .init(
            summary: "Plans the song with a language model, then turns the plan into audio. Made to follow your description and lyrics closely. Despite its name, it is slower than ACE-Step 1.5 Turbo, and TurboSpark cannot edit an existing song with it.",
            year: 2026, month: 12),
        AudioWorkspaceController.miniMaxMusicAlias: .init(
            summary: "The 8-step version of MiniMax Music 3. Describe the vocals, the instruments and each section in one text, including key and tempo. It is slower than ACE-Step 1.5 Turbo, and TurboSpark cannot edit an existing song with it.",
            year: 2026, month: 8),
        // ACE-Step variants
        AudioWorkspaceController.sftDiTAlias: .init(
            summary: "Takes more steps and has a guidance setting. Its makers rate its quality above Base and below Turbo.",
            year: 2026, month: 2),
        AudioWorkspaceController.baseDiTAlias: .init(
            summary: "The model before fine-tuning. Its makers rate it highest for variety between songs and lowest for quality.",
            year: 2026, month: 2),
        AudioWorkspaceController.xlTurboDiTAlias: .init(
            summary: "The larger version of Turbo, still 8 steps. Its makers say it gives higher audio quality.",
            year: 2026, month: 4),
        AudioWorkspaceController.xlSFTDiTAlias: .init(
            summary: "The larger version of SFT. Its makers say it gives higher audio quality.",
            year: 2026, month: 4),
        // Voice cloning
        "omnivoice-8bit": .init(
            summary: "The smallest download, and the most languages: its makers list more than 600. It works with or without a transcript of the reference. Its makers license the model for non-commercial use only.",
            year: 2026, month: 3),
        "qwen3-tts-12hz-17b-base-8bit": .init(
            summary: "Clones a voice in 10 languages, including English, Chinese, Japanese, German and Spanish. Give it the exact transcript of the reference, or choose to copy the voice alone.",
            year: 2026, month: 1),
        "fish-drama3-4bit": .init(
            summary: "Made for expressive speech. Write cues such as [whispers] or [laughs] in the script to direct the delivery. Cloning needs a transcript of the reference. Its license limits commercial use by revenue.",
            year: 2026, month: 10),
        "breeze-tts-2-mxfp4": .init(
            summary: "Lets you describe how the voice should speak, such as its tone, emotion and pace. English and Chinese only. Cloning needs the exact transcript of the reference. For research and non-commercial use only.",
            year: 2026, month: 8),
        "megatts3-f32": .init(
            summary: "English only. It needs no transcript of the reference, and you choose between speed and quality for each take.",
            year: 2025, month: 3),
        // Voice design
        "qwen3-tts-12hz-17b-voicedesign-8bit": .init(
            summary: "Makes a new voice from a written description, with no recording to copy. Works in 10 languages.",
            year: 2026, month: 1),
    ]
}

/// The summary and release month under a model's name. Empty for a model
/// without a description, so callers need no check.
struct AudioModelDescriptionText: View {
    let alias: String?
    @Environment(\.locale) private var locale

    var body: some View {
        if let description = AudioModelDescription.of(alias) {
            VStack(alignment: .leading, spacing: 4) {
                Text(LocalizedStringKey(description.summary), bundle: .module)
                Text("Released: \(description.released(locale: locale))", bundle: .module)
            }
            .themedFont(.small).foregroundStyle(.appSecondary)
            .fixedSize(horizontal: false, vertical: true)
        }
    }
}
