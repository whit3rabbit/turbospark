import Foundation

/// Helpers that add a model's section tags to the lyrics field.
///
/// The tag names are literal tokens the model reads, so they are not
/// localized. The writing tips live in the view, where they are.
enum MusicLyricsGuide {
    // The tags and layouts differ per model: see `MusicModelDescriptor`.

    static func line(for tag: String) -> String { "[\(tag)]" }

    /// Append `tags` to `lyrics`, each on its own line. The model drops any
    /// text that shares a line with a leading tag, so a tag never shares one,
    /// and sections are separated by a blank line to leave room to write.
    ///
    /// The bare instrumental token means "no vocals" for the whole song, so
    /// adding sections to it replaces it rather than leaving a contradiction.
    static func appending(_ tags: [String], to lyrics: String) -> String {
        guard !tags.isEmpty else { return lyrics }
        let existing = lyrics.trimmingCharacters(in: .whitespacesAndNewlines)
        let block = tags.map(line(for:)).joined(separator: "\n\n") + "\n"
        if AudioWorkspaceController.isInstrumental(existing) { return block }
        return existing + "\n\n" + block
    }
}
