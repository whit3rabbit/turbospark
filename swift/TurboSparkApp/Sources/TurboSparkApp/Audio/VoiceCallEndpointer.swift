import Foundation

/// How much silence ends the user's turn, read from what the recognizer has
/// committed so far. A sentence that ended ends the turn sooner; a trailing
/// comma or a word like "and" waits longer, because the user is likely
/// mid-thought (open-cascade leans on LiveKit's end-of-turn model for this;
/// this is the text-only part of it).
///
/// The recognizer commits text about 1.1 s behind the audio, so the text is
/// often older than the silence. With nothing to read, the wait is the
/// v1 silence window, so a call never ends turns later than before.
enum VoiceCallEndpointer {
    /// After a finished sentence (`.`, `?`, `!`) with no open word.
    static let sentenceEndSeconds: Double = 0.5
    /// When nothing marks the text either way: the v1 window.
    static let defaultSeconds: Double = VoiceCallTuning.silenceWindowSeconds
    /// After a comma or a continuation word.
    static let continuingSeconds: Double = 1.5
    static let continuationWords: Set<String> = [
        "and", "but", "or", "so", "because", "um", "uh", "like", "the", "a", "to", "if", "then", "with", "of",
    ]

    /// Seconds of silence after the last speech that end the turn.
    static func requiredSilence(committed: String, openWord: String) -> Double {
        let open = openWord.trimmingCharacters(in: .whitespacesAndNewlines)
        let text = committed.trimmingCharacters(in: .whitespacesAndNewlines)
        // A word still open means the committed text lags the audio, which
        // is the usual case right after the user stops: no evidence either way.
        if !open.isEmpty { return defaultSeconds }
        guard let last = text.last else { return defaultSeconds }
        if ".?!".contains(last) { return sentenceEndSeconds }
        if last == "," || last == ";" || last == ":" { return continuingSeconds }
        let word = text.split(whereSeparator: { $0.isWhitespace }).last.map {
            $0.lowercased().trimmingCharacters(in: .punctuationCharacters)
        } ?? ""
        if continuationWords.contains(word) { return continuingSeconds }
        return defaultSeconds
    }
}
