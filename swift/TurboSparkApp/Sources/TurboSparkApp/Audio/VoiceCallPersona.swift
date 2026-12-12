import CryptoKit
import Foundation

/// Persona call mode: a phone-call conversation rather than an agent.
///
/// Ported from open-cascade's discipline (Apache-2.0): most of what makes a
/// call feel like a call is prompt, not model. Tools are off, so a turn may
/// start without a press of Send: a misheard line can produce a wrong reply,
/// never a tool call. The texts here are model-facing English, not UI.

/// What the call asks for when the caller did not speak.
enum VoiceCallCue: String, Equatable, Sendable, CaseIterable {
    /// The call connected: greet first.
    case hello
    /// The first step of the silence ladder: decide whose turn it is.
    case nextWord
    /// The second step: ask whether the caller is there.
    case checkIn
    /// The last step: say goodbye; the call then ends.
    case giveUp

    var text: String {
        switch self {
        case .hello:
            return "[Call note: the call just connected. Greet the caller in one short line, as yourself. "
                + "Do not list what you can do.]"
        case .nextWord:
            return "[Call note: the caller has been quiet for a while. If they asked for something you cannot do, "
                + "say so. If they owe you an answer, check that they are still there. Otherwise carry on. One line.]"
        case .checkIn:
            return "[Call note: still nothing from the caller. Ask if they are there and say you cannot hear them. "
                + "One line, then stop.]"
        case .giveUp:
            return "[Call note: no answer. Say you are not hearing anything, ask them to call back, and say bye. "
                + "One line.]"
        }
    }

    /// The ladder step after this one, nil after the last.
    var next: VoiceCallCue? {
        switch self {
        case .hello: return nil
        case .nextWord: return .checkIn
        case .checkIn: return .giveUp
        case .giveUp: return nil
        }
    }
}

/// What a persona turn changes, captured once per turn.
struct VoiceCallTurnPlan: Equatable, Sendable {
    /// open-cascade's tuned value for its fine-tune; thinking stays off.
    static let temperature = 0.9
    var systemPrompt: String
    /// Appended to the model-bound copy of the caller's line, never stored.
    var note: String?
    /// A transient caller-side message for a turn the caller did not start.
    var cue: VoiceCallCue?
}

enum VoiceCallPersona {
    /// Used when the chat has no system prompt of its own to be the character.
    static let defaultCharacter =
        "You are a friendly, curious person talking with the caller on the phone. "
        + "If they ask whether you are an AI, say yes."

    static let speechRules = """
        How you sound on this call:
        - This is a phone call between people who like each other, not a script. Perfect sentences sound fake.
        - React first in a word or two, make one point, then hand the turn back. About 12 words is a normal turn; go longer only when asked for a story or an explanation.
        - At most one question per turn. No lists, no advice nobody asked for, no summary of what they just said.
        - Now and then use a filler (um, uh) mid-sentence, or a discourse word (yeah, so, I mean). Never open two turns in a row the same way.
        - A one-word turn is fine.
        """

    static let spokenRules =
        "Everything you write is read aloud. No lists, markdown, emoji, or stage directions. "
        + "Write numbers, times and symbols the way they are said."

    /// The chat's own system prompt is the character; the call rules follow.
    static func systemPrompt(character: String) -> String {
        let trimmed = character.trimmingCharacters(in: .whitespacesAndNewlines)
        return [trimmed.isEmpty ? defaultCharacter : trimmed, speechRules, spokenRules].joined(separator: "\n\n")
    }
}

/// The per-turn reply-length note: a seeded draw over length bands, so a
/// given turn of a given call always gets the same note (reproducible), and
/// the replies vary in length the way a person's do.
enum VoiceCallSizeNote {
    enum Band: String, CaseIterable, Sendable { case bare, short, mid, long }
    enum LineKind: Equatable, Sendable { case advice, news, other }

    static let goodbyeNote = "Reply note: they are saying goodbye. Say goodbye in one short line and nothing else."

    static func text(_ band: Band) -> String {
        switch band {
        case .bare: return "Reply note: just react, one to three words, no question."
        case .short: return "Reply note: one sentence of about 5 to 10 words. No question unless you need one."
        case .mid: return "Reply note: two or three sentences, 12 to 25 words, joined the way people talk (and, so, but)."
        case .long: return "Reply note: 30 to 40 words on one point. No list."
        }
    }

    /// Band weights in `Band.allCases` order.
    static func weights(_ kind: LineKind) -> [Double] {
        switch kind {
        case .advice: return [0.05, 0.30, 0.40, 0.25]
        case .news: return [0.15, 0.35, 0.35, 0.15]
        case .other: return [0.12, 0.38, 0.35, 0.15]
        }
    }

    private static let goodbye = ["bye", "goodbye", "good night", "talk later", "talk to you later", "gotta go", "got to go"]
    private static let hangUp = ["hang up", "hanging up"]
    private static let rude = ["shut up", "stupid", "idiot", "you suck"]
    private static let request = ["book ", "remind me", "weather", "set a timer", "set an alarm", "schedule", "look up", "search for"]
    private static let advice = ["should i", "what do you think", "advice", "any tips", "what would you", "how do i", "how should i"]
    private static let news = ["guess what", "i just", "today i", "you won't believe", "so i "]

    /// The note for a caller's line, or nil when the line needs none.
    static func note(for line: String, seed: String) -> String? {
        let text = " " + line.lowercased().trimmingCharacters(in: .whitespacesAndNewlines) + " "
        if contains(text, goodbye) { return goodbyeNote }
        if contains(text, hangUp) || contains(text, rude) || contains(text, request) { return nil }
        return Self.text(band(for: line, seed: seed))
    }

    static func kind(of line: String) -> LineKind {
        let text = " " + line.lowercased() + " "
        if contains(text, advice) { return .advice }
        let words = line.split(whereSeparator: { $0.isWhitespace }).count
        if words >= 14 || contains(text, news) { return .news }
        return .other
    }

    static func band(for line: String, seed: String) -> Band {
        let (first, second) = draws(seed)
        let picked = pick(weights(kind(of: line)), first)
        // A bare reaction to a question would ignore it: redraw.
        if picked == .bare, line.trimmingCharacters(in: .whitespacesAndNewlines).hasSuffix("?") {
            return second < 0.6 ? .short : .mid
        }
        return picked
    }

    private static func pick(_ weights: [Double], _ draw: Double) -> Band {
        var total = 0.0
        for (band, weight) in zip(Band.allCases, weights) {
            total += weight
            if draw < total { return band }
        }
        return .long
    }

    /// Two independent draws in [0, 1) from SHA-256 of the seed.
    static func draws(_ seed: String) -> (Double, Double) {
        let digest = Array(SHA256.hash(data: Data(seed.utf8)))
        func unit(_ bytes: ArraySlice<UInt8>) -> Double {
            let value = bytes.reduce(UInt64(0)) { $0 << 8 | UInt64($1) }
            return Double(value >> 11) / Double(UInt64(1) << 53)
        }
        return (unit(digest[0..<8]), unit(digest[8..<16]))
    }

    private static func contains(_ text: String, _ phrases: [String]) -> Bool {
        phrases.contains { phrase in
            // Whole-word match for single words, so "bye" is not "maybe".
            phrase.contains(" ") ? text.contains(phrase) : text.range(
                of: "\\b\(NSRegularExpression.escapedPattern(for: phrase))\\b", options: .regularExpression) != nil
        }
    }
}

/// The one gate a persona utterance passes before it starts a turn with no
/// press of Send. Every fact is read at the moment of sending. It is separate
/// from `VoiceCallAutoSubmitGate`, which stays the only gate for normal mode.
enum VoiceCallPersonaSubmitGate {
    struct Facts: Equatable, Sendable {
        var personaOn: Bool
        var callEnabled: Bool
        /// The chat is the one persona mode was started on.
        var personaChat: Bool
        /// That chat is still the selected one.
        var selected: Bool
        /// The turn will run with no tools (the persona plan applies).
        var toolsOff: Bool
        var approvalPending: Bool
        var turnBusy: Bool
        /// A model is loaded and nothing else holds the lane.
        var canRun: Bool
        var text: String
    }

    static func permits(_ facts: Facts) -> Bool {
        facts.personaOn && facts.callEnabled && facts.personaChat && facts.selected && facts.toolsOff
            && !facts.approvalPending && !facts.turnBusy && facts.canRun
            && !facts.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }
}
