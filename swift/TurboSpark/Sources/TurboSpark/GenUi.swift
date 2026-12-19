import CTurboSpark
import Foundation

/// Generative UI cards: OpenUI Lang programs evaluated against the component
/// library compiled into the Rust side (`ts_genui_*`). Model-free and
/// session-free; safe to call from any thread.
///
/// Nothing here runs an action, fetches, or calls a tool. Button actions come
/// back as data in the tree and the host decides what each one may do.
public enum GenUi {
    /// The system prompt section that teaches a model the card components.
    public static func systemPrompt() throws -> String {
        try takeString { ts_genui_system_prompt($0) }
    }

    /// Renders an OpenUI Lang program (a fence body, or a whole reply).
    ///
    /// - Parameters:
    ///   - isFinal: false while the text is still streaming; errors that
    ///     depend on the end of the text are held back.
    ///   - state: `$name` values the person set. Only names the program
    ///     declares or reads are applied.
    public static func render(_ text: String, isFinal: Bool, state: [String: JSONValue] = [:]) throws -> GenUiRender {
        let stateJSON: String? = state.isEmpty ? nil : try encodeState(state)
        // `withOptionalCString` takes a non-throwing body, so the call's error
        // travels out as a Result.
        let json: Result<String, Error> = text.withCString { textPtr in
            withOptionalCString(stateJSON) { statePtr in
                Result { try takeString { ts_genui_render(textPtr, isFinal, statePtr, $0) } }
            }
        }
        return try decode(GenUiRender.self, from: json.get())
    }

    // MARK: - The `ui` card library

    /// The system prompt section for the 24 `ui` components. The functions
    /// above keep the older library, for `openui-lang` fences in saved chats.
    public static func cardsSystemPrompt() throws -> String {
        try takeString { ts_genui_cards_system_prompt($0) }
    }

    /// As `render`, against the `ui` library. `environment` is the clock and
    /// time zone its date functions read; nil makes them report an error.
    public static func renderCard(
        _ text: String, isFinal: Bool, state: [String: JSONValue] = [:], environment: GenUiEnvironment? = .current()
    ) throws -> GenUiRender {
        let stateJSON: String? = state.isEmpty ? nil : try encodeState(state)
        let json: Result<String, Error> = text.withCString { textPtr in
            withOptionalCString(stateJSON) { statePtr in
                withOptionalCString(environment?.json) { envPtr in
                    Result { try takeString { ts_genui_cards_render(textPtr, isFinal, statePtr, envPtr, $0) } }
                }
            }
        }
        return try decode(GenUiRender.self, from: json.get())
    }

    /// The message that asks a model to fix its finished card, or nil when
    /// nothing is wrong. Written for the model; never show it to the person.
    public static func repairPrompt(_ text: String, environment: GenUiEnvironment? = .current()) throws -> String? {
        let prompt: Result<String, Error> = text.withCString { textPtr in
            withOptionalCString(environment?.json) { envPtr in
                Result { try takeString { ts_genui_cards_repair_prompt(textPtr, envPtr, $0) } }
            }
        }
        let out = try prompt.get()
        return out.isEmpty ? nil : out
    }

    /// The card after the model's answer to `repairPrompt`, or nil when the
    /// answer is no better than the card it has.
    public static func applyRepair(
        _ text: String, reply: String, environment: GenUiEnvironment? = .current()
    ) throws -> String? {
        let card: Result<String, Error> = text.withCString { textPtr in
            reply.withCString { replyPtr in
                withOptionalCString(environment?.json) { envPtr in
                    Result { try takeString { ts_genui_cards_apply_repair(textPtr, replyPtr, envPtr, $0) } }
                }
            }
        }
        let out = try card.get()
        return out.isEmpty ? nil : out
    }

    private static func encodeState(_ state: [String: JSONValue]) throws -> String {
        let data = try JSONEncoder().encode(state)
        guard let text = String(data: data, encoding: .utf8) else {
            throw TurboSparkError(code: .json, message: "state did not encode as UTF-8")
        }
        return text
    }
}

/// The person's clock and time zone, for the date functions of the `ui`
/// library. The Rust side has no clock of its own.
public struct GenUiEnvironment: Sendable, Equatable {
    public let json: String

    public init(now: Date, timeZone: TimeZone) {
        let offsets = Self.offsets(timeZone, around: now)
            .map { "[\(Int64($0.from * 1_000)),\($0.minutes)]" }
            .joined(separator: ",")
        json = "{\"nowMs\":\(Int64(now.timeIntervalSince1970 * 1_000)),\"offsets\":[\(offsets)]}"
    }

    public static func current() -> GenUiEnvironment {
        GenUiEnvironment(now: Date(), timeZone: .current)
    }

    /// The zone's offsets over 50 years each way. Dates before that use the
    /// first offset, dates after it the last.
    private static func offsets(_ zone: TimeZone, around now: Date) -> [(from: Double, minutes: Int)] {
        let span: TimeInterval = 50 * 366 * 86_400
        // Rounded to a year, so the cached list is the same all year.
        let year = (now.timeIntervalSince1970 / 31_557_600).rounded(.down) * 31_557_600
        let key = "\(zone.identifier)|\(year)"
        cacheLock.lock()
        defer { cacheLock.unlock() }
        if let cached = cache[key] { return cached }
        var at = Date(timeIntervalSince1970: year - span)
        let end = Date(timeIntervalSince1970: year + span)
        var out = [(from: at.timeIntervalSince1970, minutes: zone.secondsFromGMT(for: at) / 60)]
        while out.count < 900, let next = zone.nextDaylightSavingTimeTransition(after: at), next > at, next < end {
            out.append((next.timeIntervalSince1970.rounded(.up), zone.secondsFromGMT(for: next.addingTimeInterval(1)) / 60))
            at = next
        }
        cache = [key: out]
        return out
    }

    private static let cacheLock = NSLock()
    nonisolated(unsafe) private static var cache: [String: [(from: Double, minutes: Int)]] = [:]
}

/// What `ts_genui_render` and `ts_genui_cards_render` report.
public struct GenUiRender: Decodable, Sendable, Equatable {
    /// The card tree (`{"type", "props"}` nodes), or nil when nothing renders yet.
    public let root: JSONValue?
    /// Errors written for the model. Never show `message` or `hint` to the person.
    public let errors: [GenUiLangError]
    public let unresolved: [String]
    public let orphans: [String]
    /// The text ended inside an unclosed string or bracket.
    public let incomplete: Bool
    /// Every `$name` the program declares or reads, after the person's values.
    public let state: [String: JSONValue]
    /// What the parser dropped or cut without an error: `(1 + $r)^3` renders
    /// as `1 + $r`. Written for the model, like `errors`.
    public let diagnostics: [GenUiDiagnostic]

    /// Errors that are not warnings. A card can still render with these: a
    /// bad component is dropped and the rest draws.
    public var blockingErrors: [GenUiLangError] { errors.filter { $0.severity != "warning" } }

    /// Parts of the program that were left out or misread, so something on
    /// the card may be missing or wrong.
    public var hasProblems: Bool {
        !blockingErrors.isEmpty || !unresolved.isEmpty || diagnostics.contains { $0.severity == "error" }
    }
}

/// Text the parser ignored.
public struct GenUiDiagnostic: Decodable, Sendable, Equatable {
    public let code: String
    public let severity: String
    public let statementId: String?
    public let text: String
    public let message: String
    public let hint: String?

    /// A one-line form for feeding back to the model.
    public var modelFeedback: String {
        var line = "[\(code)]"
        if let statementId { line += " \(statementId)" }
        line += ": \(message)"
        if !text.isEmpty { line += ": " + text.replacingOccurrences(of: "\n", with: " ") }
        if let hint { line += " (\(hint))" }
        return line
    }
}

/// One OpenUI Lang error (spec section 8.3).
public struct GenUiLangError: Decodable, Sendable, Equatable {
    public let source: String
    public let code: String
    public let statementId: String?
    public let component: String?
    public let path: String?
    public let message: String
    public let hint: String?
    public let severity: String?

    /// A one-line form for feeding back to the model.
    public var modelFeedback: String {
        var line = "[\(code)]"
        if let statementId { line += " \(statementId)" }
        if let path { line += " \(path)" }
        line += ": \(message)"
        if let hint { line += " (\(hint))" }
        return line
    }
}
