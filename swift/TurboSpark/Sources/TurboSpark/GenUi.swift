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

    private static func encodeState(_ state: [String: JSONValue]) throws -> String {
        let data = try JSONEncoder().encode(state)
        guard let text = String(data: data, encoding: .utf8) else {
            throw TurboSparkError(code: .json, message: "state did not encode as UTF-8")
        }
        return text
    }
}

/// What `ts_genui_render` reports.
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

    /// Errors that are not warnings. A card can still render with these: a
    /// bad component is dropped and the rest draws.
    public var blockingErrors: [GenUiLangError] { errors.filter { $0.severity != "warning" } }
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
