import Foundation
import TurboSpark

/// A finished chat request and its reply, so a title can be asked for on top.
struct AppTitleTurn {
    let chatID: UUID
    /// The session that ran it. Not held, because a session is a loaded model.
    let sessionID: ObjectIdentifier
    let messages: [ChatMessage]
    let reply: String
    let options: GenerateOptions

    /// The chat as the engine last read it, then the question. Nil when the
    /// turn left no text, or carries images, which the engine never reuses.
    var titleRequest: [ChatMessage]? {
        guard !reply.isEmpty, messages.allSatisfy(\.images.isEmpty) else { return nil }
        var request = messages
        // A reply continued past the output limit already ends the request.
        if let last = request.last, last.role == .assistant, last.toolCalls.isEmpty {
            request[request.count - 1].content += reply
        } else {
            request.append(.assistant(reply))
        }
        return request + [.user(AppTitleGeneration.inChatRequest)]
    }
}

/// Local title generation isolated from the chat's visible turn output.
enum AppTitleGeneration {
    static let titleCharacterLimit = 80
    static let maxNewTokens: UInt32 = 64
    /// Longest prefix of the first message sent to the title prompt.
    static let promptCharacterLimit = 2_000

    static let inChatRequest = """
        Write a short, descriptive title for this conversation.
        Return only the title as plain text on one line. Do not add quotes or explanation, \
        and do not call tools.
        """

    typealias Completion = ([ChatMessage], GenerateOptions) async throws -> String

    /// Runs a small plain-text completion on the already-loaded local session.
    /// Failures and unusable output are auxiliary and therefore return nil.
    ///
    /// A session keeps one processed prompt. A separate title request replaces
    /// the chat's, and the next message then waits for the whole chat to be
    /// read again: over a minute on Muse Glimmer 1.5. Asked as part of the
    /// chat, the title keeps it. That needs an engine that can step back to
    /// where the title question began; elsewhere it would only make the title
    /// request longer.
    static func generateTitle(
        session: TurboSparkSession,
        firstUserMessage: String,
        turn: AppTitleTurn? = nil
    ) async -> String? {
        let usable = session.info.prefixRewind == true
            && turn?.sessionID == ObjectIdentifier(session)
        return await generateTitle(
            firstUserMessage: firstUserMessage, turn: usable ? turn : nil
        ) { messages, options in
            var response = ""
            for try await event in session.generateAnswer(messages, options: options) {
                try Task.checkCancellation()
                if case .content(let chunk) = event {
                    response += chunk
                }
            }
            return response
        }
    }

    /// Completion injection exercises prompt settings and failure handling
    /// without loading a model. Production calls use the local-session overload.
    static func generateTitle(
        firstUserMessage: String,
        turn: AppTitleTurn? = nil,
        completion: Completion
    ) async -> String? {
        var messages = [
            ChatMessage.system("""
                Create a short, descriptive title for this conversation.
                Return only the title as plain text on one line. Do not add quotes or explanation.
                """),
            // A title needs the opening, not a pasted 30K-token file; the full
            // text would be prefilled again just to produce a few words.
            ChatMessage.user(firstUserMessage.count > promptCharacterLimit
                ? String(firstUserMessage.prefix(promptCharacterLimit)) + "..."
                : firstUserMessage),
        ]
        var options = GenerateOptions()
        options.reasoning = .off
        options.temperature = 0.2
        options.maxNewTokens = maxNewTokens
        if let turn, let request = turn.titleRequest {
            messages = request
            // Both are written into the prompt, so changing either one would
            // give up the text this is meant to keep.
            options.tools = turn.options.tools
            options.reasoning = turn.options.reasoning
            if options.reasoning != .off { options.maxNewTokens += AppAnswerStream.thinkingTokens }
        }

        do {
            let reply = try await completion(messages, options)
            return candidateTitle(from: firstUserMessage, replyHint: reply)
        } catch {
            return nil
        }
    }

    /// Returns a normalized, bounded candidate unless it is empty or merely
    /// repeats the entire first user message.
    static func candidateTitle(from firstUserMessage: String, replyHint: String?) -> String? {
        guard let replyHint else { return nil }

        let normalizedMessage = normalizedLine(firstUserMessage)
        let normalizedReply = normalizedLine(replyHint)
        guard normalizedReply.caseInsensitiveCompare(normalizedMessage) != .orderedSame else {
            return nil
        }

        guard let firstLine = replyHint
            .components(separatedBy: .newlines)
            .first(where: { !$0.split(whereSeparator: \.isWhitespace).isEmpty })
        else { return nil }

        let candidate = normalizedLine(firstLine)
        // A chat's own instructions can make it answer with a card or a tool
        // call written as text. The placeholder is the better title then.
        guard !candidate.isEmpty,
            !["```", "<", "{"].contains(where: candidate.hasPrefix)
        else { return nil }

        guard candidate.caseInsensitiveCompare(normalizedMessage) != .orderedSame else {
            return nil
        }

        return String(candidate.prefix(titleCharacterLimit))
    }

    private static func normalizedLine(_ text: String) -> String {
        text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }
}
