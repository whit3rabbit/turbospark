import Foundation
import TurboSpark

/// Local title generation isolated from the chat's visible turn output.
enum AppTitleGeneration {
    static let titleCharacterLimit = 80
    static let maxNewTokens: UInt32 = 64
    /// Budget for a model that thinks before it answers: the thinking is
    /// spent from the same cap as the title.
    static let reasoningMaxNewTokens: UInt32 = 512
    /// Longest prefix of the first message sent to the title prompt.
    static let promptCharacterLimit = 2_000

    /// Returns nil when the model thinks although `.off` was asked for.
    typealias Completion = ([ChatMessage], GenerateOptions) async throws -> String?

    /// Runs a small plain-text completion on the already-loaded local session.
    /// Failures and unusable output are auxiliary and therefore return nil.
    static func generateTitle(
        session: TurboSparkSession,
        firstUserMessage: String
    ) async -> String? {
        // The checkpoint's own lowest level, because a template raises on one
        // it does not accept.
        let lowestReasoning = session.info.reasoningEfforts.first { $0 != .off } ?? .low
        return await generateTitle(
            firstUserMessage: firstUserMessage, lowestReasoning: lowestReasoning
        ) { messages, options in
            var response = ""
            for try await event in session.generate(messages, options: options) {
                try Task.checkCancellation()
                switch event {
                case .content(let chunk): response += chunk
                // Leaving the stream cancels the generation.
                case .reasoning where options.reasoning == .off: return nil
                default: break
                }
            }
            return response
        }
    }

    /// Completion injection exercises prompt settings and failure handling
    /// without loading a model. Production calls use the local-session overload.
    static func generateTitle(
        firstUserMessage: String,
        lowestReasoning: GenerateOptions.Reasoning = .low,
        completion: Completion
    ) async -> String? {
        let messages = [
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

        do {
            var reply = try await completion(messages, options)
            if reply == nil {
                // Muse Glimmer's template cannot turn thinking off. It reads
                // `.off` as its default effort, which for 1.5 is the highest,
                // so the small cap ends inside the thinking and no title is
                // ever written.
                options.reasoning = lowestReasoning
                options.maxNewTokens = reasoningMaxNewTokens
                reply = try await completion(messages, options)
            }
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
        guard !candidate.isEmpty else { return nil }

        guard candidate.caseInsensitiveCompare(normalizedMessage) != .orderedSame else {
            return nil
        }

        return String(candidate.prefix(titleCharacterLimit))
    }

    private static func normalizedLine(_ text: String) -> String {
        text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }
}
