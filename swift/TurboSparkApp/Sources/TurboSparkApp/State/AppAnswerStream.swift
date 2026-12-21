import Foundation
import TurboSpark

/// `generate` for the app's own helper requests (titles, summaries, verdicts),
/// which ask for reasoning `.off` under a small cap and read only `.content`.
///
/// Some templates cannot turn thinking off. Muse Glimmer's reads `.off` as its
/// default effort, which for 1.5 is the highest, so the cap ends inside the
/// thinking and the helper gets no answer. When a model starts thinking
/// although `.off` was asked for, that request is stopped and sent once more at
/// the checkpoint's lowest level, with room to think on top of the caller's
/// cap. A model that honors `.off` sees the one request it always did.
///
/// The retry pays for the prompt twice, which on Muse Glimmer is over a minute
/// for a long one, so a session that was seen thinking skips the first request
/// from then on.
enum AppAnswerStream {
    typealias Events = AsyncThrowingStream<GenerationEvent, Error>
    typealias Generate = @Sendable ([ChatMessage], GenerateOptions) -> Events

    /// Added to the caller's cap on the second request, because thinking is
    /// spent from the same cap as the answer.
    static let thinkingTokens: UInt32 = 512

    /// `generate` is injected so tests can script a model that always thinks.
    static func make(
        _ messages: [ChatMessage], options: GenerateOptions,
        lowestReasoning: GenerateOptions.Reasoning, alwaysThinks: Bool = false,
        onThinking: @escaping @Sendable () -> Void = {}, generate: @escaping Generate
    ) -> Events {
        Events { continuation in
            let task = Task {
                do {
                    let wantsNone = options.reasoning == .off
                    if !(wantsNone && alwaysThinks) {
                        guard try await forward(generate(messages, options), stopAtThinking: wantsNone, to: continuation)
                        else { return continuation.finish() }
                        onThinking()
                    }
                    var retry = options
                    retry.reasoning = lowestReasoning
                    retry.maxNewTokens += thinkingTokens
                    _ = try await forward(generate(messages, retry), stopAtThinking: false, to: continuation)
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// True when it left the stream at the first thinking event, which cancels
    /// that generation. Never after content: the caller already has part of an
    /// answer, and a second request would append another one to it.
    private static func forward(
        _ events: Events, stopAtThinking: Bool, to continuation: Events.Continuation
    ) async throws -> Bool {
        var answered = false
        for try await event in events {
            try Task.checkCancellation()
            switch event {
            case .reasoning where stopAtThinking && !answered: return true
            case .content: answered = true
            default: break
            }
            continuation.yield(event)
        }
        return false
    }
}

/// Sessions seen thinking under `.off`. Weak: a closed model is forgotten.
private final class AlwaysThinkingSessions: @unchecked Sendable {
    static let shared = AlwaysThinkingSessions()
    private let lock = NSLock()
    private let sessions = NSHashTable<TurboSparkSession>.weakObjects()

    func contains(_ session: TurboSparkSession) -> Bool { lock.withLock { sessions.contains(session) } }
    func insert(_ session: TurboSparkSession) { lock.withLock { sessions.add(session) } }
}

extension TurboSparkSession {
    /// See `AppAnswerStream`.
    func generateAnswer(_ messages: [ChatMessage], options: GenerateOptions) -> AppAnswerStream.Events {
        // The checkpoint's own lowest level, because a template raises on one
        // it does not accept.
        let lowest = info.reasoningEfforts.first { $0 != .off } ?? .low
        return AppAnswerStream.make(
            messages, options: options, lowestReasoning: lowest,
            // The template already says so when it offers no `.off`. The rest
            // are found out by the first request.
            alwaysThinks: !info.reasoningEfforts.contains(.off)
                || AlwaysThinkingSessions.shared.contains(self),
            onThinking: { [self] in AlwaysThinkingSessions.shared.insert(self) },
            generate: { [self] in generate($0, options: $1) })
    }
}
