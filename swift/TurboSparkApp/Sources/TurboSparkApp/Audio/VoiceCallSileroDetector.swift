import Foundation

/// The speech probability of one 256 ms block (4096 samples at 16 kHz).
/// Called in order, one block at a time: the model carries state across.
protocol VoiceCallSpeechProbability: AnyObject, Sendable {
    func probability(_ chunk: [Float]) async throws -> Float
}

/// A streaming Silero detector behind the call's synchronous detector seam.
///
/// `process` buffers 256 ms blocks and hands them to one serial task; the
/// probabilities that came back since the last call are turned into edges
/// on the next call (the call feeds a block every 100 ms, so an edge is at
/// most one model call plus one feed late). Time is counted in samples, as
/// in the energy detector.
///
/// If the model throws, the detector switches to the energy detector for
/// the rest of the call: a broken VAD must not leave the call deaf.
final class VoiceCallSileroDetector: VoiceCallSpeechDetecting {
    static let chunkSamples = FluidAudioSileroProbability.chunkSamples
    /// Silero's documented default threshold; the release threshold sits
    /// 0.15 below it, as in Silero's own streaming iterator.
    static let threshold: Float = 0.5
    static let releaseGap: Float = 0.15

    /// Probabilities handed back by the consumer task, tagged with the
    /// generation they were computed for so a reset drops stale ones.
    private final class Results: @unchecked Sendable {
        private let lock = NSLock()
        private var values: [(generation: Int, probability: Float)] = []
        private var failed = false
        func add(_ generation: Int, _ probability: Float) { lock.withLock { values.append((generation, probability)) } }
        func fail() { lock.withLock { failed = true } }
        var hasFailed: Bool { lock.withLock { failed } }
        func take(_ generation: Int) -> [Float] {
            lock.withLock {
                let mine = values.filter { $0.generation == generation }.map(\.probability)
                values.removeAll()
                return mine
            }
        }
    }

    private let results = Results()
    private let silenceSamples: Int
    let endSilenceSeconds: Double
    private var fallback: VoiceCallEnergyDetector
    private var pending: [Float] = []
    private var generation = 0
    private var inSpeech = false
    private var quiet = 0
    private let input: AsyncStream<(Int, [Float])>.Continuation
    private let consumer: Task<Void, Never>

    init(source: VoiceCallSpeechProbability, silenceSeconds: Double = VoiceCallEndpointer.sentenceEndSeconds) {
        silenceSamples = Int(silenceSeconds * 16_000)
        endSilenceSeconds = silenceSeconds
        var tuning = VoiceCallEnergyDetector.Tuning()
        tuning.silenceSeconds = silenceSeconds
        fallback = VoiceCallEnergyDetector(tuning: tuning)
        let (stream, continuation) = AsyncStream<(Int, [Float])>.makeStream()
        input = continuation
        let results = self.results
        consumer = Task.detached(priority: .userInitiated) {
            for await (generation, chunk) in stream {
                do {
                    results.add(generation, try await source.probability(chunk))
                } catch {
                    results.fail()
                    return
                }
            }
        }
    }

    deinit {
        input.finish()
        consumer.cancel()
    }

    /// The model failed and the energy detector took over for this call.
    var usesFallback: Bool { results.hasFailed }

    func reset() {
        generation += 1
        pending.removeAll(keepingCapacity: true)
        inSpeech = false
        quiet = 0
        _ = results.take(generation)
        fallback.reset()
    }

    func process(_ samples: [Float], onsetScale: Float) -> [VoiceCallSpeechEvent] {
        if usesFallback { return fallback.process(samples, onsetScale: onsetScale) }
        pending.append(contentsOf: samples)
        while pending.count >= Self.chunkSamples {
            input.yield((generation, Array(pending.prefix(Self.chunkSamples))))
            pending.removeFirst(Self.chunkSamples)
        }
        return edges(results.take(generation), onsetScale: onsetScale)
    }

    /// Hysteresis over block probabilities. A raised `onsetScale` (the reply
    /// is playing) raises the onset threshold toward 1.
    func edges(_ probabilities: [Float], onsetScale: Float) -> [VoiceCallSpeechEvent] {
        let onset = min(0.95, Self.threshold * max(1, onsetScale))
        let release = Self.threshold - Self.releaseGap
        var events: [VoiceCallSpeechEvent] = []
        for probability in probabilities {
            if inSpeech {
                if probability >= release {
                    quiet = 0
                } else {
                    quiet += Self.chunkSamples
                    if quiet >= silenceSamples {
                        inSpeech = false
                        quiet = 0
                        events.append(.speechEnded)
                    }
                }
            } else if probability >= onset {
                inSpeech = true
                quiet = 0
                events.append(.speechStarted)
            }
        }
        return events
    }
}
