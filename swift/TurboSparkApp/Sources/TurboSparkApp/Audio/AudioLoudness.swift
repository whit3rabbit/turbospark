import AVFoundation
import Foundation

/// Integrated loudness after ITU-R BS.1770-4, for the export's opt-in
/// "Match loudness". Every channel weighs 1 (the standard's L, R and C
/// weight); exports are mono or stereo in practice, and the standard's
/// surround weights would need a channel layout the library does not keep.
enum AudioLoudness {
    /// Streaming music services play near -14 to -16 LUFS; -16 leaves room
    /// for the peak ceiling on dense mixes.
    static let exportTarget = -16.0
    /// Sample peak after leveling, in dBFS. A true-peak meter would need
    /// oversampling; 1 dB of headroom covers most inter-sample overs.
    static let exportCeiling = -1.0

    /// One biquad, transposed direct form II, in Double.
    struct Biquad {
        let b0, b1, b2, a1, a2: Double
        var z1 = 0.0, z2 = 0.0

        mutating func step(_ x: Double) -> Double {
            let y = b0 * x + z1
            z1 = b1 * x - a1 * y + z2
            z2 = b2 * x - a2 * y
            return y
        }
    }

    /// The K-weighting pair at `sampleRate`. The analog prototypes are the
    /// ones libebur128 fits to the standard: at 48 kHz they give BS.1770's
    /// published coefficients, and they move correctly to other rates.
    static func kWeighting(sampleRate: Double) -> (shelf: Biquad, highPass: Biquad) {
        var k = tan(Double.pi * 1681.974450955533 / sampleRate)
        var q = 0.7071752369554196
        let vh = pow(10, 3.999843853973347 / 20)
        let vb = pow(vh, 0.4996667741545416)
        var a0 = 1 + k / q + k * k
        let shelf = Biquad(b0: (vh + vb * k / q + k * k) / a0, b1: 2 * (k * k - vh) / a0,
                           b2: (vh - vb * k / q + k * k) / a0,
                           a1: 2 * (k * k - 1) / a0, a2: (1 - k / q + k * k) / a0)
        k = tan(Double.pi * 38.13547087602444 / sampleRate)
        q = 0.5003270373238773
        a0 = 1 + k / q + k * k
        let highPass = Biquad(b0: 1, b1: -2, b2: 1, a1: 2 * (k * k - 1) / a0, a2: (1 - k / q + k * k) / a0)
        return (shelf, highPass)
    }

    /// Feeds interleaved PCM in order; `integrated` gates 400 ms blocks
    /// that overlap by 75%.
    struct Meter {
        let channels: Int
        private var filters: [(shelf: Biquad, highPass: Biquad)]
        private let hop: Int
        private var hopFill = 0
        private var hopSum = 0.0
        /// Sum over channels of each 100 ms hop's K-weighted squares.
        private var hops: [Double] = []
        private(set) var peak: Float = 0

        init(sampleRate: Double, channels: Int) {
            self.channels = max(1, channels)
            filters = Array(repeating: AudioLoudness.kWeighting(sampleRate: sampleRate), count: self.channels)
            hop = max(1, Int((sampleRate / 10).rounded()))
        }

        mutating func add(interleaved samples: [Float]) {
            let frames = samples.count / channels
            for frame in 0..<frames {
                var square = 0.0
                for channel in 0..<channels {
                    let sample = samples[frame * channels + channel]
                    // A non-finite sample would poison every later block.
                    let value = sample.isFinite ? sample : 0
                    peak = max(peak, abs(value))
                    var y = filters[channel].shelf.step(Double(value))
                    y = filters[channel].highPass.step(y)
                    square += y * y
                }
                hopSum += square
                hopFill += 1
                if hopFill == hop {
                    hops.append(hopSum)
                    hopSum = 0
                    hopFill = 0
                }
            }
        }

        /// LUFS, or nil when no block passes the -70 LUFS gate (silence or
        /// under 400 ms). A trailing partial hop is left out, as the
        /// standard's block grid leaves it.
        var integrated: Double? {
            guard hops.count >= 4 else { return nil }
            let blockFrames = Double(4 * hop)
            // One typed sum, not four terms in a closure: Xcode 16.4 cannot
            // type-check that expression in time.
            let blocks: [Double] = (0...(hops.count - 4)).map { (start: Int) -> Double in
                let block: ArraySlice<Double> = hops[start..<(start + 4)]
                return block.reduce(0, +) / blockFrames
            }
            func loudness(_ meanSquare: Double) -> Double { -0.691 + 10 * log10(meanSquare) }
            let absolute = blocks.filter { $0 > 0 && loudness($0) > -70 }
            guard !absolute.isEmpty else { return nil }
            let relative = loudness(absolute.reduce(0, +) / Double(absolute.count)) - 10
            let gated = absolute.filter { loudness($0) > relative }
            guard !gated.isEmpty else { return nil }
            return loudness(gated.reduce(0, +) / Double(gated.count))
        }
    }

    /// The linear gain that brings `integrated` to `target`, lowered so the
    /// sample peak stays at `ceiling`. Silence keeps gain 1.
    static func gain(integrated: Double?, peak: Float, target: Double = exportTarget,
                     ceiling: Double = exportCeiling) -> Float {
        guard let integrated, integrated.isFinite, peak > 0, peak.isFinite else { return 1 }
        let wanted = pow(10, (target - integrated) / 20)
        let allowed = pow(10, ceiling / 20) / Double(peak)
        return Float(min(wanted, allowed))
    }

    /// Measures `source`, then writes it at the export's loudness to
    /// `destination` as the same float WAV. Two passes in 1 s blocks, so a
    /// long recording is never held whole.
    static func level(from source: URL, to destination: URL, cancel: () throws -> Void = {}) throws {
        let input = try AVAudioFile(forReading: source, commonFormat: .pcmFormatFloat32, interleaved: true)
        let format = input.processingFormat
        let channels = Int(format.channelCount)
        let block = AVAudioFrameCount(max(1, format.sampleRate.rounded()))
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: block) else {
            throw AudioMediaIO.MediaError.conversion
        }
        func samples() -> [Float] {
            guard let data = buffer.floatChannelData?[0] else { return [] }
            return Array(UnsafeBufferPointer(start: data, count: Int(buffer.frameLength) * channels))
        }

        var meter = Meter(sampleRate: format.sampleRate, channels: channels)
        while input.framePosition < input.length {
            try cancel()
            try input.read(into: buffer, frameCount: block)
            if buffer.frameLength == 0 { break }
            meter.add(interleaved: samples())
        }
        let scale = gain(integrated: meter.integrated, peak: meter.peak)

        input.framePosition = 0
        let output = try AVAudioFile(forWriting: destination, settings: input.fileFormat.settings,
                                     commonFormat: .pcmFormatFloat32, interleaved: true)
        do {
            while input.framePosition < input.length {
                try cancel()
                try input.read(into: buffer, frameCount: block)
                if buffer.frameLength == 0 { break }
                if let data = buffer.floatChannelData?[0] {
                    for index in 0..<(Int(buffer.frameLength) * channels) { data[index] *= scale }
                }
                try output.write(from: buffer)
            }
        } catch {
            try? FileManager.default.removeItem(at: destination)
            throw error
        }
    }
}
