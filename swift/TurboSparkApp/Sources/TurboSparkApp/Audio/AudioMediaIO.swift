import AVFoundation
import Foundation

struct AudioCaptureChunk: Sendable {
    var wav: Data
    var sampleRate: Double
    var channels: Int
    var frameCount: Int64
    var offset: Double
    var source: String
}

enum AudioMediaIO {
    enum MediaError: LocalizedError {
        case invalidPCM, tooLong, conversion, noAudio, overlappingChunks
        var errorDescription: String? {
            switch self {
            case .invalidPCM: return AppStrings.localized("Audio samples or their format are invalid. Choose another audio file.")
            case .tooLong: return AppStrings.localized("This audio window is too large. Process the recording in smaller sections.")
            case .conversion: return AppStrings.localized("The audio format could not be converted. Try a WAV or M4A file.")
            case .noAudio: return AppStrings.localized("There is no audio to play or export.")
            case .overlappingChunks: return AppStrings.localized("Saved chunks from the same source overlap. Export each track separately.")
            }
        }
    }

    /// The same bounded Float WAV representation is used for capture and model output.
    static func wav(samples: [Float], sampleRate: Double, channels: Int) throws -> Data {
        guard sampleRate.isFinite, (8_000...192_000).contains(sampleRate),
              channels > 0, channels <= 8, samples.count % channels == 0,
              samples.count <= (Int(UInt32.max) - 36) / 4,
              samples.allSatisfy(\.isFinite) else { throw MediaError.invalidPCM }
        var data = Data(capacity: 44 + samples.count * 4)
        func append<T: FixedWidthInteger>(_ value: T) {
            var bytes = value.littleEndian
            withUnsafeBytes(of: &bytes) { data.append(contentsOf: $0) }
        }
        data.append(contentsOf: "RIFF".utf8); append(UInt32(36 + samples.count * 4))
        data.append(contentsOf: "WAVEfmt ".utf8); append(UInt32(16))
        append(UInt16(3)); append(UInt16(channels)); append(UInt32(sampleRate.rounded()))
        append(UInt32(sampleRate.rounded()) * UInt32(channels * 4))
        append(UInt16(channels * 4)); append(UInt16(32))
        data.append(contentsOf: "data".utf8); append(UInt32(samples.count * 4))
        for sample in samples { append(sample.bitPattern) }
        return data
    }

    static func importFile(_ url: URL, cancel: () throws -> Void = {}, consume: (AudioCaptureChunk) throws -> Void) throws {
        try cancel()
        let scope = url.startAccessingSecurityScopedResource()
        defer { if scope { url.stopAccessingSecurityScopedResource() } }
        let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        let format = file.processingFormat
        guard file.length > 0, (8_000...192_000).contains(format.sampleRate),
              (1...8).contains(format.channelCount) else { throw MediaError.invalidPCM }
        let capacity = AVAudioFrameCount(format.sampleRate * 5)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: capacity) else { throw MediaError.conversion }
        while file.framePosition < file.length {
            try Task.checkCancellation(); try cancel()
            let start = file.framePosition
            try file.read(into: buffer, frameCount: capacity)
            guard buffer.frameLength > 0 else { throw MediaError.conversion }
            let samples = try interleavedSamples(buffer)
            try cancel()
            try consume(AudioCaptureChunk(wav: wav(samples: samples, sampleRate: format.sampleRate, channels: Int(format.channelCount)), sampleRate: format.sampleRate, channels: Int(format.channelCount), frameCount: Int64(buffer.frameLength), offset: Double(start) / format.sampleRate, source: "import"))
        }
    }

    static func interleavedSamples(_ buffer: AVAudioPCMBuffer) throws -> [Float] {
        guard buffer.format.commonFormat == .pcmFormatFloat32,
              let pointers = buffer.floatChannelData else { throw MediaError.invalidPCM }
        let count = Int(buffer.frameLength), channels = Int(buffer.format.channelCount)
        guard channels > 0, channels <= 8, count <= 192_000 * 5 else { throw MediaError.tooLong }
        if buffer.format.isInterleaved {
            return Array(UnsafeBufferPointer(start: pointers[0], count: count * channels))
        }
        var samples = [Float](repeating: 0, count: count * channels)
        for channel in 0..<channels {
            for frame in 0..<count { samples[frame * channels + channel] = pointers[channel][frame] }
        }
        return samples
    }

    /// Inference is always a bounded read; entire meetings are never assembled in memory.
    static func readMono16k(_ clips: [AudioLibraryClip], store: ManagedAssetStore = .shared, start: Double, duration: Double, cancel: () throws -> Void = {}) throws -> [Float] {
        try readMono16k(clips, start: start, duration: duration, cancel: cancel, resolve: store.materializedURL(for:))
    }

    static func readMono16k(_ clips: [AudioLibraryClip], start: Double, duration: Double, cancel: () throws -> Void = {}, resolve: (String) throws -> URL) throws -> [Float] {
        guard start.isFinite, start >= 0, duration.isFinite, duration > 0, duration <= 30 else { throw MediaError.tooLong }
        var output: [Float] = []
        output.reserveCapacity(Int(ceil(duration * 16_000)))
        try streamMix(clips, resolve: resolve, sampleRate: 16_000, channels: 1, start: start, duration: duration, cancel: cancel) { samples in output.append(contentsOf: samples) }
        return output
    }

    /// Cloning must retain 24 kHz detail for both the speaker encoder and codec.
    static func readMono24k(_ clips: [AudioLibraryClip], store: ManagedAssetStore = .shared,
                            start: Double, duration: Double, cancel: () throws -> Void = {}) throws -> [Float] {
        try readMono24k(clips, start: start, duration: duration, cancel: cancel, resolve: store.materializedURL(for:))
    }
    static func readMono24k(_ clips: [AudioLibraryClip], start: Double, duration: Double,
                            cancel: () throws -> Void = {}, resolve: (String) throws -> URL) throws -> [Float] {
        guard start.isFinite, start >= 0, duration.isFinite, (1...30).contains(duration) else { throw MediaError.tooLong }
        var samples: [Float] = []
        try streamMix(clips, resolve: resolve, sampleRate: 24_000, channels: 1, start: start, duration: duration, cancel: cancel) {
            samples.append(contentsOf: $0)
        }
        return samples
    }

    /// A take at 48 kHz mono for enhancement, from `start` on, read in 30 s
    /// windows like `readMono16kTake`. 48 kHz is the engine's rate, so the
    /// runtime does not resample it. Clean reference passes the region.
    static func readMono48kTake(_ clips: [AudioLibraryClip], store: ManagedAssetStore, start: Double = 0, duration: Double, limit: Double, cancel: () throws -> Void = {}) throws -> [Float] {
        guard start.isFinite, start >= 0, duration.isFinite, duration > 0, duration <= limit else { throw MediaError.tooLong }
        var output: [Float] = []
        output.reserveCapacity(Int(ceil(duration * 48_000)))
        var read = 0.0
        while read < duration {
            try cancel()
            let window = min(30, duration - read)
            try streamMix(clips, resolve: store.materializedURL(for:), sampleRate: 48_000, channels: 1, start: start + read, duration: window, cancel: cancel) {
                output.append(contentsOf: $0)
            }
            read += 30
        }
        return output
    }

    /// A whole take at 44.1 kHz interleaved stereo for vocal separation, read
    /// in 30 s windows like `readMono48kTake`. 44.1 kHz stereo is the engine's
    /// layout, so the runtime does not resample it; a mono take is upmixed.
    static func readStereo44kTake(_ clips: [AudioLibraryClip], store: ManagedAssetStore, duration: Double, limit: Double, cancel: () throws -> Void = {}) throws -> [Float] {
        try readStereoTake(clips, store: store, sampleRate: 44_100, duration: duration, limit: limit, cancel: cancel)
    }

    /// The same, at `sampleRate`. Restyle reads its source at 48 kHz.
    static func readStereoTake(_ clips: [AudioLibraryClip], store: ManagedAssetStore, sampleRate: Double, duration: Double, limit: Double, cancel: () throws -> Void = {}) throws -> [Float] {
        guard duration.isFinite, duration > 0, duration <= limit else { throw MediaError.tooLong }
        var output: [Float] = []
        output.reserveCapacity(Int(ceil(duration * sampleRate)) * 2)
        var read = 0.0
        while read < duration {
            try cancel()
            let window = min(30, duration - read)
            try streamMix(clips, resolve: store.materializedURL(for:), sampleRate: sampleRate, channels: 2, start: read, duration: window, cancel: cancel) {
                output.append(contentsOf: $0)
            }
            read += 30
        }
        return output
    }

    /// Peaks saved with a generated clip: the transport's bar count.
    static let storedPeakCount = 64

    static func isValidStoredPeaks(_ peaks: [Float]) -> Bool {
        peaks.count <= storedPeakCount && peaks.allSatisfy { $0.isFinite && (0...1).contains($0) }
    }

    /// `count` peaks of interleaved PCM, scaled so the loudest is 1, as
    /// `waveformPeaks` draws them. Non-finite samples are skipped.
    static func peaks(interleaved samples: [Float], channels: Int, count: Int) -> [Float] {
        let frames = channels > 0 ? samples.count / channels : 0
        guard frames > 0, count > 0 else { return [] }
        let buckets = min(count, frames)
        var peaks = [Float](repeating: 0, count: buckets)
        for (index, sample) in samples.prefix(frames * channels).enumerated() where sample.isFinite {
            let bucket = Int(Int64(index / channels) * Int64(buckets) / Int64(frames))
            peaks[bucket] = max(peaks[bucket], abs(sample))
        }
        guard let loudest = peaks.max(), loudest > 0 else { return peaks }
        return peaks.map { $0 / loudest }
    }

    /// The saved overview when it covers the whole item at the asked size:
    /// one clip from the start. Anything else decodes.
    static func storedPeaks(_ clips: [AudioLibraryClip], count: Int) -> [Float]? {
        guard clips.count == 1, let clip = clips.first, clip.offset == 0,
              let peaks = clip.peaks, peaks.count == count, isValidStoredPeaks(peaks) else { return nil }
        return peaks
    }

    /// A playback overview uses the same timeline and mix as playback. Bound the
    /// preview's materialization cost so browsing a long meeting stays cheap.
    static func waveformPeaks(_ clips: [AudioLibraryClip], duration: Double, count: Int,
                              cancel: () throws -> Void = {}, resolve: (String) throws -> URL) throws -> [Float] {
        let pcmBytes = clips.reduce(0.0) { $0 + Double($1.frameCount) * Double($1.channels) * 4 }
        guard !clips.isEmpty, count > 0, duration.isFinite, (0...300).contains(duration),
              pcmBytes > 0, pcmBytes <= 64 * 1024 * 1024 else { return [] }
        let rate = 16_000.0
        let totalFrames = Int((duration * rate).rounded())
        guard totalFrames > 0 else { return [] }
        let channels = clips.map(\.channels).max() ?? 1
        let buckets = min(count, totalFrames)
        var peaks = [Float](repeating: 0, count: buckets)
        var cursor = 0
        try streamMix(clips, resolve: resolve, sampleRate: rate, channels: channels, start: 0, duration: duration, cancel: cancel) { samples in
            for (index, sample) in samples.enumerated() where sample.isFinite {
                let bucket = Int(Int64(cursor + index / channels) * Int64(buckets) / Int64(totalFrames))
                peaks[bucket] = max(peaks[bucket], abs(sample))
            }
            cursor += samples.count / channels
        }
        guard let loudest = peaks.max(), loudest > 0 else { return peaks }
        return peaks.map { $0 / loudest }
    }

    /// Render the common timeline in short blocks. Same-source chunks stay sequential;
    /// overlapping microphone and system tracks are mixed at their captured offsets.
    static func render(_ clips: [AudioLibraryClip], store: ManagedAssetStore = .shared, to url: URL, sampleRate: Double? = nil, cancel: () throws -> Void = {}) throws {
        try cancel()
        guard let first = clips.first else { throw MediaError.noAudio }
        let rate = sampleRate ?? first.sampleRate
        let channels = min(8, clips.map(\.channels).max() ?? 1)
        let duration = clips.map { $0.offset + $0.duration }.max() ?? 0
        guard duration > 0, duration.isFinite, duration <= 86_400 else { throw MediaError.invalidPCM }
        let file = try AVAudioFile(forWriting: url, settings: [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: rate, AVNumberOfChannelsKey: channels, AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsNonInterleaved: false], commonFormat: .pcmFormatFloat32, interleaved: false)
        do {
            try streamMix(clips, resolve: store.materializedURL(for:), sampleRate: rate, channels: channels, start: 0, duration: duration, cancel: cancel) { samples in
                guard let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(samples.count / channels)), let pointers = buffer.floatChannelData else { throw MediaError.conversion }
                buffer.frameLength = buffer.frameCapacity
                for channel in 0..<channels { for frame in 0..<Int(buffer.frameLength) { pointers[channel][frame] = samples[frame * channels + channel] } }
                try file.write(from: buffer)
            }
        } catch {
            try? FileManager.default.removeItem(at: url)
            throw error
        }
    }

    /// Native lossless formats use bounded PCM blocks rather than loading a song at once.
    static func encodeLossless(from source: URL, to destination: URL, preset: AudioExportPreset, cancel: () throws -> Void = {}) throws {
        try cancel()
        guard preset == .flac || preset == .aiff else { throw MediaError.conversion }
        do {
            let input = try AVAudioFile(forReading: source, commonFormat: .pcmFormatFloat32, interleaved: false)
            guard input.length > 0 else { throw MediaError.noAudio }
            var settings: [String: Any] = [
                AVSampleRateKey: input.processingFormat.sampleRate,
                AVNumberOfChannelsKey: input.processingFormat.channelCount
            ]
            if preset == .flac {
                settings[AVFormatIDKey] = kAudioFormatFLAC
                settings[AVEncoderBitDepthHintKey] = 24
            } else {
                settings[AVFormatIDKey] = kAudioFormatLinearPCM
                settings[AVLinearPCMBitDepthKey] = 24
                settings[AVLinearPCMIsFloatKey] = false
                settings[AVLinearPCMIsBigEndianKey] = true
                settings[AVLinearPCMIsNonInterleaved] = false
            }
            let output = try AVAudioFile(forWriting: destination, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
            guard let buffer = AVAudioPCMBuffer(pcmFormat: input.processingFormat, frameCapacity: 16_384) else { throw MediaError.conversion }
            while input.framePosition < input.length {
                try Task.checkCancellation(); try cancel()
                try input.read(into: buffer)
                guard buffer.frameLength > 0 else { throw MediaError.conversion }
                try output.write(from: buffer)
            }
        } catch {
            try? FileManager.default.removeItem(at: destination)
            throw error
        }
    }

    static func commitExport(from source: URL, to target: URL) throws {
        // Copy only completed audio, then atomically replace an existing export.
        let sibling = target.deletingLastPathComponent().appendingPathComponent(".\(UUID().uuidString).\(target.pathExtension)")
        defer { try? FileManager.default.removeItem(at: sibling) }
        try FileManager.default.copyItem(at: source, to: sibling)
        if FileManager.default.fileExists(atPath: target.path) { _ = try FileManager.default.replaceItemAt(target, withItemAt: sibling) }
        else { try FileManager.default.moveItem(at: sibling, to: target) }
    }

    static func encodeM4A(from source: URL, to destination: URL) async throws {
        let asset = AVURLAsset(url: source)
        guard let session = AVAssetExportSession(asset: asset, presetName: AVAssetExportPresetAppleM4A) else { throw MediaError.conversion }
        // The cancel handler runs on another thread while the export is in
        // flight, and `cancelExport` is the one call made from there.
        nonisolated(unsafe) let exporter = session
        exporter.outputURL = destination
        exporter.outputFileType = .m4a
        await withTaskCancellationHandler(operation: { await exporter.export() }, onCancel: { exporter.cancelExport() })
        guard exporter.status == .completed else {
            try? FileManager.default.removeItem(at: destination)
            throw exporter.error ?? MediaError.conversion
        }
    }

    private static func streamMix(_ clips: [AudioLibraryClip], resolve: (String) throws -> URL, sampleRate: Double, channels: Int, start: Double, duration: Double, cancel: () throws -> Void, consume: ([Float]) throws -> Void) throws {
        guard sampleRate.isFinite, (8_000...192_000).contains(sampleRate), (1...8).contains(channels) else { throw MediaError.invalidPCM }
        guard !clips.isEmpty else { throw MediaError.noAudio }
        for clip in clips {
            guard clip.offset.isFinite, clip.offset >= 0, clip.sampleRate.isFinite,
                  (8_000...192_000).contains(clip.sampleRate), clip.frameCount > 0,
                  (1...8).contains(clip.channels) else { throw MediaError.invalidPCM }
        }
        let selected = clips.filter { $0.offset < start + duration && $0.offset + $0.duration > start }.sorted { $0.offset < $1.offset }
        var lastEnd: [String: Double] = [:]
        for clip in selected {
            if let end = lastEnd[clip.source], clip.offset < end - 0.02 { throw MediaError.overlappingChunks }
            lastEnd[clip.source] = clip.offset + clip.duration
        }
        var readers: [UUID: ResampledReader] = [:]
        // Match clip boundaries so floating-point duration error adds no trailing frame.
        let total = Int64((duration * sampleRate).rounded())
        var frame: Int64 = 0
        while frame < total {
            try Task.checkCancellation(); try cancel()
            let count = Int(min(8192, total - frame))
            let from = start + Double(frame) / sampleRate
            let to = from + Double(count) / sampleRate
            var mix = [Float](repeating: 0, count: count * channels)
            for clip in selected where clip.offset < to && clip.offset + clip.duration > from {
                let begin = max(0, Int(((clip.offset - from) * sampleRate).rounded()))
                let end = min(count, Int(((clip.offset + clip.duration - from) * sampleRate).rounded()))
                guard end > begin else { continue }
                let reader: ResampledReader
                if let existing = readers[clip.id] { reader = existing }
                else {
                    try cancel()
                    reader = try ResampledReader(url: resolve(clip.assetReference), sampleRate: sampleRate, channels: channels, start: max(0, from - clip.offset), expected: clip)
                    readers[clip.id] = reader
                }
                let samples = try reader.read(frames: end - begin)
                for index in samples.indices { mix[begin * channels + index] += samples[index] }
            }
            // Keep Float WAV headroom intact. A renderer must not normalize each block
            // independently, which would audibly pump a meeting's volume.
            try cancel()
            try consume(mix)
            frame += Int64(count)
            readers = readers.filter { id, _ in selected.contains { $0.id == id && $0.offset + $0.duration > to } }
        }
    }

    private final class ResampledReader {
        let file: AVAudioFile
        let converter: AVAudioConverter
        let outputFormat: AVAudioFormat
        var ended = false
        init(url: URL, sampleRate: Double, channels: Int, start: Double, expected: AudioLibraryClip) throws {
            file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
            guard file.length == expected.frameCount, file.processingFormat.sampleRate == expected.sampleRate,
                  Int(file.processingFormat.channelCount) == expected.channels else { throw MediaError.invalidPCM }
            file.framePosition = AVAudioFramePosition(min(Double(file.length), (start * file.processingFormat.sampleRate).rounded(.down)))
            guard let output = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: AVAudioChannelCount(channels), interleaved: false), let converter = AVAudioConverter(from: file.processingFormat, to: output) else { throw MediaError.conversion }
            self.converter = converter
            outputFormat = output
            // The default converter channel map selects the left channel.
            // Reference speech and transcription need all recorded channels.
            converter.downmix = channels == 1 && file.processingFormat.channelCount > 1
            converter.primeMethod = .normal
            converter.sampleRateConverterQuality = AVAudioQuality.max.rawValue
        }
        func read(frames: Int) throws -> [Float] {
            guard let output = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: AVAudioFrameCount(frames)) else { throw MediaError.conversion }
            var readError: Error?
            var conversionError: NSError?
            let status = converter.convert(to: output, error: &conversionError) { count, status in
                if self.ended || self.file.framePosition >= self.file.length { status.pointee = .endOfStream; return nil }
                guard let input = AVAudioPCMBuffer(pcmFormat: self.file.processingFormat, frameCapacity: max(1, min(count, 65_536))) else { status.pointee = .noDataNow; return nil }
                do {
                    try self.file.read(into: input, frameCount: input.frameCapacity)
                    self.ended = input.frameLength == 0
                    status.pointee = self.ended ? .endOfStream : .haveData
                    return self.ended ? nil : input
                } catch { readError = error; status.pointee = .endOfStream; return nil }
            }
            if let readError { throw readError }
            if let conversionError { throw conversionError }
            guard status != .error else { throw MediaError.conversion }
            return try interleavedSamples(output)
        }
    }
}
