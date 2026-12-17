import AVFoundation
import XCTest

@testable import TurboSparkApp

/// BS.1770-4 integrated loudness for the export's Match loudness. The tone
/// cases follow EBU Tech 3341, whose tolerance is 0.1 LU.
final class AudioLoudnessTests: XCTestCase {
    private func tone(dbfs: Double, seconds: Double, rate: Double, channels: Int, hertz: Double = 1_000,
                      phase: inout Double) -> [Float] {
        let amplitude = pow(10, dbfs / 20)
        let frames = Int(seconds * rate)
        var samples = [Float](); samples.reserveCapacity(frames * channels)
        for _ in 0..<frames {
            let value = Float(amplitude * sin(phase))
            phase += 2 * .pi * hertz / rate
            for _ in 0..<channels { samples.append(value) }
        }
        return samples
    }

    private func measure(_ samples: [Float], rate: Double, channels: Int) -> AudioLoudness.Meter {
        var meter = AudioLoudness.Meter(sampleRate: rate, channels: channels)
        // Uneven pieces, as files arrive in blocks that do not fit the hop.
        var start = 0
        while start < samples.count {
            let end = min(samples.count, start + 7_777 * channels)
            meter.add(interleaved: Array(samples[start..<end]))
            start = end
        }
        return meter
    }

    func testKWeightingAt48kHzIsTheStandardsTable() {
        let (shelf, highPass) = AudioLoudness.kWeighting(sampleRate: 48_000)
        XCTAssertEqual(shelf.b0, 1.53512485958697, accuracy: 1e-8)
        XCTAssertEqual(shelf.b1, -2.69169618940638, accuracy: 1e-8)
        XCTAssertEqual(shelf.b2, 1.19839281085285, accuracy: 1e-8)
        XCTAssertEqual(shelf.a1, -1.69065929318241, accuracy: 1e-8)
        XCTAssertEqual(shelf.a2, 0.73248077421585, accuracy: 1e-8)
        XCTAssertEqual(highPass.a1, -1.99004745483398, accuracy: 1e-8)
        XCTAssertEqual(highPass.a2, 0.99007225036621, accuracy: 1e-8)
    }

    func testStereoToneAtMinus23ReadsMinus23AtEitherRate() throws {
        for rate in [48_000.0, 44_100.0] {
            var phase = 0.0
            let samples = tone(dbfs: -23, seconds: 20, rate: rate, channels: 2, phase: &phase)
            let loudness = try XCTUnwrap(measure(samples, rate: rate, channels: 2).integrated)
            XCTAssertEqual(loudness, -23, accuracy: 0.1, "\(rate) Hz")
        }
    }

    func testMonoCountsOneChannel() throws {
        var phase = 0.0
        let samples = tone(dbfs: -23, seconds: 10, rate: 48_000, channels: 1, phase: &phase)
        // Half the summed power of the same tone on two channels.
        XCTAssertEqual(try XCTUnwrap(measure(samples, rate: 48_000, channels: 1).integrated), -26.01, accuracy: 0.1)
    }

    func testRelativeGateDropsTheQuietParts() throws {
        // Tech 3341 case 3, shortened: -36, -23, -36 dBFS reads -23.
        var phase = 0.0
        var samples = tone(dbfs: -36, seconds: 2, rate: 48_000, channels: 2, phase: &phase)
        samples += tone(dbfs: -23, seconds: 12, rate: 48_000, channels: 2, phase: &phase)
        samples += tone(dbfs: -36, seconds: 2, rate: 48_000, channels: 2, phase: &phase)
        XCTAssertEqual(try XCTUnwrap(measure(samples, rate: 48_000, channels: 2).integrated), -23, accuracy: 0.1)
    }

    func testSilenceAndShortAudioHaveNoLoudness() {
        XCTAssertNil(measure([Float](repeating: 0, count: 96_000), rate: 48_000, channels: 2).integrated)
        var phase = 0.0
        let short = tone(dbfs: -10, seconds: 0.3, rate: 48_000, channels: 2, phase: &phase)
        XCTAssertNil(measure(short, rate: 48_000, channels: 2).integrated, "Under one 400 ms block")
        XCTAssertEqual(AudioLoudness.gain(integrated: nil, peak: 0), 1)
    }

    func testGainReachesTheTargetUnlessThePeakWouldPassTheCeiling() {
        XCTAssertEqual(AudioLoudness.gain(integrated: -23, peak: 0.1), Float(pow(10, 7.0 / 20)), accuracy: 1e-5)
        XCTAssertEqual(AudioLoudness.gain(integrated: -10, peak: 0.5), Float(pow(10, -6.0 / 20)), accuracy: 1e-5,
                       "A loud file comes down")
        let limited = AudioLoudness.gain(integrated: -23, peak: 0.9)
        XCTAssertEqual(limited * 0.9, Float(pow(10, -1.0 / 20)), accuracy: 1e-5)
    }

    func testLevelingAFileLandsOnTheTargetAndKeepsItsFormat() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        var phase = 0.0
        let samples = tone(dbfs: -30, seconds: 3, rate: 44_100, channels: 2, phase: &phase)
        let source = folder.appendingPathComponent("in.wav"), leveled = folder.appendingPathComponent("out.wav")
        try AudioMediaIO.wav(samples: samples, sampleRate: 44_100, channels: 2).write(to: source)

        try AudioLoudness.level(from: source, to: leveled)

        let file = try AVAudioFile(forReading: leveled, commonFormat: .pcmFormatFloat32, interleaved: true)
        XCTAssertEqual(file.processingFormat.sampleRate, 44_100)
        XCTAssertEqual(file.processingFormat.channelCount, 2)
        XCTAssertEqual(file.length, Int64(samples.count / 2))
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
        try file.read(into: buffer)
        let read = Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength) * 2))
        let meter = measure(read, rate: 44_100, channels: 2)
        XCTAssertEqual(try XCTUnwrap(meter.integrated), AudioLoudness.exportTarget, accuracy: 0.1)
        XCTAssertLessThanOrEqual(meter.peak, Float(pow(10, AudioLoudness.exportCeiling / 20)) + 1e-4)
    }
}
