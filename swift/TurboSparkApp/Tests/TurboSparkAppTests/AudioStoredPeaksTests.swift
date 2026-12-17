import XCTest

@testable import TurboSparkApp

/// A generated take saves its waveform overview, so a take longer than the
/// decode cap in `waveformPeaks` (64 MiB of float PCM) still draws.
final class AudioStoredPeaksTests: XCTestCase {
    func testPeaksTakeTheLoudestSampleOfEachBucketAcrossChannels() {
        // Two stereo frames per bucket; the right channel is louder in the
        // second bucket, and a NaN is skipped.
        let samples: [Float] = [0.1, -0.2, 0.05, 0.1, 0.3, .nan, 0.1, -0.6]
        XCTAssertEqual(AudioMediaIO.peaks(interleaved: samples, channels: 2, count: 2), [0.2 / 0.6, 1])
        XCTAssertEqual(AudioMediaIO.peaks(interleaved: samples, channels: 2, count: 64).count, 4,
                       "Never more bars than frames")
        XCTAssertEqual(AudioMediaIO.peaks(interleaved: [0, 0], channels: 2, count: 4), [0])
        XCTAssertEqual(AudioMediaIO.peaks(interleaved: [], channels: 2, count: 4), [])
    }

    private func clip(peaks: [Float]?, offset: Double = 0) -> AudioLibraryClip {
        var clip = AudioLibraryClip(assetReference: "fixture", sampleRate: 48_000, channels: 2, frameCount: 48_000_000)
        clip.offset = offset
        clip.peaks = peaks
        return clip
    }

    func testStoredPeaksServeOnlyAWholeSingleClipAtTheAskedSize() {
        let peaks = [Float](repeating: 0.5, count: AudioMediaIO.storedPeakCount)
        XCTAssertEqual(AudioMediaIO.storedPeaks([clip(peaks: peaks)], count: 64), peaks)
        XCTAssertNil(AudioMediaIO.storedPeaks([clip(peaks: peaks)], count: 32))
        XCTAssertNil(AudioMediaIO.storedPeaks([clip(peaks: nil)], count: 64))
        XCTAssertNil(AudioMediaIO.storedPeaks([clip(peaks: peaks, offset: 1)], count: 64))
        XCTAssertNil(AudioMediaIO.storedPeaks([clip(peaks: peaks), clip(peaks: peaks)], count: 64))
    }

    func testValidateRefusesPeaksNoSaveCanWrite() throws {
        func item(_ peaks: [Float]?) -> AudioLibraryItem {
            var item = AudioLibraryItem(title: "Take", kind: .music)
            item.clips = [clip(peaks: peaks)]
            item.clips[0].assetReference = ManagedAssetStore.referencePrefix + String(repeating: "a", count: 64)
            return item
        }
        XCTAssertNoThrow(try item(nil).validate())
        XCTAssertNoThrow(try item([0, 0.5, 1]).validate())
        XCTAssertThrowsError(try item([.nan]).validate())
        XCTAssertThrowsError(try item([1.5]).validate())
        XCTAssertThrowsError(try item([Float](repeating: 0, count: 65)).validate())
    }

    func testAnOlderClipWithoutPeaksStillDecodes() throws {
        let saved = clip(peaks: nil)
        var json = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(saved)) as? [String: Any])
        XCTAssertNil(json["peaks"])
        json["peaks"] = nil
        let decoded = try JSONDecoder().decode(AudioLibraryClip.self, from: JSONSerialization.data(withJSONObject: json))
        XCTAssertEqual(decoded, saved)
    }
}
