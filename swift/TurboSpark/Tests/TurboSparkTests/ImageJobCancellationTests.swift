import XCTest

@testable import TurboSpark

/// Cancelling one image stream must not stop another one's job.
final class ImageJobCancellationTests: XCTestCase {
    func testAQueuedJobSkipsItsTurnAndLeavesTheRunningOneAlone() {
        let running = ImageJobCancellation()
        let queued = ImageJobCancellation()
        XCTAssertTrue(running.begin())

        var stops = 0
        queued.cancel { stops += 1 }
        XCTAssertEqual(stops, 0, "the session's cancel would have stopped the other job")
        XCTAssertFalse(queued.begin(), "a cancelled job never starts")

        running.cancel { stops += 1 }
        XCTAssertEqual(stops, 1)
    }

    func testACancelAfterTheJobEndedStopsNothing() {
        let job = ImageJobCancellation()
        XCTAssertTrue(job.begin())
        job.end()
        job.cancel { XCTFail("the next job may be running by now") }
    }
}
