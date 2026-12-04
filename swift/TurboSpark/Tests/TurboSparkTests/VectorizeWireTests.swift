import XCTest

@testable import TurboSpark

/// `ts_vectorize` refuses unknown option keys by name and reads one image
/// part, so the encoded names here are the contract; `svg` and
/// `unsafeReasons` are the only place the extracted markup travels.
final class VectorizeWireTests: XCTestCase {

    private func keys(_ value: some Encodable) throws -> [String: Any] {
        let data = try JSONEncoder().encode(value)
        return try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    func testDefaultOptionsEncodeNoKeysAtAll() throws {
        XCTAssertTrue(try keys(VectorizeOptions()).isEmpty)
    }

    func testOptionsEncodeUnderTheirWireNames() throws {
        let json = try keys(VectorizeOptions(maxNewTokens: 9000, temperature: 0.3, seed: 4))
        XCTAssertEqual(Set(json.keys), ["maxNewTokens", "temperature", "seed"])
        XCTAssertEqual(json["temperature"] as? Double, 0.3)
    }

    func testAnImageIsOneImagePartWithExactlyOneSource() throws {
        let path = try keys(VectorizeImage.path("/tmp/a.png"))
        XCTAssertEqual(path as NSDictionary, ["type": "image", "path": "/tmp/a.png"])
        let bytes = try keys(VectorizeImage.data(Data([1, 2, 3])))
        XCTAssertEqual(bytes as NSDictionary, ["type": "image", "base64": "AQID"])
    }

    func testResultCarriesTheSVGAndItsReasons() throws {
        let json = """
            {"promptTokens":1060,"newTokens":167,"prefillSeconds":5.3,"decodeSeconds":1.0,
             "stopReason":"endOfTurn","content":"<svg></svg>","svg":"<svg></svg>",
             "unsafeReasons":["contains a <script> element"]}
            """
        let result = try decode(GenerationResult.self, from: json)
        XCTAssertEqual(result.svg, "<svg></svg>")
        XCTAssertEqual(result.unsafeSVGReasons, ["contains a <script> element"])
    }

    func testAnOrdinaryTurnHasNoSVG() throws {
        let json = """
            {"promptTokens":1,"newTokens":1,"prefillSeconds":0,"decodeSeconds":0,
             "stopReason":"eos","content":"hi"}
            """
        let result = try decode(GenerationResult.self, from: json)
        XCTAssertNil(result.svg)
        XCTAssertTrue(result.unsafeSVGReasons.isEmpty)
    }
}
