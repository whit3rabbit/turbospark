import Foundation
import XCTest

@testable import TurboSparkApp

@MainActor
final class ServedImageMetalTests: XCTestCase {
    func testInstalledImageModelThroughHTTP() async throws {
        guard let alias = ProcessInfo.processInfo.environment["TURBOSPARK_TEST_SERVED_IMAGE_ALIAS"] else {
            throw XCTSkip("set TURBOSPARK_TEST_SERVED_IMAGE_ALIAS to an installed Z-Image or Qwen-Image alias")
        }
        let model = AppModel()
        defer { model.stopServer() }
        let installed = try XCTUnwrap(model.imageModels.first { $0.alias == alias })
        model.serverAPIKeyInput = "served-image-test-key"
        await model.performServerStart(attachChat: false)
        let server = try XCTUnwrap(model.server)
        model.stopServerPolling()
        model.attachImageModelToServer(installed)
        XCTAssertEqual(try server.info().imageModels, [alias])

        let baseURL = try XCTUnwrap(server.info().baseURL)
        var request = URLRequest(url: baseURL.appendingPathComponent("v1/images/generations"))
        request.httpMethod = "POST"
        request.timeoutInterval = 900
        request.setValue("Bearer served-image-test-key", forHTTPHeaderField: "authorization")
        request.setValue("application/json", forHTTPHeaderField: "content-type")
        request.httpBody = try JSONSerialization.data(withJSONObject: [
            "model": alias, "prompt": "A red fox in a snowy forest", "size": "\(installed.width)x\(installed.height)",
            "n": 1, "seed": 7
        ])
        let pump = Task { @MainActor in
            while !Task.isCancelled {
                model.handleServerImageEvents(server)
                try? await Task.sleep(for: .milliseconds(100))
            }
        }
        defer { pump.cancel() }
        let (data, response) = try await URLSession.shared.data(for: request)
        XCTAssertEqual((response as? HTTPURLResponse)?.statusCode, 200,
                       String(data: data.prefix(1024), encoding: .utf8) ?? "")
        let document = try JSONSerialization.jsonObject(with: data) as? [String: Any]
        let encoded = (document?["data"] as? [[String: Any]])?.first?["b64_json"] as? String
        let png = try XCTUnwrap(Data(base64Encoded: try XCTUnwrap(encoded)))
        XCTAssertEqual(Array(png.prefix(8)), [137, 80, 78, 71, 13, 10, 26, 10])
        XCTAssertGreaterThan(png.count, 1024)
    }

    /// A LoRA by name over HTTP: it changes the image, an unknown name is an
    /// error, and the next plain request is byte for byte the first one. Opt
    /// in with a scratch `TURBOSPARK_HOME`, because this imports the file.
    func testLoRAByNameThroughHTTP() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let file = environment["TURBOSPARK_TEST_SERVED_LORA"], environment["TURBOSPARK_HOME"] != nil else {
            throw XCTSkip("set TURBOSPARK_TEST_SERVED_LORA to a LoRA and a scratch TURBOSPARK_HOME")
        }
        let kind = try ImageLoRAModel.model(for: URL(fileURLWithPath: file))
        let library = ImageLoRALibrary.standard(kind)
        let name = try library.add(URL(fileURLWithPath: file))
        defer { library.entries().first { $0.name == name }.map { try? library.delete($0) } }
        let model = AppModel()
        defer { model.stopServer() }
        let installed = try XCTUnwrap(model.imageModels.first {
            ImageLoRAModel(modelID: $0.modelID) == kind
        })
        model.serverAPIKeyInput = "served-image-test-key"
        await model.performServerStart(attachChat: false)
        let server = try XCTUnwrap(model.server)
        model.stopServerPolling()
        model.attachImageModelToServer(installed)
        let baseURL = try XCTUnwrap(server.info().baseURL)
        let pump = Task { @MainActor in
            while !Task.isCancelled {
                model.handleServerImageEvents(server)
                try? await Task.sleep(for: .milliseconds(50))
            }
        }
        defer { pump.cancel() }
        func post(_ loras: [[String: Any]]) async throws -> (Int?, [String: Any]) {
            var request = URLRequest(url: baseURL.appendingPathComponent("v1/images/generations"))
            request.httpMethod = "POST"
            request.timeoutInterval = 900
            request.setValue("Bearer served-image-test-key", forHTTPHeaderField: "authorization")
            request.setValue("application/json", forHTTPHeaderField: "content-type")
            request.httpBody = try JSONSerialization.data(withJSONObject: [
                "model": installed.alias, "prompt": "a red fox in a snowy forest",
                "size": "512x512", "seed": 7, "loras": loras
            ] as [String: Any])
            let (data, response) = try await URLSession.shared.data(for: request)
            let document = try JSONSerialization.jsonObject(with: data) as? [String: Any]
            return ((response as? HTTPURLResponse)?.statusCode, document ?? [:])
        }
        func image(_ loras: [[String: Any]]) async throws -> Data {
            let (status, document) = try await post(loras)
            XCTAssertEqual(status, 200, "\(document["error"] ?? "")")
            let encoded = (document["data"] as? [[String: Any]])?.first?["b64_json"] as? String
            return try XCTUnwrap(Data(base64Encoded: try XCTUnwrap(encoded)))
        }
        let plain = try await image([])
        let styled = try await image([["name": name, "strength": 0.6]])
        XCTAssertNotEqual(styled, plain)
        XCTAssertNotNil(styled.range(of: Data("LoRA: \(name) (0.6)".utf8)), "the PNG does not name its LoRA")
        let (status, document) = try await post([["name": "nothing like this"]])
        XCTAssertEqual(status, 500)
        XCTAssertTrue("\(document["error"] ?? "")".contains("nothing like this"))
        let again = try await image([])
        XCTAssertEqual(again, plain, "the LoRA stayed in the model")
    }
}
