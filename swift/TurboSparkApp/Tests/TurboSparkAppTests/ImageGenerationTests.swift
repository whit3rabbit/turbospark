import Foundation
import XCTest

import TurboSpark

@testable import TurboSparkApp

@MainActor
final class ImageGenerationTests: XCTestCase {
    func testImageRequestRetainsTheCamelCaseGenerationEnvelope() throws {
        let options = ImageGenerateOptions(
            prompt: "a red kite", seed: 42, width: 1024, height: 1024, steps: 9)
        let encoded = try JSONEncoder().encode(options)
        let object = try XCTUnwrap(
            JSONSerialization.jsonObject(with: encoded) as? [String: Any])

        XCTAssertEqual(object["prompt"] as? String, "a red kite")
        XCTAssertEqual(object["seed"] as? UInt64, 42)
        XCTAssertEqual(object["width"] as? UInt32, 1024)
        XCTAssertEqual(object["height"] as? UInt32, 1024)
        XCTAssertEqual(object["steps"] as? UInt32, 9)
    }

    func testSavedImageArtifactRetainsTheRequestForRegeneration() throws {
        let chatID = UUID()
        let request = AppImageRequest(
            options: ImageGenerateOptions(
                prompt: "a red kite", seed: 42, width: 1024, height: 1024, steps: 9))
        let artifact = AppArtifact(
            chatID: chatID,
            path: "/tmp/red-kite.png",
            title: "Generated image",
            origin: .imageGeneration,
            imageRequest: request)

        let roundTrip = try JSONDecoder().decode(
            AppArtifact.self,
            from: JSONEncoder().encode(artifact))

        XCTAssertEqual(roundTrip.imageRequest, request)
        XCTAssertEqual(roundTrip.imageRequest?.options.prompt, "a red kite")
        XCTAssertEqual(roundTrip.imageRequest?.options.seed, 42)
    }

    func testImageSizeCanBeSelectedIndependentlyOfTheInstall() {
        let model = AppModel()
        model.imageModels = [ImageInstalledModel(
            alias: "z-image-turbo",
            modelID: "Tongyi-MAI/Z-Image-Turbo",
            revision: String(repeating: "a", count: 40),
            path: "/models/z-image-turbo.image.gturbo",
            width: 1024,
            height: 1024,
            schedulerSteps: 9,
            quantization: "mlx-affine-linear-weights-group-64-bits-4")]
        model.selectImageModel(model.imageModels[0])

        XCTAssertEqual(model.imageResolution, .square1024)
        XCTAssertEqual(model.imageSizeLabel, "1024 x 1024")
        model.imageResolution = .landscape16x9
        XCTAssertEqual(model.imageResolution.width, 1024)
        XCTAssertEqual(model.imageResolution.height, 576)
        XCTAssertEqual(model.imageSizeLabel, "1024 x 576")
        XCTAssertEqual(model.imageSchedulerSteps, 9)
        XCTAssertEqual(
            model.selectedImageModel?.quantization,
            "mlx-affine-linear-weights-group-64-bits-4")
    }

    func testSelectedResolutionIsCopiedIntoTheGenerationRequest() {
        let model = AppModel()
        model.imageResolution = .square768

        let options = model.imageGenerateOptions(prompt: "a red kite", seed: 42)

        XCTAssertEqual(options.width, 768)
        XCTAssertEqual(options.height, 768)
    }

    func testImageResolutionPresetsStayWithinTheSupportedNativeBounds() {
        for resolution in ImageResolutionPreset.allCases {
            XCTAssertGreaterThanOrEqual(resolution.width, 512)
            XCTAssertGreaterThanOrEqual(resolution.height, 512)
            XCTAssertLessThanOrEqual(resolution.width, 1024)
            XCTAssertLessThanOrEqual(resolution.height, 1024)
            XCTAssertEqual(resolution.width % 16, 0)
            XCTAssertEqual(resolution.height % 16, 0)
            XCTAssertLessThanOrEqual(
                UInt64(resolution.width) * UInt64(resolution.height),
                1024 * 1024)
        }
    }

    func testDenoisingProgressMovesTheVisibleBarForward() throws {
        let chatID = UUID()
        let options = ImageGenerateOptions(prompt: "a red kite", seed: 42)
        var job = AppImageJob(
            chatID: chatID,
            options: options,
            status: .generating,
            stage: "transformer",
            completed: 1,
            total: 9)
        let model = AppModel()
        model.imageJob = job
        let firstStep = try XCTUnwrap(model.imageProgressFraction)

        job.completed = 5
        model.imageJob = job
        let fifthStep = try XCTUnwrap(model.imageProgressFraction)

        XCTAssertGreaterThan(fifthStep, firstStep)
        XCTAssertEqual(firstStep, 1.0 / 9.0, accuracy: 0.0001)
        XCTAssertEqual(fifthStep, 5.0 / 9.0, accuracy: 0.0001)
    }

    func testSavedImageCompletesTheVisibleProgressBar() throws {
        let model = AppModel()
        model.imageJob = AppImageJob(
            chatID: UUID(),
            options: ImageGenerateOptions(prompt: "a red kite", seed: 42),
            status: .completed,
            stage: "png_encode",
            completed: 1,
            total: 1,
            savedPath: "/tmp/turbospark-image.png")

        XCTAssertEqual(try XCTUnwrap(model.imageProgressFraction), 1.0)
    }

    func testImageInstallDecodesTheObservedMlxWidth() throws {
        let data = Data(
            "{\"alias\":\"z-image-turbo-mlx-6bit\",\"modelID\":\"andrevp/Z-Image-Turbo-MLX-6bit\",\"revision\":\"rev\",\"path\":\"/models/z.image.gturbo\",\"width\":1024,\"height\":1024,\"schedulerSteps\":9,\"quantization\":\"mlx-affine-linear-weights-group-64-bits-6\"}"
                .utf8)
        let model = try JSONDecoder().decode(ImageInstalledModel.self, from: data)
        XCTAssertEqual(model.quantization, "mlx-affine-linear-weights-group-64-bits-6")
    }

    func testDuplicateImageAliasesRetainDistinctRowIdentities() {
        let canonical = ImageInstalledModel(
            alias: "duplicate",
            modelID: "owner/image",
            revision: "main",
            path: "/models/image/duplicate.gturbo",
            width: 1024,
            height: 1024,
            schedulerSteps: 9)
        let legacy = ImageInstalledModel(
            alias: "duplicate",
            modelID: "owner/image",
            revision: "main",
            path: "/models/duplicate.image.gturbo",
            width: 1024,
            height: 1024,
            schedulerSteps: 9)

        XCTAssertNotEqual(canonical.id, legacy.id)
    }

    func testImageRecommendationsFollowPhysicalMemoryAndPreferTestedMlxRows() {
        let eightGB = AppModel.recommendedImageModelAliases(
            physicalMemoryBytes: 8 * 1024 * 1024 * 1024)
        let sixteenGB = AppModel.recommendedImageModelAliases(
            physicalMemoryBytes: 16 * 1024 * 1024 * 1024)
        let thirtyTwoGB = AppModel.recommendedImageModelAliases(
            physicalMemoryBytes: 32 * 1024 * 1024 * 1024)

        XCTAssertEqual(eightGB, ["z-image-turbo-mlx-2bit"])
        XCTAssertEqual(
            sixteenGB,
            [
                "z-image-turbo-mlx-4bit",
                "z-image-turbo-mlx-q4",
                "z-image-turbo-mlx-2bit",
            ])
        XCTAssertEqual(
            thirtyTwoGB,
            [
                "z-image-turbo-mlx-8bit",
                "qwen-image-2.1-turbo-mlx-mixed-4bit",
                "z-image-turbo-mlx-4bit",
                "z-image-turbo-mlx-q4",
                "z-image-turbo-mlx-2bit",
            ])
        // Qwen-Image Turbo measured 11.2 GiB, which is not a comfortable fit
        // for the 16 GiB tier alongside the app and the system.
        XCTAssertFalse(sixteenGB.contains("qwen-image-2.1-turbo-mlx-mixed-4bit"))
        XCTAssertFalse(eightGB.contains("qwen-image-2.1-turbo-mlx-mixed-4bit"))
        XCTAssertTrue(
            sixteenGB.allSatisfy { AppModel.testedImageModelAliases.contains($0) })
        XCTAssertTrue(
            thirtyTwoGB.allSatisfy { AppModel.testedImageModelAliases.contains($0) })
    }

    func testInstalledImageDetectionUsesTheValidatedImageIdentity() {
        let model = AppModel()
        model.imageModels = [ImageInstalledModel(
            alias: "custom-image",
            modelID: "andrevp/Z-Image-Turbo-MLX-4bit",
            revision: "rev",
            path: "/models/custom.image.gturbo",
            width: 1024,
            height: 1024,
            schedulerSteps: 9)]

        XCTAssertTrue(model.hasInstalledMLXImageModel)
    }

    func testSwiftImageSupportIsLimitedToTestedFamilies() {
        XCTAssertTrue(
            AppModel.supportsMLXImageModel(modelID: "andrevp/Z-Image-Turbo-MLX-8bit"))
        XCTAssertTrue(
            AppModel.supportsMLXImageModel(
                modelID: "Sawfwair/Qwen-Image-2.1-Turbo-MLX-Mixed-4bit"))
        // Only the Turbo repository is admitted, not the publisher.
        XCTAssertFalse(AppModel.supportsMLXImageModel(modelID: "Sawfwair/Something-Else"))
        XCTAssertFalse(
            AppModel.supportsMLXImageModel(modelID: "deepsweet/Z-Image-6B-MLX-Q8"))
        XCTAssertFalse(
            AppModel.supportsMLXImageModel(modelID: "mlx-community/Qwen-Image-2.1-MLX-4bit"))
        XCTAssertFalse(AppModel.testedImageModelAliases.contains("qwen-image-2.1-mlx-4bit"))
    }

    private func animaModel(sourcePath: String?) -> ImageInstalledModel {
        ImageInstalledModel(
            alias: "anima-turbo-mlx-8bit",
            modelID: "mflux-community/anima-turbo-mflux-q8",
            revision: "02978337f7bd0b32d5e0ce6c189b79300fe81ff2",
            path: "/models/anima.image.gturbo",
            width: 1024,
            height: 1024,
            schedulerSteps: 8,
            quantization: "mlx-affine-linear-weights-group-64-bits-8",
            sourcePath: sourcePath)
    }

    /// An unrouted family falls through to the Z-Image session, which would
    /// load these weights into the wrong model.
    func testAnimaRoutesToItsOwnSession() throws {
        let source = FileManager.default.temporaryDirectory
            .appendingPathComponent("anima-session-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: source) }

        let installed = animaModel(sourcePath: source.path)
        XCTAssertTrue(AppModel.supportsMLXImageModel(modelID: installed.modelID))
        XCTAssertFalse(
            AppModel.supportsMLXImageModel(modelID: "mflux-community/anima-base-mflux-q8"))
        XCTAssertTrue(AppModel.testedImageModelAliases.contains(installed.alias))
        let session = try AppModel().sharedImageSession(for: installed)
        XCTAssertTrue(session is AnimaImageGenerationSession)
        XCTAssertThrowsError(try AnimaImageGenerationSession(model: animaModel(sourcePath: nil)))
    }

    func testNonCommercialImageModelsShowTheirTerms() {
        for modelID in [
            "mflux-community/anima-turbo-mflux-q8", "Sawfwair/Qwen-Image-2.1-Turbo-MLX-Mixed-4bit",
        ] {
            XCTAssertTrue(ImageModelTerms.applies(to: ImageModelFamily.family(for: modelID)))
        }
        XCTAssertFalse(ImageModelTerms.applies(to: "z-image"))
    }

    private func qwenTurboModel(sourcePath: String?) -> ImageInstalledModel {
        ImageInstalledModel(
            alias: "qwen-image-2.1-turbo-mlx-mixed-4bit",
            modelID: "Sawfwair/Qwen-Image-2.1-Turbo-MLX-Mixed-4bit",
            revision: "d8276b786f94a4e8944189cc181e839e31759ab5",
            path: "/models/qwen-turbo.image.gturbo",
            width: 1024,
            height: 1024,
            schedulerSteps: 8,
            quantization: "mlx-affine-linear-weights-group-64-bits-4-8",
            sourcePath: sourcePath)
    }

    func testQwenSessionNeedsTheRetainedSourceTree() {
        XCTAssertThrowsError(try QwenImageGenerationSession(model: qwenTurboModel(sourcePath: nil)))
        XCTAssertThrowsError(
            try QwenImageGenerationSession(model: qwenTurboModel(sourcePath: "/does/not/exist")))
    }

    /// The pipeline floors each side to a multiple of 32, so 1008 would come
    /// back as 992 under metadata that says 1008. The session must refuse
    /// before it loads anything.
    func testQwenSessionRejectsSizesThePipelineWouldSilentlyFloor() async throws {
        let source = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen-session-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: source) }

        let session = try QwenImageGenerationSession(
            model: qwenTurboModel(sourcePath: source.path))
        let options = ImageGenerateOptions(
            prompt: "a fox", seed: 1, width: 1008, height: 1024, steps: 8)
        do {
            for try await _ in session.generate(options) {}
            XCTFail("a non-multiple-of-32 width must be rejected")
        } catch let error as QwenImageSessionError {
            XCTAssertEqual(error, .dimensionsNotSupported(1008, 1024, 32))
        }
        await session.unload()
    }

    func testImageJobStartsWaitingAndCarriesTheRequest() {
        let options = ImageGenerateOptions(prompt: "a red kite", seed: 42)
        let chatID = UUID()
        let job = AppImageJob(chatID: chatID, options: options)

        XCTAssertEqual(job.status, .waiting)
        XCTAssertEqual(job.chatID, chatID)
        XCTAssertEqual(job.options, options)
        XCTAssertNil(job.result)
        XCTAssertNil(job.savedPath)
    }

    func testSelectingAnInstalledMLXImageModelUsesItsPackedPath() {
        let model = AppModel()
        let image = ImageInstalledModel(
            alias: "z-image-turbo-mlx-4bit",
            modelID: "andrevp/Z-Image-Turbo-MLX-4bit",
            revision: String(repeating: "a", count: 40),
            path: "/models/z-image-turbo-mlx-4bit.image.gturbo",
            width: 1024,
            height: 1024,
            schedulerSteps: 9)

        model.selectImageModel(image)

        XCTAssertEqual(model.imageModelPath, image.path)
    }

    func testImageGenerationDoesNotBypassTheBusyAdmissionGate() {
        let chatID = UUID()
        let model = AppModel()
        model.chats = [AppChat(id: chatID, title: "Image")]
        model.selectedChatID = chatID
        model.imageModelPathText = "/tmp/image.image.gturbo"
        model.promptText = "a red kite"
        model.generating = true

        model.generateImage()

        XCTAssertNil(model.imageJob)
        XCTAssertTrue(model.chats[0].messages.isEmpty)
    }

    func testImageRegenerationDoesNotBypassTheBusyAdmissionGate() {
        let chatID = UUID()
        let model = AppModel()
        model.chats = [AppChat(id: chatID, title: "Image")]
        model.selectedChatID = chatID
        model.imageModelPathText = "/tmp/image.image.gturbo"
        model.imageJob = AppImageJob(
            chatID: chatID,
            options: ImageGenerateOptions(prompt: "a red kite", seed: 42),
            status: .completed)
        model.generating = true

        model.regenerateImage()

        XCTAssertNil(model.imageGenerationTask)
    }

    func testImageArtifactIsAnAutoRegisteredCandidate() {
        let file = ArtifactRegistrar.ProducedFile(
            url: URL(fileURLWithPath: "/tmp/generated.png"),
            toolCallID: UUID(),
            toolName: "image_generation",
            origin: .imageGeneration)

        let candidates = ArtifactRegistrar.artifactCandidates(from: [file])

        XCTAssertEqual(candidates, [file])
    }

    func testCancelledImageWaiterDoesNotConsumeTheNextSlot() async {
        let coordinator = ImageJobCoordinator()
        let acquired = await coordinator.acquire()
        XCTAssertTrue(acquired)

        let waiter = Task { await coordinator.acquire() }
        await Task.yield()
        waiter.cancel()
        let cancelled = await waiter.value
        XCTAssertFalse(cancelled)

        await coordinator.release()
        let next = await coordinator.acquire()
        XCTAssertTrue(next)
        await coordinator.release()
    }

    func testSavingAnImageRegistersAProfileScopedArtifactAndTranscriptPath() throws {
        let chatID = UUID()
        let model = AppModel()
        model.chats = [AppChat(id: chatID, title: "Image")]
        model.selectedChatID = chatID
        let metadata = try JSONDecoder().decode(
            GeneratedImageMetadata.self,
            from: Data(
                """
                {"prompt":"a red kite","seed":42,"width":1024,"height":1024,"batch":1,"schedulerSteps":9,"transformerForwards":270,"guidanceScale":0,"modelID":"z-image","modelRevision":"test","componentRevisions":{},"quantization":"int4","scheduler":{"numTrainTimesteps":1000,"shift":3,"timesteps":[],"sigmas":[],"evaluationCount":9,"guidancePolicy":"zero"},"noiseProvenance":"test","engineRevision":"test"}
                """.utf8))
        XCTAssertEqual(metadata.scheduler.evaluationCount, 9)
        let options = ImageGenerateOptions(prompt: "a red kite", seed: 42)
        model.imageJob = AppImageJob(
            chatID: chatID,
            options: options,
            status: .completed,
            result: ImageGenerationResult(
                png: Data([137, 80, 78, 71, 13, 10, 26, 10]), metadata: metadata))

        model.saveImage()

        let reference = try XCTUnwrap(model.imageJob?.savedPath)
        XCTAssertNotNil(ManagedAssetStore.assetID(from: reference))
        let materializedPath = AppStorageRoot.resolveStoredPath(reference)
        XCTAssertTrue(FileManager.default.fileExists(atPath: materializedPath))
        XCTAssertEqual(model.selectedChat.artifacts.last?.origin, .imageGeneration)
        XCTAssertEqual(model.selectedChat.artifacts.last?.path, reference)
        XCTAssertEqual(
            model.selectedChat.messages.last?.imagePaths,
            [reference])
        XCTAssertEqual(AppStorageRoot.resolveStoredPath(
            model.selectedChat.messages.last!.imagePaths[0]), materializedPath)

        let reloaded = AppModel()
        let persisted = try XCTUnwrap(reloaded.chats.first { $0.id == chatID })
        XCTAssertEqual(persisted.messages.last?.imagePaths, model.selectedChat.messages.last?.imagePaths)
        XCTAssertEqual(persisted.artifacts.last?.origin, .imageGeneration)
    }

    func testProfileSwitchWaitsForAnUnsavedImageResult() throws {
        let metadata = try JSONDecoder().decode(
            GeneratedImageMetadata.self,
            from: Data(
                """
                {"prompt":"a red kite","seed":42,"width":1024,"height":1024,"batch":1,"schedulerSteps":9,"transformerForwards":270,"guidanceScale":0,"modelID":"z-image","modelRevision":"test","componentRevisions":{},"quantization":"int4","scheduler":{"numTrainTimesteps":1000,"shift":3,"timesteps":[],"sigmas":[],"evaluationCount":9,"guidancePolicy":"zero"},"noiseProvenance":"test","engineRevision":"test"}
                """.utf8))
        let chatID = UUID()
        let model = AppModel()
        model.imageJob = AppImageJob(
            chatID: chatID,
            options: ImageGenerateOptions(prompt: "a red kite", seed: 42),
            status: .completed,
            result: ImageGenerationResult(png: Data([1]), metadata: metadata))

        XCTAssertFalse(model.canSwitchProfile)

        var savedJob = try XCTUnwrap(model.imageJob)
        savedJob.savedPath = "/tmp/image.png"
        model.imageJob = savedJob
        XCTAssertTrue(model.canSwitchProfile)
    }

    func testDeletingTheImageChatWaitsForAnUnsavedImageResult() throws {
        let metadata = try JSONDecoder().decode(
            GeneratedImageMetadata.self,
            from: Data(
                """
                {"prompt":"a red kite","seed":42,"width":1024,"height":1024,"batch":1,"schedulerSteps":9,"transformerForwards":270,"guidanceScale":0,"modelID":"z-image","modelRevision":"test","componentRevisions":{},"quantization":"int4","scheduler":{"numTrainTimesteps":1000,"shift":3,"timesteps":[],"sigmas":[],"evaluationCount":9,"guidancePolicy":"zero"},"noiseProvenance":"test","engineRevision":"test"}
                """.utf8))
        let chatID = UUID()
        let model = AppModel()
        model.chats = [AppChat(id: chatID, title: "Image")]
        model.selectedChatID = chatID
        model.imageJob = AppImageJob(
            chatID: chatID,
            options: ImageGenerateOptions(prompt: "a red kite", seed: 42),
            status: .completed,
            result: ImageGenerationResult(png: Data([1]), metadata: metadata))

        model.deleteChat(id: chatID)

        XCTAssertTrue(model.chats.contains { $0.id == chatID })
    }

    func testImageModelPresentationFamilyResolvesZImageAliases() {
        XCTAssertEqual(ImageModelPresentation.family("Tongyi-MAI/Z-Image-Turbo"), "Z-Image Turbo")
        XCTAssertEqual(ImageModelPresentation.family("andrevp/z-image-mlx"), "Z-Image Turbo")
        XCTAssertEqual(ImageModelPresentation.family("custom-model"), "custom-model")
    }
    func testReconcileImageSelectionAutoSelectsInstalledModelWhenEmpty() {
        let model = AppModel()
        let image = ImageInstalledModel(
            alias: "z-image-turbo-mlx-4bit",
            modelID: "andrevp/Z-Image-Turbo-MLX-4bit",
            revision: "rev",
            path: "/models/z-image-turbo-mlx-4bit.image.gturbo",
            width: 1024,
            height: 1024,
            schedulerSteps: 9,
            quantization: "4-bit")
        model.imageModels = [image]
        model.imageModelPathText = ""

        model.reconcileImageSelection()

        XCTAssertEqual(model.selectedImageModel?.alias, "z-image-turbo-mlx-4bit")
        XCTAssertEqual(model.imageResolution, .square1024)
    }
}
