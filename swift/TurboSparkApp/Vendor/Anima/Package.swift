// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "AnimaTurboSpark",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "Anima", targets: ["Anima"])
    ],
    dependencies: [
        .package(path: "../ImageLoRA"),
        .package(url: "https://github.com/ml-explore/mlx-swift", .upToNextMinor(from: "0.30.6")),
        .package(url: "https://github.com/huggingface/swift-transformers", .upToNextMinor(from: "1.1.9")),
        .package(url: "https://github.com/apple/swift-log.git", from: "1.6.4")
    ],
    targets: [
        .target(
            name: "Anima",
            dependencies: [
                .product(name: "ImageLoRAEngine", package: "ImageLoRA"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
                .product(name: "Hub", package: "swift-transformers"),
                .product(name: "Tokenizers", package: "swift-transformers"),
                .product(name: "Logging", package: "swift-log")
            ],
            path: "Sources/Anima"
        ),
        .testTarget(
            name: "AnimaTests",
            dependencies: ["Anima"],
            path: "Tests/AnimaTests"
        )
    ]
)
