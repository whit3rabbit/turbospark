// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "ImageLoRATurboSpark",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "ImageLoRAEngine", targets: ["ImageLoRAEngine"])
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", .upToNextMinor(from: "0.30.6"))
    ],
    targets: [
        .target(
            name: "ImageLoRAEngine",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift")
            ],
            path: "Sources/ImageLoRAEngine"
        ),
        .testTarget(
            name: "ImageLoRAEngineTests",
            dependencies: ["ImageLoRAEngine"],
            path: "Tests/ImageLoRAEngineTests"
        )
    ]
)
