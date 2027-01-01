// swift-tools-version: 5.9
import PackageDescription
import Foundation

// Development uses the sibling checkout. Release packaging pins this Swift
// client to the source commit that published its paired daemon crate.
let openKindRevision = ProcessInfo.processInfo.environment["OPENKIND_RELEASE_REVISION"]
let openKindURL = ProcessInfo.processInfo.environment["OPENKIND_PACKAGE_URL"]
    ?? "https://github.com/whit3rabbit/openkind.git"
let openKindIdentity = URL(string: openKindURL)?.deletingPathExtension().lastPathComponent.lowercased()
    ?? "openkind"
let openKindDependency: Package.Dependency = openKindRevision.map {
    .package(url: openKindURL, revision: $0)
} ?? .package(path: "../../../openkind")

// Swift 6.4's build system links with the deployment target as the SDK version
// (sdk 14.0), and macOS picks an app's look from that number: the toolbar,
// sidebar and buttons all drew in the old style, with no Liquid Glass. Naming
// the version here restores it. Older toolchains stamp the real SDK, and
// claiming 26 for code they compiled without the macOS 26 branches would be
// wrong, so they are left alone.
#if compiler(>=6.4)
let sdkVersionFlags = ["-Xlinker", "-platform_version", "-Xlinker", "macos", "-Xlinker", "14.0", "-Xlinker", "26.0"]
#else
let sdkVersionFlags: [String] = []
#endif

let package = Package(
    name: "TurboSparkApp",
    defaultLocalization: "en",
    platforms: [.macOS(.v14)],
    dependencies: [
        .package(path: "../TurboSpark"),
        openKindDependency,
        .package(path: "Vendor/ImageLoRA"),
        .package(path: "Vendor/ZImage"),
        .package(path: "Vendor/QwenImage"),
        .package(path: "Vendor/Anima"),
        .package(path: "Vendor/Qwen3TTS"),
        .package(path: "Vendor/VoiceIsolatorMLX"),
        // Already in the build through the packages above.
        .package(url: "https://github.com/apple/swift-log.git", from: "1.6.4"),
        .package(url: "https://github.com/sqlcipher/SQLCipher.swift.git", from: "4.10.0"),
        .package(url: "https://github.com/gonzalezreal/swift-markdown-ui", from: "2.4.0"),
        // Exact is safe from 2.7.1 on: the tag pins its own xcframework zip.
        // Tags through v2.7.0 pinned the PREVIOUS release's zip (`v2.5.0`
        // linked the 2.4.0 binary), so never pin one of those exactly; use
        // its `swift-vX.Y.Z` commit by revision. See docs/SYNTEXT.md section 6.
        .package(url: "https://github.com/whit3rabbit/syntext", exact: "2.7.2"),
        .package(url: "https://github.com/sparkle-project/Sparkle.git", from: "2.9.6"),
        // Exact on purpose. From v0.15.6 FluidAudio links a Rust staticlib
        // (NemoTextProcessing): a duplicate _rust_eh_personality and a fourth
        // compact-unwind personality, which this app's link cannot take.
        // Read docs/FLUIDAUDIO.md before changing the version.
        .package(url: "https://github.com/FluidInference/FluidAudio.git", exact: "0.15.5")
    ],
    targets: [
        // The app's resources live in their own target so the lookup can be
        // hand-written (see AppResources.swift). The executable target must
        // declare none, or SwiftPM generates a `Bundle.module` that collides
        // with the forwarding one in Theme/ResourceBundle.swift.
        .target(
            name: "TurboSparkAppResources",
            exclude: ["EGM.md"],
            resources: [
                .process("Resources"),
                // Kept apart from `Resources` because `.process` flattens
                // directories, and a skill is a folder (<name>/SKILL.md).
                .copy("BundledSkills")
            ]
        ),
        // Wire types shared by the app and the computer-use helper.
        // Foundation only: the helper links nothing else of TurboSpark, so
        // its binary (and with it its macOS grants) changes only when this
        // module or the helper's own source does.
        .target(name: "ComputerUseKit", exclude: ["EGM.md"]),
        // The helper that owns the Accessibility and Screen Recording grants.
        // `scripts/make-app-bundle.sh` wraps it in its own .app; see
        // docs/COMPUTER_USE.md for why it is a separate app.
        .executableTarget(
            name: "TurboSparkComputerUse",
            dependencies: ["ComputerUseKit"],
            exclude: ["EGM.md"]
        ),
        .executableTarget(
            name: "TurboSparkApp",
            dependencies: [
                "TurboSparkAppResources",
                "ComputerUseKit",
                .product(name: "TurboSpark", package: "TurboSpark"),
                .product(name: "OpenKind", package: openKindRevision == nil ? "openkind" : openKindIdentity),
                .product(name: "ImageLoRAEngine", package: "imagelora"),
                .product(name: "ZImage", package: "zimage"),
                .product(name: "QwenImage", package: "qwenimage"),
                .product(name: "Anima", package: "anima"),
                .product(name: "Qwen3TTS", package: "qwen3tts"),
                .product(name: "VoiceIsolatorMLX", package: "voiceisolatormlx"),
                .product(name: "SQLCipher", package: "SQLCipher.swift"),
                .product(name: "MarkdownUI", package: "swift-markdown-ui"),
                .product(name: "Syntext", package: "syntext"),
                .product(name: "SyntextContext", package: "syntext"),
                .product(name: "Sparkle", package: "Sparkle"),
                .product(name: "FluidAudio", package: "FluidAudio")
            ],
            exclude: [
                "Tools/Codemode/README.md",
                "App/EGM.md",
                "App/Updates/EGM.md",
                "Audio/EGM.md",
                "Audio/FluidAudio/EGM.md",
                "Browser/EGM.md",
                "BrowserAutomation/EGM.md",
                "Chrome/EGM.md",
                "Components/EGM.md",
                "Components/Hooks/EGM.md",
                "ComputerUse/EGM.md",
                "Diagnostics/EGM.md",
                "EGM.md",
                "Files/EGM.md",
                "Generation/EGM.md",
                "Humanize/EGM.md",
                "Images/EGM.md",
                "Import/EGM.md",
                "Installation/EGM.md",
                "Presentation/EGM.md",
                "Server/EGM.md",
                "State/ChatRecall/EGM.md",
                "State/EGM.md",
                "Theme/EGM.md",
                "Tools/Automation/EGM.md",
                "Tools/Browser/EGM.md",
                "Tools/Codemode/EGM.md",
                "Tools/ComputerUse/EGM.md",
                "Tools/Core/AgentMode/EGM.md",
                "Tools/Core/EGM.md",
                "Tools/Custom/EGM.md",
                "Tools/EGM.md",
                "Tools/File/EGM.md",
                "Tools/Guardrails/EGM.md",
                "Tools/Hooks/EGM.md",
                "Tools/MCP/EGM.md",
                "Tools/Memory/EGM.md",
                "Tools/Planning/EGM.md",
                "Tools/Projects/EGM.md",
                "Tools/Registry/EGM.md",
                "Tools/Repl/EGM.md",
                "Tools/Tasks/EGM.md",
                "Tools/Terminal/EGM.md",
                "Tools/Web/EGM.md",
                "Workflows/EGM.md"
            ],
            cSettings: [
                .define("SQLITE_HAS_CODEC")
            ],
            linkerSettings: [
                .linkedFramework("JavaScriptCore"),
                // EVERY CONSUMER OF TurboSpark HAS TO REPEAT THIS, and that
                // is a SwiftPM limitation rather than a mistake here: a
                // library search path in `unsafeFlags` is resolved against
                // the root of the package being BUILT, not the package that
                // declared it. So TurboSpark's own `-LSources/CTurboSpark`
                // is correct when its tests link and wrong for everyone
                // else, and the path below is this package's view of the
                // same directory.
                .unsafeFlags([
                    "-L../TurboSpark/Sources/CTurboSpark",
                    "-Xlinker", "-force_load",
                    "-Xlinker", "../TurboSpark/Sources/CTurboSpark/libturbospark_ffi.a",
                    "-Xlinker", "-rpath",
                    "-Xlinker", "@executable_path/../Frameworks",
                    // A bare SwiftPM executable has no Info.plist, so AppKit
                    // pinned the menu bar to English whatever the language
                    // picker wrote to AppleLanguages. The embedded copy
                    // declares the catalog's languages (see the file).
                    // Editing it needs a relink: SwiftPM does not track it.
                    "-Xlinker", "-sectcreate",
                    "-Xlinker", "__TEXT",
                    "-Xlinker", "__info_plist",
                    "-Xlinker", "Localization/Info.plist",
                ] + sdkVersionFlags)
            ]
        ),
        // Draws images for the `turbospark-image` command. The bundle script
        // ships it as Contents/Helpers/turbospark-image-mlx.
        .executableTarget(
            name: "TurboSparkImageMLX",
            dependencies: [
                .product(name: "Anima", package: "anima"),
                .product(name: "ImageLoRAEngine", package: "imagelora"),
                .product(name: "Logging", package: "swift-log"),
                .product(name: "QwenImage", package: "qwenimage"),
                .product(name: "ZImage", package: "zimage")
            ],
            exclude: ["EGM.md"]
        ),
        .executableTarget(
            name: "ZImageMLXBenchmark",
            dependencies: [.product(name: "ZImage", package: "zimage")],
            path: "Benchmarks/ZImageMLXBenchmark",
            exclude: ["EGM.md"]
        ),
        .executableTarget(
            name: "QwenImageMLXBenchmark",
            dependencies: [.product(name: "QwenImage", package: "qwenimage")],
            path: "Benchmarks/QwenImageMLXBenchmark",
            exclude: ["EGM.md"]
        ),
        .executableTarget(
            name: "AnimaMLXBenchmark",
            dependencies: [.product(name: "Anima", package: "anima")],
            path: "Benchmarks/AnimaMLXBenchmark",
            exclude: ["EGM.md"]
        ),
        .target(
            name: "DOMSnapshotFixtures",
            path: "Tests/TurboSparkAppTests/Fixtures/DOMSnapshotService",
            resources: [
                .process("forms.html"),
                .process("dialogs.html"),
                .process("dynamic-rerender.html"),
                .process("credential-fields.html")
            ]
        ),
        .testTarget(
            name: "TurboSparkAppTests",
            dependencies: [
                "TurboSparkApp",
                "ComputerUseKit",
                "DOMSnapshotFixtures",
                .product(name: "TurboSpark", package: "TurboSpark"),
                .product(name: "ImageLoRAEngine", package: "imagelora"),
                .product(name: "VoiceIsolatorMLX", package: "voiceisolatormlx"),
                .product(name: "SQLCipher", package: "SQLCipher.swift"),
                .product(name: "Syntext", package: "syntext"),
                .product(name: "SyntextContext", package: "syntext"),
                .product(name: "FluidAudio", package: "FluidAudio")
            ],
            exclude: [
                "Fixtures/DOMSnapshotService",
                // Read by path, shared with scripts/check-design.py.
                "DesignRules.json"
            ],
            cSettings: [
                .define("SQLITE_HAS_CODEC")
            ],
            linkerSettings: [
                .unsafeFlags([
                    "-L../TurboSpark/Sources/CTurboSpark",
                    "-Xlinker", "-force_load",
                    "-Xlinker", "../TurboSpark/Sources/CTurboSpark/libturbospark_ffi.a",
                ])
            ]
        )
    ]
)
