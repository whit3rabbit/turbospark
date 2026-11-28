# Swift Packages & macOS Application

This directory contains the Swift packages and native desktop application for TurboSpark:
1. **`TurboSpark`**: The core SwiftPM library package providing idiomatic Swift async/await bindings over the in-process C ABI (`crates/ffi`).
2. **`TurboSparkApp`**: The native macOS SwiftUI desktop chat and model management application, featuring a multi-turn agent runtime, native tool execution, Model Context Protocol (MCP) client, Syntext code search, and an embedded API server.

`TurboSpark` runs on macOS 13.0+ (Ventura) and `TurboSparkApp` runs on macOS 14.0+ (Sonoma), both on Apple Silicon. Text and Image inference use the in-process Metal engine. The TypeSafe API pane manages a separate loopback OpenKind daemon.

---

## Directory Structure

```
swift/
+-- docs/                            # Architectural, audit, and reference guides
+-- TurboSpark/                      # SwiftPM library package (macOS 13.0+)
|   +-- Package.swift
|   +-- Sources/
|   |   +-- CTurboSpark/             # Staged C header and staticlib (gitignored)
|   |   \-- TurboSpark/              # Swift async API (Session, Catalog, Server, Types, Errors)
|   \-- Tests/
|       \-- TurboSparkTests/         # ABI surface and real-install integration tests
\-- TurboSparkApp/                   # macOS SwiftUI Application (macOS 14.0+)
    +-- Package.swift
    +-- Localization/                # String catalogs (Localizable.xcstrings) and Info.plist
    +-- Sources/TurboSparkApp/
    |   +-- App/                     # Entry point (TurboSparkApp.swift, RootView.swift)
    |   +-- Audio/                   # Audio Studio: recording, transcription, TTS, voice cloning, music
    |   +-- Browser/                 # Built-in browser panes, tabs, and BrowserSettings
    |   +-- BrowserAutomation/       # Agent-driven browser automation, DOMSnapshotTypes, and DOMSnapshotScript
    |   +-- Chrome/                  # Window chrome, top bar, navigation rail, status bar, fan readout
    |   +-- Components/              # Settings panes (Appearance, MCP, Plugins, Models, Soul Prompt)
    |   +-- ComputerUse/             # Computer use for local vision models (talks to the helper app)
    |   +-- Diagnostics/             # Inspector, telemetry, sampling, runner diagnostics, usage dashboard
    |   +-- Files/                   # AttachmentImporter, FilePreviewView, FilesSectionView
    |   +-- Generation/              # Chat sidebar, message row, streaming row, prompt composer, context ring
    |   +-- Humanize/                # Text rewriting, diff calculation, custom rules, and audit
    |   +-- Images/                  # Image generation UI: composer, gallery, styles
    |   +-- Import/                  # Chrome bookmark importer, MarkdownFrontmatterParser
    |   +-- Installation/            # Model catalog downloader, ModelDetailPaneView, probe
    |   +-- Networking/              # Remote provider clients (Anthropic, OpenAI-compatible), SSE, redaction
    |   +-- Plugins/                 # Plugin UI
    |   +-- Presentation/            # Markdown rendering, document text extraction (PDF/Word/Excel)
    |   +-- Server/                  # Text/Image server and TypeSafe playground UI
    |   +-- State/                   # AppModel coordinator, ProfileDatabase (+Workflows/+Assets), ProfileRepository, vault
    |   +-- Theme/                  # Typography, colors, appearance tokens, dock icon, accessibility
    |   +-- Tools/                   # Agent tools, MCP client, Syntext search, sandbox, command gate
    |   +-- Whiteboard/              # Whiteboard canvas
    |   \-- Workflows/               # Workflow run engine, WorkflowAST, WorkflowLexer, and journal
    +-- Sources/ComputerUseKit/      # Computer use wire protocol shared with the helper
    +-- Sources/TurboSparkComputerUse/  # Helper app that owns the Accessibility and Screen Recording grants
    +-- Vendor/                      # Vendored Swift packages (QwenImage, VoiceIsolatorMLX, Qwen3TTS, ZImage)
    +-- Sources/TurboSparkAppResources/
    |   \-- Resources/               # Bundled prompts, logos, fonts, icons, permission-gate weights, compiled .lproj
    \-- Tests/TurboSparkAppTests/    # 100+ app unit and integration tests
```

---

## Prerequisites

- **macOS**: 13.0 (Ventura) or newer for `TurboSpark` library; 14.0 (Sonoma) or newer for `TurboSparkApp` on Apple Silicon (M1/M2/M3/M4).
- **Rust toolchain**: Stable with target `aarch64-apple-darwin` (`rustup target add aarch64-apple-darwin`).
- **Xcode Command Line Tools**: `xcode-select --install` or full Xcode with Metal toolchain (`xcrun -sdk macosx metal`).
- **Swift**: Swift 5.9+ or Swift 6.

---

## Building and Running

All targets are driven from the repository root `Makefile`.

### 1. Build the FFI Static Library

Before building or testing any Swift package, build the Rust `turbospark-ffi` static library and stage the canonical header:

```sh
make swift-lib
```

This compiles `crates/ffi` for `aarch64-apple-darwin` with `MACOSX_DEPLOYMENT_TARGET=13.0` and stages `libturbospark_ffi.a` and `turbospark.h` into `swift/TurboSpark/Sources/CTurboSpark/`.

### 2. Compile String Catalogs

Before building `TurboSparkApp`, string catalogs must be compiled into runtime `.lproj` resources:

```sh
make compile-strings
# or directly:
# ./scripts/compile-strings.sh
```

### 3. Build the macOS App

Debug build:
```sh
make swift-app-build
```

Release build:
```sh
make swift-app-release
```

Package self-contained `.app` bundle or `.dmg` installer:
```sh
# Produces dist/TurboSpark.app with bundled CLI binaries
make app-bundle

# Produces verified, mountable dist/TurboSpark-<version>.dmg
make dmg
```

### 4. Run the macOS App

```sh
make swift-app
# or alias:
make swift-demo
```

### 5. Run Tests

- **C ABI & Surface Tests** (`swift/TurboSpark` only, no downloaded model required):
  ```sh
  make swift-test
  ```

- **App Unit Tests** (covers state, tools, MCP, permissions, localization, git worktrees):
  ```sh
  make swift-test-app
  ```

- **End-to-End Real Model Tests** (requires a `.gturbo` model directory):
  ```sh
  make swift-test-real MODEL=~/models/gemma4.gturbo
  ```

- **Speculation Refusal & Vision Tests** (optional second and third installs):
  ```sh
  make swift-test-real MODEL=~/models/qwen38-27b-mtp.gturbo \
                       BLOCKED=~/models/ornith35b.gturbo \
                       IMAGE=~/models/vision-test.gturbo
  ```

---

## Swift API Overview (`TurboSpark`)

### Session Generation

```swift
import TurboSpark

let options = OpenOptions()
let session = try await TurboSparkSession(modelPath: "~/models/gemma4.gturbo", options: options)

var genOptions = GenerateOptions()
genOptions.temperature = 0.2
genOptions.reasoning = .medium

let messages = [ChatMessage(role: .user, content: "Explain how flash attention works.")]
for try await event in session.generate(messages, options: genOptions) {
    switch event {
    case .prefill(let done, let total):
        print("Prefill: \(done)/\(total)")
    case .content(let text):
        print(text, terminator: "")
    case .reasoning(let thinking):
        print("Thinking: \(thinking)")
    case .toolCall(let call):
        print("Tool call: \(call.name)(\(call.argumentsJSON))")
    case .stopped(let stopReason, _, _):
        print("Stopped: \(stopReason)")
    case .finished(let result):
        print("\nCompleted: \(result.newTokens) tokens, stop reason: \(result.stopReason)")
    }
}

// Non-blocking cancellation from any thread or Task
session.cancel()
```

### Catalog Management

```swift
import TurboSpark

// List installed and available models
let installed = try TurboSparkCatalog.installed()
let available = try TurboSparkCatalog.available()

// Stream download and repack directly from Hugging Face
for try await event in TurboSparkCatalog.install("gemma4") {
    switch event {
    case .stage(let name):
        print("Stage: \(name)")
    case .bytes(let done, let total):
        print("Progress: \(done)/\(total) bytes")
    case .finished(let model):
        print("Installed \(model.alias) at \(model.path)")
    }
}
```

### Local Text and Image API server

```swift
import TurboSpark

// Start the TurboSpark server on loopback
let server = try TurboSparkServer.start(options: ServerOptions(port: 8080))
try server.attach(session)
if let url = server.baseURL {
    print("API server listening at \(url)/v1/chat/completions")
}
```

`ServerOptions.prefixReuse` sets a process-level posture, applied at attach
to every session the server serves, including ones attached later. `nil`
(the default) leaves each attached session's own open-time decision alone.
Pass `false` for a server with more than one client: once a session is
attached, one engine's KV cache is reachable by every client of the server,
so prefix reuse can make a match against another client's prompt observable
through response timing.

The app's API workspace also includes Image generation and a separate
TypeSafe OpenKind service with a native playground. See
[Swift API workspace](docs/SWIFT_API_WORKSPACE.md).

---

## macOS Application Highlights (`TurboSparkApp`)

1. **Multi-Turn Agent Runtime**:
   Autonomous execution loops supporting native tools (terminal shell commands, file viewing, targeted multi-line editing, Syntext code search, git management, and web browsing).
2. **Model Context Protocol (MCP) Client & Marketplace**:
   Supports both standard stdio and SSE MCP servers with interactive approval policies, schema validation, and tool search progressive disclosure.
3. **Syntext Indexed Code Search**:
   Opt-in per-project indexing (`SYNTEXT.md`) for fast regex and literal code search, kept fresh by agent file writes and bounded git detection. The same library's context engine recalls a long chat's earlier turns (`SYNTEXT_CONTEXT.md`).
4. **Context Ring & Compaction**:
   Visual context usage indicator displaying exact token consumption with breakdown popovers (system instructions, memory, turns, tools, attachments) and automatic conversation compaction (`SWIFT_COMPACTION.md`).
5. **Soul Prompts & Project Customization**:
   Customizable personality and system prompt directives with per-project `SOUL.md` instruction loading.
6. **Goal-Driven Execution Loops**:
   Long-running `/goal` commands that iterate until completion with stall detection, check-in schedules, and stop evaluation (`SWIFT_GOALS.md`).
7. **Accessibility & Theming**:
   Full VoiceOver integration, dynamic typography, dark/light themes, and strict macOS Reduce Transparency support.
8. **Audio Studio**:
   Recording, transcription, text to speech, music, and a two-column Voice Cloning page: drop, import, record, or pick a reference voice, confirm consent for that exact region, write the script, and follow the run's stages before the take appears in the takes list ([Audio workspace](../docs/AUDIO_WORKSPACE.md)).

---

## Permission Gate & Containment

`TurboSparkApp` executes model-proposed shell commands with security boundaries. In `.agentAuto` mode, safe read-only operations run without prompts while mutating commands trigger approval sheets. The safety barrier combines an allowlist in `TerminalCommandClassifier` with a bundled 192 KiB linear classifier (`CommandGate`) that scores commands for hazard and obfuscation in approximately 30 microseconds.

See [`docs/PERMISSION_GATE.md`](../docs/PERMISSION_GATE.md) and [`swift/docs/SWIFT_TOOLS.md`](docs/SWIFT_TOOLS.md) for full design and security details.

---

## Feature Architecture Guides

Comprehensive documentation lives in `swift/docs/`:

| Page | Covers |
|---|---|
| [`swift/docs/SWIFT_TOOLS.md`](docs/SWIFT_TOOLS.md) | Native tool execution, containment, sandboxing, hooks, and MCP client |
| [`swift/docs/SWIFT_TOOL_CATALOG.md`](docs/SWIFT_TOOL_CATALOG.md) | Reference catalog for all built-in agent tools and parameters |
| [`swift/docs/SYNTEXT.md`](docs/SYNTEXT.md) | Syntext indexed code search, project indexing, the package pin, and freshness |
| [`swift/docs/SYNTEXT_CONTEXT.md`](docs/SYNTEXT_CONTEXT.md) | Conversation recall on syntext's context engine: memory vs recall, wiring, gates, limitations |
| [`swift/docs/SWIFT_AGENT_MODE.md`](docs/SWIFT_AGENT_MODE.md) | The `.agentAuto` classifier permission mode and safety gates |
| [`swift/docs/SWIFT_PLUGINS.md`](docs/SWIFT_PLUGINS.md) | Plugin system manifest, contributions, lifecycle, and marketplace |
| [`swift/docs/SWIFT_SKILLS.md`](docs/SWIFT_SKILLS.md) | Agent skills architecture, scopes, file layout, and marketplace |
| [`swift/docs/SWIFT_MEMORY.md`](docs/SWIFT_MEMORY.md) | Approved memory claims: ledger, capture, recall, forget, and how memory differs from conversation recall |
| [`swift/docs/SWIFT_COMPACTION.md`](docs/SWIFT_COMPACTION.md) | Context compaction thresholds, summarization, and boundary rules |
| [`swift/docs/SWIFT_GOALS.md`](docs/SWIFT_GOALS.md) | Autonomous `/goal` loop, stall checks, and stop evaluators |
| [`swift/docs/SWIFT_CONTEXT_RING.md`](docs/SWIFT_CONTEXT_RING.md) | Composer context ring, tint tiers, and breakdown popovers |
| [`swift/docs/SWIFT_TURN_PIPELINE.md`](docs/SWIFT_TURN_PIPELINE.md) | Message queue, mid-turn steering at step boundaries, and system reminders |
| [`swift/docs/SWIFT_MESSAGE_EDITING.md`](docs/SWIFT_MESSAGE_EDITING.md) | Message edit, retry, and branching with version switching |
| [`swift/docs/SWIFT_MODEL_HUB.md`](docs/SWIFT_MODEL_HUB.md) | Catalog browsing, probing, fit evaluation, and server model attachment |
| [`swift/docs/SWIFT_PROFILES.md`](docs/SWIFT_PROFILES.md) | User profiles, settings isolation, and profile switching |
| [`swift/docs/SWIFT_LOCALIZATION.md`](docs/SWIFT_LOCALIZATION.md) | String catalog compilation, lproj structure, and parity gates |
| [`swift/docs/KEYBOARD_SHORTCUTS.md`](docs/KEYBOARD_SHORTCUTS.md) | Menu commands, keyboard shortcuts, and VoiceOver accessibility |
| [`DESIGN.md`](../DESIGN.md) | UI design rules and the shared control, surface, progress, and motion vocabulary |
| [`docs/AUDIO_WORKSPACE.md`](../docs/AUDIO_WORKSPACE.md) | Audio Studio: recording, transcription, speech, voice cloning, and music |
| [`swift/docs/SWIFT_SETTINGS_AUDIT.md`](docs/SWIFT_SETTINGS_AUDIT.md) | Settings persistence, UI control wiring, and audit checklist |
| [`swift/docs/SWIFT_STATE_LEDGER.md`](docs/SWIFT_STATE_LEDGER.md) | State defect ledger (`state#N`) documenting state mitigations |

For low-level C ABI and Swift binding contracts, see [`docs/SWIFT_BINDINGS.md`](../docs/SWIFT_BINDINGS.md).
