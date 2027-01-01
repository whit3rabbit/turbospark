# swift/

This is the macOS product surface. It includes the Swift package, bindings,
TurboSparkApp, and release scripts.

Keep the seams explicit. Rust ABI changes, staged headers, Swift wrappers, and
app packaging can fail independently even when one layer builds cleanly.

Short seams. Verify each one before release.

## Read first

- [Design rules](../DESIGN.md): ALWAYS read before any UI or design change
  (views, controls, copy, color, type, layout, menus, shortcuts, motion).
  It covers accessibility, theming, localization, and layout.
- [Design system](../docs/design-system/README.md): tokens, component
  guides, and contrast figures for every theme. Use it with DESIGN.md for
  exact values. Never paste its hex values into Swift: use the theme
  accessors it maps them to.
- [Detailed archived Swift guide](../.claude/docs/modules/swift.md)
- [Swift tool implementation](docs/SWIFT_TOOLS.md)
- [Swift skills](docs/SWIFT_SKILLS.md)
- [Swift storage](docs/storage.md)
- [Crash recovery and containment limits](docs/SWIFT_CRASH_RECOVERY.md)
- [Trajectory log (local, off by default, plaintext)](docs/SWIFT_TRAJECTORY.md)
- [Remote providers (API keys only, opt-in, foundation layers)](docs/SWIFT_REMOTE_PROVIDERS.md)
- [Swift memory architecture](docs/SWIFT_MEMORY.md)
- [Syntext code search](docs/SYNTEXT.md) and
  [conversation recall (Syntext context engine)](docs/SYNTEXT_CONTEXT.md)
- [Swift localization](docs/SWIFT_LOCALIZATION.md)
- [Swift audio and meeting notes architecture](docs/SWIFT_AUDIO_MEETING_NOTES.md)
- [Swift keyboard and accessibility](docs/KEYBOARD_SHORTCUTS.md)
- [Swift API workspace](docs/SWIFT_API_WORKSPACE.md)
- [Automatic app updates](docs/AUTO_UPDATE.md)
- [Download manager](docs/DOWNLOAD_MANAGER.md)
- [Rust binding contract](../docs/SWIFT_BINDINGS.md)
- [Verification reference](../.claude/docs/verification.md)

## Build order

```sh
make swift-lib
make swift-test
make swift-test-app
make swift-test-qwenimage
make swift-test-zimage
make swift-test-imagelora
make swift-test-anima
make swift-test-voiceisolator
make swift-test-real MODEL=/path/to/model
make swift-app
make app-bundle
make dmg
```

`make swift-lib` stages the static library and handwritten header into the
Swift package. Run it before SwiftPM tests when the Rust ABI or generated
staging files changed.

## Rules

- Keep the Rust ABI, staged header, Swift wrapper, and capability predicates
  synchronized. A Rust-only test does not validate the handwritten header.
- The app is a full multi-chat product with persistence, projects, tools,
  model discovery, attachments, localization, and phase inspection. Do not
  describe it as a minimal demo.
- Keep app bundle and DMG creation in the release scripts. Verify the mounted
  DMG contents, not only the packager exit code.
- Localization changes go through the string catalog and ten parity gates
  (`swift/docs/SWIFT_LOCALIZATION.md`). Key-only initializers outside `Text`
  must never take bare string literals. Use `AppStrings.localized("Key")` for
  UI strings without `Text`. `Localization/Info.plist` declares
  `CFBundleLocalizations` for all 21 languages so menu bar and system dialogs
  follow the in-app picker after relaunch.
- Office documents (docx, xlsx, pptx and the macro-enabled variants) are
  hostile input. `OfficeRenderModel` renders them read-only inside the bounds
  in `OfficeRenderLimits`; keep every read behind `OfficePackage`, never
  follow an external relationship, never enable entity resolution, and fall
  back to QuickLook on any failure (`docs/designs/zcode-parity/ZP-08-office-document-rendering.md`).
- Containment: SwiftUI cannot catch a trap in a view body, so do not add a
  wrapper that claims to. Parse and decode untrusted or truncated input with
  typed errors and render a failure state, and avoid force unwraps, `try!` and
  unchecked subscripts on disk, document, network or model data in code a view
  reaches. `CrashRecoveryStore` marks a session at launch and clears it only in
  `applicationWillTerminate` (`docs/SWIFT_CRASH_RECOVERY.md`).
- Store durability: `AppJSONStore` quarantines unreadable or corrupt JSON
  files (`corrupt-...`) instead of overwriting them on save, preventing silent
  data loss.
- Generation menu shortcuts: `Cmd+Return` and `Cmd+.` are scoped by workspace.
  `runsChatGenerationCommand` enables chat generation only in Chat. Full-bleed
  workspaces (`.images`, `.audio`, `.humanize`) declare `ownsGenerationShortcuts`
  to bind those chords to their own run/stop controls.
- Concurrent chats (ZP-23): one turn at a time app-wide. A chat that owns the
  running turn is `generatingChatID`; any other chat can be selected, created
  or deleted while it runs (`ChatGenerationCoordinator.verdict`), and the live
  buffer (`outputText`) is drawn only for that chat. Chat-level guards must
  ask `laneVerdict`, not `generating`, unless they touch workspace-global
  state. Every site that raises `generating` for a chat turn must call
  `claimLane(for:)`; unattributed work keeps the blanket refusal. A tool
  proposal from a chat that is not selected parks and replays when the chat is
  foreground, so nothing runs unattended in the background. Deferred items and
  the reasoning: `docs/designs/zcode-parity/ZP-23-concurrent-chats.md`.
- Helper requests (titles, summaries, verdicts) that ask for reasoning `.off`
  and read only `.content` call `session.generateAnswer` (`AppAnswerStream`),
  never `session.generate`. Muse Glimmer's template cannot turn thinking off,
  so a small cap ends inside the thinking and the helper gets nothing, with no
  error. `AppAnswerStreamTests` pins which files may call `session.generate`,
  and why.
- Tool options in Chat vs Projects: In Chat (`interactionMode == .chat`), tools
  can be toggled on/off via `chatToolsEnabled` (persisted in `MacAppSettings`,
  default true, switched from the Tools chip popover below the prompt composer
  or the composer plus menu, and configured in General Settings). When enabled in
  Chat, file, search and shell tools, user-scope custom tools and app-level MCP
  servers work in the chat's own private folder (`ChatWorkingFolder`), resolved
  only by `AppToolRegistry.workingRoot(project:chatID:)`. Never use `/`, the
  home directory or a placeholder as a root. Only `projectOnlyToolNames`
  (worktrees, language-server tools) need a project, and the offer, the picker
  and `execute` all read that one set. The chat folder is a working directory,
  never a `projectURL`: skills, hooks, agents, custom tools and MCP config must
  not be looked up in it, because the model writes there. Permissions use the
  chat's mode, which asks before shell commands and file writes by default.
- Tool profiles (`AppToolProfile`, `AppModel+ToolProfiles`): a profile only
  REMOVES tools. `AppToolCatalog.captureTurnAvailableTools(profile:)` narrows
  the one capture that feeds the prompt, the native lane, the token estimate
  and `TurnAvailableTools.validate`, so a removed tool is refused at execution,
  not just unlisted. Built-ins (Default, Minimal, Read-only) are code-defined
  and never persisted; only `customToolProfiles` are stored. A profile stores
  lowercase keys from `AppToolCatalog.profileKey(for:)` (`read`, `write`,
  `edit` fold the file handlers' aliases), so a stored profile survives a
  rename of the advertised name. The composer popover edits an unsaved session
  override (`toolProfileOverride`), never the saved profile. Prompt sections
  that name a tool (`TodoWrite`, `agent`) must stay conditional on that tool
  being offered. The profile applies to interactive turns only, not to
  `SubagentRunner` or `AutomationExecutors`.
- Tool call normalization (`Tools/Core/ToolCallNormalization.swift`):
  `TurnAvailableTools.validate` resolves a call's tool name (case, then
  family such as `read`/`read_file`/`FileRead`, `bash`/`shell`) and renames
  argument keys (`filePath`, `path`, `oldString`, `include`, `numResults`) to
  the offered definition's declared properties BEFORE schema validation, and
  the dispatch gate then carries the offered name. It only resolves to tools
  the turn offered, so it never widens a profile or agent allowlist. Do not
  make two tools with different schemas share a family (`Grep` and
  `grep_search` stay separate). `docs/TOOL_NAME_ALIGNMENT.md` has the
  comparison with Claude Code, opencode and Pi and what is left undone.
- Resources live in the `TurboSparkAppResources` target
  (`Sources/TurboSparkAppResources/Resources`), and the `TurboSparkApp` target
  declares none. `Bundle.module` in the app is a hand-written forwarder
  (`Theme/ResourceBundle.swift`) to `AppResources.bundle`, which checks
  `Bundle.main.resourceURL` first. Do not add `resources:` to `TurboSparkApp`:
  SwiftPM then generates its own `Bundle.module`, which collides, and on Xcode
  16.4's native build system it looks only at the `.app` root and a
  build-machine path, which crashed v0.2.0 and v0.3.0 on launch. The bundle
  cannot move to the root instead: `codesign` rejects anything there but
  `Contents/`, symlinks included.
- A bundle that packages is not a bundle that starts. Run
  `scripts/verify-app-bundle.sh` (it launches the built app and checks every
  Mach-O's deployment target) after any change to bundle layout, resources,
  `Package.swift`, or the Xcode pin. CI runs it before the DMG is built.
- syntext is pinned `exact:` from 2.7.1 on. Never pin an exact tag up to
  2.7.0: those tags pin the previous release's xcframework, and
  `exact: "2.5.0"` linked 2.4.0 with no error. For one of those, pin its
  `swift-vX.Y.Z` commit by `revision:`. After any bump,
  `.build/workspace-state.json` must name the matching zip
  (`docs/SYNTEXT.md` section 6). An archive member built above the 14.0 floor
  is only an ld warning, which `verify-app-bundle.sh` cannot see.
- Never write or read the Keychain at launch for a feature the user has not
  turned on. The app is ad-hoc signed, so every new build is a different
  identity from the one that created an item, and macOS asks again on each
  update. Storage is opt-in per credential (the TypeSafe key:
  `TypeSafeKeychain.isKeychainEnabled`, the server key:
  `ServerKeychain.resolveOptIn`, which keeps an item an earlier version
  stored rather than dropping the key). Probe for an item with an
  attributes-only query, never by reading the secret. Show the system's reason
  on failure (`TypeSafeKeychain.describe`), not a bare "could not save".
  Do not launch the installed or an older build to compare behavior while
  testing credential storage: builds before v0.3.2 create the TypeSafe Keychain
  item at start when it is missing and read it on every start, which recreates
  the state under test.
- "Start server on launch" never serves keyless. With no key in the field
  (no Keychain opt-in, or a failed read) the auto-start branch in
  `AppModel+Persistence.swift` refuses with a warning toast
  (`AppModel.autoStartNeedsKey`, #150): an auto-start never shows the
  Server pane that warns about a missing key. A start the user clicks may
  still run keyless, because the pane shows the warning there.
- macOS privacy prompts (microphone, screen and system audio recording) are
  opt-in the same way. Only `RecordingPermissions` calls
  `AVCaptureDevice.requestAccess` or `CGRequestScreenCaptureAccess`, from the
  access sheet's Allow button. `AudioCapture` and the controller only check
  status (`microphoneAccessAllowed`, `systemAudioAccessAllowed`) and throw,
  and every `SCShareableContent` query sits behind that check, because a
  query prompts when access is missing. A new capture entry point uses
  `.recordingAccessGate` (DESIGN.md, Asking for macOS access). A declined
  permission must leave import, transcription, and the other source usable.
  `RecordingPermissionsTests` scans `Sources/` for the prompt APIs.
- On macOS 14.2+ system audio is a process tap, governed by System Audio
  Recording Only, which has no public status or request API (do not add the
  private TCC preflight without asking). `RecordingPermissions` reports
  `.checkedByMacOS` once the explanation was seen and never reads screen
  recording on that path. macOS prompts when the tap first starts.
- Computer use's Accessibility and Screen Recording grants belong to the
  separate helper app (`Sources/TurboSparkComputerUse`), never to TurboSpark,
  whose ad-hoc identity changes every update. The app never calls
  `AXIsProcessTrustedWithOptions`. The helper prompts only on a
  `requestPermission` the app sends from the user's Allow click. Changing
  `Sources/ComputerUseKit` or the helper makes a new helper binary, and users
  grant it again. Read `docs/COMPUTER_USE.md` first.
- Test permission flows in the bundled app (`make app-bundle`), not
  `swift run`. An unbundled build is attributed to the app that launched it
  (Terminal, Xcode), so its prompts and System Settings rows name that app.
  `tccutil reset Microphone com.whit3rabbit.turbospark` (and `ScreenCapture`)
  returns the bundle to never asked. It resets the installed app too.
- The API destination has three modes. Text and Image share the TurboSpark
  Rust listener, address, and key. TypeSafe manages a separate loopback
  `openkindd` process, URL, and API key through the OpenKind Swift package.
  The key is in memory per launch unless the user opts in to Keychain storage. Keep its native playground on the typed `SystemRequest` client;
  form and raw JSON must produce the same request contract.
- The Image API and Images screen share one resident MLX image session and
  serialize generation through `ImageJobCoordinator`. Stop and detach must
  cancel queued and active served image jobs. Keep base64 PNGs out of traffic
  text previews.
- The app bundle and mounted DMG must contain an executable `openkindd`, in
  `Contents/Helpers/openkind` with its own `mlx.metallib`. Never put either in
  `Contents/MacOS`: MLX would load the daemon's kernels into the app.
  Pin the OpenKind Swift package and daemon to the same published revision
  for release; a sibling package path is for development only.
  The daemon build (`openkind-server --features mlx`) needs `SDKROOT` and
  `BINDGEN_EXTRA_CLANG_ARGS="-isysroot $SDKROOT"` under Xcode 27, or
  mlx-sys's bindgen fails on `stdlib.h`. `make-app-bundle.sh` sets both.
- Keep user data and model storage scoped through the documented profile and
  storage abstractions. Do not invent another `~/.turbospark` path.
- Accessibility and keyboard changes must follow the existing shortcuts and
  VoiceOver contracts.
- Every UI or design change follows [DESIGN.md](../DESIGN.md): build from
  its shared control vocabulary (`Theme/AppControls.swift`,
  `Theme/AppSurfaces.swift`, `Theme/AppProgressBar.swift`,
  `Theme/AppPreferenceOptions.swift`, `Theme/AppStrings.swift`,
  `Theme/TurboSparkMotion.swift`), not local variants, and run its
  verification list.
- Voice cloning consent covers one exact reference region
  (`AudioCloneOptions.consentedReference`) and lapses on any retrim. A UI
  seam that sets the reference (drop, import, inline recording, reuse from a
  take, Clean reference) never sets or copies consent. Clean reference
  enhances only the trimmed region into a new `.enhancement` take, leaves the
  source take as it was, and clears consent when that take becomes the
  reference (`AudioVoiceReferenceCleaningTests`). A voice reference recording captures
  the microphone through local flags and never writes the Record page's
  capture settings. `AudioVoiceCloneWorkspaceTests` pins all three. The
  reference transcript follows the region: choosing a take replaces it with
  that take's own (or none), and any retrim clears it, because OmniVoice
  speaks a mismatched transcript in place of the script
  (`crates/audio/src/tts/omnivoice/README.md`). The same tests pin both.
  The OmniVoice and Drama 3 clone requests carry the user's reference
  transcript, trimmed and omitted when blank, and clear the instruction
  (`nativeCloneRequest`); MegaTTS3's request sends none, because the engine
  aligns the reference itself.
- The Voice Cloning page only presents models with native Metal or MLX
  acceleration (`clonesNatively`). Portable CPU-only models remain gated to
  the Advanced portable experiment and must not be presented as voice clone
  options until an accelerated backend is implemented. OmniVoice, MegaTTS3
  and Drama 3 are Metal-accelerated and present on the Voice Cloning page.
  A new native cloner stays unlisted until `nativeCloneRequest` builds its
  request shape and its family joins `nativeCloneRequestFamilies`. Without
  that it gets MegaTTS3's request, which the runtime refuses.
  Drama 3 and OmniVoice also speak on Voiceover with no reference
  (`referenceFreeSpeechFamilies`). Whether a run clones follows the
  recipe's speech mode (`runClonesNatively`), which `normalizeModelOptions`
  sets by page, never the profile alone. MegaTTS3 always clones.
  Breeze TTS 2 (`breeze_tts`, Swift MLX, `.breezeMLX`) is a native cloner
  in this sense: its request is `nativeCloneRequest`'s, it needs the exact
  reference transcript, and `BreezeTTSSpeech.modelRequest` refuses a
  reference without consent again because the Swift job runs outside the
  Rust session's own check. Its resident `breezeModel` is cleared wherever
  `qwenModel` is (`docs/BREEZE_TTS.md`).
- Audio model residency lifecycle is managed by `AudioWorkspaceController`
  (`isModelLoaded`, `canLoadModel`, `canUnloadModel`). Unloading is wired into
  `AppModel.canUnloadAnyModel` and the toolbar's unload button, ensuring audio
  models can be loaded and unloaded consistently with text and image sessions.
  The toolbar observes AppModel, so AppModel republishes when
  `canUnloadModel` flips (`forwardAudioUnloadChanges`). An AppModel predicate
  that reads another nested controller needs the same forwarding, or its
  views stay stale until something else republishes.
- A Qwen3-TTS load runs its Swift-side work through
  `AudioModelOpening.perform`, not beside it: an opening enters its stop
  barrier at init and only `open` or `perform` ends it, and
  `stopAndDrain` waits on that barrier, so verification run outside
  `perform` hangs a shutdown forever. A managed install refuses to load
  without a verification token (`CancellationError`, thrown inside
  `perform` so the barrier still ends); a chosen folder has no catalog
  install to verify and loads without one. Byte verification is what keeps
  a tampered or truncated download from loading.
  `AudioQwenLoadShutdownTests` pins both the refusal and the drain.
- Audio meeting notes and summary isolation: Post-meeting summary and action
  item generation (`AudioMeetingNotesAdvisor`, `AudioMeetingNotesView`) strictly
  mutates `item.summary` and never modifies or overwrites `item.transcripts`,
  `item.transcriptText` or `item.userNotes`. The raw timestamped transcript
  remains immutable ground truth, and the user's notes are only ever written
  by the user. Ask answers are session-only and never saved.
- Enhancement and separation (Clean Up, `AudioWorkspaceJobs`) save their
  result as a new take; the source take is never changed. The request must
  carry the rate (and, for separation, the channel layout) the take was read
  in (`AudioEnhancementRequestTests`, `AudioSeparationRequestTests`).
- The offline Voice Isolator (`voice-isolator-v1`) runs on the vendored MLX
  port (`Audio/VoiceIsolatorMLXModel.swift`, `Vendor/VoiceIsolatorMLX`), not
  the Rust session; its catalog provider stays `.rust`. The model is resident
  like the Qwen model, so release `voiceIsolatorModel` wherever `qwenModel`
  is released. Only an MLX construction failure falls back to Rust; a
  finding or verification failure propagates (`VoiceIsolatorMLXTests`).
- Live noise reduction (`AudioLiveVoiceCleaner`, "Reduce background noise")
  stays off by default and cleans only the microphone feed to live text. The
  saved recording and the final pass keep the original audio, and running
  late, a backed-up queue, or a failed open or push falls back to raw audio
  for the rest of the take (`AudioLiveNoiseReductionTests`). It has no path
  to voice cloning references, so the per-region consent rule is unchanged.
  It streams on MLX (`Audio/VoiceIsolatorMLXLive.swift`) first, even with
  the Core ML step installed; the Rust stream opens only when the MLX load
  fails. The MLX model has its own slot (`liveVoiceIsolator`), so
  a take never evicts the resident model, and is released wherever
  `qwenModel` is (`VoiceIsolatorMLXLiveTests`).
- CoreAudio process tap vs ScreenCaptureKit: Meeting audio capture on macOS
  14.2+ uses native CoreAudio process tapping (`CATapDescription`) with
  `NSAudioCaptureUsageDescription` to isolate conference apps without
  triggering Screen Recording prompts or displaying system recording
  overlays. ScreenCaptureKit is the fallback for macOS 14.0-14.1 and a
  failed tap, and still needs the screen recording grant. A failed tap on
  14.2+ without that grant reports the source as unavailable.
- Speaker intelligence and voiceprints: Cross-meeting speaker recognition
  extracts 64-band log-mel voiceprints using Accelerate vDSP without
  external neural dependencies. Cosine similarity thresholding (>= 0.78)
  matches known speakers in `speaker_profiles.json`. Local microphone energy
  isolation assigns "You" tags deterministically to prevent false re-labeling.
- Custom vocabulary normalization: Jargon and acronym replacements
  (`AudioCustomVocabulary`) must enforce regex word boundaries `\b` to prevent
  destructive substring replacement in transcripts.
- The Sparkle updater starts only inside a real .app bundle (see
  `SparkleUpdateController`); never bypass that guard for `swift run` builds.
  Update trust is the EdDSA signature, not Apple code signing -- the bundle
  is ad-hoc signed. Bundle-script signing order ends innermost-first inside
  Sparkle.framework (XPCServices, Autoupdate, Updater.app, then the
  framework) before the app itself. The brew cask's `auto_updates true` and
  the in-app updater are one contract: either may change, not just one.
- FluidAudio is pinned `exact: "0.15.5"` ([FLUIDAUDIO.md](../docs/FLUIDAUDIO.md)).
  From v0.15.6 it links a Rust staticlib whose unwind personality the app
  link cannot take. Only `Audio/FluidAudio/` imports it, and
  `FluidAudioEngine` sets `ModelHub.offlineMode` and a blocked
  `ModelRegistry.baseURL` before any use. Left alone, FluidAudio downloads
  Hugging Face `main` and deletes a model folder after a failed load.
- Never call a FluidAudio download, cache or purge API
  (`FluidAudioIsolationTests` scans for them). Installs come from the pinned
  Rust audio catalog. A family runs only once `FluidAudioFamily.hasAdapter`
  is true for it. Check a model's inputs before handing it to FluidAudio:
  a mismatch is a `preconditionFailure` that ends the app, not an error.
- Apple Speech (built-in) is the zero-download final-pass engine, macOS 26+
  only (`Audio/AppleSpeech/`, `AudioRuntimeProvider.appleSpeech`). Only
  `AppleSpeechTranscriber.swift` imports Speech. Never add `SFSpeechRecognizer`
  as a fallback: it needs a speech-recognition grant and can send audio to
  Apple's servers. The language-model download goes through
  `AssetInventory`, only inside a run the user started. Its row has an empty
  repository and counts as installed (`isInstalled`, `installStatus`), so an
  installed catalog model still outranks it.
- Keep source files modular and focused (aiming under 800 lines). Break out
  multi-view SwiftUI files into individual view components
  (`Generation/MessageRowView.swift`, `ActiveStreamingRowView.swift`). Delegate
  Markdown YAML frontmatter extraction to `MarkdownFrontmatterParser`. Keep
  database protocol conformances and secondary schemas in companion extensions
  (`ProfileDatabase+Workflows.swift`, `ProfileDatabase+Assets.swift`,
  `ProfileRepository.swift`). Separate compiler pipelines into `WorkflowAST.swift`
  and `WorkflowLexer.swift`. Isolate large embedded browser automation JavaScript
  payloads into dedicated script extensions (`DOMSnapshotScript.swift`).
- The ANE+Steel prefill split (`AppAnePrefillOption`) defaults to `.auto` in
  `MacAppSettings`, resolving to split prefill when Apple Silicon M4+
  (`TurboSparkCapabilities.chipSupportsAnePrefill`) and dense Qwen
  (`ModelFeatureDescriptor.supportsAnePrefill`) are detected. Missing or
  incompatible ANE programs fall back gracefully to Steel at runtime rather
  than failing session open.
- Expert cache locking (`AppExpertSlotsWiringOption`, Engine settings) defaults
  to `.auto`, which the engine resolves per family: qwen4_exp gets a wired
  cache at twice the slot budget, every other family stays unwired, and a
  refused lock falls back to unwired instead of failing the load. The outcome
  is `SessionInfo.expertSlotsWiring`. Wired memory is taken from the rest of
  the system for the session's life, which is why only measured families
  default to it.
- Rearranged INT4 weights (`AppInt4StripsOption`, Engine settings) default to
  `.auto`. The engine checks memory but cannot see the temperature, so
  `openOption(temperature:)` sends `.off` for sampled chats: DFlash2 runs at 0
  only. Pass the setting through that function, never as it is.

## Checks

```sh
make swift-lib
make swift-test
```

`make swift-test` covers only `swift/TurboSpark`. Run `make swift-test-app`
(TurboSparkApp; relinks the staged archive with localized symbols, so run it
after, not interleaved with, `make swift-test`) and
`make swift-test-qwenimage` (Vendor/QwenImage),
`make swift-test-zimage` (Vendor/ZImage),
`make swift-test-imagelora` (Vendor/ImageLoRA),
`make swift-test-anima` (Vendor/Anima) or
`make swift-test-voiceisolator` (Vendor/VoiceIsolatorMLX) for app or vendor
changes.

Use the real-install and app-bundle gates from the linked verification pages
for runtime or release changes.

## Open issues

- **A fresh build directory fails to link on Xcode 27.0 (beta, build 27A266a).**
  `swift build` into a new `--scratch-path` stops with "Build input file cannot
  be found: .../CSyntext.o". `CSyntext` is a header-only C target in the
  external `syntext` package and the new build system expects an object for it.
  A 336-byte placeholder `CSyntext.o` left in the shared `.build/out/Products/*`
  hides it, which is why it only shows up on a clean build. CI uses released
  Xcodes and is not affected. Workaround for a scratch build: copy that file
  into `<scratch>/out/Products/Debug/`. Revisit when Xcode 27 ships or syntext
  adds a source file to the target.
