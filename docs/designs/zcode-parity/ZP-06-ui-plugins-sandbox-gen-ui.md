# ZP-06: UI plugins, page sandbox, and Gen UI

Findings 4.3, 4.4, and 4.5 in [ZCODE_COMPARISON.md](../../ZCODE_COMPARISON.md).
Parity targets: ZCode's
[UI_PLUGIN.en.md](https://github.com/zai-org/ZCode/blob/main/UI_PLUGIN.en.md),
[pluginSandbox contract](https://github.com/zai-org/ZCode/blob/main/packages/desktop/src/main/pluginSandbox/CONTRACT.md),
and the feat/ui-plugin branch
([662c30be](../../ZCODE_COMPARISON.md), audited 2026-10-31). ZCode
revision `a60ba6a7` (v3.17.1), audited 2026-10-31
([INDEX.md](INDEX.md)).

* Author: whit3rabbit
* Status: Implemented. Phases A (sandbox, bridge, failure card), B (opt-in, registry, side pane) and C (Gen UI as a closed native schema, not HTML) landed; deviations and deferrals are in Implementation notes
* Date: 2026-11-11

Terms: ZCode and the ZP set are defined in [INDEX.md](INDEX.md);
DESIGN.md is the app UI rule set; `make design-check` is its static scan;
a mutation check breaks the guard on purpose and confirms the test fails;
the ladder is the tool risk ladder the permission engine uses [author to
link the defining doc].

--------------------------------------------------------------------------------

## Overview

Let a plugin declare interactive web surfaces: HTML pages rendered inline
in the conversation or in a session side pane, backed by a strict page
sandbox, with Gen UI: the agent writes a small interactive HTML page (for
example sliders and charts) for one question and the chat renders it
inline.
TurboSpark already has `ArtifactWebView`
(`swift/TurboSparkApp/Sources/TurboSparkApp/Generation/ArtifactWebView.swift`),
an offline-by-default sandboxed webview for model-written HTML artifacts;
this design generalizes that host into a plugin page system.

## The Problem

Plugin MCP results render as ordinary tool rows. A plugin can declare
`ui.surfaces` today, but `PluginManifestParser` ignores the field with
no diagnostic. Users get no interactive plugin pages,
no side pane, and the agent cannot produce rich interactive output
(sliders, charts, forms) beyond the existing artifact panel. ZCode ships
this whole layer (capability negotiation, page retention and teardown,
per-identity partitions, a `window.zcode`-style bridge) on Electron
guests; the Swift app has a webview host but no plugin UI layer.

## Goals

* Plugins can declare `ui.surfaces` entries; the manifest parser parses
  them into a typed model; a malformed entry produces a diagnostic.
* An enabled plugin's page opens inline (in the transcript as a card) or
  in a side pane, with a page lifecycle (retain while visible, tear down
  on close) and a provisional cap of 8 live pages (author to confirm;
  ZCode uses 64 on Electron, and TurboSpark shares unified memory with
  model weights). Opening past the cap closes the least recently visible
  page after teardown; a page being interacted with is never evicted.
  Page identity is plugin id + surface id + session id. The constant is
  `PluginUiHost.maxLivePages`.
* Each page identity gets an isolated `WKWebsiteDataStore` partition,
  derived `WKContentConfiguration`-style CSP from the manifest's resource
  declarations, Node-free, scriptable only from plugin-declared
  resources.
* A page bridge API, `window.turbospark`, exposes (v1): server tool calls
  (through the plugin's declared MCP tools), widget state get/set, and
  follow-up message send (draft-only: it fills the composer draft and
  never sends). `displayMode` is deferred until a CUJ needs it.
* Gen UI: the agent can write an HTML page with adjustable controls such
  as sliders that renders inline in the conversation using the same
  host, partition, and bridge. Gen UI pages are self-contained HTML (see
  Open Questions) and use the Gen UI page's own data store.

## Phasing

* **Phase 1: Gen UI.** Extend `ArtifactWebView` with the page bridge
  (widget state and draft-only follow-up). No manifest, no registry.
* **Phase 2: plugin surfaces.** Manifest model, `PluginUiHost`, side
  pane. Starts only when a real plugin declares a surface.

Target Files items 1, 5, 6, 8 move to phase 2. [Author to confirm.]

## Non-Goals

* No remote page loading from arbitrary URLs; pages come from plugin
  bundles or agent-written artifacts on disk.
* No script runtime of its own beyond the injected bridge; the bridge is
  the only app-provided script surface.
* No cross-page messaging.

## Critical User Journeys

### CUJ 1: plugin page in the side pane

Content source: the plugin ships page HTML in its bundle; `resourceUri`
is a bundle-relative path, never fetched over the network or from the MCP
server at render time [author to confirm]. A tool result references a
page with `_meta.ui.resourceUri` (as in ZCODE_COMPARISON 4.3); the
transcript row shows an Open button that opens the declared placement.
Example manifest entry [author to confirm field names]:

```json
{ "ui": { "surfaces": [ { "id": "chart", "resourceUri": "ui/chart.html",
    "resources": ["ui/chart.js"], "capabilities": ["invokeTool", "widgetState"],
    "placement": "sidePane" } ] } }
```

* **Given**: an enabled plugin declares a surface with a resourceUri and
  declared resources.
* **When**: its MCP tool result carries the page reference and the user
  opens it.
* **Then**: the side pane loads the page in the plugin's partition with
  the derived CSP; the page calls `window.turbospark.invokeTool(...)`
  and the call runs the declared MCP tool through the ordinary
  permission engine; closing the pane tears the page down and frees the
  partition slot.

### CUJ 2: Gen UI question

* **Given**: the user asks a question with a visual component.
* **When**: the agent writes an HTML page via the Gen UI tool and calls
  the render tool.
* **Then**: an inline card renders the page in the Gen UI partition with
  widget state bridged; the user drags a slider, and the page's
  follow-up send fills the composer draft, labeled with the page title
  and plugin name, for the user to send (draft-only, never auto-sent).

### CUJ 3: refused capability

* **Given**: a plugin page is open and its manifest does not declare
  `invokeTool`.
* **When**: the page calls `window.turbospark.invokeTool(...)`.
* **Then**: the bridge refuses with a named error visible in the page
  and logs; the page keeps rendering; nothing executes undeclared.

## Technical Plan (Architecture)

```text
PluginManifestParser: ui.surfaces typed model
  {resourceUri, resources[], capabilities[], placement?}
       |
       v
PluginUiHost (new)  <----  GenUiController
  page registry (identity -> live page),   agent tool: write page
  cap PluginUiHost.maxLivePages            (bounded size, app-generated name)
  placement: inline card or side pane      render inline via PluginUiHost
  lifecycle: retain while visible,         with the Gen UI identity
  teardown on close
       |
       v
ArtifactWebView (modified, optional bridge and CSP parameters)
  WKWebsiteDataStore nonPersistent() per identity
  CSP derived from manifest resource declarations
  navigation + permission gating
       |
       v
PageBridge (script message handler)
  invokeTool (declared tools only -> permission engine)
  sendFollowUp (draft-only, to composer)
  widgetState get/set (session-scoped store)
```

The existing `ArtifactWebView` grants model (offline by default,
per-content network grant baked into view identity, ephemeral storage)
stays the security floor. A plugin page has no more network or file
authority than an equivalently granted artifact. The bridge adds
script-to-app methods, each validated against the manifest.

## Alternatives Considered

### Alternative A: one shared WKWebsiteDataStore for all plugin pages

* **Pros**: no per-page store to allocate or free.
* **Cons**: pages from different plugins would share cookies and
  localStorage if the store were persistent, and one page could read
  another's data. A non-persistent store shared across views still
  lets two live pages observe each other's storage in memory.
* **Reason for Rejection**: `ArtifactWebView` already gives every view
  its own `.nonPersistent()` store. Keeping that per-view isolation
  costs nothing and is the existing security floor.

### Alternative B: native SwiftUI rendering of a declarative widget schema instead of HTML

* **Pros**: no web host; matches the native posture.
* **Cons**: not compatible with plugins that ship MCP Apps HTML, and
  it removes agent-authored Gen UI.
* **Reason for Rejection**: HTML is the interchange format of the
  ecosystem being adopted (ZCODE_COMPARISON.md 4.3). [Author to
  confirm: no recorded decision was found.]

### Alternative C: extend `ArtifactWebView` with a bridge only, no plugin layer

* **Pros**: smallest change, one security-critical host.
* **Cons**: no manifest-declared surfaces or side pane.
* **Reason for Rejection**: Not rejected. This is phase 1 (see Phasing).
  [Author to confirm.]

### Alternative D: defer plugin surfaces, ship Gen UI only

* **Pros**: Gen UI needs no manifest, registry or partitions.
* **Cons**: leaves finding 4.3 open.
* **Reason for Rejection**: Adopted as the phase order, not an
  exclusion. [Author to confirm.]

## Open Questions

* **Inline card vs side pane default**: Resolved per surface type: side
  pane for tool-result pages, inline for Gen UI answers. [Author to
  confirm.]
* **Gen UI vendor bundle**: Resolved: option (b), Gen UI pages are
  self-contained HTML; a bundled charts helper is a follow-up. [Author
  to confirm.]

## Non-Functional Requirements

* **Security**: the page sandbox denies all navigation and permissions by
  default; CSP is minimum-privilege from declarations; the bridge
  validates every call against the declaring manifest; instance cap is
  `PluginUiHost.maxLivePages`. Pages are offline and navigation is
  denied. A plugin page has no more authority than an equivalently
  granted artifact.
* **Privacy**: partitions are non-persistent; widget state is
  session-scoped and cleared on teardown.
* **Performance**: pages render off the transcript's main render path;
  teardown frees the data store; the cap bounds memory.
* **Design compliance**: the side pane, cards, and controls follow
  DESIGN.md; the sandbox contract itself gets a section in
  `swift/docs/SWIFT_PLUGINS.md`, like `SWIFT_GHOST_MODE.md` does for its
  subsystem [author to confirm model page].

## Risks and Mitigations

* **`sendFollowUp` as an injection channel.** A page can put text in
  front of the model. Mitigation: it only fills the composer draft,
  never sends; the draft is labeled with the page title and plugin
  name; the user presses send. [Author to confirm draft-only.]
* **`invokeTool` from a page.** A page can request tool calls in a
  loop. Mitigation: every call goes through the permission engine
  and the prompt names the page and plugin; calls need a recent user
  gesture in that page or are refused; at most N pending calls per
  page, rate limited to M per minute. [Author to set N and M.]
* **Gen UI has no manifest.** Mitigation: Gen UI pages get
  `widgetState` only. No `invokeTool`, `sendFollowUp` is draft-only,
  no network grant. Ladder position: render is not "low" until the
  page carries no tool authority.
* **Frames.** Bridge handlers accept messages from the main frame
  only (check `WKScriptMessage.frameInfo.isMainFrame`) and subframes
  are denied navigation. [Author to confirm iframes are unsupported
  in v1.]
* **Hostile page content.** All page content is untrusted; the
  bridge validates every call against the declaring manifest and
  fails closed.

## Detailed Implementation Plan

### Target Files to Create/Modify

1. `swift/TurboSparkApp/Sources/TurboSparkApp/Plugins/UI/PluginUiHost.swift` (Create)
   * **Type / Scope**: page host and registry.
   * **Proposed Changes**: page identity registry with the page cap
     (`PluginUiHost.maxLivePages`),
     placement routing (inline card vs side pane), lifecycle retention
     and teardown, partition allocation per identity
     (`WKWebsiteDataStore nonPersistent()`).
2. `swift/TurboSparkApp/Sources/TurboSparkApp/Generation/ArtifactWebView.swift` (Modify)
   * **Type / Scope**: page webview.
   * **Proposed Changes**: add optional bridge and CSP parameters to the
     existing view instead of a sibling type. No network grant for plugin
     pages in v1; pages are offline.
3. `swift/TurboSparkApp/Sources/TurboSparkApp/Plugins/UI/PageBridge.swift` (Create)
   * **Type / Scope**: script-message bridge.
   * **Proposed Changes**: `window.turbospark` bridge (v1: invokeTool,
     widgetState get/set, sendFollowUp draft-only; displayMode is
     deferred until a CUJ needs it), per-call validation against the
     declaring manifest's capabilities, named refusal errors visible to
     the page (`undeclared_method`, `permission_denied`,
     `payload_too_large`, `rate_limited` [author to confirm names]), bridge
     messages at most [N] KB, TBD by author. Widget state is keyed by
     page identity, so no page reads another's state. Ladder per method:
     invokeTool asks per the tool's own ladder; widgetState is low;
     sendFollowUp is medium, draft-only.
4. `swift/TurboSparkApp/Sources/TurboSparkApp/Plugins/UI/GenUiController.swift` (Create)
   * **Type / Scope**: Gen UI agent tools.
   * **Proposed Changes**: write-page tool takes content only (at most
     [N] KB, TBD by author); the app generates the filename inside the
     chat's artifact folder; reuse the existing artifact write and
     registration path with a render-inline flag [author to confirm the
     registrar symbol]; render tool; registers through the ordinary tool
     registry with ladder entries. Ladder: write is medium risk, render
     is low only for pages with no tool authority (see Risks and
     Mitigations).
5. `swift/TurboSparkApp/Sources/TurboSparkApp/State/PluginManifestParser.swift` (Modify)
   * **Type / Scope**: manifest model.
   * **Proposed Changes**: parse `ui.surfaces` into a typed model
     (resourceUri, resources, capabilities, placement); keep a diagnostic
     only for malformed entries.
6. `swift/TurboSparkApp/Sources/TurboSparkApp/State/PluginModels.swift` (Modify)
   * **Type / Scope**: model types.
   * **Proposed Changes**: surface/capability types and the live-page
     registry entry type.
7. `swift/TurboSparkApp/Sources/TurboSparkApp/Generation/TranscriptPluginCardView.swift` (Create)
   * **Type / Scope**: inline card UI.
   * **Proposed Changes**: inline placement host with page chrome
     (title, close, display mode), DESIGN.md compliant, localized.
8. `swift/TurboSparkApp/Sources/TurboSparkApp/Generation/SplitChatPanes.swift` (Modify)
   * **Type / Scope**: side pane routing.
   * **Proposed Changes**: Route the side pane through the artifact panel
     (`ArtifactPanelView.swift`), not `SplitChatPanes.swift`, whose panes
     are read-only chat followers. [Author to confirm.] First consumer: a
     test plugin shipped under the app's fixtures. Lifecycle: page is
     torn down on pane close, chat switch and session end; widget state
     is cleared with it.

     | Event | Page | Widget state |
     | --- | --- | --- |
     | Pane close | torn down | cleared |
     | Chat switch | torn down | cleared |
     | App quit | torn down | cleared |
9. `swift/TurboSparkApp/Tests/TurboSparkAppTests/PluginUiHostTests.swift` (Create)
   * **Type / Scope**: unit tests.
   * **Proposed Changes**: cap enforcement, teardown frees the slot,
     bridge validation (undeclared method refused), CSP derivation from
     declarations, Gen UI write bounds and path sanitization. Extend
     `ArtifactWebViewSecurityTests` with pure-function tests for:
     navigation to http(s), file outside folder and subframes refused;
     bridge rejects messages whose frame is not the main frame; bridge
     refuses undeclared methods and oversize payloads. Mutation checks
     are listed in the Verification Plan.
10. `swift/docs/SWIFT_PLUGINS.md` (Modify)
    * **Type / Scope**: docs.
    * **Proposed Changes**: new UI plugins section: manifest fields,
      sandbox contract, bridge API table, Gen UI contract, and the
      page-cap constant `PluginUiHost.maxLivePages`.

### Verification Plan

* **Compilation/Build**: `make swift-lib`, then build the app scheme.
* **Unit Tests**: `swift test` for PluginUiHostTests plus existing
  plugin manifest tests, and the extended `ArtifactWebViewSecurityTests`
  (navigation, frame and bridge policy tests, item 9).
* **Mutation checks**: drop the cap check and assert the cap test fails;
  loosen bridge validation and assert the refusal test fails; drop the
  main-frame check in the bridge and assert the frame test fails.
* **Static Analysis and Linting**: `make design-check` and
  `make design-check-full` for the card and side pane.
* **Localization**: the [ten parity gates](../../../swift/docs/SWIFT_LOCALIZATION.md);
  all new strings in the catalog for the
  [21 languages](../../../swift/docs/SWIFT_LOCALIZATION.md).
* **Manual**: load a test plugin declaring one surface, open the side
  pane, exercise invokeTool with allowed and undeclared methods, render
  a Gen UI page from a chat, close panes and confirm teardown, and
  verify a page cannot navigate to any network origin without the
  explicit grant.

--------------------------------------------------------------------------------

## Implementation notes

### Phase A (host, sandbox, bridge, failure card, manifest model)

Landed in `Plugins/UI/` plus `PluginModels.swift` and
`PluginManifestParser.swift`. Contract and limits are in
[SWIFT_PLUGINS.md](../../../swift/docs/SWIFT_PLUGINS.md) (UI plugins section).

Deviations from the draft, and why:

* **A sibling `PluginPageWebView`, not parameters on `ArtifactWebView`.**
  The draft (Alternative C, EGM finding M2) said to extend `ArtifactWebView`.
  The implemented host differs in three ways that cannot be representable
  parameters without weakening the artifact host: every byte is served by a
  `WKURLSchemeHandler` (CSP and the file root are enforced by app code),
  the bridge handler is installed, and the session outlives any one SwiftUI
  view. It reuses `ArtifactContentRuleList` so there is one definition of
  "no network". ZP-17 named `PluginPageWebView.swift` for the failure card,
  which also matches this.
* **Origin model.** `WKContentConfiguration` does not exist and
  `nonPersistent()` returns a fresh store per call (EGM B3). Pages load from
  `tsplugin://<random token>/`; the token is the per-load origin, the data
  store is non-persistent per page. "Partition per identity" is therefore
  "one store and one origin per live page".
* **Declared-files-only.** The draft allowed the plugin's resource root. The
  handler serves only the page and the resources the manifest lists, which
  is stricter and makes CSP derivable.
* **`invokeTool` and the approval prompt.** A page cannot show an approval
  card, so a call goes through `executeDeferredMcpCall` (the same path
  codemode uses) and an `ask` verdict is refused as `permission_denied`.
  The "prompt names the page and plugin" item is therefore moot: nothing
  prompts. Pages can only run tools the engine already allows without
  asking. Numbers chosen for the draft's N and M: 2 pending, 12 per minute,
  5 s user-gesture window, 16 KiB message, 16 KiB widget state per message,
  64 KiB tool result, 2 MiB per served file.
* **User gesture** is a real AppKit mouse-down or key-down reaching the web
  view (`PluginGestureWebView`), not a page-supplied flag. `sendFollowUp`
  also needs it (the draft asked only for `invokeTool`).
* **No `_meta.ui.resourceUri` parsing.** `McpClientEngine.callTool` returns
  a flattened string, so there is no `_meta` to read. Surfaces open from the
  Plugins pane (phase B). A tool-result "Open" row is deferred.
* **`displayMode`** stays deferred as the draft said.
* **Camera, microphone, location** are denied by default in the page, the
  same default as ZP-14. In a test run without capture hardware WebKit leaves
  `getUserMedia` pending instead of rejecting, so the test asserts "never
  granted"; the delegate's `.deny` cannot be unit-called because
  `WKSecurityOrigin` has no public initializer.

Mutation checks run (each mutation applied, the named tests failed, source
restored): hidden or dot path segment allowed; declared-files allow-list
dropped; symlink refusal, belt check and `O_NOFOLLOW` dropped; resource size
cap dropped; CSP connect, img and frame sources opened plus navigation policy
opened; offline rule list not installed (killed by the CSP-relaxed probe
`testOfflineRuleListAloneKeepsTheNetworkOut`, since the first version of the
network test survived it); bridge capability check dropped; main-frame and
origin check dropped; message size cap dropped; user-gesture check dropped;
declared-tool allow-list dropped; rate limit dropped.

ZP-17's deferred page-load failure card is implemented as
`PluginPageFailureCard`; its note is updated.

### Phase B (plugin UI declaration wiring)

`PluginUiHost` (registry, cap 8, eviction, teardown), `PluginUiOptInStore`
(`plugin_ui_optin.json`), `PluginPagePanelView` (the side pane), the
`.pluginPage` right-column claimant, `PluginUiPagesSection` in the plugin
detail pane, and `AppModel+PluginUi`. Deviations:

* **Side pane is a new claimant, not `ArtifactPanelView`.** The draft said to
  route through the artifact panel. That panel renders artifact files and
  inline previews; a plugin page has neither a file nor an artifact id, so
  it joins the right column as its own claimant (`.pluginPage(UUID)`, a
  preview pane for the inspector shortcut, same width as the artifact
  panel). `SplitChatPanes` is untouched, as the draft agreed.
* **No transcript card for plugin pages.** The draft's
  `TranscriptPluginCardView` is not built: plugin pages open in the side
  pane (draft Open Question 1: side pane for tool-result pages, inline for
  Gen UI). `placement: inline` parses and is treated as `sidePane` in v1.
* **Opt-in is per plugin and off by default** (new; the draft had no
  consent step). It is a separate file rather than a `MacAppSettings` field
  so no settings migration is involved. It is keyed by plugin id, not
  version: a plugin update that adds surfaces does not re-ask, because the
  sandbox, not the opt-in, is the control, and every tool call still goes
  through the permission engine.
* **First consumer** is the test fixtures in `PluginPageSandboxTests` and
  `PluginUiHostTests`; no plugin ships a surface yet (the draft's "starts
  only when a real plugin declares a surface" is therefore still true of
  shipped content).
* **Quit teardown** is the process exit: pages and widget state are in
  memory only. Pane close, chat switch and plugin disable or opt-out tear
  the page down explicitly.

Mutation checks run on the host: cap loop disabled; interacting-page
protection dropped; opt-in guard dropped; teardown call dropped; reconcile
opt-out check dropped; chat-switch close disabled. Each failed its test.

### Phase C (Gen UI)

`GenUiSpec.swift` (closed schema, parser, value expansion),
`GenUiCardView.swift` (native renderer), `GenUiTool.swift`
(`gen_ui_render`), wired through `AppToolCatalog`, `AppToolRegistry`,
`ToolRiskClassifier`, `ToolPresentation` and `ToolCallCardView`.

Deviations, the first being a change of direction:

* **Gen UI does not render model HTML.** The draft's Alternative B (a native
  rendering of a declarative schema) was rejected for "HTML is the
  interchange format of the ecosystem", and the draft chose agent-written
  self-contained HTML. The implementation task for this work set the
  opposite rule: model-emitted UI must render through a closed schema and
  component set, never raw HTML or script from the model. So Alternative B is
  adopted for Gen UI. Plugin pages (shipped by a plugin author, behind an
  opt-in, in the sandbox) remain HTML; model output never is. The ecosystem
  argument still applies to plugins, which is where MCP Apps HTML would
  arrive, and is unaffected.
* **One tool, not two.** The draft had a write-page tool (content only,
  generated filename, artifact registrar) and a render tool. With no file
  there is nothing to write, name, sanitize or register, so
  `gen_ui_render` takes the spec and the chat draws it. The artifact write
  path is not touched.
* **Ladder.** Category `automation`, risk `safe`, works without a project.
  The draft said render is not low until the page has no tool authority;
  that condition is true by construction here (no tool, file, network or
  script path exists in the schema), and `testToolSitsAtTheSafeAutomationRung`
  pins it. Adding any component with an effect means moving this entry up
  first.
* **Inline in the transcript.** The card is drawn by `ToolCallCardView`
  under the tool's summary row once the call has a non-error result, so
  `TranscriptPluginCardView` is not needed.
* **`sendFollowUp`** is the `follow_up` component: it substitutes `{id}`
  with control values into plain text and fills the composer draft, labeled
  with the card title. It needs no gesture because it is a visible button
  the person presses, in native code.
* **Components** (the closed set): text, slider, stepper, toggle, picker,
  readout (bound to a control id), table, bars, follow_up. No expressions,
  no formulas, no charts library. Limits: 16 KiB, 40 components, 120-char
  labels, 1000-char text, 12 options, 20 table rows by 8 columns, 24 bars,
  10,000 slider steps.

Mutation checks run: unknown-field check dropped; unknown component type
skipped instead of rejected; component cap dropped; spec size cap dropped;
control-character stripping dropped; readout bind check dropped; follow-up
clip dropped; tool dropped from the safe rung. Each failed its test.

Deferred, not decided here (none needs a dependency, crypto or CI change):

* A tool-result "Open" row from `_meta.ui.resourceUri`: needs
  `McpClientEngine` to keep result `_meta`; today it flattens to a string.
* An approval card for a page-originated tool call that asks. Pages can
  only run tools the permission engine allows without asking.
* Inline placement for plugin pages (parsed, treated as side pane).
* A bundled charts helper for plugin pages.
* Re-prompting the opt-in when a plugin update adds surfaces.


### Phase D (OpenUI Lang)

Phase C's closed JSON schema (`GenUiSpec`, `GenUiParser`) is replaced by
OpenUI Lang through the `genui-lang` crate, linked into `turbospark-ffi`
(`ts_genui_system_prompt`, `ts_genui_render`). The closed-schema rule from
Phase C stands: the component library is compiled in, the Swift reader
(`GenUiTree`) keeps a closed node set, and no model HTML or script is drawn.
Contract and limits: [SWIFT_PLUGINS.md](../../../swift/docs/SWIFT_PLUGINS.md)
(Gen UI section). Deviations from Phase C, and why:

* **A fence, not only a tool.** Most local models have weaker tool calling
  than prose output, and a tool call cannot stream. An `openui-lang` fence in
  the reply draws as a card while it streams; `gen_ui_render(source)` stays
  for agent profiles. The prompt section is opt-in
  (`genUiCardsEnabled`) because it costs about 2,300 tokens per request.
* **genui's Swift package is not used.** It ships its own Rust staticlib, and
  this app's link cannot take a second Rust runtime (the same reason
  FluidAudio is pinned, `docs/FLUIDAUDIO.md`). The crate links into the
  existing FFI library instead. It turns on `serde_json`'s `preserve_order`
  for the whole workspace; the full workspace suite passed with it on.
* **Stateless FFI.** Swift holds the person's control values and passes them
  back on each render; Rust applies only `$names` the program declares or
  reads, so a host cannot plant state.
* **No tool authority, by construction.** The library declares no actions
  and one pure function, `@Pow` (a Rust `Host`, finite results only), the
  prompt keeps tool calls off, and the Swift reader keeps only
  `@ToAssistant` (draft only, `context` dropped), `@Set` and `@Reset`.
* **`@Pow` came from a real-model run.** qwen4-35b wrote a loan payment as
  `(1 + r)^n`; genui's lexer skips `^`, so the statements vanished. Told only
  that no power operator exists, it wrote `(1 + r) * n`: a clean card showing
  148.29 instead of 495.03. With `@Pow` and the rule "never replace a power
  with multiplication", three seeds gave 495.03. `gen_ui_render` also rejects
  a card whose `unresolved` list is not empty: a statement that does not parse
  leaves no error, only a name nothing defines.

Mutation checks run (each applied, the named test failed, source restored):
host state applied without the declared-name check
(`user_state_cannot_plant_undeclared_names`); unknown actions passed through
the step filter (`testOnlyComposeSetAndResetSurvive`).

### Phase E (24 components, a `ui` fence, repair)

New cards use a second library, `genui/cards.json`, with the names and
argument order of OpenUI's Intelligent UI library. Decisions:

* **24 of its 50 components.** The whole prompt is about 25,000 characters
  and is sent with every request.
* **A new fence tag.** `Card` and `Slider` take their arguments in another
  order than in Phase D, so `openui-lang` fences keep the old library and
  saved chats draw as before.
* **One repair, local only.** genui 0.3 reports what its parser dropped or
  cut, so a formula like `(1 + r)^n` no longer passes as a clean card. Remote
  chats are not repaired: that would send a request nobody asked for.
* **The schema is wider than the prompt.** It takes every argument and function
  OpenUI's library has for these components. Before, a card that used one the
  prompt leaves out lost that component: 15 of the 34 upstream examples built
  only from these components failed here and not there. None does now.


*Drafted with EGM*
