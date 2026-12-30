# DESIGN.md

Design rules for the TurboSpark macOS app (`swift/TurboSparkApp`). Read this
before ANY UI or design change: a new view, a new control, a copy change, a
color, a font, a layout, a menu item, a shortcut, an animation.

Every rule here exists because breaking it already shipped a defect. The
2026-10-11 UI audit found truncated headers, controls with no accessible
name, English under every language, duplicate menus, and a different button
style on every pane. Earlier cleanup passes found raw font sizes, system
colors on themed surfaces and scenes drawn with the wrong theme. Following
this file is how those stay fixed.

Code lives in `swift/TurboSparkApp/Sources/TurboSparkApp` (below: `Sources/`).

## Contents

1. Principles
2. The shared control vocabulary
3. Layout
4. Theming and type
5. Accessibility
6. Localization
7. Menus, commands, and shortcuts
8. Platform constraints
9. Verification

## 1. Principles

- **Native first.** Build on `Button`, `Menu`, `Toggle`, `Picker`,
  `TextField`, and `Form`. They carry keyboard, focus, and VoiceOver behavior
  for free. Share the TREATMENT through the vocabulary below, never by
  replacing a native control with a drawn one. Do not add a UI dependency
  without asking first.
- **One source of truth.** A setting, a label, a command name, or a set of
  picker options is defined once and reused. Two spellings of the same thing
  drift (Installed vs Installed Models, three different Text Size pickers).
- **Every control has a name, and every name is localized.** Visible text,
  placeholders, tooltips, dialog titles, and VoiceOver names all go through
  the string catalog.
- **The theme decides color and size.** No view picks its own color, font
  family, or point size.
- **Layouts adapt instead of clipping.** Long translations, the Extra Large
  text size and a narrow window are normal conditions, not edge cases.
- **Access is asked for, never taken.** The app shows a macOS privacy prompt
  only after the user chooses to allow access, and declining one permission
  never blocks a feature that does not need it.

## 2. The shared control vocabulary

Build from these instead of local variants. They live in
`Sources/Theme/AppControls.swift`, `Sources/Theme/AppSurfaces.swift`,
`Sources/Theme/AppProgressBar.swift`, `Sources/Theme/AppAttention.swift`,
`Sources/Theme/AppWaveform.swift`, `Sources/Theme/AppPreferenceOptions.swift`,
`Sources/Theme/AppPillPicker.swift`, `Sources/Theme/AppStrings.swift` and
`Sources/Theme/TurboSparkMotion.swift`.

| Need | Use |
| :--- | :--- |
| An action | `.appAction(.primary / .secondary / .quiet / .destructive, size:)` |
| The glow under a surface's one primary action | `.appPrimaryGlow(_:)` |
| Overflow of a crowded header, or any bordered menu | `AppMenu { ... } label: { ... }.appMenuAction()`; a menu nested in a menu stays a plain `Menu` |
| A pop-up choice | `AppPicker(selection:content:label:)`, the same shape as `Picker`; radio and inline pickers stay a plain `Picker` |
| A segmented choice | `AppSegmentedPicker(selection:label:overflow:) { [AppSegment(title, value:)] }`; `overflow: .menu` or `.stacked` outside an `AppAdaptiveHeader`, so names that do not fit change layout instead of being cut |
| A pane or workspace header | `AppAdaptiveHeader(leading:actions:compactActions:)` |
| Search | `AppSearchField(text:prompt:)`, with `focus:` for a field that takes focus |
| An icon-only action | `AppIconButton(symbol, label: Text(...)) { ... }` |
| A composer-style toggle chip | `AppChip(Text(...), systemImage:isOn:) { ... }` |
| Switching one pane between a few modes | `AppPillPicker(selection:items:label:)` with `AppPillItem(value:label:systemImage:liveLabel:)`, two to four short options, inside an `AppAdaptiveHeader` so it reflows to its own row; never wrap it in another `ViewThatFits` |
| A multi-line editor | `TextEditor(...).appEditorSurface(minHeight:)` |
| A focus glow on an editor with no native ring | `.appFocusGlow(_:radius:halo:)` |
| A card | `.appCardSurface(padding:)` |
| A floating overlay, HUD, or transient pill | `.appGlassSurface(_:interactive:)` (grouped with `AppGlassContainer`) |
| A composer-style surface (prompt box, Humanize cards, script editor) | `.appComposerSurface(focused:halo:)` |
| A heading in a scrolling pane | `AppSectionHeader(title:subtitle:)`; a heading built from a `Label` or `Text` instead (icon headings, `AppAdaptiveHeader` leading content) adds `.accessibilityAddTraits(.isHeader)` itself |
| A filesystem path in a row | `SettingsPathText(path, size:)` (code font, selectable, middle truncation, full path in `.help`) |
| An empty list or workspace | `AppEmptyState(systemImage:title:message:) { actions }` |
| Progress, determinate or not | `AppProgressBar(value:label:valueText:size:animated:)`, `animated: false` while paused |
| A surface that still needs the user (missing input after they tried to go on) | `.appAttention(_:ping:radius:)` with an `AppAttentionNote` inside; bump `ping` only on the user's attempt |
| A live input level, or a waveform that fills as work completes | `AppLevelWaveform(levels:)`, `AppFillWaveform(fill:rippling:)` |
| Mode, Text Size, Language pickers | `AppearanceModeOptions()`, `TextSizeOptions()`, `LanguageOptions()` |
| A localized `String` value | `AppStrings.localized("Key")` |
| A window toolbar command | a `ToolbarItem` in `MainToolbar`, with the same command in the menu bar (`Sources/Chrome/ToolbarCommands.swift`); `ToolbarGap()` starts a new glass capsule |
| A window's name | `WindowTitle` (strings from `AppStrings.localized`, never a pane header that repeats it) |
| A prominent button with its own style | `.appProminentTint()`; `.appAction(.primary)` already applies it |
| A section's content in the sidebar | `SidebarModePanel(title:groupLabel:selection:)`, or `SidebarPanelList` with `SidebarPanelRow` (`Sources/Chrome/SidebarPanelList.swift`) |
| An animation from an action | `TSMotion.animate(TSMotion.pane) { ... }` |
| An animation on a value | `.tsAnimation(TSMotion.hover, value:)` |
| A live indicator (recording, active stage) | `.tsPulse(active:)` |
| A text-holding frame or a width breakpoint | multiply by `AppMetrics.textScale(theme)` |
| Radii | `AppMetrics.controlRadius` (fields, chips), `AppMetrics.cardRadius` (cards), `AppMetrics.composerRadius` (composer surfaces) |

If the vocabulary lacks something you need twice, add it to the vocabulary in
the same change, documented here. A second local copy is how the drift starts.

### Action hierarchy

- **One primary action per surface**: the thing the pane exists to do. The
  rest are secondary, quiet (in-row or repeated actions), or destructive.
- Header actions use `.regular`. Actions inside rows, cards, and inspectors
  use `.small`. Do not mix sizes within one row.
- macOS draws a bordered button, a menu and a picker in its own fixed font and
  ignores a font set on the control or its container, so they stay small at
  Extra Large. Only a font inside the label is read, and a segmented control
  reads none. `.appAction`, `AppMenu`, `AppPicker` and `AppSegmentedPicker` set
  the theme font where it is read (`Sources/Theme/AppNativeControls.swift`):
  `.label` for regular and large controls, `.small` for `.small`, `.tiny` for
  `.mini` (`AppMetrics.labelFontStep`). Give every button in a window one of
  these; an unstyled `Button` keeps the fixed font. A site that truly needs
  another size sets it inside the label, which still wins. Menus and pickers
  move up a control size when the label outgrows the bezel.
- Destructive actions use `Button(role: .destructive)` and go through a
  `confirmationDialog` with a localized title, message, and button. The role
  reaches VoiceOver and the dialog, the red label only reaches sighted users.
- Destructive means data is lost. Removing an entry from a list the user can
  rebuild (a scan folder, an exclusion) deletes nothing: it is a quiet action
  with a neutral glyph (`minus.circle`), not a red trash can. A destructive
  role with no confirmation dialog is always a defect: either the action is
  not destructive, or the dialog is missing.
- A disabled control says why, in its tooltip or in adjacent text. The chat
  Send button is the reference.
- When all that is missing is input the user can still give (a checkbox, a
  script, a reference), do not leave the primary action dead. Keep it
  pressable and let the press show what is missing: `.appAttention` on each
  unfinished card, focus on the first, a VoiceOver announcement. Nothing is
  flagged before the first attempt. Voice Cloning's Generate speech is the
  reference. A blocker that is the app's own state (installing, no model, a
  recording) still disables the button, since a press could not help. When a
  press can help, say what it will do instead: Music's button reads
  "Download and generate" with the total size while a model is missing.

### Asking for macOS access

Microphone and screen recording (which ScreenCaptureKit needs even for audio
only) are macOS privacy grants. A prompt the user did not ask for reads as
the app taking access, and macOS shows each prompt only once.

- Never request at launch, on appear, on a toggle, or as a side effect.
  Reading status never prompts, so show it freely. Requesting does, and so
  does any ScreenCaptureKit content query while access is missing.
- Only `RecordingPermissions` calls the prompt APIs, from an Allow button the
  user pressed after seeing what the access is for. The capture layer checks
  and throws an error that points to the access sheet. It never asks.
  `RecordingPermissionsTests` scans `Sources/` to hold this.
- A control that starts a capture goes through
  `.recordingAccessGate($request, permissions: RecordingPermissions.shared)`:
  start directly when nothing is missing, otherwise set a
  `RecordingAccessRequest`. The Record panel and the voice reference card
  are the references.
- Each permission row shows status as glyph plus text and offers one next
  step: Allow while macOS can still prompt, Open System Settings after.
- System audio through a process tap (macOS 14.2+) is the exception: macOS
  offers no request or status call and prompts when the recording starts, and
  a refusal records silence. Show `SystemAudioSteps` and the reason before
  the first take (Continue, which requests nothing), never claim Allowed or
  Off, and warn while a take has heard no system audio
  (`SystemAudioSilenceHint`). Never check screen recording for it: that
  reported Off to a user who had turned the right grant on.
- Declining is a supported path. Offer to continue with the allowed sources
  (Record microphone only), keep Not now one click away, and say what still
  works without access. Import, transcription, and editing need none.

## 3. Layout

### Window structure

- The main window is four chrome bands, each answering one question:
  sidebar (where am I), toolbar (what is this window, what can I do),
  working panes, status strip (what is the machine doing). Do not add a fifth
  band or move a question between bands
  (`.claude/docs/modules/swift.md` Gotcha 17).
- The sidebar, toolbar, and title are the system's: `NavigationSplitView`,
  `.toolbar`, `.navigationTitle`. That is what gives the app Liquid Glass on
  macOS 26, vibrancy before it, overflow, and full-screen behavior. Never draw
  a bar or a title row by hand, never hide the title bar, and put nothing in
  the toolbar that changes per token.
- Glass belongs to that functional layer and to floating panels
  (`.appGlassSurface`). Cards, editors, and lists are never glass.
- Columns follow the title bar's direction (`LayoutDirection.window`), and
  what is inside them follows the picked language.
- The sidebar has three parts. The Chat, Image and Audio selector is at the
  top, the selected section's content is under it, and Models, API and Files
  are on one line at the foot, because they belong to no mode. The selector and
  the foot hold one position in every section.
- A new section goes in one of those three places
  (`AppNavigationSection.sidebarMode`, `SidebarLayout.tools`). Do not add a
  fourth segment or a second selector: a page of a mode is a row in its
  content, as Projects and Humanize are in Chat.
- Collapsed, the sidebar becomes the icon rail (`NavigationRailView`), on the
  page with no band of its own. Its buttons and menus share `railIcon`, so a
  selected section looks the same on both.
- Every part of the sidebar fits its narrowest width at Extra Large text
  (`testTheSidebarFitsItsNarrowestWidth`). Names that do not fit fall back to
  symbols with `ViewThatFits`, and never truncate.
- The workspace tab strip (`Chrome/WorkspaceTabStripView.swift`) is a row of
  the working-panes band, not a fifth band: it answers "which project am I in", and
  it is drawn only while two or more tabs are open. Its badge is the
  strongest ZP-02 state among the project's chats, as a glyph plus VoiceOver
  text. Next and previous tab are Ctrl+Tab and Ctrl+Shift+Tab, because Cmd+W
  closes the window.
- Settings is the same shape as System Settings: a split view with the search
  field in the sidebar (`.searchable`), the shared `SidebarPanelRow`, and the
  pane's name as the window title.
- No window has a fixed frame. The main window enforces its minimum through
  `MainWindowMinimumSize`. The Settings window is resizable above
  `AppSettingsView.minimumSize` and opens at its default size through
  `SettingsWindowFrame`, because the Settings scene ignores ideal sizes.
- Each Settings pane is shown under a shell that ALREADY renders the pane
  title. A pane never repeats its own title. It starts with a one-line
  purpose (`.themedFont(.small)`, `.appSecondary`, as Files & Permissions
  and Models & Storage do) and its actions. Insets come from
  `SettingsLayout`.
- The same holds one level down: a control directly under a section header
  that names it keeps its real label for VoiceOver and hides it with
  `.labelsHidden()` (the inspector's Model picker under "Model").
- A workspace header owns its title too. A list beneath it begins with search
  and actions, rather than repeating the workspace name (Audio Library).
- A missing-model setup page replaces the unavailable workflow inline. Do not
  dim disabled inputs behind it or mark it modal: the sidebar and workspace
  navigation must remain available to keyboard and VoiceOver users.
- A pane whose sections share a card treatment defines it once (Models &
  Storage: `modelsSettingsCard()`) and EVERY section uses it, including a
  card that lives in its own file. An inline copy drifted to its own padding
  within one release.

### Headers and rows

- A header never truncates. Use `AppAdaptiveHeader`: one row, then actions
  under the leading content, then a compact set that keeps the primary action
  visible and folds the rest into a labeled menu. This includes a section
  header whose only action is a toggle: a bare `HStack` with a `Spacer`
  truncates the title under German and Extra Large text.
- No fixed `.frame(width:)` on a picker, search field, or label in a header or
  form row, nor on a glyph sized with `.themedFont` (it grows with Text
  Size). Use `minWidth`/`idealWidth`/`maxWidth`. A fixed width is what
  wrapped "Installed model type" into several lines and clipped the Agents
  scope picker.
- Extension-style panes (MCP, Skills, Agents, Plugins, Hooks) share one
  header layout: scope picker if any, search, spacer, secondary or overflow
  menu, and primary action.
- List and detail splits are adjustable: `HSplitView`, or a list column with
  min, ideal, and max widths. Never a fixed list width.
- In a narrow list/detail workspace, selecting an item brings its detail into
  view. The Audio Library collapses its chooser above the detail and lets the
  user reopen it; never stack an unbounded list above the selected item.
- Repeated list rows keep selection dominant. Put occasional actions,
  including confirmed deletion, in one labeled overflow menu instead of a
  vertical stack of buttons. Audio Library keeps Favorite beside that menu.
- A workspace that switches between one and two columns sets its breakpoint
  in points times `AppMetrics.textScale(theme)`, and scales its column widths
  the same way, so Extra Large text falls back to one column instead of
  squeezing both. Voice Cloning (`VoiceCloneWorkspaceView`) is the reference.
  A page that stays one column at every width still caps its reading measure
  the same way; the Record page's 980 scaled-point column
  (`AudioWorkspaceView`) is the reference.

### Text in layouts

- Never shrink text to make it fit. Let it wrap, or truncate with the full
  value in a tooltip.
- Long filesystem paths are selectable (`.textSelection(.enabled)`), use
  `.lineLimit(1)` with `.truncationMode(.middle)`, and carry the full path in
  `.help`.
- `TextEditor` has no intrinsic height, and both obvious ways to give it one
  pick the maximum. Measure with a hidden `Text` instead
  (`PromptComposerEditor`, `AudioMeasuredTextEditor`, Gotcha 18).
  `TextEditor` has no top inset: pad the editor by what its placeholder is
  padded by, or the caret sits above the placeholder.
- Blocks in a reply are one text line apart, and code blocks and tables 1.4
  lines (`Theme.turboSpark`), in ems so the gaps follow Text Size.

### Forms and files

- Settings forms use `Form` with `.formStyle(.grouped)`,
  `.scrollContentBackground(.hidden)` and `.background(.appPage)`. A grouped
  `Section` draws AppKit chrome no SwiftUI background can override, so do
  not fight it with custom fills.
- One computed property per `Section`. A `Form` holding several sections in
  one expression exceeded the macOS 14 SDK type-checker budget in CI while
  compiling fine locally.
- Keep view files near 400 lines. Split by subview into a sibling file
  rather than growing one (Gotcha 15).

### Empty states and placement

- Every list and workspace has an `AppEmptyState` that says what goes here
  and offers the action that fills it, in user terms. Never name an internal
  tool or type (the Scheduled Tasks empty state used to say "CronCreate").
- A setting has ONE canonical location. If it must be reachable from a
  second place, reuse the same component and the same label there, and point
  the settings search entry at the canonical pane.

### Audio workspace direction

Use the same compact controls across Audio for capture, saved takes, and
playback. Keep source selection near capture, the script or prompt near
Generate, and the take near its waveform and transcript.

- Music pairs the prompt composer with a listening column that holds model
  setup, the selected waveform, and saved takes. Stack these sections when
  the window narrows. Keep the composer and saved takes available before
  the model is installed. Offer short duration presets within the hardware
  estimate and an exact duration field. Fold lyrics, frames, context, and
  sampling settings into disclosures. Put comparison beside the take list.
  Keep the Music model menu visible above the setup card, and outside the
  installed model's disclosure, so the other models stay discoverable. Under
  it, keep the "ACE Music" credit and its link visible at all times: the ACE
  Music V1 Flash license requires them, here and in the About panel.
  ACE-Step and Flash add a "Musical settings" disclosure (BPM, key, time
  signature).
  Starting points live in a Styles menu in the description header. With
  ACE-Step, a Create / Restyle pill leads the composer. Restyle puts the
  source song card (drop, import, library) and its two sliders above the
  description, replaces the duration choices with a line saying the take is as
  long as the source, opens the lyrics, and names the action "Restyle song".
- Text-to-Speech, Voice Design, and Voice Cloning use a compact script editor
  and the same voice, language, and speed layout. Voice Cloning keeps the
  reference and consent visible beside the script.
- Show the model setup when the workspace needs it. Summarize an installed
  model in a disclosure that reopens its controls, and keep Load Model or
  Unload in view below it, never inside. Advanced and Clean Up
  lead with the operation and source. Put Advanced's decoder and model
  details below the run controls in a disclosure.

- Put Record beside the empty state or recent takes. During capture, keep
  elapsed time, Pause, and Stop together. Show a labeled level meter for each
  selected source so the user can confirm what the Mac is hearing. Show
  missing permission beside the affected source with its next action, using
  the shared recording access flow.
- A Meeting take puts the user's notes beside Transcript, Summary and Ask
  (`AudioMeetingColumns`), during the recording as well as after it, and
  stacks them when the scaled columns do not fit. Generated text never
  replaces what the user typed.
- Put a compact player above the take's transcript. Draw its waveform
  from the take's audio and use the playhead for scrubbing. Keep an
  adjustable playback position with a spoken time value. Clicking a
  transcript timestamp moves the playhead, and playback highlights the
  current transcript segment. Keep the time slider available while waveform
  data is unavailable.
- Give the current task one prominent action. Use quiet native controls
  for secondary actions. Group audio and transcript exports in Export,
  and put Duplicate, Run Again, and confirmed Delete in the take's action
  menu. Put model details and vocabulary behind a compact, labeled control.
  Reduce padding and repeated chrome while keeping readable text and
  keyboard targets. Reflow the recorder and player at narrow widths.
- Make saved takes easy to scan and audition. Show duration and a labeled
  play control in the list, and the waveform in the take's player. Preserve
  the playback position when comparing generated variants.
- Inherit the app's Appearance settings, including custom themes. Use
  `.appPage` for the workspace, `.appSurface` for recorder and player
  surfaces, `.appAccent` for the playhead and progress, and `.appAccentText`
  for timestamps and other accent labels. Use the theme's selection and
  focus treatments. Recording and permission states use text and a symbol
  with the semantic status colors. Respect Increase Contrast, Reduce
  Transparency, and Reduce Motion in the audio visuals.

## 4. Theming and type

### Color

- Read the theme from the environment: `@Environment(\.appTheme)` or the
  semantic shape styles `.appPage`, `.appSurface`, `.appElevated`, `.appText`,
  `.appSecondary`, `.appBorder`, `.appAccent`. These resolve per mode and per
  custom theme. `.appAccentText` is the accent where it is text or a glyph
  (selected rail and sidebar icons, links): light mode darkens it and dark
  mode lightens it, only as far as 4.5:1 needs.
- The accent means primary action, live state, or current place. The scene sets
  it with `.accentColor`, not `.tint`: a scene tint colors every bordered
  button, menu, and picker, and repaints destructive red. A primary button
  fills with `theme.prominentFill`, so its white label always clears 4.5:1. A
  primary button you draw yourself (Send, Stop, Humanize) fills with it too and
  colors its glyph with `theme.prominentFill.contrastForeground`, never with the
  raw accent.
- A selected sidebar row is a neutral fill (`theme.sidebarRowFill`) with an
  accent glyph, chat and project rows included. The accent wash (`.appAccentTint`) marks an on chip or the
  selected item of the collapsed rail, which also has the accent bar.
- Chart series use `.appCategory(1...8)` (`AppCategoricalPalette`), in that
  order. The order keeps neighbours apart for color-blind readers, so do not
  reorder or extend it. Four of the light hues are under 3:1 on white: always
  name a series in text too.
- Never use system colors on a themed surface (`Color(nsColor:
  .separatorColor)`, `.controlBackgroundColor` and friends). They ignore the
  palette, which is how a dark-navy theme drew neutral gray boxes
  (Gotcha 62). The SwiftUI spellings count too: `Color.accentColor`,
  `Color.secondary`, `.secondary`, `.tertiary` and `Color.primary.opacity`
  ignore a custom theme's accent and text colors. Use `.appAccent`,
  `.appSecondary` and `.appSurface`. In a ternary that mixes two styles, wrap
  each side in `AnyShapeStyle`.
- `TurboSparkTheme`'s static accessors are for non-view code only.
  `NSApp.effectiveAppearance` does not move with `.preferredColorScheme`, so
  a static read in a view draws the wrong mode (Gotcha 36). In a view, call
  the mode-explicit form with the environment's mode
  (`TurboSparkTheme.sidebarBackgroundColor(isDark: theme.isDark)`) or use the
  resolved theme (`theme.accent`), never the bare property
  (`TurboSparkTheme.barBackgroundColor`, `TurboSparkTheme.accentColor`).
- `DesignTokenRatchetTests` counts the spellings above, hard-coded
  `.appBorder.opacity(...)` borders, system `NSColor`s on a themed surface,
  system status colors and color literals, outside `Theme/`. The rules and
  baselines live in `swift/TurboSparkApp/Tests/TurboSparkAppTests/
  DesignRules.json`, which `make design-check` and CI's `design` job read too.
  The counts may only go down: fix a site and lower its baseline in the same
  change, never raise one. A count below its baseline fails as well, so slack
  cannot hide a new violation.
- Every scene injects the theme, locale, and layout direction itself:
  `Window`, `Settings`, and `MenuBarExtra` each call `.appThemed()` and set
  `\.locale` and `\.layoutDirection`. A new scene must too, or it renders the
  light fallback theme in English.
- Keep menus on `.appMenuAction`: it recreates the native menu bridge when
  light/dark mode changes. Without that refresh, AppKit can retain pale label
  text on a light bezel until the page is reopened. Use `quiet: true` for a
  borderless menu beside the primary content.
- Red is the destructive convention. Status is never color alone: pair it
  with a glyph or text (checkmark, triangle, octagon), so it survives color
  blindness and Differentiate Without Color.
- Status is `.appSuccess`, `.appWarning` and `.appDanger` (`theme.success`,
  `.warning`, `.danger`), with 14% washes `.appSuccessTint` and friends.
  Never system `.green`, `.orange` or `.red` for a status: light-mode system
  red is 3.6:1 on white. `AppAttention.color` is the warning style. A hue that
  names a category rather than a state (model family, chat label, ANSI,
  syntax) may stay a fixed color. `DesignTokenRatchetTests` counts the rest.
  `AppStatusColorTests` pins the ratios (4.5:1, 7:1 under Increase Contrast,
  4.5:1 on the 14% wash) on every shipped preset. Code with no view in scope
  takes the theme: `status.color(in: theme)`, not a stored `Color`. Changing
  a status hex also means `derive_tokens.py` and the design-system README.

### Type

- Size text by role, never by number: `.themedFont(.small)`,
  `.themedCode(.base)`, or `theme.ui(.title3, weight:)`. The roles are
  `AppFontStep`: micro, tiny, small, callout, label, base, large, title3,
  title2, title, hero, display. Never write `.font(.caption)` or a point size.
- Sidebar rows and table cells are `.label` (13pt on the factory base, the size
  of a system sidebar). Sidebar group headers are `.small`.
- No text draws under 10pt, Apple's macOS minimum: the role lookup holds it
  there (`AppFontCatalog.minimumTextSize`). `.micro` and `.tiny` draw the same
  size on the factory base, so tell them apart with weight or color, and never
  undo the floor with `minimumScaleFactor`.
- A badge keeps its own width. Where a header can get narrow, move badges to a
  `FlowLayout` line instead of letting an `HStack` break them mid-word.
- `.themedFont(fitting:)` is only for glyphs whose size a frame dictates
  (`size * 0.45`), never a constant.
- A size the scale lacks is a new `AppFontStep` case, documented in its doc
  table, with the pinned expectation in `FontPropagationTests` updated
  (Gotcha 63).
- The factory base is 14pt UI and 12pt code (`AppFontCatalog.factoryUISize`
  and `factoryCodeSize`), with Hack as the code family. The doc table and the
  design system list roles at the 16pt design reference
  (`AppFontCatalog.defaultUISize`), which `textScale` and `ui(fitting:)`
  divide by. Never change the reference to move the default: it reflows
  every frame. Change the `factory*` constants instead.
- Text Size is Small (0.875), Default, Large, Extra Large. Small is below
  the reference, so `textScale` clamps at 1 and frames keep their designed
  size while the text shrinks.
- Font families come from Appearance settings. A site that must look serif
  or monospaced at the default passes `systemDesign:`.

### Surfaces and effects

- Surfaces go through the theme so Reduce Transparency and Increase Contrast
  apply: `surfaceOpacity` forces opaque structural surfaces, and
  `isHighContrast` raises borders and secondary text (Gotcha 79) and swaps the
  status colors for a higher-contrast set. Do not hard-code a lower opacity
  for borders or secondary text than the theme gives.
- Blur and glass only on floating or navigation chrome where they help
  hierarchy, availability-gated, and opaque under Reduce Transparency.
- Glows are accent shadows from the vocabulary only: `.appFocusGlow` on an
  editor with no native focus ring (a `TextField` keeps its system ring) and
  `.appPrimaryGlow` under the one primary action while it can run. The
  focus halo is cast by an edge drawn behind the surface, never by a shadow on
  the view, so text over a see-through surface does not glow. The chat and
  Humanize composers pass `halo: false` and show focus with a 1pt edge only.
  The focused edge is the solid accent, never a partial-opacity one (55% was
  2.1:1 in light), and falls back to the foreground color when the accent
  cannot reach 3:1 on the page and the composer
  (`ResolvedAppTheme.focusEdge`). Under Increase Contrast glows become solid
  rings or nothing, so never rely on a glow alone to show focus or readiness.
- Corners are continuous (`style: .continuous`) and use `AppMetrics` radii. An
  inner corner follows the outer one: its radius is the outer radius minus the
  inset between them.

### Spacing

- Take the gaps in a new or reworked view from one ladder: 4, 8, 12, 16, 20,
  24, 32, with 2 and 6 for tight spots inside a control. Shipped views that
  use other values keep them until the whole view is reworked, so one view
  never mixes the two.
- Padding inside a control may leave the ladder when it sets the height.
  Controls that share a row share one height.
- Group with distance, not dividers: parts of one reply sit closer than a
  message and its reply, which sit closer than two turns.
- An action that shows only on hover never moves anything when it appears.

## 5. Accessibility

### Names, values, and structure

- Every control has an accessible name. A toggle, slider, or picker whose
  visible row label is separate keeps a REAL label and hides it with
  `.labelsHidden()`. `Toggle("")` is a control with no name, and the
  localization gate rejects it.
- Icon-only actions use `AppIconButton`, which makes the label both the
  tooltip and the VoiceOver name so the two cannot drift.
- Sliders and steppers expose their formatted value with
  `.accessibilityValue`.
- Titles and section headings carry `.accessibilityAddTraits(.isHeader)`.
  Selected rows, tabs, and on chips carry `.isSelected`.
- A row that reads as one item is one element
  (`.accessibilityElement(children: .combine)`).
- Hover-only actions are also exposed with `.accessibilityAction` and are
  reachable by keyboard. Chat messages and sidebar rows are the reference
  (`swift/docs/KEYBOARD_SHORTCUTS.md`).
- Long lists that users navigate by item offer a rotor (the transcript's
  Messages rotor, Audio's Markers and Speakers rotors).
- Asynchronous completion and failure are announced. `showToast` already
  posts an announcement, so prefer it over a silent status change.

### Keyboard

- Every action is reachable by keyboard. Sheets bind Save or Done to
  `.keyboardShortcut(.defaultAction)` and Cancel to `.cancelAction`.
- Nothing clickable is smaller than 20 by 20pt, the macOS minimum. `.appAction`
  widens small and mini buttons to it; a drawn control sets its own frame and
  `contentShape`.
- Focus moves predictably: a sheet focuses its first field, and closing a
  sheet returns focus to where it was.

### Motion and display settings

- Use the `TSMotion` curves (hover, select, press, pane, insert, reveal and
  dismiss, and sweep, breathe and snap for looping indicators). No inline
  durations. A message just sent enters with `tsArrival`, a popup the app
  draws with `tsPopup`.
- Things leave faster than they arrive, a menu grows from the control that
  opened it, and streamed text never moves the line it lands on.
- A looping animation is a `phaseAnimator` inside a modifier that is applied
  only while the state is live (`tsPulse`, `AppProgressBar`), so it stops with
  that state. Never a `repeatForever` started from `withAnimation`.
- Animations honor Reduce Motion through `TSMotion.animate`,
  `.tsAnimation(_:value:)` or `TSMotionContext`. A bare `withAnimation` or
  `.animation(_:value:)` animates even when the user turned motion off
  (Humanize did).
- Layouts survive the Extra Large text size, Increase Contrast, and Reduce
  Transparency. These are checked, not assumed (section 9).

## 6. Localization

The string catalog (`swift/TurboSparkApp/Localization/Localizable.xcstrings`)
is the source of truth for 21 languages. The full pipeline and its ten
gates are in `swift/docs/SWIFT_LOCALIZATION.md`. The rules that matter on
every change:

- **A new string ships with all 21 languages in the same change.** Add the
  key (the English text is the key), translate it, run
  `make compile-strings`. "Translate later" fails the parity gate.
- **Never pass a bare literal to a key-only API.** Those overloads resolve
  against `Bundle.main`, which is empty in a SwiftPM build, so the text
  renders in English under every language. Use the bundled spellings:

  | Instead of | Write |
  | :--- | :--- |
  | Text with a bare literal | `Text("Save", bundle: .module)` |
  | Button with a title | `Button { ... } label: { Text("Save", bundle: .module) }` |
  | Label with a title | `Label { Text("Add", bundle: .module) } icon: { Image(systemName: "plus") }` |
  | Toggle with a title | `Toggle(isOn: $x) { Text("Enabled", bundle: .module) }` |
  | Picker with a title | `Picker(selection: $x) { ... } label: { Text("Mode", bundle: .module) }` |
  | TextField with a placeholder | `TextField(text: $q, prompt: Text("Search...", bundle: .module)) { Text("Search...", bundle: .module) }` |
  | Tooltip | `.help(Text("Tip", bundle: .module))` |
  | VoiceOver name or hint | `.accessibilityLabel(Text("Name", bundle: .module))` |
  | Dialog title | `.confirmationDialog(Text("Delete Skill", bundle: .module), isPresented: ...)` |

- **Fixed English held in a variable** (an enum's `title` or `label`) renders
  through `Text(LocalizedStringKey(value), bundle: .module)`, and every value
  it can take is a catalog key. No source scan can see these, so add the
  enum to `testEnumBackedDisplayStringsAreCatalogKeys` in
  `LocalizationParityTests` in the same change.
- **A `String` that reaches the UI without a `Text`** (toast, alert, or panel
  title, a status string stored in a model, a seeded chat draft) uses
  `AppStrings.localized("Key")`. `String(localized:bundle:)` follows the
  system language and ignores the in-app language picker.
- **Interpolation becomes a format key.** A String interpolates as `%@`, an
  Int as `%lld`. Never interpolate a Double, CGFloat, or Date into a localized
  key: format it to a String first. Translations keep the same specifiers
  (positional `%1$@` when word order changes).
- **Nothing to translate means verbatim.** Glyphs, units, numbers, key
  names, code, file names, model ids, and URLs use `Text(verbatim:)`. Language
  names stay in their own script.
- **Ternaries hide from the gates.** Write `cond ? Text("A", bundle: .module)
  : Text("B", bundle: .module)`, never a ternary inside one `Text`.
- **Components take `Text`, not `String` or a key**, so the bundled literal
  stays at the call site where the gates can see it.
- **Comments are scanned too.** Do not quote a literal call shape like a
  `Button` with a string argument in a comment. Paraphrase it.
- **Settings search is generated from source.** Keep
  `.settingsControl("Title", pane: ...)` and `preferenceRow(title: "...")`
  with a string literal first argument, and run
  `scripts/generate-settings-catalog.py` after changing them.
- **Right-to-left works by construction.** Use leading and trailing, never
  left and right, and let `AppLanguage` set the layout direction.
- **Do not localize** prompts sent to a model, persisted values that are
  compared or decoded later, identifiers, or log lines.

## 7. Menus, commands, and shortcuts

- Menu labels use `Text(_, bundle: .module)` like every other label.
- App navigation joins the SYSTEM View menu (`CommandGroup`), generated from
  `AppNavigationSection` like the sidebar and the Keyboard Shortcuts pane.
  Never declare a second menu named after a system menu.
- Display preference pickers (Mode, Text Size, Language) use the shared
  option views everywhere they appear: the Appearance menu, the sidebar
  profile menu, and General and Appearance settings.
- A command acts on the section whose UI it changes. If a workspace binds a
  chord to its own button, the menu item for that chord is disabled there.
  An enabled menu item takes the chord from a disabled in-window button and
  acts on something the user cannot see. The Generation menu sent hidden
  chat drafts from Audio and Humanize this way.
- Name the target when a menu could mean several things (Load Chat Model,
  Unload Image Model). A label that reads true only in context is wrong in a
  menu.
- A menu item carries one chord. Alternate chords are hidden buttons in
  `AlternateShortcutBridge` that mirror the menu item's disabled state, and
  every chord is listed in `KeyboardShortcutCatalog`, which
  `KeyboardShortcutCatalogTests` holds against the app.
- Every toolbar item has a menu command. A narrow window overflows the
  toolbar, and the menu bar is where the keyboard and VoiceOver look first. The
  first native toolbar shipped five items with no menu command, and
  `testEveryToolbarCommandIsInTheMenuBar` holds it now.
- A menu command's chord is carried through `.keyboardChord(id, keybinds)`,
  never a literal `.keyboardShortcut`, so the user's override reaches it. A
  chord shared with an in-window button stays a literal and is marked fixed in
  the catalog (`rebindable: false`). A new command adds an id and a default to
  the catalog first.

## 8. Platform constraints

- The floor is macOS 14 and CI compiles with that SDK. `#available` gates
  execution, not symbol resolution: a newer API inside an availability check
  still fails to compile there. Use an AppKit equivalent.
- On the macOS 14 SDK only `body` is main-actor isolated. A view type whose
  helpers call each other needs an explicit `@MainActor` on the TYPE.
- Keep expressions small for the older type checker: split large `Form`s and
  view builders into computed properties.

## 9. Verification

Before calling a UI change done:

```sh
# from the repository root
make design-check    # about a second, no build: the ratchet rules and the design-system tokens
make compile-strings
(cd swift/TurboSparkApp && swift build -Xbuild-tools-swiftc -suppress-warnings)
(cd swift/TurboSparkApp && swift test --filter 'LocalizationParityTests|LocalizationTests|LocalizationAndAccessibilityTests|FontPropagationTests|KeyboardShortcutCatalogTests|UIAuditFixesTests|SettingsWindowLayoutTests|DesignTokenRatchetTests|AppStatusColorTests')
python3 scripts/generate-settings-catalog.py --check
make swift-test-app
```

`make design-check` runs as CI's `design` job and from `.githooks/pre-commit`
once you opt in with `git config core.hooksPath .githooks`. `make
design-check-full` adds the contrast and ratchet tests. CI does not run the
app's `swift test` suite, so the contrast ratios and the rest of this section
are checked only when you run them. The `design` job skips pushes that touch
only `docs/**` or `*.md`.

Then look at the change in the running app. A green build proves none of the
following, and a UI change is not verified until the touched screens have
been checked against them:

- Small, Default, and Extra Large text size.
- The narrowest window the view allows.
- Light, dark, and one custom theme.
- Keyboard only, including sheets and menus.
- VoiceOver: every control announces a name, a value where it has one, and
  its role. Headings navigate.
- Reduce Motion, Reduce Transparency, and Increase Contrast.
- English, a long translation (German), and a right-to-left language (Arabic
  or Hebrew).

Report which of these you checked. Do not claim a visual or accessibility
result from compilation alone.

## Related docs

- `docs/design-system/`: tokens for every theme with computed contrast,
  a guide per vocabulary control, the brand book, and a local preview
  gallery. Derived from this file and the Swift theme.
  `python3 docs/design-system/tools/derive_tokens.py --check` fails when it
  drifts from the shipped presets, and `scripts/check-design.py` fails when
  its status hexes drift from `Theme/AppStatusColors.swift`.
- `swift/AGENTS.md`: Swift package, build order, and app rules.
- `swift/docs/SWIFT_LOCALIZATION.md`: the catalog pipeline and its gates.
- `swift/docs/KEYBOARD_SHORTCUTS.md`: shortcuts, menus, and VoiceOver
  contracts.
- `swift/docs/SWIFT_SETTINGS_SCOPE_AND_THEMES.md`: settings scope, themes and
  the settings search catalog.
- `.claude/docs/modules/swift.md`: the numbered Swift gotchas cited above.
