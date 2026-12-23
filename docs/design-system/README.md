# TurboSpark design system

The condensed, machine-readable reference for TurboSparkApp UI: tokens for
every theme, the shared control vocabulary as component guides, and the brand
book. It condenses [DESIGN.md](../../DESIGN.md) and the SwiftUI theme in
`swift/TurboSparkApp/Sources/TurboSparkApp/Theme`. Read it together with
DESIGN.md before any UI or design change.

## Using this folder

Precedence, when two sources disagree:

1. [DESIGN.md](../../DESIGN.md) decides the rules.
2. The Swift theme code decides the values. If `tokens.json` disagrees with
   it, `tokens.json` is stale: regenerate it (below) instead of copying the
   stale value into Swift.
3. This folder is the derived reference.

For a UI change, read in this order:

1. DESIGN.md.
2. The matching section of this README (Color, Type, Space, Motion,
   Accessibility, Localization, Iconography).
3. `components/<Name>/README.md` for the control you are touching. Each one
   names its SwiftUI call, what the caller supplies, and its do and don't
   rules.
4. `tokens.json` for an exact value or a contrast figure.

What is here:

| Path | What it is |
| --- | --- |
| `tokens.json` | Colors for 12 themes, type scale, spacing, radii, shadows, and layout sizes. Every token has a `usage` note that names where it is used and, for text colors, the worst contrast it holds. |
| `tokens.css` | `tokens.json` compiled to CSS custom properties, one `[data-theme]` block per theme. Generated. |
| `components/<Name>/README.md` | One guide per control in the DESIGN.md vocabulary. |
| `components/<Name>/preview.html`, `components/bundle.css` | Static web renditions of those controls. The app draws native macOS controls, not these. |
| `components/Cover/preview.html` | The cover art for the rendered copy. |
| [assets.md](assets.md) | Where the logos, mascot art, tool icons, and fonts live in the repo. Nothing is duplicated here. |
| `gallery.html` | A local viewer for every preview in every theme. |
| `tools/derive_tokens.py` | Regenerates the color and shadow tokens and `tokens.css` from the shipped theme values. |

Rules for using it:

- Never paste a hex value from `tokens.json` into Swift. Use the theme
  accessor from the SwiftUI mapping table at the end of this file.
- A token whose note starts with "Intentional addition" does not exist in
  Swift yet. Adding it to the theme is a code change, with its own review and
  tests, not a lookup.
- Theme ids: `dark` and `light` are macOS, the default. `spark-*` (Spark Blue,
  the brand theme), `codex-*` and `emerald-*` are shipped presets. `hc-*` is the High Contrast preset under Increase
  Contrast.

Commands, from the repository root:

```sh
# Regenerate color and shadow tokens and tokens.css after a theme value changes
python3 docs/design-system/tools/derive_tokens.py
# Fail if tokens.json or tokens.css is stale, or a preset hex no longer matches Swift
python3 docs/design-system/tools/derive_tokens.py --check
# Browse every preview in every theme
python3 -m http.server 8000
# then open http://localhost:8000/docs/design-system/gallery.html
```

A rendered copy of this system lives on claude.ai as the "TurboSpark" Design
System artifact: https://claude.ai/artifact/9vc8M9xMSUaWt5yymosrG2. It is
private, so ask the owner for access. This folder is the source and the
artifact mirrors it, so update the folder first. An agent with the Artifact
tool can read the artifact, but it should read this folder instead.

---

TurboSpark is a macOS app that runs local models for text, audio, images, and agent decisions on the user's own Mac. The interface is a Mac app first: the system toolbar, sidebar, and controls, a neutral canvas, one blue accent, and machine facts in monospace. Native controls carry keyboard, focus, and VoiceOver behavior for free. It ships in 21 languages and must survive Extra Large text, Increase Contrast, Reduce Motion, Reduce Transparency, and right-to-left layout as normal conditions, not edge cases.

## Principles

- **Native first:** Build on `Button`, `Menu`, `Toggle`, `Picker`, `TextField`, `Form`, with `.appAction`, `AppMenu`, `AppPicker` and `AppSegmentedPicker` for the ones whose labels otherwise ignore Text Size. Window structure is native too: `NavigationSplitView`, `.toolbar`, and the window title, which macOS 26 draws in Liquid Glass. Share the treatment through the vocabulary (`.appAction`, `AppChip`, `.appCardSurface` and the rest), never by drawing a replacement control.
- **The theme decides color and size:** No view picks its own color, font family, or point size. Read `@Environment(\.appTheme)` or the `.app*` shape styles. Size text by role (`.themedFont(.small)`), never by number.
- **One accent, spent on purpose:** `accent` marks the one primary action, the current location, focus, and live work. Everything else is ink on layered surfaces.
- **Machine facts in mono:** Model ids, file paths, token counts, context sizes, telemetry, and keyboard chords are set in the `code` styles. Prose and labels stay in the interface face.
- **Layouts adapt instead of clipping:** A header reflows to two rows, then folds actions into a labeled menu. Text is never shrunk to fit.
- **Every control has a name, and every name is localized.**

## Voice and copy

TurboSpark speaks plainly about what the machine is doing. Short, literal, local.

- Lead with the user's outcome or the machine's state: "Everything here runs on your Mac. Nothing leaves it." "No tasks yet". "Eject the loaded model and free its memory".
- Title Case for buttons, menu items, settings rows, and pane and window titles: "Choose Model Folder...", "Reload Model", "Unload Model", "Power Profile". Sentence case for descriptions, placeholders, empty-state messages, and tooltips: "Ask anything", "No internal reasoning (fastest)".
- Name the target when a label could mean several things: "Load Chat Model", "Unload Image Model". A label that reads true only in context is wrong in a menu.
- Say what to do next, in user terms. An empty state never names an internal tool or type.
- ASCII only: three periods for an ellipsis ("Search..."), "--" or a colon where an em dash would go. No emoji anywhere in the interface.
- Second person, no "I". The assistant's own voice lives in the transcript, not in chrome.
- Units and numbers are verbatim and grouped: "262,144 ctx", "12.16 GB", "2.6% CPU".
- Never localize prompts sent to a model, persisted values, identifiers, or log lines.

## Color

The palette is three values per mode (background, foreground, accent), and every surface is a fixed step off the background. That is what lets any custom theme keep the same hierarchy. macOS is the default preset: `page` #1B1C1F with `accent` #0091FF in dark, white with #0088FF in light. The accents are the system blue AppKit returned on macOS 27.2.

- **Surfaces, lowest to highest:** `page` (canvas, transcript, and `bar`, the status strip), `sidebar` (when its system material is off), `surface` (cards, fields, editors), `elevated` (menus, popovers), and `composer` (the prompt box). Separate them by fill step and a 1px `border`, not by shadow.
- **Seams:** chrome meets the canvas at a 1px `border`. The split view draws its own divider. Never `Color(nsColor: .separatorColor)` or any system color on a themed surface.
- **Bubble:** `bubble` is the user's message, the page washed with accent, so it no longer shares one gray with code cards and the composer.
- **Text:** `ink` for content, `ink-secondary` for subtitles, metadata, and placeholders, `ink-disabled` only for disabled controls.
- **Accent:** `accent` fills progress and marks. A primary button, Send included, fills with `prominent-fill`: the accent darkened until its `on-prominent` label reaches 4.5:1 (`.appAction(.primary)` applies it). Never put a label on the raw `accent` (white on it is 3.2:1 in macOS dark, 2.7:1 in Spark Blue dark). `accent-ink` is accent as text or a small glyph. Selected cards and list rows use `selection`. A selected sidebar row is `row-selected`, a neutral gray, with an `accent-ink` glyph, as in Finder. An on chip uses `accent-tint` with `accent-edge`. The selected rail item uses `accent-tint` with a 2.5pt `accent` bar.
- **Status:** `success`, `warning`, and `danger`, each with a `-tint` background, always with a glyph and a word: checkmark.circle.fill "Allowed", exclamationmark.triangle.fill "Degraded", xmark.octagon.fill "Failed". Status is never color alone, so it survives color-vision deficiency and Differentiate Without Color. Red is the destructive convention and also carries `role: .destructive`.
- `night` is the constant brand navy for the cover, marketing art, and icons. It is not a UI surface.

### Theme presets

Users pick a preset or build their own. Each is a background, foreground, and accent per mode, and the surface ladder above is derived from them.

| Preset | Light accent / background / ink | Dark accent / background / ink |
| --- | --- | --- |
| macOS (default) | #0088FF / #FFFFFF / #1D1D1F | #0091FF / #1B1C1F / #F5F5F7 |
| Spark Blue | #1D6FE0 / #FFFFFF / #141A24 | #3B9EFF / #090D16 / #F2F5FB |
| Codex | #111827 / #FFFFFF / #1A1C1F | #F3F4F6 / #181818 / #FFFFFF |
| TurboSpark Emerald | #237D32 / #FFFFFF / #1A1C1F | #6ABA71 / #151816 / #F0FDF4 |
| Midnight Blue | #2563EB / #F8FAFC / #0F172A | #38BDF8 / #0B0F19 / #F1F5F9 |
| Charcoal Mono | #18181B / #FAFAFA / #18181B | #E4E4E7 / #09090B / #FAFAFA |
| High Contrast | #000000 / #FFFFFF / #000000 | #FFFFFF / #000000 / #FFFFFF |
| Sandstone | #98602B / #FAF6EE / #302A24 | #E6B77C / #211C17 / #F3E9D8 |
| Orchid | #7B3DA5 / #FAF5FC / #2C2034 | #D3A6F0 / #201626 / #F4EAF9 |
| Forest | #176B5D / #F0F8F4 / #18342C | #76D3B3 / #10251F / #E2F5EB |

The ten shipped themes in this system are macOS, Spark Blue, Codex, and TurboSpark Emerald, each in dark and light, plus the High Contrast preset under Increase Contrast in dark and light. Spark Blue is the brand night sky and was the default through 0.17. Codex is the neutral near-black look. Emerald is the original brand green.

## Type

One canonical scale, sized by role. Each role is a multiplier of the user's base size (14pt UI, 12pt code by default), so Text Size (Small 0.875, Default 1.0, Large 1.15, Extra Large 1.30) and Dynamic Type move every surface together. The point sizes in `tokens.json` and the component previews are the roles at the 16pt design reference base (`AppFontCatalog.defaultUISize`), which layout scaling divides by. The factory base is 14pt (`AppFontCatalog.factoryUISize`), so the app draws each role at 0.875x of the listed size: micro 10, tiny 10, small 11, callout 12, label 13, base 14, large 15, title3 16, title2 18, title 24, hero 26, display 32. Existing installs keep whatever base they saved.

No text draws under 10pt, Apple's macOS minimum (`AppFontCatalog.minimumTextSize`). The floor holds at every base and Text Size, so on the 14pt base `micro` and `tiny` draw alike and differ by weight and color. On the 12pt code base `code` at `small`, `tiny` and `micro` all draw at 10.

- Body and transcript: `base`. Control labels, card and sheet titles: `callout`. Sidebar rows and table cells: `label`. Secondary rows, sidebar group headers, subtitles: `small`. Timestamps, dense metadata: `tiny`. Overline badges and chart ticks: `micro`, never for sentences.
- Headings: `title3` for sections and empty states, `title2` for panes, `title` for windows. Mark every heading with `.accessibilityAddTraits(.isHeader)`.
- Code and machine facts: `code` (12pt) for code blocks, terminal output, model ids, paths, token counts, and chords. `code-callout` is for telemetry in the status strip.
- The welcome greeting is the one serif line in the app: `greeting`, the system serif at display size, regular weight. Use it nowhere else.
- The interface face is the system font (SF Pro) unless the user picks another. The code face is Hack, bundled with the app (`AppFontCatalog.factoryCodeFamily`), and the web specimens use it first. SF Mono, Geist Mono and the other bundled families are options. If Hack fails to register the theme falls back to the system monospaced face. Line heights here are the web rendition. SwiftUI uses each face's natural leading.
- The Appearance options type group in `tokens.json` shows the bundled families a user can choose: Inter for the interface, and JetBrains Mono, Fira Code, Cascadia Code, Hack, and Source Code Pro for code. They are specimens. A view never names a family, it reads the theme. Iosevka also ships but is not carried here (11 MB per file).
- A size the scale lacks is a new `AppFontStep` case with its pinned expectation in `FontPropagationTests`, never a literal.

## Space, shape, and layout

- Space a new or reworked view from one ladder: 4, 8, 12, 16, 20, 24, 32, with 2 and 6 for tight spots inside a control. Some older views still use 3, 5, 9 and 18. Leave those until the view is reworked, then move the whole view at once.
- Padding inside a control may leave the ladder when it sets the height: a bubble's 10 above and below a 20pt line makes 40.
- Distance groups things, so a transcript needs no dividers: 12 between the parts of a reply, 16 from a bubble to its reply, 24 to the next turn.
- An inner corner follows the outer one: inner radius is the outer radius minus the inset.
- Controls in one row share one height, 28 (`.appPillFrame()`). The composer's round buttons, Send included, are 32.
- Corners are continuous: `radius-control` (8) for fields, editors, and sidebar rows, `radius-chip` (8) for chips and rail items, `radius-card` (12) for cards, `radius-panel` (18) for floating panels, `radius-composer` (24) for the composer, `radius-bubble` (20) for a message, and `radius-pill` for progress and status pills.
- The main window is four bands, each answering one question: the sidebar (where am I), the system toolbar (what is this window, and what can I do), the working panes, and the `status-bar-height` strip (what is the machine doing). Do not add a fifth band or move a question between bands.
- The sidebar has three parts: the Chat, Image and Audio selector, the selected section's content, and one line for Models, API and Files above the profile and Settings. The first and last hold one position in every section. Collapsed, it becomes a 52pt icon rail.
- No window or header control has a fixed width. Use min, ideal and max (`search-min-width` to `search-max-width`), and adjustable split views for list and detail.
- A frame that holds text, and any width breakpoint, is multiplied by `AppMetrics.textScale(theme)` so Extra Large text changes layout instead of clipping.
- Nothing clickable is under 20 by 20pt (`hit-target-min`), the macOS minimum. Regular controls are 28pt. `.appAction` widens small and mini buttons for you.
- Long paths are selectable, truncate in the middle on one line, and carry the full value in the tooltip.

## Depth and effects

- Cards are flat: fill step plus border. The composer is the only surface with a drop shadow (`shadow-composer`, `shadow-composer-focus`).
- Glows are accent shadows from the vocabulary only: `glow-focus` around an editor that has no native ring, `glow-primary` under the one primary action while it can run. Under Increase Contrast every glow becomes a solid ring or nothing, so a glow is never the only signal of focus or readiness.
- Glass and translucency only on the functional layer: the toolbar, the sidebar, and floating panels (`.appGlassSurface`). Content is never glass. All of it turns opaque under Reduce Transparency and Increase Contrast.

## Motion

Motion is fast, springy, and named. Every animation goes through `TSMotion` and honors Reduce Motion (the app setting first, the system setting as its fallback).

| Curve | Value | Use |
| --- | --- | --- |
| hover | ease-out 0.13s | hover, chip highlight, focus edge |
| select | spring response 0.32, damping 0.82 | selection moving, segments, disclosure |
| press | spring response 0.22, damping 0.7 | button press-down (scale 0.96 to 0.98) |
| pane | spring response 0.44, damping 0.86 | panes sliding, welcome entrance |
| sweep | ease-in-out 1.4s | one pass of a progress sheen or indeterminate sweep |
| breathe | ease-in-out 0.85s | one breath of a live dot (opacity 0.45 to 1) |
| snap | linear 0.01s | the invisible reset at the end of a sweep |
| insert | spring response 0.36, damping 0.84 | a message just sent and its reply (`tsArrival`: up 16pt, from 97% scale), a popup the app draws (`tsPopup`) |
| reveal | ease-out 0.22s | content fading in where it sits (`tsReveal`): a reply's first words, a loaded picture |
| dismiss | ease-in 0.16s | a popup leaving |

Things leave faster than they arrive, a menu grows from the control that opened it, and streamed text never moves the line it lands on. A reply fades in once, as its first words land: the Markdown package gives a growing paragraph a new identity on every token, so fading each phrase would flash the whole paragraph. Nothing animates when an old conversation opens.

Hover lifts by scale (1.012), never by padding, so a row never re-lays-out its neighbors. A looping animation runs only while its state is live and stops for paused work. Under Reduce Motion an indeterminate bar becomes a static half bar.

## Accessibility

Every pair below was computed from the tokens, as the worst case across every surface in that theme, rounded down. Status is the lowest of `success`, `warning`, and `danger`, on any surface or its own tint.

| Theme | `ink` | `ink-secondary` | `accent-ink` | `on-prominent` | status (worst) | `focus-ring` | `border-strong` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| macOS dark | 11.9 | 5.6 | 4.5 | 4.6 | 6.9 | 4.0 | 3.0 |
| macOS light | 15.0 | 5.8 | 4.6 | 4.5 | 5.4 | 3.1 | 3.0 |
| Spark Blue dark | 13.9 | 6.2 | 5.4 | 4.5 | 8.3 | 5.4 | 3.0 |
| Spark Blue light | 15.5 | 6.1 | 5.0 | 4.7 | 5.4 | 4.2 | 3.0 |
| Codex dark | 13.3 | 6.1 | 12.1 | 16.7 | 7.3 | 12.1 | 3.0 |
| Codex light | 15.2 | 5.9 | 15.8 | 17.7 | 5.4 | 15.8 | 3.0 |
| Emerald dark | 13.0 | 6.0 | 5.7 | 4.5 | 7.4 | 5.7 | 3.0 |
| Emerald light | 15.2 | 5.9 | 4.6 | 5.1 | 5.4 | 4.6 | 3.0 |
| High contrast dark | 17.9 | 16.6 | 17.9 | 18.3 | 10.8 | 17.9 | 10.4 |
| High contrast light | 18.5 | 17.5 | 18.5 | 21.0 | 7.3 | 18.5 | 9.7 |

Known gaps, kept exact and flagged. Surfaces here use `NSColor.blended`'s real math (a gamma 1.8 mix, not a straight sRGB one), checked against the running macOS API.

- `border` is 1.2:1 to 1.4:1 on the page outside High Contrast (macOS 1.4:1 dark, 1.2:1 light). Fine for decorative card edges. Use `border-strong` where an edge alone identifies a control.
- Status clears 4.5:1 on page, surface, elevated and composer in every shipped preset (and on its own 14% wash), and 7:1 on those surfaces under Increase Contrast. The first hexes (`danger` `#FF6961` dark, `#C00013` light) did not: 3.9:1 on Forest dark, and 4.2:1 to 4.3:1 for the light hues on their own wash. `AppStatusColorTests` holds all of it against the app's real surfaces. A custom user theme is not covered, because its surfaces are arbitrary.
- `focus-edge` was accent at 55%, 2.7:1 dark and 2.1:1 light. The app now draws the solid accent, and `ink` when an accent cannot reach 3:1 on every surface. The macOS light accent is the closest at 3.1:1.
- Spark Blue's light `accent` as text drops to 4.3:1 on `composer`. The app now sets selected rail and sidebar glyphs, markdown links and `Link` buttons in `accent-ink` (`ResolvedAppTheme.accentText`, `.appAccentText`), `#1A64CC` for Spark Blue light. Any other accent moves toward black (light) or white (dark) just enough for 4.5:1.
- The app draws status with `.appSuccess`, `.appWarning` and `.appDanger`. What still uses a fixed system hue names a category, not a state: model families, chat labels, context-ring segments, agent scopes, feature badges, ANSI and syntax palettes.

Rules:

- Every control has an accessible name. Icon-only actions use `AppIconButton`, whose label is both tooltip and VoiceOver name. A toggle with a separate row label keeps a real label hidden with `.labelsHidden()`.
- Sliders and steppers expose `.accessibilityValue`. Selected rows, tabs, and on chips carry `.isSelected`. A row that reads as one item is one element.
- Hover-only actions are also an `.accessibilityAction` and reachable by keyboard. Long lists offer a rotor.
- Every action is reachable by keyboard. Sheets bind Save or Done to `.defaultAction` and Cancel to `.cancelAction`. A sheet focuses its first field and returns focus on close.
- Asynchronous completion and failure are announced (`showToast` posts an announcement).
- A disabled control says why, in its tooltip or adjacent text.
- macOS privacy prompts appear only after the user presses Allow. Declining one never blocks a feature that does not need it.

## Localization

The string catalog is the source of truth for 21 languages: English, Spanish, French, German, Italian, Portuguese (Brazil), Russian, Japanese, Korean, Chinese Simplified, Chinese Traditional, Arabic, Hindi, Dutch, Polish, Turkish, Ukrainian, Swedish, Vietnamese, Indonesian, and Hebrew.

- A new string ships with all 21 translations in the same change.
- Every visible string, placeholder, tooltip, dialog title, and VoiceOver name goes through `Text("...", bundle: .module)` or `AppStrings.localized("Key")`. A bare literal renders English under every language.
- Components take `Text`, not `String`, so the literal stays visible to the localization gates.
- Leading and trailing, never left and right. Arabic and Hebrew mirror the whole layout, and progress mirrors as a whole drawing.
- Budget for expansion: German runs about a third longer than English, and Extra Large text adds 30% more. Headers reflow. Labels wrap or truncate with the full text in the tooltip.
- Glyphs, units, numbers, key names, code, file names, model ids, and URLs are verbatim. Language names stay in their own script.
- Check every UI change in English, German, and Arabic or Hebrew, at Small, Default, and Extra Large text, and in light, dark, and one custom theme.

## Iconography

- **Interface glyphs are SF Symbols**, named in code (`magnifyingglass`, `xmark.circle.fill`, `arrow.up`, `sparkles`). They inherit the themed font size and `ink-secondary` or `accent-ink`. Previews in this system draw stand-ins with stroke `currentColor`.
- **Tool icons are Lucide**, pinned to revision 266fd1c (ISC), shipped as 24px single-ink SVGs with stroke `currentColor` and stroke width 2. All 51 are listed in [assets.md](assets.md). They mark tool calls and agent capabilities in the transcript.
- **Status glyphs** are fixed: checkmark for success, triangle for warning, octagon for danger.
- No emoji, anywhere.
- **The mascot** is a cyan flame with a face. It appears on the welcome screen, task progress, and the AGENTS.md, MEMORY.md, and SOUL.md file screens, one character per screen at most, and never as a status indicator. The art is raster. Never redraw or recolor it.
- **The app icon** is the mascot riding a rocket on the night sky. The lockup sets it beside the TurboSpark wordmark.

## SwiftUI mapping

| Token | SwiftUI |
| --- | --- |
| `page`, `surface`, `elevated` | `.appPage`, `.appSurface`, `.appElevated` |
| `ink`, `ink-secondary`, `border`, `accent` | `.appText`, `.appSecondary`, `.appBorder`, `.appAccent` |
| `sidebar` | `.modifier(SidebarBackground())` |
| `bar` | `.appPage` with an `.appBorder` line above |
| prominent button fill | `.appAction(.primary)`, or `.appProminentTint()` on a native prominent button |
| `composer` | `theme.composerBackground` |
| `selection` | `theme.selection` |
| `prominent-fill`, `on-prominent` | `theme.prominentFill`, `theme.prominentFill.contrastForeground` |
| `accent-ink`, `accent-tint` | `.appAccentText`, `.appAccentTint` |
| `row-selected` | `theme.sidebarRowFill(isSelected:isHovered:)` |
| sidebar selector, tools line | `SidebarModeSelector`, `SidebarToolStrip` |
| window toolbar, title | `MainToolbar`, `WindowTitle` |
| type styles | `.themedFont(.<role>)`, `.themedCode(.<role>)`, `theme.ui(.display, systemDesign: .serif)` |
| `radius-control`, `radius-card`, `radius-panel`, `radius-composer`, `radius-bubble` | `AppMetrics.controlRadius`, `.cardRadius`, `.panelRadius`, `.composerRadius`, `.bubbleRadius` |
| `space-8` | `AppMetrics.actionSpacing`, `AppMetrics.composerInset`, `SidebarMetrics.gutter`, `.rowInset` |
| `space-12`, `space-16`, `space-24` in a transcript | `ConversationLayout.partSpacing`, `.replySpacing`, `.turnSpacing` |
| control height 28, side padding 10 | `.appPillFrame()` |
| `bubble` as a whole box | `.appBubbleSurface()`, or `.appBubble` for the fill alone |
| motion | `TSMotion.hover / select / press / pane / insert / reveal / dismiss / sweep / breathe / snap` |

Every scene injects the theme, locale, and layout direction itself with `.appThemed()`. A new scene that skips it renders the light fallback in English.
