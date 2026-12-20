# NavigationRail

The 52pt icon rail that stands in for a collapsed sidebar: where am I. One item per section, selected by accent, with Settings and the profile at the foot.

- `sidebar` fill with a `border` on its trailing edge.
- Items are 34pt squares (up to 42pt with the sidebar scale), `radius-chip`, glyph in `ink-secondary`, `hover` fill on hover.
- Selected: `accent-ink` glyph on `accent-tint`, plus a 2.5pt `accent` bar on the leading edge at 55% of the item height. The item carries `.isSelected`.
- Every item is an `AppIconButton`-style control: the section name is the tooltip and the VoiceOver name.
- Two groups: the modes (Chat, Image Generation, Audio), then Humanize and the tools (Models, API, Files).
- Sections come from `AppNavigationSection`, the same source as the View menu and the Keyboard Shortcuts pane.

The consumer supplies the sections and the selection.
