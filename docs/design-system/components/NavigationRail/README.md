# NavigationRail

The 52pt icon rail shown while the sidebar is collapsed, so hiding the sidebar never strands a section. One item per section, with the profile and Settings at the foot.

- It sits on the `page` itself, with no fill and no edge of its own.
- Items are 34pt squares (up to 42pt with the sidebar scale), `radius-control`, glyph in `ink-secondary`, `hover` fill on hover.
- Selected: `accent-ink` glyph on `accent-tint`, plus a 2.5pt `accent` bar on the leading edge at 55% of the item height. The item carries `.isSelected`.
- Every item is an `AppIconButton`-style control: the section name is the tooltip and the VoiceOver name.
- Two groups: the modes (Chat, Image Generation, Audio), then Humanize and the tools (Models, API, Files). A `border` line separates them.
- Image Generation, Audio, Models, and API open a menu of their destinations, because the panel that lists those is hidden. Menus and buttons share one icon (`railIcon`), so selection looks the same on both.
- Sections come from `AppNavigationSection`, the same source as the View menu and the Keyboard Shortcuts pane.

The consumer supplies the sections and the selection.
