# SidebarRow

A row in the sidebar, for a section's pages and for Settings tabs: an 18pt glyph and a `label` size title that wraps to two lines.

```swift
SidebarPanelRow(title: Text("Projects", bundle: .module), systemImage: "folder", isSelected: true) { ... }
```

- At least 28 tall, `radius-control`, 8pt between glyph and label.
- Every row, group header and tool starts at one edge: an 8pt gutter plus an 8pt inset (`SidebarMetrics`).
- Resting: `ink-secondary` glyph, `ink` label. Hover: a faint neutral fill. Selected: `row-selected` (ink at 11%, 24% under Increase Contrast), medium weight, `accent-ink` glyph, and `.isSelected`.
- Chat and project rows fill the same way (`theme.sidebarRowFill`), with no accent bar. Group headers (Recents, Today) are `small`.
- `showsSelectionFill: false` when the row's own list sits right below it and shows the selection (Chats and Projects). The glyph and weight still mark the row.
- The label is the tooltip and the VoiceOver name. Hover actions on a row are also accessibility actions and reachable by keyboard.
- Keyboard chords are verbatim, in `code`, trailing.
- The top-level modes and tools are not rows: see SidebarSelector.
- Use `SidebarModePanel` or `SidebarPanelList` rather than building rows by hand.

The consumer supplies a localized title, an SF Symbol, the selection, and the action.
