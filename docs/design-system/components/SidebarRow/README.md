# SidebarRow

A row in the sidebar, for sections, modes, and Settings tabs: an 18pt glyph and a `small` label that wraps to two lines.

```swift
SidebarPanelRow(title: Text("Chat", bundle: .module), systemImage: "bubble.left", isSelected: true) { ... }
```

- 8pt by 4pt padding, `radius-control`, 9pt between glyph and label.
- Resting: `ink-secondary` glyph, `ink` label. Hover: a faint neutral fill. Selected: a stronger neutral fill (ink at 11%, 24% under Increase Contrast), medium weight, `accent-ink` glyph, and `.isSelected`.
- `showsSelectionFill: false` when the row's own list sits right below it and shows the selection (Chats and Projects). The glyph and weight still mark the row.
- The label is the tooltip and the VoiceOver name. Hover actions on a row are also accessibility actions and reachable by keyboard.
- Keyboard chords are verbatim, in `code`, trailing.
- Use `SidebarModePanel` or `SidebarPanelList` rather than building rows by hand.

The consumer supplies a localized title, an SF Symbol, the selection, and the action.
