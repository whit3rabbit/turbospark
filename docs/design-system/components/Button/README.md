# Button

The four action treatments, picked by consequence: one primary per surface, secondary for the rest, quiet for in-row and repeated actions, and destructive for anything that deletes or discards.

```swift
Button { load() } label: { Text("Load Model", bundle: .module) }
    .appAction(.primary)
    .appPrimaryGlow(canLoad)
```

- **Primary:** the thing the pane exists to do. `prominent-fill`, the accent darkened until its `on-prominent` label reaches 4.5:1. `glow-primary` only on a surface's hero action, while it can run. One per surface.
- **Secondary:** every other action. The system's neutral bezel, never tinted.
- **Quiet:** in-row and repeated actions (Cancel, row actions). No fill until hover.
- **Destructive:** `danger` label on the secondary shape. Always `Button(role: .destructive)` behind a `confirmationDialog` with a localized title, message, and button, so the role reaches VoiceOver and not only sighted users.
- Header actions use `.regular`. Actions inside rows, cards, and inspectors use `.small`. Never mix sizes in one row.
- Small and mini buttons keep a clickable box of at least 20 by 20pt (`hit-target-min`), which `.appAction` adds.
- A prominent button that needs its own style adds `.appProminentTint()`. A drawn one fills with `theme.prominentFill` and labels with `theme.prominentFill.contrastForeground`.
- A disabled button says why, in its tooltip or in text beside it. The chat Send button is the reference.
- Crowded headers fold the rest into `AppMenu { ... } label: { ... }.appMenuAction()`, a labeled pull-down drawn like a secondary action.

The consumer supplies a localized `Text` label, an optional SF Symbol, the role, and the size.
