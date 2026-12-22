# Composer

The prompt box: the app's hero surface, with the most raised fill, the largest radius, and the only drop shadow.

```swift
VStack { editor; toolbar }
    .appComposerSurface(focused: isFocused, halo: false)
```

- `composer` fill, `radius-composer` (24), `shadow-composer`, a 1px `composer-edge`. On focus the edge becomes 1.5px `focus-edge` and the shadow deepens. The chat and Humanize composers pass `halo: false`: a 1px edge and no glow.
- `focus-edge` is the solid accent, which clears the 3:1 focus floor (it was accent at 55%, 2.7:1 dark and 2.1:1 light). It falls back to `ink` if an accent cannot. Increase Contrast thickens it to 2.5px.
- Attached pictures show above the text as 104 by 72pt thumbnails, and other files as chips with a name, type and length. The box grows to hold them.
- Toolbar: the attach menu on the leading side, mode chips, then dictation and Send on the trailing side.
- Controls sit 8pt in from the edge (`AppMetrics.composerInset`) and the round ones are 32 (`composerControlSize`), so their radius of 16 shares the box's corner. The text insets 14 on top and 16 at the sides.
- Send is the surface's one primary action: `prominent-fill` circle, `on-prominent` arrow, `glow-primary` while there is something to send. Disabled Send says why in its tooltip. While a reply runs the same button is Stop: the arrow shrinks away as the square grows in its place, and its shortcut, tooltip and VoiceOver name change with it.
- The placeholder is "Ask anything" in `ink-secondary`. The editor measures its own height up to a cap, then scrolls, and shows a scroller only then. The editor and the placeholder share one inset, so the caret starts on the placeholder's line.

The consumer supplies the editor, the chips, and the send action.
