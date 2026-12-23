# SidebarSelector

The sidebar's two fixed ends: the Chat, Image and Audio selector at the top, and the Models, API and Files line at the foot. The selected section's content sits between them.

```swift
SidebarModeSelector(model: model)
// ... the section's SidebarModePanel or chat list ...
SidebarToolStrip(model: model)
SidebarFooterView(model: model)
```

- **Selector:** the system's segmented control, `.large`, through `AppSegmentedPicker` so its labels follow Text Size. Never draw a replacement. It shows no selection while Models, API, or Files is open, because those belong to no mode.
- **Tools line:** each is a button with a symbol and a `small` label. The open one takes `row-selected`, medium weight, and an `accent-ink` symbol, the same as a sidebar row.
- Both hold one position in every section, so switching never moves them.
- Both fit the narrowest sidebar (220pt) at Extra Large text through `ViewThatFits`: the selector falls back from words to symbols, the tools line drops symbols, then words. Never truncate a name. `testTheSidebarFitsItsNarrowestWidth` holds it in six languages.
- Right-click hides or restores a section (`SidebarCustomizationMenu`, `SidebarLayout`). Chat and Models cannot be hidden, and an open section never disappears.
- Do not add a fourth segment or a second selector. A page of a mode is a row in its content, as Projects and Humanize are in Chat. To switch one pane between a few jobs, use `AppPillPicker`.
- The system draws the selected segment in neutral gray, so accent blue stays with Send and live work. Judge it in the window: an offscreen render paints it blue.

The consumer supplies the app model. Sections, names, and symbols come from `AppNavigationSection`.
