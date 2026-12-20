# WindowToolbar

The window's own chrome: the system toolbar, the title, and the sidebar that macOS 26 draws in Liquid Glass. The preview is a stand-in, the app draws none of it by hand.

```swift
NavigationSplitView { sidebar } detail: {
    detail
        .modifier(WindowTitle(model: model, audio: audio))
        .toolbar { MainToolbar(...) }
}
```

- **Title:** `WindowTitle` names the chat or section, and the subtitle its project, mode, or count. A pane never repeats it.
- **Items:** a `ToolbarItem` in `MainToolbar` with a `Label` and `.help`. A pane that opens and closes is a `Toggle`, so its on state is drawn and spoken.
- **Every item has a menu command** (`ToolbarCommands.swift`, `testEveryToolbarCommandIsInTheMenuBar`). A narrow window overflows the toolbar, so it must never be the only way to a command.
- `ToolbarGap()` starts a new glass capsule. Group by what the actions affect: this chat, downloads and memory, side panes.
- Nothing in it changes per token. Memory, speed, and phase live in the status strip.
- No primary button, no accent fill, no custom background, and never a hidden title bar.
- Settings follows the same rule: a split view with `.searchable` in the sidebar and the pane's name as the window title.

The consumer supplies the items and their menu commands.
