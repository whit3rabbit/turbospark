# MessageBubble

One turn of a conversation: the user's message in a bubble on the trailing side, and the reply as plain text on the page. The app draws it in `MessageRowView`.

```swift
Text(message.text)
    .appBubbleSurface()   // bubble fill, 10 by 16, radius 20
```

- **Bubble:** `bubble` fill, `ink` text, `space-10` above and below, `space-16` at the sides, `radius-bubble`, at most `bubble-max-width` wide. Under Increase Contrast it is `surface` with a `border`.
- **Reply:** no fill and no border, `space-16` under its bubble. Its parts (text, code, cards) sit `space-12` apart.
- **Turns:** `space-24` apart. The distance groups them, so no divider.
- **Actions:** a bubble's actions sit beside it on hover: copy, edit, and a More menu with the rest and the time it was sent. A reply's actions keep a row under it, so showing them moves nothing. All of them are also accessibility actions.
- A link in a bubble is `ink` with an underline. `accent-ink` can miss 4.5:1 on the tint.
- A new bubble arrives with `tsArrival` and a reply's first words with `tsReveal`. Nothing animates when an old conversation opens.

The consumer supplies the message, its actions, and whether it has just arrived.
