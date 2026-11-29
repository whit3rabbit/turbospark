import SwiftUI

private struct LazyRowIdentity<ID: Hashable>: Hashable {
    let container: String
    let id: ID
}

extension View {
    /// Identity for a row of a `LazyVStack` or lazy grid whose id can reappear
    /// under another `ForEach`: grouped and flat, pinned and dated.
    ///
    /// SwiftUI can carry such a row across without redrawing it, so it keeps the
    /// values it first drew with (a pin on an unpinned chat, an old title in
    /// the Inbox). Naming the container makes the move a new row. Not every
    /// row shape freezes: prove it with a test like `LazyRowRedrawTests`.
    func lazyRowIdentity(in container: String, id: some Hashable) -> some View {
        self.id(LazyRowIdentity(container: container, id: id))
    }
}
