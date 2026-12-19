import SwiftUI
import TurboSpark

// What a card needs from its host, and the values the person set in it.

/// Fills the message box with a card's draft. Set by the transcript; nil
/// elsewhere, where a `ui` or `openui-lang` fence stays a code block.
struct GenUiComposeDraftKey: EnvironmentKey {
    static let defaultValue: (@MainActor (String) -> Void)? = nil
}

/// Names the transcript item a card belongs to (a message or tool call id),
/// so the same program in two replies keeps two sets of values.
struct GenUiCardScopeKey: EnvironmentKey {
    static let defaultValue: String? = nil
}

/// True while the local model is rewriting a card of this message.
struct GenUiRepairingKey: EnvironmentKey {
    static let defaultValue = false
}

extension EnvironmentValues {
    var genUiIsRepairing: Bool {
        get { self[GenUiRepairingKey.self] }
        set { self[GenUiRepairingKey.self] = newValue }
    }

    var genUiComposeDraft: (@MainActor (String) -> Void)? {
        get { self[GenUiComposeDraftKey.self] }
        set { self[GenUiComposeDraftKey.self] = newValue }
    }

    var genUiCardScope: String? {
        get { self[GenUiCardScopeKey.self] }
        set { self[GenUiCardScopeKey.self] = newValue }
    }
}

/// One card's control values. Only values the person changed are stored;
/// a missing name renders the program's own default.
@MainActor
final class GenUiCardState: ObservableObject {
    let key: String
    private weak var store: GenUiCardStateStore?

    @Published var values: [String: JSONValue] = [:] {
        didSet { store?.remember(self) }
    }

    init(key: String, store: GenUiCardStateStore?) {
        self.key = key
        self.store = store
    }
}

/// Process-wide memory of card control values for this app session. Not
/// persisted: a relaunch shows each card at the model's defaults.
@MainActor
final class GenUiCardStateStore {
    static let shared = GenUiCardStateStore()

    /// Bounds memory in a long session. Only cards the person touched count,
    /// so streaming partial programs (each a new key) never evict real ones.
    let capacity: Int
    private var states: [String: GenUiCardState] = [:]
    private var order: [String] = []

    init(capacity: Int = 256) {
        self.capacity = capacity
    }

    static func key(scope: String?, source: String) -> String {
        (scope ?? "") + "\u{1F}" + source
    }

    /// The stored state, or a fresh one that is kept only after its first write.
    func state(for key: String) -> GenUiCardState {
        states[key] ?? GenUiCardState(key: key, store: self)
    }

    var count: Int { states.count }

    fileprivate func remember(_ state: GenUiCardState) {
        guard states[state.key] == nil else { return }
        states[state.key] = state
        order.append(state.key)
        while order.count > capacity {
            states.removeValue(forKey: order.removeFirst())
        }
    }
}

/// Program text to a drawable card, or nil when nothing drawable rendered.
enum GenUiCardSource {
    static func card(
        _ source: String, library: GenUiLibrary = .legacy, isFinal: Bool, state: [String: JSONValue] = [:]
    ) -> GenUiCard? {
        switch library {
        case .cards:
            guard let render = try? GenUi.renderCard(source, isFinal: isFinal, state: state) else { return nil }
            return GenUiCardsTree.card(from: render)
        case .legacy:
            guard let render = try? GenUi.render(source, isFinal: isFinal, state: state) else { return nil }
            return GenUiTree.card(from: render)
        }
    }
}
