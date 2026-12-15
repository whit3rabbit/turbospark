import Foundation

/// How the Music page lists its takes.
enum MusicTakeOrder: Hashable, Sendable { case newest, favorites }

extension AudioLibraryItem {
    /// The seed the take really ran with. ACE-Step draws one for a request of
    /// 0 and records it in `resolvedSeed`; the recipe keeps the 0 it asked for.
    var displaySeed: UInt64 { resolvedSeed ?? recipe.seed }
}

extension AudioWorkspaceController {
    /// Puts a take's description, lyrics and settings back in the editor
    /// without running. The seed stays the one the take asked for, so a take
    /// that drew a seed draws a new one next time; Run again replays it.
    func useSettings(of item: AudioLibraryItem) {
        guard !isBusy, !hasRecordingActivity else { return }
        restoreRecipe(item.recipe)
    }

    /// The take can become the source of a restyle: ACE-Step is the selected
    /// music model and the take's length is one a restyle accepts.
    func canRestyle(_ item: AudioLibraryItem) -> Bool {
        task == .music && musicDescriptor.isAceStep && selectedProfile != nil
            && item.hasPlayableAudio && MusicModelDescriptor.restyleDurations.contains(item.duration)
    }

    /// Switches the composer to Restyle with the take as its source.
    func restyleTake(_ item: AudioLibraryItem) {
        guard !isBusy, !hasRecordingActivity, canRestyle(item) else { return }
        recipe.restyling = true
        setRestyleSource(item)
    }

    /// `musicTakes` in the chosen order. Favorites first keeps newest first
    /// within each group.
    var orderedMusicTakes: [AudioLibraryItem] {
        let takes = musicTakes
        guard musicTakeOrder == .favorites else { return takes }
        return takes.filter(\.favorite) + takes.filter { !$0.favorite }
    }
}
