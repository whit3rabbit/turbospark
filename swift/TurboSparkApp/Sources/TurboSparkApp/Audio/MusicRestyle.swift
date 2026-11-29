import Foundation
import TurboSpark

extension AudioRecipe {
    /// The restyle a run of `family` would do: only ACE-Step restyles, and
    /// only in restyle mode with a source chosen.
    func restyleRun(family: String?) -> AudioRestyleSettings? {
        guard restyling == true, MusicModelDescriptor.of(family).isAceStep,
              let settings = restyle, settings.source != nil else { return nil }
        return settings
    }

    /// The recipe as stored with an item or prompt of `task`: only a music
    /// restyle keeps the source. Anything else would hold a song's audio after
    /// the user deleted it.
    func droppingUnusedRestyle(for task: AudioTask) -> AudioRecipe {
        guard task != .music || restyling != true else { return self }
        var copy = self
        copy.restyling = nil
        copy.restyle = nil
        return copy
    }

    var restyleSettings: AudioRestyleSettings {
        get { restyle ?? AudioRestyleSettings() }
        set { restyle = newValue }
    }
}

extension AudioWorkspaceController {
    /// Restyle mode is on and the selected model can do it. The mode itself
    /// stays in the recipe while another model is picked.
    var isRestyling: Bool {
        task == .music && recipe.restyling == true && musicDescriptor.isAceStep && selectedProfile != nil
    }

    /// Library audio a restyle can start from, favorites first, then newest.
    var restyleCandidates: [AudioLibraryItem] {
        items.filter { $0.status == .completed && $0.hasPlayableAudio }
            .sorted { $0.favorite == $1.favorite ? $0.createdAt > $1.createdAt : $0.favorite }
    }

    func setRestyleSource(_ item: AudioLibraryItem) {
        guard item.hasPlayableAudio else { return }
        recipe.restyleSettings.source = AudioRestyleSource(sourceID: item.id, title: item.title, clips: item.clips)
        persistPreferences()
    }

    func clearRestyleSource() {
        recipe.restyle?.source = nil
        persistPreferences()
    }
}
