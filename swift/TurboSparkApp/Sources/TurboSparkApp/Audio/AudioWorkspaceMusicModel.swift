import Foundation
import TurboSpark

/// The Music page's choice between its models: which one is selected, when
/// that choice is saved, and the duration each one was last used with.
extension AudioWorkspaceController {
    nonisolated static let aceStepMusicAlias = "ace-step15-turbo"
    nonisolated static let flashMusicAlias = "ace-music-v1-flash-4bit"
    nonisolated static let miniMaxMusicAlias = "minimax-music3-turbo-4bit-8step"
    nonisolated static let defaultMusicProfileAlias = aceStepMusicAlias
    /// What the Music page offers, in menu order. The other MiniMax quants stay
    /// usable from Advanced.
    nonisolated static let curatedMusicAliases = [aceStepMusicAlias, flashMusicAlias, miniMaxMusicAlias]
    /// Its own key, so a pick here does not replace Advanced's saved choice.
    nonisolated static let musicSelectionKey = "music:page"

    nonisolated static func curatedMusicProfiles(_ profiles: [AudioProfile]) -> [AudioProfile] {
        curatedMusicAliases.compactMap { alias in profiles.first { $0.identity.alias == alias } }
    }

    var musicDescriptor: MusicModelDescriptor { .of(selectedProfile?.family) }

    private func isMusicModelInstalled(_ alias: String) -> Bool {
        availableProfiles.first { $0.identity.alias == alias }.map { installStatus(for: $0) == .installed } ?? false
    }

    /// Whether the model exists on this Mac in some form, so it can be preferred
    /// over one that would first have to be downloaded.
    private func isMusicModelPresent(_ alias: String) -> Bool {
        guard let profile = availableProfiles.first(where: { $0.identity.alias == alias }) else { return false }
        return !installStatus(for: profile).offersDownload || adoptable(alias) != nil
    }

    /// The saved pick, else an installed model, else ACE-Step. A recipe that
    /// already names an installed or picked model keeps it. Whenever the model
    /// changes here, its own duration comes with it.
    func restoreMusicSelection() {
        defer {
            if page == .music && musicDurationAlias != recipe.modelID { applyMusicDuration() }
        }
        let listed = availableProfiles.map(\.identity.alias)
        // Nothing to choose from until the catalog is read.
        guard !listed.isEmpty else { return }
        let saved = preferences.selectedModels[Self.musicSelectionKey]
        if let id = recipe.modelID, listed.contains(id), id == saved || isMusicModelInstalled(id) { return }
        if let saved, listed.contains(saved) {
            recipe.modelID = saved
        } else {
            recipe.modelID = listed.first(where: isMusicModelInstalled)
                ?? listed.first(where: isMusicModelPresent) ?? listed.first
        }
    }

    /// A pick made by the user. Only this and reusing a take's recipe save one,
    /// so an automatic default never turns into a saved choice.
    func selectMusicModel(_ alias: String?) {
        guard let alias, availableProfiles.contains(where: { $0.identity.alias == alias }) else { return }
        rememberMusicDuration()
        recipe.modelID = alias
        preferences.selectedModels[Self.musicSelectionKey] = alias
        if musicDurationAlias != alias { applyMusicDuration() }
        normalizeModelOptions()
        persistPreferences()
    }

    /// The model's last duration, else its default capped at what this Mac's
    /// memory allows.
    private func applyMusicDuration() {
        guard let profile = selectedProfile else { return }
        let model = MusicModelDescriptor.of(profile.family)
        var seconds = preferences.musicDurations?[profile.family] ?? model.defaultDuration
        if model.takesSongSettings && preferences.musicDurations?[profile.family] == nil {
            let limit = MusicMemoryAdvisor.evaluate(for: profile).maxSupportedSeconds
            if limit > 0 { seconds = min(seconds, limit) }
        }
        recipe.durationSeconds = seconds
        musicDurationAlias = recipe.modelID
    }

    /// Records the duration only while it is the selected model's own, so a
    /// value carried over from another page or model is never filed under it.
    func rememberMusicDuration() {
        guard page == .music, musicDurationAlias == recipe.modelID, let family = selectedProfile?.family,
              recipe.durationSeconds.isFinite, recipe.durationSeconds > 0 else { return }
        if preferences.musicDurations == nil { preferences.musicDurations = [:] }
        preferences.musicDurations?[family] = recipe.durationSeconds
    }

    /// A recipe nobody has written in yet still carries the generic 10 seconds.
    func applyAceStepDefaults() {
        if recipe.durationSeconds == AudioRecipe().durationSeconds
            && recipe.caption.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            recipe.durationSeconds = MusicModelDescriptor.aceStep.defaultDuration
        }
    }
}
