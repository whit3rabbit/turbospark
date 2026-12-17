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

    /// The Music page's mode. Repaint is a restyle with a section set, so it
    /// shares the source song.
    var musicMode: MusicMode {
        get {
            guard restyling == true else { return .create }
            return restyle?.repaint == nil ? .restyle : .repaint
        }
        set {
            switch newValue {
            case .create:
                restyling = nil
            case .restyle:
                restyling = true
                restyle?.repaint = nil
            case .repaint:
                restyling = true
                if restyleSettings.repaint == nil {
                    restyleSettings.repaint = .initial(for: restyle?.source?.duration ?? 0)
                }
            }
        }
    }
}

/// Create a new song, restyle a whole one, or repaint a section of one.
enum MusicMode: Hashable, Sendable { case create, restyle, repaint }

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

    /// Repaint mode is on and the selected model can do it.
    var isRepainting: Bool { isRestyling && recipe.restyle?.repaint != nil }

    func setRestyleSource(_ item: AudioLibraryItem) {
        guard item.hasPlayableAudio else { return }
        let source = AudioRestyleSource(sourceID: item.id, title: item.title, clips: item.clips)
        let changed = recipe.restyle?.source?.sourceID != item.id
        recipe.restyleSettings.source = source
        // A section belongs to its song: another song starts over.
        if let region = recipe.restyle?.repaint, changed || !region.fits(duration: source.duration) {
            recipe.restyle?.repaint = .initial(for: source.duration)
        }
        persistPreferences()
    }

    /// The request with a repaint start that rounding put past the source as
    /// read (`frames` at 48 kHz) moved back onto its end. An Extend starts at
    /// the take's nominal length, and a resampled read can come back a few
    /// samples short of it, which the runtime would refuse. A start further
    /// out than `slack` is left for the runtime to refuse.
    nonisolated static func fittingRepaint(_ request: AudioRequest, sourceFrames frames: Int,
                                           slack: Double = 0.05) -> AudioRequest {
        guard let start = request.repaintStartSeconds else { return request }
        let length = Double(frames) / 48_000
        guard start > length, start - length <= slack else { return request }
        var fitted = request
        fitted.repaintStartSeconds = length
        return fitted
    }

    /// Why the repaint cannot run as set, or nil.
    var repaintValidationMessage: String? {
        guard isRepainting, let region = recipe.restyle?.repaint,
              let source = recipe.restyle?.source else { return nil }
        guard region.fits(duration: source.duration) else {
            return AppStrings.localized("Choose a section that starts within the song and ends after it starts.")
        }
        return nil
    }

    func clearRestyleSource() {
        recipe.restyle?.source = nil
        persistPreferences()
    }
}
