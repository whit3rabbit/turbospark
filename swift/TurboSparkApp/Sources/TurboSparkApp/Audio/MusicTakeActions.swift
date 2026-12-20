import SwiftUI

/// How the Music page lists its takes.
enum MusicTakeOrder: Hashable, Sendable { case newest, favorites }

extension AudioLibraryItem {
    /// The seed the take really ran with. A request of 0 draws one for
    /// ACE-Step and Flash and records it in `resolvedSeed`; the recipe keeps the 0 it asked for.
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
        recipe.restyle?.repaint = nil
        setRestyleSource(item)
    }

    /// Switches the composer to Repaint with the take as its source and
    /// `region` as the section, without running.
    func repaintTake(_ item: AudioLibraryItem, region: AudioRepaintRegion) {
        guard !isBusy, !hasRecordingActivity, canRestyle(item),
              region.fits(duration: item.duration) else { return }
        recipe.restyling = true
        setRestyleSource(item)
        recipe.restyleSettings.repaint = region
        persistPreferences()
    }

    /// The section Regenerate From Here sets: from the playhead, when it is
    /// in this take, to the take's end.
    func regenerateRegion(for item: AudioLibraryItem) -> AudioRepaintRegion? {
        guard playbackItemID == item.id, playbackTime > 0, playbackTime < item.duration - 1 else { return nil }
        return AudioRepaintRegion(start: playbackTime.rounded(.down), end: item.duration)
    }

    /// The section Extend sets: new music after the take's end.
    func extendRegion(for item: AudioLibraryItem) -> AudioRepaintRegion? {
        let end = min(item.duration + AudioRepaintRegion.extendSeconds, AudioRepaintRegion.maximumEnd)
        guard end > item.duration else { return nil }
        return AudioRepaintRegion(start: item.duration, end: end)
    }

    /// What Run again runs: the restored editor recipe, with the take's real
    /// seed and variation, which the editor does not hold.
    nonisolated static func replayInputs(_ restored: AudioRecipe, of item: AudioLibraryItem,
                                         variation: AudioMusicVariation?) -> AudioRecipe {
        var inputs = restored
        let model = MusicModelDescriptor.of(item.modelFamily)
        guard model.takesSongSettings else { return inputs }
        // A seed was drawn for a take that asked for 0; replaying uses it
        // and leaves the editor's 0 alone.
        if inputs.seed == 0, let seed = item.resolvedSeed { inputs.seed = seed }
        guard model.isAceStep else { return inputs }
        // A variation, the take's own or a new one, needs the noise seed it
        // varies fixed. A variation of a variation varies the same base seed.
        if let variation = variation ?? item.recipe.ace?.variation {
            inputs.seed = item.displaySeed
            inputs.aceSettings.variation = variation
        }
        return inputs
    }

    /// An ACE-Step take that Run again can replay and whose seed is known.
    func canMakeVariation(_ item: AudioLibraryItem) -> Bool {
        item.kind == .music && item.modelFamily == MusicModelDescriptor.aceStepFamily
            && item.recipe.modelID != nil && item.displaySeed != 0
    }

    /// Runs the take again with a second, new noise seed mixed in at
    /// `strength`: a new take close to this one.
    func makeVariation(of item: AudioLibraryItem, strength: Double,
                       variationSeed: UInt64 = .random(in: 1...UInt64(UInt32.max))) {
        guard !isBusy, !hasRecordingActivity, canMakeVariation(item) else { return }
        runAgain(item, variation: AudioMusicVariation(seed: variationSeed, strength: strength))
    }

    /// `musicTakes` in the chosen order. Favorites first keeps newest first
    /// within each group.
    var orderedMusicTakes: [AudioLibraryItem] {
        let takes = musicTakes
        guard musicTakeOrder == .favorites else { return takes }
        return takes.filter(\.favorite) + takes.filter { !$0.favorite }
    }

    /// Day headers only for Newest: a favorites-first list drawn by day would
    /// be re-sorted by date inside each day and split across days.
    var musicTakesGroupByDay: Bool { musicTakeOrder == .newest }
}

/// Repaint actions, in both take menus. Each sets up the composer; Generate
/// runs it.
struct MusicRepaintActions: View {
    @ObservedObject var controller: AudioWorkspaceController
    let item: AudioLibraryItem

    var body: some View {
        if controller.canRestyle(item) {
            if let region = controller.regenerateRegion(for: item) {
                Button { controller.repaintTake(item, region: region) } label: {
                    Text("Regenerate from here", bundle: .module)
                }
            }
            Button { controller.repaintTake(item, region: .initial(for: item.duration)) } label: {
                Text("Repaint a section", bundle: .module)
            }
            if let region = controller.extendRegion(for: item) {
                Button { controller.repaintTake(item, region: region) } label: {
                    Text("Extend this take", bundle: .module)
                }
            }
        }
    }
}

/// Make a variation, in both take menus: Subtle stays near the take, Strong
/// moves further. Each choice starts a run at once.
struct MusicVariationMenu: View {
    @ObservedObject var controller: AudioWorkspaceController
    let item: AudioLibraryItem

    var body: some View {
        if controller.canMakeVariation(item) {
            Menu {
                Button { controller.makeVariation(of: item, strength: AudioMusicVariation.subtle) } label: {
                    Text("Subtle", bundle: .module)
                }
                Button { controller.makeVariation(of: item, strength: AudioMusicVariation.strong) } label: {
                    Text("Strong", bundle: .module)
                }
            } label: {
                Text("Make a variation", bundle: .module)
            }
            .disabled(controller.isBusy || controller.hasRecordingActivity)
        }
    }
}
