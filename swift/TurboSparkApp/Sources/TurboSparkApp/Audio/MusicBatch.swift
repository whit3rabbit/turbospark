import Foundation

/// Several takes from one Generate on the Music page, run one after another.
extension AudioWorkspaceController {
    static let musicBatchRange = 1...4

    /// A restyle reloads the model for every run, so it stays one at a time.
    var canBatchMusic: Bool { task == .music && !isRestyling }

    /// Which take of a running batch is playing, for the composer.
    var musicBatchPosition: (index: Int, total: Int)? {
        guard isBusy, musicBatchTotal > 1, musicBatchRunID == activeRunID else { return nil }
        return (musicBatchTotal - musicBatchQueue.count, musicBatchTotal)
    }

    /// One recipe per take. Seed 0 must give different takes: ACE-Step and
    /// Flash draw a seed per run (`musicRequest`), MiniMax takes 0 as a fixed seed, so it gets
    /// drawn ones here. A fixed seed counts up so each take differs yet the
    /// batch can be repeated.
    nonisolated static func musicBatchInputs(
        _ recipe: AudioRecipe, count: Int, family: String,
        freshSeed: () -> UInt64 = { UInt64.random(in: 1...UInt64(UInt32.max)) }
    ) -> [AudioRecipe] {
        (0..<max(1, count)).map { index in
            var inputs = recipe
            if recipe.seed == 0 {
                if !MusicModelDescriptor.of(family).takesSongSettings { inputs.seed = freshSeed() }
            } else {
                // Past UInt64.max it wraps and skips 0, which means "draw one".
                let (next, wrapped) = recipe.seed.addingReportingOverflow(UInt64(index))
                inputs.seed = wrapped ? next &+ 1 : next
            }
            return inputs
        }
    }

    /// Starts a batch when more than one take is asked for. False leaves the
    /// run to the caller.
    func startMusicBatch() -> Bool {
        endMusicBatch()
        guard canBatchMusic, musicBatchSize > 1, let family = selectedProfile?.family else { return false }
        let runs = Self.musicBatchInputs(recipe, count: musicBatchSize, family: family)
        musicBatchQueue = Array(runs.dropFirst())
        musicBatchTotal = runs.count
        startBatchRun(runs[0])
        return true
    }

    /// Called when a run ends well; starts the batch's next take.
    func continueMusicBatch(after id: UUID) {
        guard musicBatchRunID == id else { return }
        guard !musicBatchQueue.isEmpty else { endMusicBatch(); return }
        startBatchRun(musicBatchQueue.removeFirst())
    }

    func endMusicBatch() {
        musicBatchQueue = []
        musicBatchTotal = 0
        musicBatchRunID = nil
    }

    private func startBatchRun(_ inputs: AudioRecipe) {
        beginRun(inputs)
        if isBusy, let id = activeRunID { musicBatchRunID = id } else { endMusicBatch() }
    }
}
