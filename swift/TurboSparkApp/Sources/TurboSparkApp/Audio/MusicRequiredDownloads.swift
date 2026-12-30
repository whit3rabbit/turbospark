import Foundation
import TurboSpark

/// A song asked for before its models were on this Mac. It runs `recipe` as it
/// was at the press, so edits made during a long download go to the next take.
struct PendingMusicRun {
    let recipe: AudioRecipe
    let batchSize: Int
    let parts: [AudioProfile]
    /// The controller's epoch at the press: another profile never runs it.
    let epoch: UUID
}

/// Download and generate: the Music page's run button downloads what the chosen
/// settings need and then runs them. A part that does not arrive drops the run
/// and says so. It never runs with another model, decoder, variant or plan.
extension AudioWorkspaceController {
    /// What the editor's settings need and this Mac lacks: the model, then each
    /// chosen add-on. Nil when the catalog does not list a chosen one.
    var missingMusicParts: [AudioProfile]? {
        guard task == .music, let base = selectedProfile else { return nil }
        var aliases: [String] = []
        if musicDescriptor.isAceStep {
            aliases = [recipe.ace?.dit, recipe.ace?.vae].compactMap { $0 }
            if recipe.plansWithLM(family: base.family) { aliases.append(Self.plannerAlias) }
        }
        var parts = modelInstalled ? [] : [base]
        for alias in aliases where installedPaths[alias] == nil {
            guard let part = profiles.first(where: { $0.identity.alias == alias }) else { return nil }
            parts.append(part)
        }
        return parts
    }

    /// The parts one press can download, or nil when there is nothing to
    /// download or a part needs something else first: adopting a folder,
    /// connecting its drive, or repairing a broken install.
    var musicDownloadParts: [AudioProfile]? {
        guard page == .music, pendingMusicRun == nil, !isInstalling, !isRefreshingModels,
              installHandler != nil, downloadStatus != nil, selectedProfileIsRunnable,
              let parts = missingMusicParts, !parts.isEmpty,
              parts.allSatisfy({
                  !$0.identity.repository.isEmpty && installStatus(for: $0).offersDownload
                      && modelState($0, download: nil) == .notInstalled
              }) else { return nil }
        return parts
    }

    /// Whether the settings would run once `musicDownloadParts` are here, so a
    /// download never ends in a refusal the app could have given first.
    var canDownloadAndRunMusic: Bool {
        musicDownloadParts != nil && !isBusy && !isShutDown && !hasRecordingActivity
            && importTask == nil && musicSettingsAllowRun
    }

    /// Why a chosen add-on blocks the run, or nil.
    var musicMissingPartMessage: String? {
        musicDecoderValidationMessage ?? musicDiTMissingMessage ?? musicPlannerValidationMessage
    }

    /// Queues `parts` and keeps the current settings to run when they are all
    /// installed. The caller has shown every part's terms, so a list that
    /// changed since then is refused.
    func downloadAndRunMusic(_ parts: [AudioProfile], library: String?) {
        guard canDownloadAndRunMusic, musicDownloadParts == parts else { return }
        musicRunNotice = nil
        // The press is a choice of this model. Unsaved, a catalog refresh could
        // move the page to another installed model while this one downloads.
        selectMusicModel(recipe.modelID)
        pendingMusicRun = PendingMusicRun(recipe: recipe, batchSize: musicBatchSize, parts: parts, epoch: epoch)
        for part in parts where downloadStatus?(part)?.isTerminal != false {
            install(part, acknowledged: part.requiredAcknowledgments.map(\.id), library: library)
        }
        advancePendingMusicRun()
    }

    /// Runs the waiting song once its parts are installed, or drops it when one
    /// will not arrive. Called from `tick`, which covers every event it waits
    /// for (a finished download, the catalog read after it, a busy session).
    func advancePendingMusicRun() {
        guard let pending = pendingMusicRun else { return }
        guard valid(pending.epoch) else { pendingMusicRun = nil; return }
        let waiting = pending.parts.filter { !isInstalled($0) }
        guard !waiting.isEmpty else {
            guard !isBusy, opening == nil, !isInstalling, !hasRecordingActivity, importTask == nil else { return }
            startPendingMusicRun(pending)
            return
        }
        // A refresh may be about to list a part whose download just finished.
        guard !isRefreshingModels else { return }
        for part in waiting {
            guard let status = downloadStatus?(part), !status.isTerminal else {
                dropPendingMusicRun(AppStrings.localized("A download stopped, so the song was not generated."))
                return
            }
        }
    }

    /// Drops the waiting song when the page or the model it was for changes.
    /// Its downloads continue.
    func dropPendingMusicRunIfReplaced() {
        guard let pending = pendingMusicRun, page != .music || recipe.modelID != pending.recipe.modelID else { return }
        dropPendingMusicRun(AppStrings.localized("The song was not generated because you changed the model or left Music. Its downloads continue."))
    }

    private func dropPendingMusicRun(_ notice: String) {
        pendingMusicRun = nil
        musicRunNotice = notice
    }

    /// `beginRun` reads the editor, so the kept settings stand in for it during
    /// this call and the draft comes back before anything else can run.
    private func startPendingMusicRun(_ pending: PendingMusicRun) {
        pendingMusicRun = nil
        let draft = recipe, draftBatchSize = musicBatchSize
        recipe = pending.recipe
        musicBatchSize = pending.batchSize
        defer { recipe = draft; musicBatchSize = draftBatchSize }
        if canRun {
            run()
        } else {
            musicRunNotice = musicValidationMessage
                ?? AppStrings.localized("A download stopped, so the song was not generated.")
        }
    }
}
