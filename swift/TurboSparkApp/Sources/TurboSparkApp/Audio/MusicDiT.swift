import Foundation
import TurboSpark

/// ACE-Step's model variant: the checkpoint's turbo DiT, or a DiT add-on
/// install that the Rust session loads in its place
/// (`AudioSession(ditPath:)`): SFT and base (2B or XL) sample with
/// classifier-free guidance, two DiT forwards a step, over a step count the
/// user picks; XL turbo runs turbo's fixed 8 steps on the larger DiT.
extension AudioWorkspaceController {
    /// The catalog family of a DiT add-on. Never a model of its own.
    nonisolated static let aceStepDiTFamily = "ace_step15_dit"
    nonisolated static let sftDiTAlias = "ace-step15-sft"
    nonisolated static let baseDiTAlias = "ace-step15-base"
    nonisolated static let xlTurboDiTAlias = "ace-step15-xl-turbo"
    nonisolated static let xlSFTDiTAlias = "ace-step15-xl-sft"
    /// The add-on DiTs that sample as turbo does: no guidance, 8 steps. The
    /// runtime decides it from the DiT's config; this mirrors it for the
    /// catalog rows the app offers.
    nonisolated static let turboDiTAliases: Set<String> = [xlTurboDiTAlias]
    /// The add-on DiTs stored in f32 that load as about twice the 2B DiT.
    nonisolated static let xlDiTAliases: Set<String> = [xlTurboDiTAlias, xlSFTDiTAlias]

    /// The add-on DiT rows the catalog lists, in this order.
    var aceStepDiTProfiles: [AudioProfile] {
        [Self.sftDiTAlias, Self.baseDiTAlias, Self.xlTurboDiTAlias, Self.xlSFTDiTAlias].compactMap { alias in
            profiles.first { $0.identity.alias == alias && $0.family == Self.aceStepDiTFamily }
        }
    }

    /// The folder of `recipe`'s DiT (the editor's when nil) for an ACE-Step
    /// session, or nil for turbo, another model, or a DiT not installed.
    func aceStepDiTPath(for profile: AudioProfile, recipe: AudioRecipe? = nil) -> String? {
        guard profile.family == MusicModelDescriptor.aceStepFamily,
              let alias = (recipe ?? self.recipe).ace?.dit else { return nil }
        return installedPaths[alias]
    }

    /// `aceStepDiTPath(for:)` for a run: a chosen DiT that is not installed
    /// is an error, never a silent fallback to turbo.
    func requiredAceStepDiTPath(for profile: AudioProfile, recipe: AudioRecipe) throws -> String? {
        guard profile.family == MusicModelDescriptor.aceStepFamily, recipe.ace?.dit != nil else { return nil }
        guard let path = aceStepDiTPath(for: profile, recipe: recipe) else {
            throw AudioWorkspaceError.message(AppStrings.localized("Download this model variant, or choose Turbo."))
        }
        return path
    }

    /// Why the run cannot start with this variant and its settings, or nil.
    var musicDiTValidationMessage: String? {
        guard musicDescriptor.isAceStep else { return nil }
        return musicDiTMissingMessage ?? recipe.aceSettings.guidedSettingsProblem
    }

    /// The message for a chosen variant that is not installed, or nil.
    var musicDiTMissingMessage: String? {
        guard musicDescriptor.isAceStep, let alias = recipe.ace?.dit, installedPaths[alias] == nil else { return nil }
        return AppStrings.localized("Download this model variant, or choose Turbo.")
    }
}

/// The guided DiTs' own settings and limits. Upstream's presets: SFT (2B or
/// XL) 50 steps, base 32, guidance 7 over the whole schedule.
extension AudioAceStepSettings {
    static let turboSteps = 8
    static let stepRange = 1...200
    static let guidanceRange: ClosedRange<Double> = 1...15
    static let defaultGuidance = 7.0
    /// Shifts the guided DiTs take; turbo keeps its trained 1, 2 and 3.
    static let guidedShifts = [1, 2, 3, 4, 5]

    /// Whether the run uses an SFT or base DiT, which takes guidance. XL
    /// turbo is a replacing DiT but samples as turbo does.
    var isGuided: Bool {
        guard let dit else { return false }
        return !AudioWorkspaceController.turboDiTAliases.contains(dit)
    }

    /// The step count a guided run starts at for `dit`.
    static func defaultSteps(dit: String?) -> Int {
        [AudioWorkspaceController.sftDiTAlias, AudioWorkspaceController.xlSFTDiTAlias].contains(dit) ? 50 : 32
    }

    var effectiveSteps: Int { isGuided ? steps ?? Self.defaultSteps(dit: dit) : Self.turboSteps }
    var effectiveDCW: Bool { dcw ?? !isGuided }
    var shiftChoices: [Int] { isGuided ? Self.guidedShifts : Self.shifts }

    /// Picks a variant, keeping only the settings it takes: turbo and XL
    /// turbo drop the guided ones and a shift they were not trained on, and
    /// a DCW choice that matched the old variant's default follows the new
    /// one's.
    mutating func selectDiT(_ alias: String?) {
        guard alias != dit else { return }
        let followsDefault = dcw == nil
        dit = alias
        steps = nil
        if !isGuided {
            guidance = nil; guidanceStart = nil; guidanceEnd = nil
            if let shift, !Self.shifts.contains(shift) { self.shift = nil }
        }
        if followsDefault { dcw = nil }
    }

    /// A typed value outside what the guided DiTs take, or nil.
    var guidedSettingsProblem: String? {
        guard isGuided else { return nil }
        if let steps, !Self.stepRange.contains(steps) {
            return AppStrings.localized("Steps must be between 1 and 200.")
        }
        if let guidance, !Self.guidanceRange.contains(guidance) {
            return AppStrings.localized("Guidance must be between 1 and 15.")
        }
        let start = guidanceStart ?? 0, end = guidanceEnd ?? 1
        if !(0...1).contains(start) || !(0...1).contains(end) || start > end {
            return AppStrings.localized("The guidance range must lie between 0 and 1, with the start not after the end.")
        }
        return nil
    }
}
