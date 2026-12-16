import Foundation
import TurboSpark

/// ACE-Step's Plan with LM: the 5 Hz LM planner add-on install, which the
/// Rust session loads beside the model (`AudioSession(plannerPath:)`). On a
/// planned run it writes the song's audio codes from the caption, lyrics,
/// length and musical settings, and the DiT then renders the song from them.
/// It never applies to a restyle or repaint, which the runtime refuses.
extension AudioWorkspaceController {
    /// The catalog family of the planner add-on. Never a model of its own.
    nonisolated static let aceStepPlannerFamily = "ace_step15_lm"
    nonisolated static let plannerAlias = "ace-step15-lm-06b"

    /// The planner row, when the catalog lists it.
    var aceStepPlannerProfile: AudioProfile? {
        profiles.first { $0.identity.alias == Self.plannerAlias && $0.family == Self.aceStepPlannerFamily }
    }

    /// The planner's folder when `recipe` (the editor's when nil) plans on
    /// an ACE-Step session, or nil: no plan, a restyle, another model, or a
    /// planner not installed. A session without a plan never loads it.
    func aceStepPlannerPath(for profile: AudioProfile, recipe: AudioRecipe? = nil) -> String? {
        guard (recipe ?? self.recipe).plansWithLM(family: profile.family) else { return nil }
        return installedPaths[Self.plannerAlias]
    }

    /// `aceStepPlannerPath(for:)` for a run: a planned run without the
    /// planner installed is an error, never a silent run without a plan.
    func requiredAceStepPlannerPath(for profile: AudioProfile, recipe: AudioRecipe) throws -> String? {
        guard recipe.plansWithLM(family: profile.family) else { return nil }
        guard let path = aceStepPlannerPath(for: profile, recipe: recipe) else {
            throw AudioWorkspaceError.message(AppStrings.localized("Download the planner, or turn off Plan with LM."))
        }
        return path
    }

    /// Why a planned run cannot start, or nil.
    var musicPlannerValidationMessage: String? {
        guard musicDescriptor.isAceStep, recipe.plansWithLM(family: MusicModelDescriptor.aceStepFamily),
              installedPaths[Self.plannerAlias] == nil else { return nil }
        return AppStrings.localized("Download the planner, or turn off Plan with LM.")
    }
}

extension AudioRecipe {
    /// Whether a run of `family` plans with the LM: ACE-Step text2music with
    /// Plan with LM on. A restyle or repaint has its source's structure.
    func plansWithLM(family: String?) -> Bool {
        MusicModelDescriptor.of(family).isAceStep && ace?.plan == true && restyleRun(family: family) == nil
    }
}
