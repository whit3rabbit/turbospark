import Foundation
import TurboSpark

/// ACE-Step's decoder choice: the checkpoint's own VAE, or the ScragVAE
/// add-on install, a community fine-tune that the Rust session loads in its
/// place (`AudioSession(vaePath:)`). It changes how a song sounds, not the
/// latents the model writes.
extension AudioWorkspaceController {
    /// The catalog family of a VAE add-on. Never a model of its own.
    nonisolated static let aceStepVAEFamily = "ace_step15_vae"
    nonisolated static let scragVAEAlias = "ace-step15-scragvae"

    /// The ScragVAE row, when the catalog lists it.
    var scragVAEProfile: AudioProfile? {
        profiles.first { $0.identity.alias == Self.scragVAEAlias && $0.family == Self.aceStepVAEFamily }
    }

    /// Whether the recipe asks for a decoder other than the official one.
    var usesAceStepVAE: Bool { recipe.ace?.vae != nil }

    /// The folder of `recipe`'s VAE (the editor's when nil) for an ACE-Step
    /// session, or nil for the official one, another model, or a VAE that is
    /// not installed.
    func aceStepVAEPath(for profile: AudioProfile, recipe: AudioRecipe? = nil) -> String? {
        guard profile.family == MusicModelDescriptor.aceStepFamily,
              let alias = (recipe ?? self.recipe).ace?.vae else { return nil }
        return installedPaths[alias]
    }

    /// `aceStepVAEPath(for:)` for a run: a chosen VAE that is not installed
    /// is an error, never a silent fallback to the official decoder.
    func requiredAceStepVAEPath(for profile: AudioProfile, recipe: AudioRecipe) throws -> String? {
        guard profile.family == MusicModelDescriptor.aceStepFamily, recipe.ace?.vae != nil else { return nil }
        guard let path = aceStepVAEPath(for: profile, recipe: recipe) else {
            throw AudioWorkspaceError.message(AppStrings.localized("Download ScragVAE, or choose the Official decoder."))
        }
        return path
    }

    /// Why the run cannot start with this decoder, or nil.
    var musicDecoderValidationMessage: String? {
        guard musicDescriptor.isAceStep, let alias = recipe.ace?.vae, installedPaths[alias] == nil else { return nil }
        return AppStrings.localized("Download ScragVAE, or choose the Official decoder.")
    }
}
