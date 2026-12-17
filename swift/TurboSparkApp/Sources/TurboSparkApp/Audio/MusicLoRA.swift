import AppKit
import Foundation
import TurboSpark

/// ACE-Step LoRA: a PEFT adapter folder the user picks (what upstream's
/// trainer writes, `adapter_config.json` and `adapter_model.safetensors`),
/// which the Rust session runs beside the DiT (`AudioSession(loraPath:)`).
/// It is the user's own file, never a catalog install, and the runtime
/// refuses any adapter that is not plain LoRA or was trained for the other
/// kind of DiT. Each request sets its strength.
extension AudioWorkspaceController {
    /// The files a LoRA folder must hold before the app will pick it.
    nonisolated static let loraFiles = ["adapter_config.json", "adapter_model.safetensors"]

    /// Whether `folder` holds both LoRA files.
    nonisolated static func isLoRAFolder(_ folder: String) -> Bool {
        let manager = FileManager.default
        return loraFiles.allSatisfy { name in
            var isDirectory: ObjCBool = false
            return manager.fileExists(atPath: (folder as NSString).appendingPathComponent(name), isDirectory: &isDirectory)
                && !isDirectory.boolValue
        }
    }

    /// The LoRA folder of `recipe` (the editor's when nil) for an ACE-Step
    /// session, or nil: none chosen, another model, or a folder that is
    /// gone. The session key includes it, so a new LoRA reopens the model.
    func aceStepLoRAPath(for profile: AudioProfile, recipe: AudioRecipe? = nil) -> String? {
        guard profile.family == MusicModelDescriptor.aceStepFamily,
              let folder = (recipe ?? self.recipe).ace?.lora, Self.isLoRAFolder(folder) else { return nil }
        return folder
    }

    /// `aceStepLoRAPath(for:)` for a run: a chosen LoRA that is gone is an
    /// error, never a silent run without it.
    func requiredAceStepLoRAPath(for profile: AudioProfile, recipe: AudioRecipe) throws -> String? {
        guard profile.family == MusicModelDescriptor.aceStepFamily, recipe.ace?.lora != nil else { return nil }
        guard let path = aceStepLoRAPath(for: profile, recipe: recipe) else {
            throw AudioWorkspaceError.message(AppStrings.localized("The LoRA folder is missing. Choose it again, or remove the LoRA."))
        }
        return path
    }

    /// Why a run with the chosen LoRA cannot start, or nil.
    var musicLoRAValidationMessage: String? {
        guard musicDescriptor.isAceStep, let folder = recipe.ace?.lora else { return nil }
        if !Self.isLoRAFolder(folder) {
            return AppStrings.localized("The LoRA folder is missing. Choose it again, or remove the LoRA.")
        }
        return recipe.aceSettings.loraProblem
    }

    /// Picks a LoRA folder. A folder without both files is not taken.
    func chooseAceStepLoRA() {
        let panel = NSOpenPanel()
        // NSOpenPanel takes plain Strings, so these go through AppStrings to
        // follow the in-app language picker rather than the process locale.
        panel.title = AppStrings.localized("Choose LoRA Folder")
        panel.message = AppStrings.localized("Choose the folder holding adapter_config.json and adapter_model.safetensors.")
        panel.prompt = AppStrings.localized("Choose LoRA")
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.canCreateDirectories = false
        panel.resolvesAliases = true
        guard panel.runModal() == .OK, let url = panel.url else { return }
        guard Self.isLoRAFolder(url.path) else {
            error = AppStrings.localized("That folder has no adapter_config.json and adapter_model.safetensors.")
            return
        }
        recipe.aceSettings.lora = url.path
    }
}

/// The LoRA's limits: upstream's LoRA scale runs 0 through 1.
extension AudioAceStepSettings {
    static let loraStrengthRange: ClosedRange<Double> = 0...1
    static let defaultLoRAStrength = 1.0

    var effectiveLoRAStrength: Double { loraStrength ?? Self.defaultLoRAStrength }

    /// Removes the LoRA and its strength together.
    mutating func removeLoRA() {
        lora = nil
        loraStrength = nil
    }

    /// A strength outside what the runtime takes, or nil.
    var loraProblem: String? {
        guard lora != nil, let loraStrength else { return nil }
        guard loraStrength.isFinite, Self.loraStrengthRange.contains(loraStrength) else {
            return AppStrings.localized("LoRA strength must be between 0 and 1.")
        }
        return nil
    }
}
