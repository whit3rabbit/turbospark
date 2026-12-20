import Foundation
import Metal
import TurboSpark

/// Memory and context size advisor for the Music generation section.
/// Evaluates unified host and GPU working set limits to prevent out-of-memory
/// conditions while maximizing context frames when hardware supports it.
enum MusicMemoryAdvisor {
    /// Reference constants for MiniMax Music 3 and general music text-to-audio models.
    static let defaultContextSize = 10_240
    static let defaultMaxFrames = 9_000
    static let defaultFrameRate = 25.0
    static let defaultMaxDuration = 360.0

    /// Base memory working reserve required by the flow decoder and vocoder.
    static let baseWorkingReserveBytes: UInt64 = 2 * 1024 * 1024 * 1024 // 2 GiB
    /// Estimated memory growth per second of generated audio.
    static let memoryPerSecondBytes: UInt64 = 64 * 1024 * 1024 // 64 MiB/s
    /// Typical MiniMax Music 3 resident weight footprint (~9.2 GiB).
    static let defaultModelWeightBytes: UInt64 = 9_865_000_000

    /// ACE-Step's open estimate, `ace_step15::open_bytes` over the pinned
    /// files: DiT + 2 x text encoder + 3 x VAE + 512 MiB.
    static let aceStepOpenBytes: UInt64 = 8_720_163_512
    /// What an XL DiT adds to that: its f32 shards load as bf16
    /// (9_974_670_252 bytes) in place of the 2B DiT (4_787_825_604).
    /// Measured on M4 Max: XL open footprint 12.51 GiB against the
    /// runtime's 12.95 GiB estimate.
    static let xlDiTExtraBytes: UInt64 = 5_186_844_648

    /// The open estimate with `dit` (a recipe's DiT add-on; nil is turbo).
    static func aceStepSessionBytes(dit: String?) -> UInt64 {
        let xl = dit.map { AudioWorkspaceController.xlDiTAliases.contains($0) } ?? false
        return aceStepOpenBytes + (xl ? xlDiTExtraBytes : 0)
    }
    /// Room for the app's own footprint, which Rust admission counts too.
    static let aceStepAppReserveBytes: UInt64 = 512 * 1024 * 1024
    static let aceStepMinimumDuration = 10.0
    static let aceStepMaximumDuration = 600.0

    /// What Rust admission allows the whole process: (physical - 2 GiB) x 3/4.
    private static func admissionBudget(_ physicalMemoryBytes: UInt64) -> UInt64 {
        let kept: UInt64 = 2 * 1024 * 1024 * 1024
        return physicalMemoryBytes > kept ? (physicalMemoryBytes - kept) / 4 * 3 : 0
    }

    /// The longest ACE-Step take this Mac admits, or 0 when even the shortest
    /// one does not fit. Mirrors `admit_memory` in the Rust runtime, which
    /// stays the authority.
    static func aceStepMaximumSeconds(physicalMemoryBytes: UInt64, dit: String? = nil) -> Double {
        let budget = admissionBudget(physicalMemoryBytes)
        let fixed = aceStepSessionBytes(dit: dit) + baseWorkingReserveBytes + aceStepAppReserveBytes
        guard budget > fixed else { return 0 }
        let seconds = Double((budget - fixed) / memoryPerSecondBytes)
        return seconds < aceStepMinimumDuration ? 0 : min(aceStepMaximumDuration, seconds)
    }

    private static func aceStepProfile(physicalMemoryBytes physical: UInt64) -> Profile {
        let seconds = aceStepMaximumSeconds(physicalMemoryBytes: physical)
        let frames = Int(seconds * defaultFrameRate)
        let physicalGib = Double(physical) / (1024 * 1024 * 1024)
        let summary = seconds > 0
            ? String(format: AppStrings.localized("%.0f GB Unified Memory - ACE-Step takes up to %.0f seconds"), physicalGib, seconds)
            : String(format: AppStrings.localized("%.0f GB Unified Memory - not enough to run ACE-Step"), physicalGib)
        return Profile(
            physicalMemoryBytes: physical,
            budgetBytes: admissionBudget(physical),
            modelResidentBytes: aceStepOpenBytes,
            maxModelContextTokens: 0,
            maxModelFrames: Int(aceStepMaximumDuration * defaultFrameRate),
            frameRate: defaultFrameRate,
            maxSupportedFrames: frames,
            maxSupportedSeconds: seconds,
            canSupportMaxContext: seconds >= aceStepMaximumDuration,
            tierSummary: summary
        )
    }

    private static func validateAceStep(recipe: AudioRecipe, physicalMemoryBytes: UInt64) -> String? {
        let duration = recipe.durationSeconds
        let limit = aceStepMaximumSeconds(physicalMemoryBytes: physicalMemoryBytes, dit: recipe.ace?.dit)
        guard limit > 0 else {
            return AppStrings.localized("This Mac does not have enough memory to run ACE-Step.")
        }
        guard duration.isFinite, duration >= aceStepMinimumDuration else {
            return AppStrings.localized("ACE-Step takes are at least 10 seconds.")
        }
        if duration > limit {
            return String(
                format: AppStrings.localized("ACE-Step takes on this Mac are at most %.0f seconds."), limit)
        }
        if let bpm = recipe.ace?.bpm, !AudioAceStepSettings.bpmRange.contains(bpm) {
            return AppStrings.localized("BPM must be between 30 and 300.")
        }
        return nil
    }

    // MARK: - ACE Music V1 Flash

    /// `ace_flash_song::open_bytes` over the pinned files: the transformer
    /// and the decoder.
    static let flashOpenBytes: UInt64 = 5_875_962_576 + 724_341_928
    /// What an open session holds, measured at 3.8 GiB on an M4 Max. The
    /// runtime reads this off the process when a song starts.
    static let flashHeldBytes: UInt64 = 4 << 30
    /// `ace_flash_song::run_bytes`: a base, and what each second adds.
    static let flashRunBaseBytes: UInt64 = 3 << 30
    static let flashPerSecondBytes: UInt64 = 2 << 20
    static let flashMinimumDuration = 10.0
    static let flashMaximumDuration = 600.0
    /// The model reads 4,096 characters, of which the headings it puts around
    /// the description and the lyrics take 22 (`ace_flash::plan`).
    static let flashMaximumCharacters = 4_096 - 22

    /// The longest Flash take this Mac admits, or 0 when even the shortest
    /// one does not fit. The runtime checks twice, before the models load and
    /// before a song starts, and loading takes less than its estimate.
    static func flashMaximumSeconds(physicalMemoryBytes: UInt64) -> Double {
        let budget = admissionBudget(physicalMemoryBytes)
        let fixed = flashHeldBytes + flashRunBaseBytes + aceStepAppReserveBytes
        guard budget > fixed, budget >= flashOpenBytes + aceStepAppReserveBytes else { return 0 }
        let seconds = Double((budget - fixed) / flashPerSecondBytes)
        return seconds < flashMinimumDuration ? 0 : min(flashMaximumDuration, seconds)
    }

    private static func flashProfile(physicalMemoryBytes physical: UInt64) -> Profile {
        let seconds = flashMaximumSeconds(physicalMemoryBytes: physical)
        let physicalGib = Double(physical) / (1024 * 1024 * 1024)
        let summary = seconds > 0
            ? String(
                format: AppStrings.localized("%.0f GB Unified Memory - ACE Music V1 Flash takes up to %.0f seconds"),
                physicalGib, seconds)
            : String(
                format: AppStrings.localized("%.0f GB Unified Memory - not enough to run ACE Music V1 Flash"),
                physicalGib)
        return Profile(
            physicalMemoryBytes: physical,
            budgetBytes: admissionBudget(physical),
            modelResidentBytes: flashOpenBytes,
            maxModelContextTokens: 0,
            maxModelFrames: Int(flashMaximumDuration * defaultFrameRate),
            frameRate: defaultFrameRate,
            maxSupportedFrames: Int(seconds * defaultFrameRate),
            maxSupportedSeconds: seconds,
            canSupportMaxContext: seconds >= flashMaximumDuration,
            tierSummary: summary
        )
    }

    private static func validateFlash(recipe: AudioRecipe, physicalMemoryBytes: UInt64) -> String? {
        let duration = recipe.durationSeconds
        let limit = flashMaximumSeconds(physicalMemoryBytes: physicalMemoryBytes)
        guard limit > 0 else {
            return AppStrings.localized("This Mac does not have enough memory to run ACE Music V1 Flash.")
        }
        guard duration.isFinite, duration >= flashMinimumDuration else {
            return AppStrings.localized("ACE Music V1 Flash takes are at least 10 seconds.")
        }
        if duration > limit {
            return String(
                format: AppStrings.localized("ACE Music V1 Flash takes on this Mac are at most %.0f seconds."), limit)
        }
        if let bpm = recipe.ace?.bpm, !AudioAceStepSettings.bpmRange.contains(bpm) {
            return AppStrings.localized("BPM must be between 30 and 300.")
        }
        // The runtime counts Unicode scalars, and refuses longer text rather
        // than cut lyrics.
        let text = recipe.caption.unicodeScalars.count
            + (recipe.instrumental == true ? 0 : recipe.lyrics.unicodeScalars.count)
        if text > flashMaximumCharacters {
            return String(
                format: AppStrings.localized(
                    "ACE Music V1 Flash reads up to %lld characters of description and lyrics together."),
                Int64(flashMaximumCharacters))
        }
        return nil
    }

    struct Profile: Sendable, Equatable {
        let physicalMemoryBytes: UInt64
        let budgetBytes: UInt64
        let modelResidentBytes: UInt64
        let maxModelContextTokens: Int
        let maxModelFrames: Int
        let frameRate: Double
        let maxSupportedFrames: Int
        let maxSupportedSeconds: Double
        let canSupportMaxContext: Bool
        let tierSummary: String
    }

    /// Evaluates system hardware memory against the active or given music model.
    /// `ace_step15::restyle_run_bytes`: the source encode sets a high base,
    /// and each source second adds little.
    static let restyleBaseBytes: UInt64 = 19 * 512 * 1024 * 1024 // 9.5 GiB
    static let restylePerSecondBytes: UInt64 = 8 * 1024 * 1024

    /// The longest source this Mac restyles, or 0 when none fits.
    static func restyleMaximumSeconds(physicalMemoryBytes: UInt64, dit: String? = nil) -> Double {
        let budget = admissionBudget(physicalMemoryBytes)
        let fixed = aceStepSessionBytes(dit: dit) + aceStepAppReserveBytes + restyleBaseBytes
        guard budget > fixed else { return 0 }
        let seconds = min(MusicModelDescriptor.restyleDurations.upperBound,
                          Double((budget - fixed) / restylePerSecondBytes))
        return seconds < MusicModelDescriptor.restyleDurations.lowerBound ? 0 : seconds
    }

    /// The longest song an extend makes on this Mac: the runtime sizes it as
    /// a restyle of the extended length, up to 600 s.
    static func extendMaximumSeconds(physicalMemoryBytes: UInt64, dit: String? = nil) -> Double {
        let budget = admissionBudget(physicalMemoryBytes)
        let fixed = aceStepSessionBytes(dit: dit) + aceStepAppReserveBytes + restyleBaseBytes
        guard budget > fixed else { return 0 }
        return min(AudioRepaintRegion.maximumEnd, Double((budget - fixed) / restylePerSecondBytes))
    }

    /// A restyle is sized by its source, not the recipe's duration; an
    /// extend (`extendedTo`, a repaint's end) by the song it grows into.
    static func validateRestyle(
        recipe: AudioRecipe, duration: Double, profile: AudioProfile?,
        extendedTo end: Double? = nil,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> String? {
        let limit = restyleMaximumSeconds(physicalMemoryBytes: physicalMemoryBytes, dit: recipe.ace?.dit)
        guard limit > 0 else {
            return AppStrings.localized("Restyle needs more memory than this Mac has.")
        }
        let shortest = MusicModelDescriptor.restyleDurations.lowerBound
        guard duration.isFinite, duration >= shortest else {
            return String(format: AppStrings.localized("The source song must be at least %.0f seconds long."), shortest)
        }
        if duration > limit {
            return String(format: AppStrings.localized("On this Mac the source song can be at most %.0f seconds long."), limit)
        }
        if let end, end > duration {
            let longest = extendMaximumSeconds(physicalMemoryBytes: physicalMemoryBytes, dit: recipe.ace?.dit)
            if end > longest {
                return String(format: AppStrings.localized("On this Mac an extended song can be at most %.0f seconds long."), longest)
            }
        }
        if let bpm = recipe.ace?.bpm, !AudioAceStepSettings.bpmRange.contains(bpm) {
            return AppStrings.localized("BPM must be between 30 and 300.")
        }
        return nil
    }

    static func evaluate(
        for audioProfile: AudioProfile?,
        physicalMemoryBytes physical: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> Profile {
        if audioProfile?.family == MusicModelDescriptor.aceStepFamily {
            return aceStepProfile(physicalMemoryBytes: physical)
        }
        if audioProfile?.family == MusicModelDescriptor.flashFamily {
            return flashProfile(physicalMemoryBytes: physical)
        }
        let metalDevice = MTLCreateSystemDefaultDevice()
        let workingSet = metalDevice?.recommendedMaxWorkingSetSize ?? (physical * 3 / 4)
        let budget = min(physical * 3 / 4, workingSet)

        let modelBytes: UInt64
        if let resident = audioProfile?.residentMemoryBytes, resident > 0 {
            modelBytes = resident
        } else {
            modelBytes = defaultModelWeightBytes
        }

        let maxTokens = audioProfile?.capabilities.maxContextTokens ?? defaultContextSize
        let maxModelFrames = audioProfile?.capabilities.maxAudioFrames ?? defaultMaxFrames
        let frameRate = Double(audioProfile?.capabilities.frameRateHz ?? Int(defaultFrameRate))
        let maxModelDuration = Double(audioProfile?.capabilities.maxInputSeconds ?? Int(defaultMaxDuration))

        // Full context needs: model weights + base overhead (2 GiB) + duration scaling
        let maxDurationNeed = baseWorkingReserveBytes.saturatingAdd(
            UInt64(maxModelDuration.rounded(.up)) * memoryPerSecondBytes
        )
        let totalMaxContextNeed = modelBytes.saturatingAdd(maxDurationNeed)

        let canSupportMax = budget >= totalMaxContextNeed

        let maxSupportedSeconds: Double
        let maxSupportedFrames: Int

        if canSupportMax {
            maxSupportedSeconds = maxModelDuration
            maxSupportedFrames = maxModelFrames
        } else {
            // Constrained memory: compute safe budget headroom
            let reserved = modelBytes.saturatingAdd(baseWorkingReserveBytes)
            if budget > reserved {
                let available = budget - reserved
                let rawSeconds = Double(available) / Double(memoryPerSecondBytes)
                let clamped = min(maxModelDuration, max(15.0, rawSeconds))
                maxSupportedSeconds = clamped
                maxSupportedFrames = min(maxModelFrames, max(375, Int(clamped * frameRate)))
            } else {
                // Minimum fallback for tightly constrained environments
                maxSupportedSeconds = 30.0
                maxSupportedFrames = min(maxModelFrames, Int(30.0 * frameRate))
            }
        }

        let gibBudget = Double(budget) / (1024 * 1024 * 1024)
        let physicalGib = Double(physical) / (1024 * 1024 * 1024)
        let tierSummary: String
        if canSupportMax {
            tierSummary = String(
                format: AppStrings.localized("%.0f GB Unified Memory - Full context supported (up to %d frames / %.0fs)"),
                physicalGib, maxModelFrames, maxModelDuration
            )
        } else {
            tierSummary = String(
                format: AppStrings.localized("%.0f GB Unified Memory (%.0f GB budget) - Constrained to %d frames (%.0fs)"),
                physicalGib, gibBudget, maxSupportedFrames, maxSupportedSeconds
            )
        }

        return Profile(
            physicalMemoryBytes: physical,
            budgetBytes: budget,
            modelResidentBytes: modelBytes,
            maxModelContextTokens: maxTokens,
            maxModelFrames: maxModelFrames,
            frameRate: frameRate,
            maxSupportedFrames: maxSupportedFrames,
            maxSupportedSeconds: maxSupportedSeconds,
            canSupportMaxContext: canSupportMax,
            tierSummary: tierSummary
        )
    }

    /// Approximate prompt token count for description and lyrics.
    static func estimatePromptTokens(caption: String, lyrics: String) -> Int {
        let chars = caption.count + lyrics.count
        guard chars > 0 else { return 0 }
        // Qwen tokenizer averages ~3.5 characters per token across natural English / formatting
        return max(1, Int((Double(chars) / 3.5).rounded(.up)))
    }

    /// Validates a music recipe against the hardware memory profile and context constraints.
    static func validate(
        recipe: AudioRecipe, profile: AudioProfile?,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> String? {
        if profile?.family == MusicModelDescriptor.aceStepFamily {
            return validateAceStep(recipe: recipe, physicalMemoryBytes: physicalMemoryBytes)
        }
        if profile?.family == MusicModelDescriptor.flashFamily {
            return validateFlash(recipe: recipe, physicalMemoryBytes: physicalMemoryBytes)
        }
        let mem = evaluate(for: profile, physicalMemoryBytes: physicalMemoryBytes)
        let duration = recipe.durationSeconds
        guard duration.isFinite, duration > 0 else {
            return AppStrings.localized("Duration must be greater than 0 seconds.")
        }

        let frames = Int(exactly: (duration * mem.frameRate).rounded()) ?? Int.max

        if frames > mem.maxSupportedFrames {
            return String(
                format: AppStrings.localized("Duration requires %d frames (%.0fs), exceeding the safe system memory limit of %d frames (%.0fs)."),
                frames, duration, mem.maxSupportedFrames, mem.maxSupportedSeconds
            )
        }

        if frames > mem.maxModelFrames {
            return String(
                format: AppStrings.localized("Duration requires %d frames, exceeding the model frame cap of %d frames."),
                frames, mem.maxModelFrames
            )
        }

        let promptTokens = estimatePromptTokens(caption: recipe.caption, lyrics: recipe.lyrics)
        let totalTokens = promptTokens + frames
        let contextLimit = recipe.music?.contextSize ?? mem.maxModelContextTokens
        if totalTokens > contextLimit {
            return String(
                format: AppStrings.localized("Prompt (%d tokens) and music (%d frames) total %d, exceeding context size %d."),
                promptTokens, frames, totalTokens, contextLimit
            )
        }

        return nil
    }
}

private extension UInt64 {
    func saturatingAdd(_ other: UInt64) -> UInt64 {
        let (res, overflow) = addingReportingOverflow(other)
        return overflow ? UInt64.max : res
    }
}
