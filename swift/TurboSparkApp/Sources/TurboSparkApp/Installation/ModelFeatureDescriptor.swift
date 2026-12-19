import Foundation
import SwiftUI
import TurboSpark

/// Deep architectural and runtime feature descriptor for installed models and catalog entries.
public struct ModelFeatureDescriptor: Sendable, Equatable {
    public enum RoutingType: String, Sendable, Equatable {
        case moe = "MoE"
        case dense = "Dense"

        public var label: String { rawValue }
        public var iconSystemName: String {
            switch self {
            case .moe: return "circle.grid.cross.fill"
            case .dense: return "cube.fill"
            }
        }
    }

    public enum SpeculativeDrafterType: String, Sendable, Equatable {
        case none = "None"
        case dynamicSloth = "Dynamic Sloth"
        case mtp = "MTP Head"

        public var label: String { rawValue }
        public var iconSystemName: String {
            switch self {
            case .none: return "bolt"
            case .dynamicSloth: return "bolt.badge.clock.fill"
            case .mtp: return "bolt.fill"
            }
        }
    }

    public enum WeightContainerFormat: String, Sendable, Equatable {
        case mlx = "MLX (.gturbo)"
        case gguf = "GGUF"

        public var shortLabel: String {
            switch self {
            case .mlx: return "MLX"
            case .gguf: return "GGUF"
            }
        }

        public var iconSystemName: String {
            switch self {
            case .mlx: return "shippingbox.fill"
            case .gguf: return "doc.zipper"
            }
        }
    }

    public enum StorageSource: String, Sendable, Equatable {
        case turboSpark = "TurboSpark Store"
        case lmStudio = "LM Studio"
        case custom = "Custom Folder"

        public var shortLabel: String {
            switch self {
            case .turboSpark: return "TurboSpark"
            case .lmStudio: return "LM Studio"
            case .custom: return "Custom"
            }
        }

        public var iconSystemName: String {
            switch self {
            case .turboSpark: return "sparkles"
            case .lmStudio: return "desktopcomputer"
            case .custom: return "folder.fill"
            }
        }
    }

    public let alias: String
    public let name: String
    public let family: String
    public let routingType: RoutingType
    public let routingDetails: String
    public let speculativeDrafter: SpeculativeDrafterType
    public let format: WeightContainerFormat
    public let quantFormat: String
    public let storageSource: StorageSource
    /// Whether this family's decode flow dispatches the steering edit.
    ///
    /// **DERIVED FROM THE INSTALL'S OWN `family`, against the exact set
    /// `crates/runtime/src/steering.rs`'s `family_dispatches_steering`
    /// answers true for.** It used to match alias SUBSTRINGS ("gemma",
    /// "qwen38", "mixtral", ...), which is the U2 mistake this file's own
    /// comments already record for routing: a side-loaded model whose alias
    /// happens to contain "gemma" is not thereby a steerable family, and the
    /// chain MISSED `gptOss` and `museGlimmer`, both of which steer and are
    /// measured doing so on real installs in `docs/OBLITERATION.md`.
    ///
    /// A pre-open ESTIMATE from an exact table. When a session for this model
    /// is open, `resolve` takes `info.steering.supported` instead, which is
    /// the engine answering rather than this app agreeing with it.
    public let isSteeringReady: Bool
    /// Whether `--kv-bits` would be ACCEPTED at open on this install, read
    /// from `manifest.json` alone with no session open.
    ///
    /// **A CLIENT-SIDE MIRROR OF THE ENGINE'S OWN REFUSAL RULE, NOT AN
    /// ESTIMATE.** `--kv-bits` REFUSES the whole `ts_session_open` call by
    /// name when a checkpoint's `head_dim` is not a power of two in
    /// 32...512, or when every eligible layer is excluded by the
    /// last-full-attention-layer rule (`docs/TRUBOQUANT.md`,
    /// `model_io::rht_supported` and `model_io::layer_is_quantized`) --
    /// there is no soft "opens anyway, reports unsupported" path the way
    /// steering has one. `AppKvBitsOption.auto` reads THIS before ever
    /// building an `OpenOptions.kvBits`, so the app never sends a request
    /// the engine would refuse for a default nobody asked for; an
    /// explicit width bypasses this and is sent (and refused, if wrong)
    /// unconditionally, the same as any other named request in this app.
    public let supportsKvQuant: Bool
    /// Whether this model and host hardware support the ANE+Steel prefill split.
    public let supportsAnePrefill: Bool
    public let hasLinearAttention: Bool
    public let supportsChunkedPrefill: Bool
    public let supportsReasoning: Bool
    /// Whether this checkpoint's own markup frames tool calls the engine
    /// parses, or `nil` when that is not yet known.
    ///
    /// **`nil` UNTIL A SESSION IS OPEN, AND RENDERED AS "unknown".** This was
    /// a hardcoded `true`, i.e. a badge that cannot fail (`swift/CLAUDE.md`
    /// Gotcha 22), and it drove a "Tool Guardrails" chip on the detail pane.
    /// The fact is a property of the DIALECT, which is resolved from the
    /// tokenizer at load and appears in neither `installed.json` nor the
    /// manifest's `arch` block -- so there is genuinely no pre-open answer,
    /// and inventing one is Gotcha 23's "a zero from an absent measurement is
    /// not a measurement of zero".
    public let supportsToolCalls: Bool?
    public let supportsVision: Bool
    /// Rough estimate of the resident working set, in bytes. `nil` when
    /// there is no real measurement or on-disk size to derive it from --
    /// never a placeholder byte count presented as if it were one (U3;
    /// `swift/CLAUDE.md` Gotcha 23 fixed the same shape once already, on
    /// the sibling numeric fields on this same pane).
    // `estimatedWorkingSetRAM` was HERE and is deliberately gone. It
    // hardcoded 2.2 GB for `gemma4`, 1.7 GB for `qwen36`, nil for every other
    // MoE family, and a dense model's on-disk size as a proxy for its
    // resident weights -- which is wrong in the one direction that matters,
    // since a dense install's mapped weights are not charged to the process
    // footprint at all (root Gotcha 40: Qwen3.8-27B reads 661 MiB against
    // 15.1 GB of weights).
    //
    // Two numbers measured in `crates/bench` and asserted here is exactly the
    // rot root Gotcha 58 is about, and nothing went red when they went stale.
    // The engine answers this now: `AppModel.fit(for:)` reads
    // `ts_recommend_json`, which applies a frozen catalog row when one was
    // taken at this context AND this slot count, and estimates from the
    // checkpoint's own shape otherwise.
    public let isSlotCacheStreaming: Bool
    public let contextLimit: Int?
    public let layerCount: Int?
    public let hiddenSize: Int?
    public let vocabSize: Int?
    public let expertCount: Int?
    public let topKExperts: Int?

    /// Family strings this port has an actual measured/documented MoE
    /// architecture for (`AGENTS.md` Gotcha 36, `CLAUDE.local.md`'s oracle
    /// ceilings). Matched against the INSTALL's own `family` field, which
    /// comes from the scanner/installer rather than a user-editable alias,
    /// unlike the free-text `alias`/`name` substrings this used to key off
    /// of (U2): a side-loaded model whose alias happens to contain "gemma"
    /// or "deepseek" is not thereby a Gemma-4-shaped MoE, and `qwen38` is
    /// this repo's dense MTP/DFlash2 family, not MoE at all -- the old
    /// alias-substring chain wrongly flagged it as MoE.
    /// True when `family` is exactly one of the families with a documented MoE
    /// architecture. Shared with the recommendation row so the two surfaces
    /// cannot disagree about whether a model is MoE.
    static func isKnownMoEFamily(_ family: String?) -> Bool {
        guard let family else { return false }
        return knownMoEFamilies.contains(family.lowercased())
    }

    /// True when `repo` looks like a real Hugging Face `owner/name`. Scanner
    /// tags such as `custom/foo` and `lm studio/foo` share the shape but name
    /// no Hugging Face repository, so they must not become links.
    static func isHuggingFaceRepo(_ repo: String) -> Bool {
        let lower = repo.lowercased()
        guard !lower.hasPrefix("custom/"), !lower.hasPrefix("lm studio/") else { return false }
        let parts = repo.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2 else { return false }
        return parts.allSatisfy { part in
            !part.isEmpty && part.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || "._-".contains($0)) }
        }
    }

    /// Whether an install is a mixture-of-experts model: the manifest's own expert
    /// count when it has one, else the families with a documented MoE architecture.
    /// The one rule `resolve` and the load gate share, so the badge on a model and
    /// the speed warning before loading it cannot disagree about what it is.
    ///
    /// Reads `manifest.json` from the install (memoized by mtime and size). For a
    /// model whose manifest cannot be read, only the family can say.
    static func isMoE(installedModel model: InstalledModel) -> Bool {
        let facts = model.path.isEmpty ? ManifestFacts() : ManifestFactsCache.facts(forInstallPath: model.path)
        return isMoE(manifestExperts: facts.experts, family: model.family)
    }

    static func isMoE(manifestExperts: Int?, family: String) -> Bool {
        (manifestExperts ?? 0) > 1 || knownMoEFamilies.contains(family.lowercased())
    }

    private static let knownMoEFamilies: Set<String> = [
        "gemma4", "qwen36", "qwen4exp", "qwen3moe", "qwen35moe", "gptoss", "mixtral",
        // deepseek2: 64 experts top-6 plus a fused shared expert.
        "deepseek2",
        // flint: 256 routed experts top-6 plus one shared expert.
        "flint",
        // minimax_m2: routed MoE architecture.
        "minimax_m2",
        // inkling2_loop: 128 experts top-8 (Inkling 2 Mini).
        "inkling2_loop",
        // mistral_large5: 512 experts top-10 plus one shared expert (NemoChonk).
        "mistral_large5",
    ]

    /// True when `lowercasedPath` is a root or lies below one, matched on a path
    /// component boundary so `/x/models-old` is not under `/x/models`. The
    /// app's process-local store root is included because a moved store has no
    /// ".turbospark" component and no TURBOSPARK_HOME.
    static func isUnderStoreRoot(lowercasedPath: String, roots: [String]) -> Bool {
        for root in roots {
            var r = root.lowercased()
            while r.count > 1 && r.hasSuffix("/") { r.removeLast() }
            guard !r.isEmpty else { continue }
            if lowercasedPath == r || lowercasedPath.hasPrefix(r == "/" ? "/" : r + "/") { return true }
        }
        return false
    }

    /// Whether `kvBits` would be accepted for an install with these facts.
    ///
    /// **ANSWERED BY THE ENGINE, NOT RESTATED HERE.** This was a Swift copy of
    /// `model_io::rht_supported` + `layer_is_quantized`; it now asks
    /// `TurboSparkCapabilities.kvQuantSupported`, which calls the rule
    /// `ts_session_open` itself applies, so the two cannot disagree.
    /// `false` on any input this cannot read -- refusing to default ON is the
    /// safe direction when the answer is unknown, matching every other
    /// `nil`-means-unknown field on this descriptor (U3).
    static func kvQuantEligible(
        family: String? = nil, fullHeadDim: Int?, fullAttentionLayerMask: [Int]?, numLayers: Int?
    ) -> Bool {
        if let family, !family.isEmpty,
           !TurboSparkCapabilities.family(family).kvQuantSupported
        {
            return false
        }
        guard let fullHeadDim, let numLayers, numLayers > 0, let mask = fullAttentionLayerMask
        else { return false }
        return TurboSparkCapabilities.kvQuantSupported(
            fullHeadDim: fullHeadDim, layerMask: mask, numLayers: numLayers)
    }

    /// The same check for a caller with only a path in hand (no
    /// `InstalledModel`/`CatalogEntry` to build a full descriptor from),
    /// e.g. `AppModel.setModelURL`'s manually-typed path. Reads
    /// `manifest.json` directly; `false` when it cannot.
    public static func supportsKvQuant(atInstallPath path: String) -> Bool {
        guard !path.isEmpty else { return false }
        let manifestURL = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
            .appendingPathComponent("manifest.json")
        guard let data = try? Data(contentsOf: manifestURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let arch = json["arch"] as? [String: Any]
        else { return false }
        return Self.kvQuantEligible(
            family: arch["family"] as? String,
            fullHeadDim: arch["fullHeadDim"] as? Int,
            fullAttentionLayerMask: arch["fullAttentionLayerMask"] as? [Int],
            numLayers: arch["numLayers"] as? Int)
    }

    /// The install can use the prefill bank when the runner streams its experts.
    static func supportsMoEPrefillBank(atInstallPath path: String) -> Bool {
        !path.isEmpty && ManifestFactsCache.facts(forInstallPath: path).supportsMoEPrefillBank
    }

    // MARK: - Resolution

    /// - Parameter sessionInfo: the OPEN session's own report, when this
    ///   model is the one loaded. Authoritative for the two capability fields
    ///   that the engine can answer and this app can only estimate.
    public static func resolve(
        installedModel: InstalledModel?,
        catalogEntry: CatalogEntry? = nil,
        sessionInfo: SessionInfo? = nil
    ) -> ModelFeatureDescriptor {
        let alias = installedModel?.alias ?? catalogEntry?.alias ?? ""
        let family = installedModel?.family ?? catalogEntry?.family ?? ""
        let path = installedModel?.path ?? ""
        let repo = installedModel?.repo ?? ""

        // U1: join to the curated catalog by alias when the caller did not
        // already resolve one. An installed row's alias identifies a real
        // catalog row far more often than any caller actually threads a
        // `CatalogEntry` through -- the escape hatch existed but nothing
        // used it, so every catalog-backed GGUF install (Q4_K_M, Q6_K,
        // MXFP4, ...) fell through to the text-guessing below and rendered
        // as generic MLX/INT4.
        let resolvedCatalogEntry: CatalogEntry? = catalogEntry ?? installedModel.flatMap { model in
            (try? TurboSparkCatalog.available())?.first(where: { $0.alias == model.alias })
        }
        let name = resolvedCatalogEntry?.name ?? catalogEntry?.name ?? alias

        let lAlias = alias.lowercased()
        let lFamily = family.lowercased()
        let lName = name.lowercased()
        let lPath = path.lowercased()
        let lRepo = repo.lowercased()
        let combined = "\(lAlias) \(lFamily) \(lName) \(lPath) \(lRepo)"

        // 1. Storage Source (U4): the hardcoded ".turbospark" substring
        // check ignored `TURBOSPARK_HOME`, so any install under a
        // configured custom store root -- which contains no ".turbospark"
        // path component at all -- mistagged every one of its rows as
        // "Custom Folder", and the "TurboSpark" source filter returned
        // zero results for exactly the installs it should have matched.
        let turboSparkHomeOverride = ProcessInfo.processInfo.environment["TURBOSPARK_HOME"]
        var storeRoots = [ModelStorageManager.defaultTurboSparkStoreRoot]
        if let override = turboSparkHomeOverride, !override.isEmpty {
            storeRoots.append(ModelStorageManager.expandPath(override))
        }
        let isUnderTurboSparkStore = Self.isUnderStoreRoot(lowercasedPath: lPath, roots: storeRoots)
            || lPath.contains(".turbospark")
        let source: StorageSource
        if lRepo.hasPrefix("lm studio/") || lPath.contains(".lmstudio") {
            source = .lmStudio
        } else if lRepo.hasPrefix("custom/") || (!lPath.isEmpty && !isUnderTurboSparkStore && !lPath.contains(".lmstudio")) {
            source = .custom
        } else {
            source = .turboSpark
        }

        // 2. Manifest inspection if path exists -- the one source of
        // REAL, per-install measurements available without a live session.
        let facts = path.isEmpty ? ManifestFacts() : ManifestFactsCache.facts(forInstallPath: path)
        let manifestContext = facts.context
        let manifestLayers = facts.layers
        let manifestHidden = facts.hidden
        let manifestVocab = facts.vocab
        let manifestExperts = facts.experts
        let manifestTopK = facts.topK
        let supportsKvQuant = facts.supportsKvQuant

        // 3. Format & quantization (U1): a resolved catalog entry's own
        // `name` states this explicitly (every GGUF row's name leads with
        // "GGUF", e.g. "(GGUF Q4_K_M)"; every MLX row leads with "MLX",
        // e.g. "(MLX INT4, group 64)") via the SAME derivation the model
        // hub already uses (`ModelFamilyVisuals.formatLabel`,
        // `swift/CLAUDE.md` Gotcha 22). Restating it per-branch here,
        // independent of that fix, was the bug. Only a side-loaded file
        // with no catalog row at all falls back to guessing from text.
        let isGGUFPathHint = lPath.hasSuffix(".gguf") || lAlias.contains("gguf") || lName.contains("gguf") || lRepo.contains("gguf")
        let catalogFormatLabel = resolvedCatalogEntry.map { ModelFamilyVisuals.formatLabel(alias: $0.alias, name: $0.name) }

        let format: WeightContainerFormat
        let quant: String
        if let catalogFormatLabel {
            format = catalogFormatLabel.lowercased().contains("gguf") || isGGUFPathHint ? .gguf : .mlx
            quant = catalogFormatLabel
        } else {
            format = isGGUFPathHint ? .gguf : .mlx
            // No catalog row to read a stated format from (a side-loaded
            // LM Studio/Custom file): the best information actually
            // available is text association, same as before.
            if combined.contains("ternary") || combined.contains("1.58") {
                quant = "Ternary (1.58-bit)"
            } else if combined.contains("1-bit") || combined.contains("1bit") || combined.contains("bonsai") {
                quant = "1-Bit Affine"
            } else if combined.contains("iq3_xxs") || combined.contains("iq3") {
                quant = "IQ3_XXS (3-bit)"
            } else if combined.contains("iq4_nl") || combined.contains("iq4_xs") || combined.contains("iq4") {
                quant = "IQ4_NL (4-bit)"
            } else if combined.contains("q4_k_m") || combined.contains("q4_k") {
                quant = "Q4_K_M"
            } else if combined.contains("q5_k") {
                quant = "Q5_K"
            } else if combined.contains("q6_k") {
                quant = "Q6_K"
            } else if combined.contains("q8_0") || combined.contains("q8") {
                quant = "Q8_0"
            } else if combined.contains("mxfp4") {
                quant = "MXFP4"
            } else if combined.contains("int8") {
                quant = "INT8"
            } else if combined.contains("fp16") || combined.contains("f16") {
                quant = "FP16"
            } else if combined.contains("int4") {
                quant = "INT4 (Group 64)"
            } else if isGGUFPathHint {
                quant = "GGUF Quantized"
            } else {
                quant = "MLX (format unconfirmed)"
            }
        }

        // 4. Routing Type & Details (U2): the install's own manifest is
        // authoritative when present; the alias/name-substring fallback is
        // now scoped to a small set of family strings this port actually
        // has a documented MoE architecture for, matched EXACTLY against
        // the scanner-assigned `family` rather than the free-text alias a
        // side-loaded file can carry anything in.
        let isMoE = Self.isMoE(manifestExperts: manifestExperts, family: lFamily)

        let routingType: RoutingType
        let routingDetails: String
        if isMoE {
            routingType = .moe
            if let exp = manifestExperts, let topK = manifestTopK {
                routingDetails = "\(topK)/\(exp) Experts"
            } else {
                // No per-family expert/top-k counts guessed here: getting
                // even one wrong (this file's own prior "4/128" for Gemma
                // 4, which is actually top-8, is exactly that mistake)
                // restates a fact this port already measures elsewhere
                // instead of reading it.
                routingDetails = "Routed Slot Cache"
            }
        } else {
            routingType = .dense
            routingDetails = "Full Resident Weights"
        }

        // 5. Speculative Drafter: the engine's answer for an install, the
        // name only when there is no install to ask
        // (`InstallSpeculationCache.swift`).
        let drafter = Self.speculativeDrafter(
            combinedText: combined,
            alias: lAlias,
            engineAnswer: path.isEmpty ? nil : InstallSpeculationCache.answer(forInstallPath: path))

        // 6. Special capabilities
        //
        // The engine's answer wins whenever there is one. Before that, the
        // family table below is the estimate.
        let isSteeringReady =
            sessionInfo?.steering.supported ?? TurboSparkCapabilities.family(family).steeringSupported
        let supportsAnePrefill =
            sessionInfo?.anePrefill?.supported ?? (TurboSparkCapabilities.family(family).anePrefillSupported && TurboSparkCapabilities.chipSupportsAnePrefill)

        let hasLinearAttention = lAlias.contains("qwen36") || lFamily == "qwen36" || lFamily == "qwen4exp"
        let supportsChunkedPrefill = lAlias.contains("gemma") || lFamily.contains("gemma") || lFamily.contains("llama") || lAlias.contains("mistral") || lFamily == "qwen4exp" || lFamily == "flint" || lAlias.contains("flint")
        let supportsReasoning = combined.contains("think") || combined.contains("reason") || combined.contains("harmony") || lAlias.contains("gptoss") || lAlias.contains("museglimmer") || lAlias.contains("deepseek") || lAlias.contains("qwen")
        let supportsToolCalls: Bool? = sessionInfo?.toolCalling.native
        let supportsVision = combined.contains("vision") || combined.contains("vlm") || combined.contains("mrope")

        // 7. Whether this model STREAMS its experts, which is a property of
        // the routing and is all this descriptor claims about memory. The
        // byte figure is the engine's answer, not this file's; see the note
        // on the removed `estimatedWorkingSetRAM` above.
        let isSlotCache = (routingType == .moe)

        return ModelFeatureDescriptor(
            alias: alias,
            name: name,
            family: family,
            routingType: routingType,
            routingDetails: routingDetails,
            speculativeDrafter: drafter,
            format: format,
            quantFormat: quant,
            storageSource: source,
            isSteeringReady: isSteeringReady,
            supportsKvQuant: supportsKvQuant,
            supportsAnePrefill: supportsAnePrefill,
            hasLinearAttention: hasLinearAttention,
            supportsChunkedPrefill: supportsChunkedPrefill,
            supportsReasoning: supportsReasoning,
            supportsToolCalls: supportsToolCalls,
            supportsVision: supportsVision,
            isSlotCacheStreaming: isSlotCache,
            // No per-alias guessed default (U3): a trained context this
            // port did not read off the install's own manifest is unknown,
            // not "probably 4096".
            contextLimit: manifestContext,
            layerCount: manifestLayers,
            hiddenSize: manifestHidden,
            vocabSize: manifestVocab,
            expertCount: manifestExperts,
            topKExperts: manifestTopK
        )
    }
}

/// The per-install numbers `ModelFeatureDescriptor.resolve` reads from
/// `manifest.json`.
struct ManifestFacts: Equatable {
    var context: Int?
    var layers: Int?
    var hidden: Int?
    var vocab: Int?
    var experts: Int?
    var topK: Int?
    var supportsKvQuant = false
    var supportsMoEPrefillBank = false

    /// Pure parse of the manifest bytes; an unreadable manifest yields the
    /// all-nil value, matching the old inline behaviour.
    static func parse(_ data: Data) -> ManifestFacts {
        var facts = ManifestFacts()
        guard let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let arch = json["arch"] as? [String: Any] else { return facts }
        // A sliding window is not the trained context; leave it unknown.
        facts.context = arch["trainedContext"] as? Int
        facts.layers = arch["numLayers"] as? Int
        facts.hidden = arch["hiddenSize"] as? Int
        facts.vocab = arch["vocabSize"] as? Int
        facts.experts = arch["numExperts"] as? Int
        facts.topK = arch["topKExperts"] as? Int
        facts.supportsMoEPrefillBank = arch["family"] as? String == "qwen4exp" && (facts.experts ?? 0) > 1
        facts.supportsKvQuant = ModelFeatureDescriptor.kvQuantEligible(
            family: arch["family"] as? String,
            fullHeadDim: arch["fullHeadDim"] as? Int,
            fullAttentionLayerMask: arch["fullAttentionLayerMask"] as? [Int],
            numLayers: facts.layers)
        return facts
    }
}

/// Memoizes `ManifestFacts` per install path. `resolve` runs many times per
/// SwiftUI body on the main thread; without this each call re-read and
/// re-parsed manifest.json. An entry is trusted only while the file's mtime
/// and size are unchanged, so a re-install or edit is picked up on the next
/// call without any explicit invalidation.
enum ManifestFactsCache {
    private struct Entry {
        let stamp: Stamp
        let facts: ManifestFacts
    }
    private struct Stamp: Equatable {
        let modified: Date?
        let size: Int?
    }
    private static let lock = NSLock()
    nonisolated(unsafe) private static var entries: [String: Entry] = [:]
    private static let maxEntries = 256

    static func facts(forInstallPath path: String) -> ManifestFacts {
        let url = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
            .appendingPathComponent("manifest.json")
        let attrs = try? FileManager.default.attributesOfItem(atPath: url.path)
        let stamp = Stamp(
            modified: attrs?[.modificationDate] as? Date,
            size: (attrs?[.size] as? NSNumber)?.intValue)
        lock.lock()
        if let hit = entries[url.path], hit.stamp == stamp, attrs != nil {
            lock.unlock()
            return hit.facts
        }
        lock.unlock()
        let facts = (try? Data(contentsOf: url)).map(ManifestFacts.parse) ?? ManifestFacts()
        lock.lock()
        if entries.count >= maxEntries { entries.removeAll() }
        entries[url.path] = Entry(stamp: stamp, facts: facts)
        lock.unlock()
        return facts
    }

    /// Test seam.
    static func reset() {
        lock.lock(); entries.removeAll(); lock.unlock()
    }
    static var cachedCount: Int {
        lock.lock(); defer { lock.unlock() }; return entries.count
    }
}
