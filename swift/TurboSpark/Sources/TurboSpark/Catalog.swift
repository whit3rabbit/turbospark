import CTurboSpark
import CryptoKit
import Foundation

// THE TWO TYPES BELOW DECODE snake_case WHERE EVERYTHING ELSE IN THIS
// PACKAGE DECODES camelCase, and that asymmetry is deliberate rather than an
// oversight.
//
// The rest of this binding's JSON is a WIRE shape invented for it, so the
// Rust side spells it camelCase and no CodingKeys are needed anywhere. These
// two are not: they are the engine's own on-disk formats -- `models.json`
// (checked into the repository) and `~/.turbospark/installed.json` (written
// by text-model installs) -- passed through unchanged so a GUI's
// rows and the CLI's rows are provably the same data. Renaming them to suit
// Swift would either fork the format or rewrite files this binding does not
// own.
//
// The drift this guards against is real and was caught here: the first draft
// assumed camelCase, and `SurfaceTests` failed on `downloadBytes`. That is
// the Swift test target doing the one job no Rust test can.

/// Where a catalog row's weights come from.
public struct CatalogSource: Decodable, Sendable, Equatable {
    /// `mlx` or `gguf`.
    public let kind: String
    /// `owner/name` on Hugging Face.
    public let repo: String
    /// A commit sha, never a floating ref.
    public let revision: String
    /// The `.gguf` filename. Nil for an `mlx` row.
    public let file: String?
}

/// A separate repository supplying a multi-token-prediction head.
public struct CatalogMtpSource: Decodable, Sendable, Equatable {
    public let repo: String
    public let revision: String
}

/// What one catalog artifact measured on one chip. These are observations
/// from a dated session, not guarantees; show `measuredOn` beside any figure.
public struct CatalogMeasurement: Decodable, Sendable, Equatable {
    public let chip: String
    /// Every footprint is a footprint at ONE context window.
    public let context: UInt32
    public let expertCacheSlots: UInt32
    public let peakFootprintMib: UInt64
    public let decodeTokSMin: Double
    public let decodeTokSMax: Double
    public let measuredOn: String
    public let source: String

    enum CodingKeys: String, CodingKey {
        case chip, context, source
        case expertCacheSlots = "expert_cache_slots"
        case peakFootprintMib = "peak_footprint_mib"
        case decodeTokSMin = "decode_tok_s_min"
        case decodeTokSMax = "decode_tok_s_max"
        case measuredOn = "measured_on"
    }
}

/// A row of the curated model table.
public struct CatalogEntry: Decodable, Sendable, Identifiable, Equatable {
    public var id: String { alias }

    public let alias: String
    public let name: String
    public let family: String
    /// `model` for an installable trunk, `vision-tower` for a sidecar with no
    /// text half. A tower cannot be opened as a session on its own, so a
    /// picker should not offer it as a chat model. Rows from an older engine
    /// that omit the key are trunk models.
    public let kind: String
    /// Whether a combined install of this row includes the vision tower.
    public let includeVision: Bool
    /// Where the weights come from.
    public let source: CatalogSource?
    /// Bytes read off the network during an install.
    public let downloadBytes: UInt64
    /// Approximate bytes on disk afterwards.
    public let installBytes: UInt64
    public let status: String
    /// Test names that assert something about this exact artifact.
    public let gates: [String]
    /// One entry per chip this artifact was taken through an oracle on.
    /// Empty means nobody has measured it, not that it is slow.
    public let measured: [CatalogMeasurement]
    /// Separate repository the MTP head is pulled from, when the weights'
    /// own conversion carries none.
    public let mtp: CatalogMtpSource?
    public let notes: String?
    /// Position in the Featured list, lowest first; `nil` is not featured.
    /// Optional on the wire, so an engine older than the field decodes.
    public let featuredRank: Int?
    /// Upstream date, `YYYY-MM-DD`, or `nil` when unconfirmed. For rows with
    /// an `upstream`, the Hub `createdAt` of that repository, which can
    /// precede public availability: show it at month precision.
    public let released: String?
    /// The original publisher's repository, `owner/name`. Rows that share it
    /// are quantizations of one model. `nil` when unconfirmed.
    public let upstream: String?
    /// Whether this row is already installed, so a list needs one call
    /// rather than two and a join. Added by the binding, not by the
    /// catalog file.
    public let installed: Bool

    /// Whether the catalog features this row.
    public var isFeatured: Bool { featuredRank != nil }

    /// True for a vision-tower sidecar row.
    public var isVisionTower: Bool { kind == "vision-tower" }

    enum CodingKeys: String, CodingKey {
        case alias, name, family, kind, source, status, gates, measured, mtp, notes, installed
        case released, upstream
        case featuredRank = "featured_rank"
        case includeVision = "include_vision"
        case downloadBytes = "download_bytes"
        case installBytes = "install_bytes"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        alias = try c.decode(String.self, forKey: .alias)
        name = try c.decode(String.self, forKey: .name)
        family = try c.decode(String.self, forKey: .family)
        kind = try c.decodeIfPresent(String.self, forKey: .kind) ?? "model"
        includeVision = try c.decodeIfPresent(Bool.self, forKey: .includeVision) ?? false
        source = try c.decodeIfPresent(CatalogSource.self, forKey: .source)
        downloadBytes = try c.decode(UInt64.self, forKey: .downloadBytes)
        installBytes = try c.decode(UInt64.self, forKey: .installBytes)
        status = try c.decode(String.self, forKey: .status)
        gates = try c.decodeIfPresent([String].self, forKey: .gates) ?? []
        measured = try c.decodeIfPresent([CatalogMeasurement].self, forKey: .measured) ?? []
        mtp = try c.decodeIfPresent(CatalogMtpSource.self, forKey: .mtp)
        notes = try c.decodeIfPresent(String.self, forKey: .notes)
        featuredRank = try c.decodeIfPresent(Int.self, forKey: .featuredRank)
        released = try c.decodeIfPresent(String.self, forKey: .released)
        upstream = try c.decodeIfPresent(String.self, forKey: .upstream)
        installed = try c.decode(Bool.self, forKey: .installed)
    }
}

/// A model already on disk.
public struct InstalledModel: Decodable, Sendable, Identifiable, Equatable {
    public var id: String { alias }

    public let alias: String
    /// The weights repository, `owner/name`.
    public let repo: String
    /// The revision streamed. For a floating row this is the literal `main`
    /// and therefore says less than it looks like it does.
    public let revision: String
    public let path: String
    public let family: String
    /// `text`, `image`, or `audio`. Older rows decode as `text`.
    public let modality: String
    public let installBytes: UInt64
    /// `YYYY-MM-DD`. Whole days only.
    public let installedOn: String
    /// The catalog status at install time, or `unlisted` for a `--repo` pull.
    /// Recorded then rather than looked up later, so it can differ from the
    /// row's current status. Nil on rows written before the field existed.
    public let status: String?
    /// `vision-tower` for a sidecar install, nil for an ordinary trunk model.
    public let kind: String?
    /// The GGUF quantization label chosen for a variant install, if any.
    public let variant: String?

    // The fields below describe WHERE the model is. An engine from before
    // model libraries sends none of them, and every row it listed was a
    // This Mac row that could be opened, so that is what absence decodes to
    // (and what the memberwise defaults describe).

    /// The holding library's id: `internal` for This Mac, nil for a custom
    /// location (`pull --out`), and nil from an older engine. Use
    /// `locationKind` to tell those two apart, never this alone.
    public let library: String?
    /// The library's name, raw. For This Mac it is the English literal "This
    /// Mac", for a custom folder "custom location", and for a library that is
    /// no longer listed "unknown library": localize from `locationKind`, and
    /// run a real library's name through `UntrustedText.display`.
    public let libraryName: String?
    /// `<library>:<modality>/<alias>`, the identity a move, a forget and a
    /// delete take. `library` is `internal` when the row has none, so an older
    /// engine's row is `internal:text/<alias>`. A row an app built itself from
    /// a folder the registry never listed has no registry identity: do not
    /// pass its default to a move or a delete.
    public let installId: String
    /// Whether the model can be opened now. `TurboSparkCatalog.installed()`
    /// returns only `.available` rows; `installedWithAvailability()` returns
    /// the rest.
    public let availability: LibraryAvailability
    public let locationKind: LibraryLocationKind
    /// The library, or for a custom folder the volume, to connect when
    /// `availability` is `.notConnected`. Raw and untrusted.
    public let connectName: String?

    public init(
        alias: String,
        repo: String,
        revision: String = "main",
        path: String,
        family: String,
        modality: String = "text",
        installBytes: UInt64 = 0,
        installedOn: String = "",
        status: String? = nil,
        kind: String? = nil,
        variant: String? = nil,
        library: String? = nil,
        libraryName: String? = nil,
        installId: String? = nil,
        availability: LibraryAvailability = .available,
        locationKind: LibraryLocationKind = .thisMac,
        connectName: String? = nil
    ) {
        self.alias = alias
        self.repo = repo
        self.revision = revision
        self.path = path
        self.family = family
        self.modality = modality
        self.installBytes = installBytes
        self.installedOn = installedOn
        self.status = status
        self.kind = kind
        self.variant = variant
        self.library = library
        self.libraryName = libraryName
        self.installId = installId ?? "internal:\(modality)/\(alias)"
        self.availability = availability
        self.locationKind = locationKind
        self.connectName = connectName
    }

    enum CodingKeys: String, CodingKey {
        case alias, repo, revision, path, family, modality, status, kind, variant
        case library, availability
        case installBytes = "install_bytes"
        case installedOn = "installed_on"
        case libraryName = "library_name"
        case installId = "install_id"
        case locationKind = "location_kind"
        case connectName = "connect_name"
    }

    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        self.alias = try values.decode(String.self, forKey: .alias)
        self.repo = try values.decode(String.self, forKey: .repo)
        self.revision = try values.decode(String.self, forKey: .revision)
        self.path = try values.decode(String.self, forKey: .path)
        self.family = try values.decode(String.self, forKey: .family)
        self.modality = try values.decodeIfPresent(String.self, forKey: .modality) ?? "text"
        self.installBytes = try values.decode(UInt64.self, forKey: .installBytes)
        self.installedOn = try values.decode(String.self, forKey: .installedOn)
        self.status = try values.decodeIfPresent(String.self, forKey: .status)
        self.kind = try values.decodeIfPresent(String.self, forKey: .kind)
        self.variant = try values.decodeIfPresent(String.self, forKey: .variant)
        // `decodeIfPresent` reads a JSON null as nil too, which is what a
        // custom location sends.
        let library = try values.decodeIfPresent(String.self, forKey: .library)
        self.library = library
        self.libraryName = try values.decodeIfPresent(String.self, forKey: .libraryName)
        self.installId = try values.decodeIfPresent(String.self, forKey: .installId)
            ?? "internal:\(self.modality)/\(self.alias)"
        self.availability = try values.decodeIfPresent(LibraryAvailability.self, forKey: .availability)
            ?? .available
        // An install RESULT carries `library` but not `location_kind`, and
        // it is a row in the library it names, so read that rather than
        // labelling a library install as This Mac.
        let inferredKind: LibraryLocationKind =
            (library != nil && library != "internal") ? .library : .thisMac
        self.locationKind = try values.decodeIfPresent(LibraryLocationKind.self, forKey: .locationKind)
            ?? inferredKind
        self.connectName = try values.decodeIfPresent(String.self, forKey: .connectName)
    }
}

/// A valid image-generation install. Image artifacts intentionally have a
/// separate type and listing from text models.
public struct ImageInstalledModel: Decodable, Sendable, Identifiable, Equatable {
    public var id: String { path }

    public let alias: String
    public let modelID: String
    public let revision: String
    public let path: String
    public let width: UInt32
    public let height: UInt32
    public let schedulerSteps: UInt32
    public let quantization: String
    /// Original Diffusers-style source retained for the MLX runtime adapter.
    /// Older packed installs do not carry this field and use the Hub cache.
    public let sourcePath: String?
    /// Resolved by the engine (`catalog::image_family_for_model_id`). Falls
    /// back to the Swift mirror only for a row from an older engine that does
    /// not send it.
    public let family: String
    /// The holding library's id (`internal` for This Mac). Nil for a row of
    /// `imageInstalled(in:)`, which scans a folder outside every library, and
    /// for a payload from before model libraries.
    public let library: String?
    /// The library's name, raw (This Mac's is the English literal). Nil when
    /// `library` is.
    public let libraryName: String?
    /// `<library>:image/<alias>`, the identity a move and a delete take. Nil
    /// when `library` is: a scanned folder is no registry install, so there is
    /// nothing to name, and an id invented for it could address a different
    /// install of the same alias.
    public let installId: String?

    public init(
        alias: String,
        modelID: String,
        revision: String,
        path: String,
        width: UInt32,
        height: UInt32,
        schedulerSteps: UInt32,
        quantization: String = "unknown",
        sourcePath: String? = nil,
        family: String? = nil,
        library: String? = nil,
        libraryName: String? = nil,
        installId: String? = nil
    ) {
        self.alias = alias
        self.modelID = modelID
        self.revision = revision
        self.path = path
        self.width = width
        self.height = height
        self.schedulerSteps = schedulerSteps
        self.quantization = quantization
        self.sourcePath = sourcePath
        self.family = family ?? ImageModelFamily.family(for: modelID)
        self.library = library
        self.libraryName = libraryName
        self.installId = installId
    }

    private enum CodingKeys: String, CodingKey {
        case alias, modelID, revision, path, width, height, schedulerSteps, quantization, sourcePath, family
        case library, libraryName, installId
    }

    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        self.alias = try values.decode(String.self, forKey: .alias)
        self.modelID = try values.decode(String.self, forKey: .modelID)
        self.revision = try values.decode(String.self, forKey: .revision)
        self.path = try values.decode(String.self, forKey: .path)
        self.width = try values.decode(UInt32.self, forKey: .width)
        self.height = try values.decode(UInt32.self, forKey: .height)
        self.schedulerSteps = try values.decode(UInt32.self, forKey: .schedulerSteps)
        self.quantization = try values.decodeIfPresent(String.self, forKey: .quantization) ?? "unknown"
        self.sourcePath = try values.decodeIfPresent(String.self, forKey: .sourcePath)
        self.family = try values.decodeIfPresent(String.self, forKey: .family)
            ?? ImageModelFamily.family(for: self.modelID)
        self.library = try values.decodeIfPresent(String.self, forKey: .library)
        self.libraryName = try values.decodeIfPresent(String.self, forKey: .libraryName)
        self.installId = try values.decodeIfPresent(String.self, forKey: .installId)
    }
}

/// A curated image-generation source that can be downloaded into the shared
/// image store. This is separate from `CatalogEntry` because image installs
/// are not text-model installs.
public struct ImageCatalogEntry: Decodable, Sendable, Identifiable, Equatable {
    public var id: String { alias }

    public let alias: String
    public let modelID: String
    public let revision: String
    public let quantization: String
    public let family: String?

    public var resolvedFamily: String { family ?? ImageModelFamily.family(for: modelID) }
}

/// Family routing for image catalog metadata and session selection.
public enum ImageModelFamily {
    public static func family(for modelID: String) -> String {
        if modelID.hasPrefix("baa-ai/Krea-2-Turbo") {
            return "krea-2-turbo"
        }
        if modelID.hasPrefix("mlx-community/Qwen-Image-2.1") {
            return "qwen-image-2.1"
        }
        // Scoped to the Turbo repository, mirroring the Rust prefix in
        // `catalog::QWEN_IMAGE_21_TURBO_PREFIX`.
        if modelID.hasPrefix("Sawfwair/Qwen-Image-2.1-Turbo") {
            return "qwen-image-2.1-turbo"
        }
        // Turbo only, mirroring `catalog::ANIMA_TURBO_PREFIX`.
        if modelID.hasPrefix("mflux-community/anima-turbo-mflux-") {
            return "anima-turbo"
        }
        return "z-image"
    }
}

/// What an install will cost, before it starts.
public struct InstallCost: Decodable, Sendable, Equatable {
    public let downloadBytes: UInt64
    public let installBytes: UInt64
}

/// One install-progress event.
/// What `TurboSparkCatalog.localInstallKind(path:)` answers: the local
/// intake a file or folder takes. `kind` is `lamq` (a LookAtMyQuant release
/// folder) or `gguf`, nil for anything else.
public struct LocalInstallKind: Decodable, Sendable, Equatable {
    public let kind: String?
    public let family: String?
    /// True for a GGUF, which carries no tokenizer: the install needs a
    /// `tokenizerFrom` folder.
    public let needsTokenizer: Bool

    public init(kind: String?, family: String?, needsTokenizer: Bool) {
        self.kind = kind
        self.family = family
        self.needsTokenizer = needsTokenizer
    }
}

public enum InstallEvent: Sendable, Equatable {
    case stage(String)
    case bytes(done: UInt64, total: UInt64)
    case finished(InstalledModel)
}

/// Progress from a curated image source download and pack.
public enum ImageInstallEvent: Sendable, Equatable {
    case stage(String)
    case bytes(done: UInt64, total: UInt64)
    case finished(ImageInstalledModel)
}

/// Progress while curated checkpoint headers are ranked for this machine.
public enum RecommendationEvent: Sendable, Equatable {
    case progress(completed: UInt32, total: UInt32)
    case finished([ModelRecommendation])
}

/// Browsing, probing and installing models.
///
/// Available on every platform, including ones that cannot then RUN a model:
/// the artifact is the same either way, and refusing to list a catalog on a
/// machine that cannot decode would be a restriction with no reason behind
/// it.
public enum TurboSparkCatalog {
    /// The active process-local model store root.
    public static func storeRoot() throws -> String {
        try takeString { out in ts_store_root_get(out) }
    }

    /// Sets or clears the active process-local model store root. Passing nil
    /// restores the environment-derived default.
    public static func setStoreRoot(_ root: String?) throws {
        try check(withOptionalCString(root) { ts_store_root_set($0) })
    }

    /// The curated table, each row carrying whether it is installed.
    public static func available() throws -> [CatalogEntry] {
        try decode([CatalogEntry].self, from: try takeString { ts_catalog_json($0) })
    }

    /// Includes checkpoint revisions and measured evidence, which the display
    /// rows omit. Installing a model does not change its hardware fit.
    public static func recommendationCatalogFingerprint() throws -> String {
        let json = try takeString { ts_catalog_json($0) }
        return try recommendationCatalogFingerprint(json: Data(json.utf8))
    }

    static func recommendationCatalogFingerprint(json: Data) throws -> String {
        guard var rows = try JSONSerialization.jsonObject(with: json) as? [[String: Any]] else {
            throw DecodingError.dataCorrupted(.init(
                codingPath: [], debugDescription: "Expected a catalog row array"))
        }
        for index in rows.indices { rows[index].removeValue(forKey: "installed") }
        rows.sort { ($0["alias"] as? String ?? "") < ($1["alias"] as? String ?? "") }
        let data = try JSONSerialization.data(withJSONObject: rows, options: [.sortedKeys])
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    /// The text models that can be opened now: This Mac's, and those in a
    /// connected library.
    ///
    /// **This keeps its contract from before model libraries: every row it
    /// returns is usable.** The app feeds the list to its pickers, gating and
    /// session selection unfiltered, so a model on an unplugged drive or with
    /// its folder gone must not appear here. Use `installedWithAvailability()`
    /// for the rows that cannot be opened, which a model list shows as "Not
    /// connected" or "Missing".
    ///
    /// Call off the main actor: the listing can read the mount table, probe a
    /// drive and write `installed.json` once.
    public static func installed() throws -> [InstalledModel] {
        try installedWithAvailability().filter { $0.availability == .available }
    }

    /// Every text model the registry lists, including those in a library that
    /// is not connected (`availability == .notConnected`, with `connectName`
    /// naming what to connect) and those whose folder is gone (`.missing`).
    /// Sorted by alias. Listing never fails because a drive is away.
    ///
    /// Call off the main actor, as for `installed()`.
    public static func installedWithAvailability() throws -> [InstalledModel] {
        try decode([InstalledModel].self, from: try takeString { ts_installed_json($0) })
    }

    /// Valid image-generation installs in the shared machine store.
    public static func imageInstalled() throws -> [ImageInstalledModel] {
        try decode(
            [ImageInstalledModel].self,
            from: try takeString { ts_image_installed_json($0) })
    }

    /// Valid image-generation installs under a folder outside the managed
    /// store: the folder and its immediate subdirectories, or one install
    /// bundle passed directly. Read-only. Throws if `root` is not a directory.
    public static func imageInstalled(in root: String) throws -> [ImageInstalledModel] {
        try decode(
            [ImageInstalledModel].self,
            from: try takeString { out in
                root.withCString { ts_image_installed_in_json($0, out) }
            })
    }

    /// The curated pinned image sources, including the Z-Image MLX variants.
    public static func imageAvailable() throws -> [ImageCatalogEntry] {
        try decode(
            [ImageCatalogEntry].self,
            from: try takeString { ts_image_catalog_json($0) })
    }

    /// What installing `alias` will cost. Call this before `install` to show
    /// a determinate bar and warn about disk space.
    public static func cost(of alias: String) throws -> InstallCost {
        try decode(
            InstallCost.self,
            from: try takeString { out in
                alias.withCString { ts_install_bytes_json($0, out) }
            })
    }

    /// Resolves a model alias or relative directory path to its canonical on-disk install path.
    ///
    /// - Parameter modelOrAlias: The catalog alias (e.g. "gemma4") or directory path.
    /// - Returns: The canonical path if the model exists on disk, or nil if unresolved.
    public static func resolvePath(for modelOrAlias: String) throws -> String? {
        do {
            return try takeString { out in
                modelOrAlias.withCString { ts_model_resolve_path($0, out) }
            }
        } catch let error as TurboSparkError where error.code == .open {
            return nil
        }
    }

    /// Returns the install path for an alias if installed, or nil if not installed.
    public static func path(of alias: String) throws -> String? {
        try resolvePath(for: alias)
    }

    /// Checks whether a model alias or directory path is installed locally.
    public static func isInstalled(_ aliasOrPath: String) throws -> Bool {
        try resolvePath(for: aliasOrPath) != nil
    }

    /// Deletes a validated image install from the shared image store by its
    /// listed path. An alias remains accepted when it identifies one row.
    public static func deleteImage(_ path: String) throws {
        try check(path.withCString { ts_image_delete($0) })
    }

    /// Returns the catalog entry for a given alias from the curated table, if present.
    public static func entry(for alias: String) throws -> CatalogEntry? {
        try available().first { $0.alias == alias }
    }

    /// Probes a Hugging Face repository by header alone: kilobytes and
    /// seconds, no download.
    ///
    /// `repo` is `owner/name` or `owner/name@revision`.
    ///
    /// **`context`, `expertCacheSlots` and `loadGuard` MUST be what your
    /// sessions will OPEN with**, for `recommend`'s reason: `report.fit` is
    /// an answer at one configuration, and probing under one while opening
    /// under another promises a fit the loader then refuses.
    public static func probe(
        repo: String,
        file: String? = nil,
        sidecarRepo: String? = nil,
        context: UInt32 = 4096,
        expertCacheSlots: OpenOptions.Sizing? = nil,
        loadGuard: OpenOptions.LoadGuard? = nil
    ) throws -> ProbeReport {
        let options = ProbeOptions(
            contextWindow: context == 0 ? nil : context,
            loadGuard: loadGuard,
            expertCacheSlots: expertCacheSlots,
            speculation: nil,
            speculativeDrafter: nil)
        let json = try encodeOptions(options)
        let raw = try takeString { out in
            repo.withCString { r in
                withOptionalCString(file) { f in
                    withOptionalCString(sidecarRepo) { s in
                        withOptionalCString(json) { o in
                            ts_probe_json(r, f, s, o, out)
                        }
                    }
                }
            }
        }
        return try decode(ProbeReport.self, from: raw)
    }

    /// What a longer context window would cost an INSTALLED model.
    ///
    /// A different question from `recommend`'s and not derivable from it: KV
    /// is not linear in the window, so multiplying one figure is 3.5x high on
    /// a sliding-window family. `rungs` is EMPTY when the install's shape
    /// could not be read, which is a question nothing answered rather than a
    /// model with no memory cost.
    ///
    /// **`speculation` and `speculativeDrafter` must be what the session
    /// will open with**, for the slot count's reason: a qwen4_exp open that
    /// names a draft depth (a block, or an adaptive cap) builds the MTP head,
    /// and every rung then counts it (`mtpBytes`, inside `counted`). `nil`
    /// is `auto`, which builds a present qwen4_exp head at depth 2 and
    /// counts it on every rung it fits beside (`mtpBytes` 0 where the open
    /// would drop it).
    public static func contextLadder(
        modelPath: String,
        expertCacheSlots: OpenOptions.Sizing? = nil,
        loadGuard: OpenOptions.LoadGuard? = nil,
        speculation: OpenOptions.Speculation? = nil,
        speculativeDrafter: OpenOptions.SpeculativeDrafter? = nil
    ) throws -> ContextLadder {
        let json = try encodeOptions(
            ProbeOptions(
                contextWindow: nil, loadGuard: loadGuard,
                expertCacheSlots: expertCacheSlots,
                speculation: speculation,
                speculativeDrafter: speculativeDrafter))
        return try decode(
            ContextLadder.self,
            from: try takeString { out in
                modelPath.withCString { p in
                    withOptionalCString(json) { o in
                        ts_context_ladder_json(p, o, out)
                    }
                }
            })
    }

    /// Every `.gguf` a repository publishes, best quality first. One API
    /// call, no header reads, no download.
    ///
    /// **It carries no fit**, deliberately: a fit needs the checkpoint's
    /// shape, which needs a header read PER FILE. Use this to fill a
    /// quantization picker and `probe(repo:file:)` on the one the user picks.
    public static func variants(repo: String) throws -> RepoVariants {
        try decode(
            RepoVariants.self,
            from: try takeString { out in
                repo.withCString { ts_repo_variants_json($0, out) }
            })
    }

    /// What a `.gguf` control vector declares, read from the file alone: no
    /// model, no session, no network. A vector is around 1.3 MB, so this is
    /// milliseconds.
    ///
    /// Call it BEFORE offering a vector against an install, so a UI can say
    /// "this file is 4096 wide and your model is 5120" instead of letting
    /// `TurboSparkSession.init` fail minutes into a load. It reads the same
    /// parser the open reads, so the two cannot disagree about what a file
    /// means.
    public static func controlVectorInfo(path: String) throws -> ControlVectorInfo {
        let json = try takeString { out in
            path.withCString { p in ts_control_vector_info_json(p, out) }
        }
        return try decode(ControlVectorInfo.self, from: json)
    }

    /// Deletes an installed model of THIS MAC by alias: its directory and its
    /// row. An alias says nothing of where an install is, so an alias a
    /// library holds is refused with the `useInstallId` code and nothing is
    /// deleted: use `deleteInstall(installId:)`.
    ///
    /// **Do not fall back to removing the row's `path` yourself when this
    /// throws.** `useInstallId`, `busy` and the own-folder refusals are the
    /// engine protecting files, and a raw delete of a recorded path follows
    /// planted links and can remove a different drive mounted at the old
    /// mount point.
    public static func delete(_ alias: String) throws {
        try check(alias.withCString { ts_model_delete($0) })
    }

    /// Deletes a text install by the `installId` of its row: its folder, its
    /// registry row and its entry in the library's marker. The install is
    /// looked for where its library is NOW, never at the row's recorded
    /// `path`, and nothing is deleted through a link. A This Mac row
    /// (`internal:text/<alias>`) is deleted at its own folder.
    ///
    /// A library that is not connected or is read-only is refused with
    /// nothing touched (`notConnected`, `libraryReadOnly`); a folder that is
    /// already gone is only forgotten, and the call succeeds, so this also
    /// serves "remove from the list" for a missing row. For a row whose
    /// library is not connected, offer `TurboSparkLibraries.forget(installId:)`
    /// instead. Other refusals: `unknownInstall`, `unknownLibrary`, `io`, and
    /// `busy` while an install or a move runs.
    ///
    /// Unload the model first: this library cannot see sessions. Call off the
    /// main actor, because the delete can read the mount table, remove many
    /// gigabytes and write `installed.json`.
    public static func deleteInstall(installId: String) throws {
        try check(installId.withCString { ts_model_delete_install($0) })
    }

    /// Deletes an image install by the `installId` of its row
    /// (`<library>:image/<alias>`), with the MLX source folder kept beside it.
    /// Image installs are not recorded, so there is no row to forget, and a
    /// folder that is not there is `unknownInstall`. Placed and removed as
    /// `deleteInstall(installId:)` does; an id of This Mac
    /// (`internal:image/<alias>`) is `deleteImage` of the alias and answers
    /// with the message that call gives, which carries no code. Same
    /// refusals, and the same off-main-actor and unload rules.
    public static func deleteImageInstall(installId: String) throws {
        try check(installId.withCString { ts_image_delete_install($0) })
    }

    /// Ranks curated models by hardware fit for this machine at `context`.
    ///
    /// **`loadGuard` MUST match what your sessions will OPEN with.** This
    /// ranking and the loader's refusal share one memory budget by
    /// construction, which is what makes a recommendation worth showing;
    /// ranking under `.relaxed` while opening under `.strict` promises a fit
    /// the loader then refuses, in the one place a user cannot see the two
    /// disagree. `nil` means `.relaxed`, the default on both sides.
    /// **`expertCacheSlots` must match too**, for the same reason one term
    /// over: a footprint is `slots x layers x expert stride`, so a ranking at
    /// one slot count and an open at another are two configurations rather
    /// than one approximation. **`speculation` and `speculativeDrafter` must
    /// match as well**: with a draft depth named, a probed row that pins a
    /// qwen4_exp MTP head file counts the head (`mtpBytes`, inside
    /// `countedBytes`). `nil` is `auto`, which counts such a head at depth 2
    /// where it fits and drops it where it would refuse, as the open does.
    public static func recommend(
        context: UInt32 = 4096,
        expertCacheSlots: OpenOptions.Sizing? = nil,
        loadGuard: OpenOptions.LoadGuard? = nil,
        probe: Bool = false,
        speculation: OpenOptions.Speculation? = nil,
        speculativeDrafter: OpenOptions.SpeculativeDrafter? = nil
    ) throws -> [ModelRecommendation] {
        let json = try encodeOptions(
            RecommendOptions(
                loadGuard: loadGuard,
                expertCacheSlots: expertCacheSlots,
                probe: probe ? true : nil,
                speculation: speculation,
                speculativeDrafter: speculativeDrafter))
        return try decode(
            [ModelRecommendation].self,
            from: try takeString { out in
                withOptionalCString(json) { ts_recommend_json(context, $0, out) }
            })
    }

    /// Ranks curated models on a dedicated thread and reports real header
    /// probe progress. Use this for interactive surfaces when `probe` is
    /// true; the synchronous overload remains the cheap offline path.
    public static func recommendWithProgress(
        context: UInt32 = 4096,
        expertCacheSlots: OpenOptions.Sizing? = nil,
        loadGuard: OpenOptions.LoadGuard? = nil,
        probe: Bool = true,
        speculation: OpenOptions.Speculation? = nil,
        speculativeDrafter: OpenOptions.SpeculativeDrafter? = nil
    ) -> AsyncThrowingStream<RecommendationEvent, Error> {
        AsyncThrowingStream { continuation in
            let thread = Thread {
                let box = RecommendationBox(continuation)
                let userdata = Unmanaged.passRetained(box).toOpaque()
                defer { Unmanaged<RecommendationBox>.fromOpaque(userdata).release() }
                do {
                    let json = try encodeOptions(
                        RecommendOptions(
                            loadGuard: loadGuard,
                            expertCacheSlots: expertCacheSlots,
                            probe: probe ? true : nil,
                            speculation: speculation,
                            speculativeDrafter: speculativeDrafter))
                    let result = try takeString { out in
                        withOptionalCString(json) {
                            ts_recommend_progress_json(
                                context,
                                $0,
                                recommendationCallback,
                                userdata,
                                out)
                        }
                    }
                    continuation.yield(.finished(
                        try decode([ModelRecommendation].self, from: result)))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            thread.name = "com.turbospark.recommend"
            thread.start()
        }
    }

    /// Encodes an options bag, or `nil` when every field is absent.
    ///
    /// NULL and `{}` mean the same thing to the ABI, so sending nothing when
    /// there is nothing to send keeps the no-options call byte-identical to
    /// what it was before these knobs existed.
    private static func encodeOptions<T: Encodable>(_ options: T) throws -> String? {
        let data = try JSONEncoder().encode(options)
        let text = String(decoding: data, as: UTF8.self)
        return text == "{}" ? nil : text
    }

    /// The options bag `ts_recommend_json` takes. Private because the
    /// only caller is `recommend` above; a JSON blob rather than a second C
    /// argument for the reason every other options bag in this ABI is one --
    /// a knob added later is a field rather than a break.
    private struct RecommendOptions: Encodable {
        let loadGuard: OpenOptions.LoadGuard?
        let expertCacheSlots: OpenOptions.Sizing?
        /// Omitted for the fast offline path so existing callers keep the
        /// byte-for-byte options shape they used before probing was exposed.
        let probe: Bool?
        /// Omitted when nil, so a caller that names no speculation sends the
        /// options it sent before these fields existed.
        let speculation: OpenOptions.Speculation?
        let speculativeDrafter: OpenOptions.SpeculativeDrafter?
    }

    /// The options bag `ts_probe_json` takes: `RecommendOptions` plus the
    /// window, because a probe reports a FIT and a fit is only meaningful at
    /// a stated context and slot count.
    private struct ProbeOptions: Encodable {
        let contextWindow: UInt32?
        let loadGuard: OpenOptions.LoadGuard?
        let expertCacheSlots: OpenOptions.Sizing?
        /// Read by `ts_context_ladder_json` only; `probe` sends nil.
        let speculation: OpenOptions.Speculation?
        let speculativeDrafter: OpenOptions.SpeculativeDrafter?
    }

    /// Installs a catalog row, streaming progress.
    ///
    /// **A failed or cancelled walk CANNOT RESUME**: it streams gigabytes without writing the
    /// checkpoint to disk whole, and a failure restarts it from the
    /// beginning. Tell the user before starting; the first `.stage` event
    /// says so. Pause/resume preserves the current worker while the app stays open.
    ///
    /// Byte events arrive from several download threads at once and may go
    /// backwards in wall-clock order. Take the maximum rather than the last
    /// if you drive a progress bar from them.
    ///
    /// **CANCELLABLE SINCE `ts_install_cancel` EXISTED ON THE RUST SIDE**
    /// (`cancelInstall()` below): a cancelled walk dies the same death a
    /// network failure gives it -- nothing of the partial install is kept,
    /// and the error carries the "install cancelled" text.
    public static func install(_ alias: String) -> AsyncThrowingStream<InstallEvent, Error> {
        install(alias, library: nil)
    }

    /// `install(_:)` into the library whose `ModelLibrary.id` is `library`.
    /// Nil, `internal` and an empty string all mean This Mac.
    ///
    /// The destination is settled before the first request, so a refusal costs
    /// no download. The stream throws a `TurboSparkError` whose `libraryFault`
    /// is `notConnected`, `libraryReadOnly`, `unknownLibrary` (a NAME is not an
    /// id) or `aliasElsewhere` (the alias is already installed in another
    /// place: offer a move), or `libraryDisconnected` when the drive is lost
    /// while the walk runs and nothing partial is listed; or `busy` while a
    /// move runs. Any other failure keeps its message with no code, as before
    /// libraries. The finished row carries `library`, `libraryName` and
    /// `installId`.
    public static func install(
        _ alias: String,
        library: String?
    ) -> AsyncThrowingStream<InstallEvent, Error> {
        AsyncThrowingStream { continuation in
            // A dedicated thread, not a global queue slot: this blocks for
            // tens of minutes, and parking a shared concurrent-queue worker
            // for that long starves everything else in the process.
            let thread = Thread {
                let box = InstallBox(continuation)
                let userdata = Unmanaged.passRetained(box).toOpaque()
                defer { Unmanaged<InstallBox>.fromOpaque(userdata).release() }
                do {
                    let options = try installDestinationOptions(library: library)
                    let json = try takeString { out in
                        alias.withCString { a in
                            withOptionalCString(options) { o in
                                ts_install_with_options(a, o, installCallback, userdata, out)
                            }
                        }
                    }
                    continuation.yield(.finished(try decode(InstalledModel.self, from: json)))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            thread.name = "com.turbospark.install"
            thread.start()
        }
    }

    /// Downloads and packs one curated image source into the shared image
    /// store. The source is staged temporarily and removed after publication.
    public static func installImage(_ alias: String) -> AsyncThrowingStream<ImageInstallEvent, Error> {
        installImage(alias, library: nil)
    }

    /// `installImage(_:)` into a library. The library's own staging folder
    /// holds the download and the build, and the install is published into
    /// its `image` folder only when complete. Destination and errors as for
    /// `install(_:library:)`.
    public static func installImage(
        _ alias: String,
        library: String?
    ) -> AsyncThrowingStream<ImageInstallEvent, Error> {
        AsyncThrowingStream { continuation in
            let thread = Thread {
                let box = ImageInstallBox(continuation)
                let userdata = Unmanaged.passRetained(box).toOpaque()
                defer { Unmanaged<ImageInstallBox>.fromOpaque(userdata).release() }
                do {
                    let options = try installDestinationOptions(library: library)
                    let json = try takeString { out in
                        alias.withCString { a in
                            withOptionalCString(options) { o in
                                ts_image_install_with_options(
                                    a, o, imageInstallCallback, userdata, out)
                            }
                        }
                    }
                    continuation.yield(.finished(
                        try decode(ImageInstalledModel.self, from: json)))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            thread.name = "com.turbospark.image-install"
            thread.start()
        }
    }

    /// Probes and installs an arbitrary Hugging Face repository, streaming progress.
    ///
    /// `repo` is `owner/name` or `owner/name@revision`. `alias` is the local name.
    ///
    /// Supports pause/resume while the worker stays alive; cancellation,
    /// failure, or quitting requires a fresh install.
    public static func install(
        repo: String,
        alias: String,
        file: String? = nil,
        sidecarRepo: String? = nil
    ) -> AsyncThrowingStream<InstallEvent, Error> {
        install(repo: repo, alias: alias, file: file, sidecarRepo: sidecarRepo, library: nil)
    }

    /// `install(repo:alias:file:sidecarRepo:)` into a library. The
    /// destination is settled before the probe, the walk's first request.
    /// Destination and errors as for `install(_:library:)`.
    public static func install(
        repo: String,
        alias: String,
        file: String? = nil,
        sidecarRepo: String? = nil,
        library: String?
    ) -> AsyncThrowingStream<InstallEvent, Error> {
        AsyncThrowingStream { continuation in
            let thread = Thread {
                let box = InstallBox(continuation)
                let userdata = Unmanaged.passRetained(box).toOpaque()
                defer { Unmanaged<InstallBox>.fromOpaque(userdata).release() }
                do {
                    let options = try installDestinationOptions(library: library)
                    let json = try takeString { out in
                        repo.withCString { r in
                            alias.withCString { a in
                                withOptionalCString(file) { f in
                                    withOptionalCString(sidecarRepo) { s in
                                        withOptionalCString(options) { o in
                                            ts_install_repo_with_options(
                                                r, a, f, s, o, installCallback, userdata, out)
                                        }
                                    }
                                }
                            }
                        }
                    }
                    continuation.yield(.finished(try decode(InstalledModel.self, from: json)))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            thread.name = "com.turbospark.install"
            thread.start()
        }
    }

    /// Installs Inkling 2 Mini from files on disk as `alias`: a
    /// LookAtMyQuant packed release folder or an Inkling 2 GGUF.
    /// `tokenizerFrom` is a folder holding `tokenizer.json` and the chat
    /// files; a GGUF carries none, so it is required for one (check with
    /// `localInstallKind(path:)`). Progress arrives as `.stage` lines. The
    /// install is read back before it is recorded, and a failure leaves
    /// nothing behind. `cancelInstall()` does not stop it: the intake reads
    /// local files and has no ranged walk to interrupt.
    public static func install(
        localPath: String,
        alias: String,
        tokenizerFrom: String? = nil,
        library: String? = nil
    ) -> AsyncThrowingStream<InstallEvent, Error> {
        AsyncThrowingStream { continuation in
            let thread = Thread {
                let box = InstallBox(continuation)
                let userdata = Unmanaged.passRetained(box).toOpaque()
                defer { Unmanaged<InstallBox>.fromOpaque(userdata).release() }
                do {
                    let options = try installDestinationOptions(library: library)
                    let json = try takeString { out in
                        localPath.withCString { p in
                            alias.withCString { a in
                                withOptionalCString(tokenizerFrom) { t in
                                    withOptionalCString(options) { o in
                                        ts_install_local_with_options(
                                            p, a, t, o, installCallback, userdata, out)
                                    }
                                }
                            }
                        }
                    }
                    continuation.yield(.finished(try decode(InstalledModel.self, from: json)))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            thread.name = "com.turbospark.install"
            thread.start()
        }
    }

    /// Which local intake `path` takes, if any. Reads only a manifest.json
    /// or a GGUF header, so it is cheap enough for a file picker's answer.
    public static func localInstallKind(path: String) throws -> LocalInstallKind {
        let raw = try takeString { out in
            path.withCString { p in ts_local_install_kind_json(p, out) }
        }
        return try decode(LocalInstallKind.self, from: raw)
    }

    /// The options JSON of an install entry point for a destination:
    /// `{"library": "<id>"}`, or nil for This Mac so a call with no
    /// destination sends exactly what it sent before libraries. Encoded, never
    /// interpolated, because an id comes from outside this process.
    static func installDestinationOptions(library: String?) throws -> String? {
        try encodeOptions(InstallDestination(library: library))
    }

    private struct InstallDestination: Encodable {
        let library: String?
    }

    /// Signals every in-flight install walk to stop.
    ///
    /// Returns true when at least one walk was running and has been
    /// signalled. The walk does not die ON this call: it fails at its next
    /// ranged chunk read with the "install cancelled" error, seconds later,
    /// and keeps nothing (the walk cannot resume, so a cancelled install is
    /// a dead install, exactly like one that failed on the network).
    /// Documented safe from any thread.
    @discardableResult
    public static func cancelInstall() -> Bool {
        ts_install_cancel() != 0
    }

    /// Pauses at the next download boundary without discarding current work.
    /// An in-flight request may finish first. The app must remain open.
    @discardableResult
    public static func pauseInstall() -> Bool {
        ts_install_pause() != 0
    }

    /// Continues a paused install in this process. Cannot revive a cancelled
    /// or failed install, or recover an install after quitting the app.
    @discardableResult
    public static func resumeInstall() -> Bool {
        ts_install_resume() != 0
    }

    /// How many install walks have finished (success, failure, or cancel)
    /// since process start. Read twice around `cancelInstall()` to confirm
    /// a cancelled walk actually exited rather than being wedged inside a
    /// blocking read.
    public static func installsFinished() -> UInt32 {
        ts_installs_finished()
    }
}

/// Carries an install continuation across the C boundary.
///
/// The byte callback fires from several download threads at once, which the
/// C header states as an obligation on the caller. `AsyncThrowingStream`'s
/// continuation is documented `Sendable` and safe to yield to concurrently,
/// so no lock is needed here -- but a caller's own progress state does need
/// one, which is why `install`'s docs say to take the maximum.
private final class InstallBox: @unchecked Sendable {
    let continuation: AsyncThrowingStream<InstallEvent, Error>.Continuation
    init(_ continuation: AsyncThrowingStream<InstallEvent, Error>.Continuation) {
        self.continuation = continuation
    }
}

private final class RecommendationBox: @unchecked Sendable {
    let continuation: AsyncThrowingStream<RecommendationEvent, Error>.Continuation

    init(_ continuation: AsyncThrowingStream<RecommendationEvent, Error>.Continuation) {
        self.continuation = continuation
    }
}

private let recommendationCallback: TsRecommendCallback = { userdata, completed, total in
    guard let userdata else { return }
    let box = Unmanaged<RecommendationBox>.fromOpaque(userdata).takeUnretainedValue()
    box.continuation.yield(.progress(completed: completed, total: total))
}

private let installCallback: TsInstallCallback = { userdata, kind, text, len, done, total in
    guard let userdata else { return }
    let box = Unmanaged<InstallBox>.fromOpaque(userdata).takeUnretainedValue()
    switch kind {
    case TS_INSTALL_STAGE:
        guard let text, len > 0,
            let s = String(bytes: UnsafeRawBufferPointer(start: text, count: len), encoding: .utf8)
        else { return }
        box.continuation.yield(.stage(s))
    case TS_INSTALL_BYTES:
        box.continuation.yield(.bytes(done: done, total: total))
    default:
        return
    }
}

private final class ImageInstallBox: @unchecked Sendable {
    let continuation: AsyncThrowingStream<ImageInstallEvent, Error>.Continuation

    init(_ continuation: AsyncThrowingStream<ImageInstallEvent, Error>.Continuation) {
        self.continuation = continuation
    }
}

private let imageInstallCallback: TsInstallCallback = { userdata, kind, text, len, done, total in
    guard let userdata else { return }
    let box = Unmanaged<ImageInstallBox>.fromOpaque(userdata).takeUnretainedValue()
    switch kind {
    case TS_INSTALL_STAGE:
        guard let text, len > 0,
            let stage = String(
                bytes: UnsafeRawBufferPointer(start: text, count: len), encoding: .utf8)
        else { return }
        box.continuation.yield(.stage(stage))
    case TS_INSTALL_BYTES:
        box.continuation.yield(.bytes(done: done, total: total))
    default:
        return
    }
}

/// Calls `body` with a C string, or NULL when the value is absent.
///
/// Written out rather than using `?.withCString`, which cannot express the
/// null case without duplicating the body.
func withOptionalCString<R>(
    _ value: String?,
    _ body: (UnsafePointer<CChar>?) -> R
) -> R {
    guard let value else { return body(nil) }
    return value.withCString { body($0) }
}

/// What a `.gguf` control vector declares about itself.
///
/// **A SHAPE MATCH IS NOT A SEMANTIC MATCH, and this reports the shape only.**
/// The engine refuses a width or layer-count mismatch and refuses NOTHING
/// else: a vector extracted for a different checkpoint of the same hidden size
/// opens, steers, and changes behaviour in a direction nobody asked for,
/// silently. A UI rendering these fields owes its user that sentence.
public struct ControlVectorInfo: Decodable, Sendable, Equatable {
    /// The hidden size every direction in the file declares. Must equal the
    /// install's own `arch.hiddenSize` or the open refuses the set.
    public let hidden: Int
    /// How many blocks actually carry a direction.
    public let coveredLayers: Int
    /// Lowest block index covered.
    ///
    /// **NORMALLY 1, NOT 0, AND THAT IS NOT A GAP.** Block 0 is not
    /// expressible in a file this engine writes and llama.cpp never applies a
    /// direction there, so a "31 of 32" reading is that convention working.
    public let minLayer: Int?
    /// Highest block index covered.
    public let maxLayer: Int?
    /// The span the directions cover, which is what the install's own
    /// `arch.numLayers` is compared against. A gapped vector covering 4 blocks
    /// across 8 spans 8: comparing the COUNT instead would call it compatible
    /// with a 5-layer model.
    public let spannedLayers: Int
    /// The mode the file itself declares, used when a caller names none.
    public let declaredMode: String?
    /// The architecture the file was extracted against, when it carries one.
    /// **Advisory only** -- nothing validates against it, which is exactly why
    /// it is worth showing.
    public let declaredArch: String?
}
