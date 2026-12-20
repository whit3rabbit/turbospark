//! What an ACE Music V1 Flash install holds beyond its pinned files.
//!
//! Every file comes from one repository at one revision through the catalog's
//! ordinary resumable transfer, and each is checked against a pinned size and
//! SHA-256. Most stay as they are. The language model cannot: its upstream
//! folder reads as a plain Qwen 3.5, so `repack::write_ace_flash_lm_install`
//! writes it out under its own family, and the upstream copy is dropped. The
//! license asks for a NOTICE file that upstream does not ship, so that is
//! written too.
//!
//! Both happen inside the transfer's staging directory, before publication:
//! a failed conversion publishes nothing, and the download cache lets a retry
//! start from the bytes already here. The results are recorded in the install
//! receipt with the hashes they had when they were made.

use std::path::Path;

use crate::audio_catalog::AudioAsset;

/// The catalog alias of the pinned profile.
pub const ALIAS: &str = "ace-music-v1-flash-4bit";
/// The profile's family. The language model inside has a family of its own
/// (`ace_flash_loop`).
pub const FAMILY: &str = "ace_flash";
/// The manifest's name for this conversion.
pub const TOOL: &str = "ace_flash_intake";
/// Bumped when the conversion's output or [`SOURCES`] changes, so an older
/// receipt is recognised instead of trusted.
pub const TOOL_VERSION: u32 = 1;

/// Folder of the converted language model inside an install.
pub const LM_DIR: &str = "lm";
/// Upstream's folder of it, present only while an install is being made.
const SOURCE_DIR: &str = "lm-mlx-4bit";

/// What the conversion writes: 1,131,320,990 bytes from the pinned files,
/// rounded up.
const OUTPUT_BYTES: u64 = 1_140_000_000;

/// The outputs a receipt must record.
pub const REQUIRED_OUTPUTS: [&str; 5] = [
    "NOTICE",
    "lm/manifest.json",
    "lm/ace_flash_loop.json",
    "lm/tokenizer.json",
    "lm/model_weights.bin",
];

/// The files the conversion reads and then drops: path, size and SHA-256, as
/// in `crates/audio/src/music/ace_flash/pins.json`.
const SOURCES: [(&str, u64, &str); 6] = [
    (
        "lm-mlx-4bit/config.json",
        3_094,
        "9c1a64c681da9d30bf6cc21f8daf7b43a6fd9144ef5e211a74db1d8d4b5acd91",
    ),
    (
        "lm-mlx-4bit/loop/config.json",
        105,
        "f29204824559f53becbb0ac54f29e12ffcc2ea61339c6b63314dbffe9e66a4cf",
    ),
    (
        "lm-mlx-4bit/loop/weights.safetensors",
        8_397_032,
        "c89242cc2f040dc5c845f7c200cc2eb699a5158362968727b1d09ee0beb42c75",
    ),
    (
        "lm-mlx-4bit/model.safetensors",
        1_096_873_622,
        "c5386ed0a8bc4a2d5dc6861d1d1088c7c350e69e58c2ae2fc2b191955b683208",
    ),
    (
        "lm-mlx-4bit/tokenizer.json",
        26_084_173,
        "180dc437638af067d84fa6fc44cc14a0073785b6451684dd2a0c25115b4814e9",
    ),
    (
        "lm-mlx-4bit/tokenizer_config.json",
        1_167,
        "1c1b379d36cfe15f429377390bbd59f8668051231a5e1ffe0ea0ee32ca3f8937",
    ),
];

/// The license's Section 3 text, then its Section 3 marking of changed files.
const NOTICE: &str = "\
ACE Music v1 Flash is licensed under the ACE Music v1 Flash Community License Agreement, \
Copyright \u{a9} 2026 TimeDomain, Inc. All Rights Reserved.

Changed files: TurboSpark converted the language model in lm/ from upstream's lm-mlx-4bit/ \
folder to its own file layout. Every other file is upstream's, unchanged.

Based on ACE Music v1 Flash. ACE Music: https://acemusic.ai
The language model derives from Qwen3.5-2B-Base (Apache License 2.0, LICENSE-APACHE-2.0.txt).
";

/// The pins of the files the conversion reads and drops.
pub fn sources() -> Vec<AudioAsset> {
    let asset = |&(path, size, sha256): &(&str, u64, &str)| AudioAsset {
        path: path.into(),
        size,
        sha256: sha256.into(),
    };
    SOURCES.iter().map(asset).collect()
}

/// Bytes an install downloads and does not keep.
pub fn source_bytes() -> u64 {
    SOURCES.iter().map(|s| s.1).sum()
}

/// What the finished install occupies, for `kept` bytes of pinned files.
pub fn install_bytes(kept: u64) -> u64 {
    kept + OUTPUT_BYTES
}

/// Free space an install needs while it runs. The transfer keeps its resume
/// cache until the install is published, so the download is on disk twice.
pub fn working_bytes(kept: u64) -> u64 {
    2 * (kept + source_bytes()) + OUTPUT_BYTES
}

/// Turns the verified download in `root` into the install: writes [`LM_DIR`]
/// and NOTICE, and removes upstream's language model folder.
pub fn convert(root: &Path, revision: &str) -> Result<(), String> {
    let source = root.join(SOURCE_DIR);
    repack::write_ace_flash_lm_install(
        &source,
        &root.join(LM_DIR),
        &format!("ACE-Music/ACE-Music-V1-Flash@{revision}/{SOURCE_DIR}"),
        |_| {},
    )
    .map_err(|e| format!("converting the ACE Music Flash language model: {e}"))?;
    std::fs::remove_dir_all(&source)
        .map_err(|e| format!("removing the converted source {}: {e}", source.display()))?;
    std::fs::write(root.join("NOTICE"), NOTICE).map_err(|e| format!("writing NOTICE: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The engine's pin file is the record of what was measured; this list
    /// and the catalog row must agree with it byte for byte.
    #[test]
    fn every_downloaded_file_is_the_one_the_engine_was_measured_on() {
        let pins: serde_json::Value =
            serde_json::from_str(include_str!("../../audio/src/music/ace_flash/pins.json"))
                .unwrap();
        let weights = &pins["weights"];
        let catalog = crate::AudioCatalog::embedded().unwrap();
        let profile = catalog.get(ALIAS).unwrap();
        assert_eq!(profile.identity.repository, weights["repository"]);
        assert_eq!(profile.identity.revision, weights["revision"]);
        let pinned = weights["files"].as_array().unwrap();
        let mut wanted = sources();
        wanted.extend(profile.assets.iter().cloned());
        for asset in &wanted {
            let pin = pinned.iter().find(|f| f["path"] == asset.path.as_str());
            let pin = pin.unwrap_or_else(|| panic!("{} is not pinned", asset.path));
            assert_eq!(pin["size"], asset.size, "{}", asset.path);
            assert_eq!(pin["sha256"], asset.sha256.as_str(), "{}", asset.path);
        }
        assert_eq!(wanted.len(), 6 + 9);
    }

    #[test]
    fn the_notice_carries_the_text_the_license_gives() {
        assert!(NOTICE.starts_with(
            "ACE Music v1 Flash is licensed under the ACE Music v1 Flash Community License \
             Agreement, Copyright \u{a9} 2026 TimeDomain, Inc. All Rights Reserved.\n"
        ));
        assert!(NOTICE.contains("https://acemusic.ai"));
    }
}
