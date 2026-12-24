//! Report and share types for the model probe subsystem.

use crate::hf::RepoRef;
use model_io::{ArchConfig, ModelFamily};

/// Expert-cache slot counts the CLI offers, for the working-set table.
pub const SLOT_COUNTS: [u64; 3] = [8, 16, 32];

/// What the probe concluded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Every gate passed. `pull` may proceed.
    Runnable,
    /// A gate failed, with the reason already phrased for a user.
    Refused(String),
}

impl Verdict {
    pub fn is_runnable(&self) -> bool {
        matches!(self, Verdict::Runnable)
    }
}

/// One ggml block type and how much of the file it accounts for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeShare {
    pub name: String,
    pub tensors: usize,
    /// `None` when this port cannot size the type, which is a louder
    /// statement than zero. See the module header.
    pub bytes: Option<u64>,
    /// Whether this type blocks the install. True for a type with kernels
    /// AND for one that is transcoded away at repack time.
    pub executable: bool,
    /// Whether it is executable because it is TRANSCODED rather than because
    /// it has kernels. Worth distinguishing in the output: printing "has
    /// kernels" beside F32 states something false about this port, and the
    /// false version is the one that invites somebody to go looking for the
    /// F32 GEMV that does not exist.
    pub transcoded: bool,
}

/// The full result of a probe.
#[derive(Debug, Clone)]
pub struct ProbeReport {
    pub repo: RepoRef,
    pub kind: crate::SourceKind,
    /// The weights file, for a GGUF probe.
    pub file: Option<String>,
    /// Total weight bytes on the wire.
    pub download_bytes: Option<u64>,
    /// The architecture string as the file spells it: `general.architecture`
    /// for GGUF, `model_type` for safetensors.
    pub architecture: Option<String>,
    pub family: Option<ModelFamily>,
    pub arch: Option<ArchConfig>,
    /// GGUF only, sorted by descending bytes with unsized types last.
    pub types: Vec<TypeShare>,
    /// MLX affine only: the effective default width and group size.
    pub affine: Option<(u32, u32)>,
    /// MLX `mode: "mxfp4"` (4-bit E2M1, group 32). Its affine per-tensor
    /// overrides are already checked by `parse_gemma4_quantization`.
    pub mxfp4: bool,
    /// One routed expert's bytes, for an MoE. `None` for a dense model.
    pub expert_stride: Option<u64>,
    /// The window the checkpoint was TRAINED at, from the same header this
    /// probe already fetched.
    ///
    /// Deliberately beside `arch` rather than inside it: it is a property of
    /// the CHECKPOINT where `ArchConfig` is per-ARCHITECTURE, and a
    /// YaRN-extended release declares a longer one than the base it was built
    /// from, so putting it there would make every such pair a baseline
    /// mismatch (AGENTS.md Gotcha 55).
    ///
    /// `None` means the file declares none, never "a window of zero".
    pub trained_context: Option<u32>,
    /// Sidecars this port can use, split by whether the repo has them.
    pub sidecars_present: Vec<String>,
    pub sidecars_missing: Vec<String>,
    /// Where a chat template was found, if anywhere.
    pub chat_template: Option<String>,
    pub verdict: Verdict,
    /// Set when the probed repository is a PEFT LoRA adapter: the adapter
    /// repo itself. `repo` then names the BASE it merges into, which is
    /// what the install streams; the adapter's own tokenizer files are
    /// the sidecar source.
    pub adapter: Option<RepoRef>,
    /// GGUF only: whether the install would speculate, read off the header
    /// with the runtime gate's rules (`repack::gguf_speculation`). `None`
    /// when the family has no GGUF speculation path, or for safetensors.
    pub speculation: Option<repack::GgufSpeculation>,
    /// Advisory lines that do not gate: expert-cache arithmetic, quantization
    /// surprises, anything a reader should see before committing a download.
    pub warnings: Vec<String>,
}

impl ProbeReport {
    /// Record a refusal, keeping the FIRST one.
    ///
    /// The gates run cheapest-first, which is also most-fundamental-first, so
    /// the earliest refusal is the one a reader needs. Letting a later gate
    /// overwrite an earlier one is not hypothetical: probing
    /// `bartowski/Phi-3.5-mini-instruct-GGUF` refuses at the architecture
    /// (recognized, no decode flow, and the registry says what it would need)
    /// and then refuses again at the sidecars, because a GGUF repo carries no
    /// `tokenizer.json`. The second message is true and useless -- it sends
    /// the reader off to find a sidecar repo for a model that would not run
    /// with one.
    pub fn refuse(&mut self, why: String) {
        if self.verdict.is_runnable() {
            self.verdict = Verdict::Refused(why);
        }
    }

    /// Whether an `auto` open of the install this source would become may keep
    /// its experts resident on a machine with `room`, for
    /// [`crate::Shape::resident_experts`].
    ///
    /// The blob format is the one gate `model_io::auto_keeps_experts_resident`
    /// leaves out. An install answers it from its own layout
    /// (`runtime::install_resident_experts_supported`); a probe has only the
    /// source's declared format. Qwen 3.6 routes on the GPU over 4-bit affine
    /// experts alone, so its GGUFs stream, and a checkpoint that overrides the
    /// default width on its experts is taken at the default. Every published
    /// Inkling 2 format has resident kernels.
    pub fn resident_experts(&self, room: Option<crate::ResidencyRoom>) -> crate::ResidentExperts {
        let blobs = match self.family {
            Some(ModelFamily::QwenGdnMoe) => self.affine == Some((4, 64)),
            Some(ModelFamily::Inkling2Loop) => true,
            _ => false,
        };
        match room {
            Some(room) if blobs => crate::ResidentExperts::IfFits(room),
            _ => crate::ResidentExperts::No,
        }
    }

    /// The pinned-slot working set implied by [`Self::expert_stride`], as
    /// `(slots, bytes)` pairs. Empty for a dense model.
    pub fn slot_cache_bytes(&self) -> Vec<(u64, u64)> {
        let (Some(stride), Some(arch)) = (self.expert_stride, self.arch.as_ref()) else {
            return Vec::new();
        };
        // A dense lead layer has no experts, so it holds no slots.
        let layers = arch.routed_layers().len() as u64;
        SLOT_COUNTS
            .iter()
            .map(|&slots| (slots, slots * layers * stride))
            .collect()
    }
}

/// The sidecar files this port can make use of, in the order it looks for
/// them. Only `tokenizer.json` is required; the rest change what the
/// tokenizer knows rather than whether it loads.
pub const KNOWN_SIDECARS: [&str; 7] = [
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "chat_template.json",
    "generation_config.json",
    "vocab.json",
    "merges.txt",
];
