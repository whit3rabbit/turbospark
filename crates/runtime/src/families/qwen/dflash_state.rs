use model_io::{ArchConfig, ResidentIndex};

use crate::families::qwen::{
    prefixed_layer_tensor, MOE_SPECULATION_BLOCKER_MARKER, TRUNK_PREFIX,
    VISION_SPECULATION_BLOCKER_MARKER,
};
use crate::real_forward::RealForwardError;
use crate::real_forward_utils::entry;

/// The drafter's tensor-name prefix, matching the repack walk's.
pub(crate) const DFLASH_PREFIX: &str = "dflash";

/// The published drafter's TRAINED block: 8 proposals plus the bonus row,
/// and the widest this port will build. Not the serving default -- see
/// [`DFLASH_SERVING_BLOCK`].
pub const DFLASH_BLOCK: usize = 8;

/// What `auto` serves with the 8-row INT4 tile off: block 3. With the tile
/// on, the default on a dense trunk, it serves [`DFLASH_SERVING_BLOCK_TILE`];
/// [`dflash_auto_block`] picks between them.
///
/// **RE-MEASURED 2026-10-26 on the current engine** (lazy GDN tape, `Dk = 128`
/// bake, tree verify on, chunked prefill), `tslab profile`, experiment
/// `dflash-depth-sweep`, short-explanation + medium-review + long-synthesis,
/// 128 greedy tokens each, `Qwen3.8-27B` + DFlash2, M4 Max on AC. Decode
/// tok/s over the three prompts:
///
/// | block | tile off | tile on (`TURBOSPARK_INT4_MMA8=1`) |
/// | ---: | ---: | ---: |
/// | 2 | 37.0 | 33.5 |
/// | 3 | 37.5 | 39.2 |
/// | 4 | 23.1 | 39.4 |
/// | 5 | 22.6 | 41.7 |
/// | 7 | 19.3 | 42.1 |
///
/// Paired A/Bs on the close calls (3 clean pairs each, no dirty runs):
/// tile off, block 3 against 2 is a WIN of +3.71%, 95% CI [+3.41%, +4.10%]
/// (`dflash-depth-off-ab`); tile on, block 7 against 5 is NOISE at +1.76%,
/// CI [+0.62%, +1.92%], every pair favoring 7 (`dflash-depth-on-ab`).
///
/// **WHY THE TWO DIFFER.** Without the tile a verify row costs a batched
/// INT4 GEMV row, and from 5 rows (block 4) the verify pass roughly doubles,
/// 62 to 111 ms a round, so a longer block loses more to verify than it gains
/// in acceptance. With the tile, 8 rows cost about what 1 does (59 to 65 ms a
/// round across these blocks), so the longest block wins.
///
/// The block-2 table this replaced (August 2026, before the lazy tape) had
/// block 2 fastest on prose, code and math, because a rejected round then
/// restored a whole gated-DeltaNet snapshot. The lazy tape removed that
/// term, which is what moved the optimum.
///
/// A caller who has measured their own workload names a block explicitly;
/// `auto` is for the caller who has not.
pub const DFLASH_SERVING_BLOCK: usize = 3;

/// What `auto` serves with the 8-row INT4 tile on: block 7, measured with `=1`
/// ([`DFLASH_SERVING_BLOCK`] carries the table).
pub const DFLASH_SERVING_BLOCK_TILE: usize = 7;

/// The block `auto` opens a DFlash2 drafter at: [`DFLASH_SERVING_BLOCK_TILE`]
/// when its speculative runs take the 8-row INT4 tile
/// ([`crate::real_forward_dispatch::dflash_tile_mode`]),
/// [`DFLASH_SERVING_BLOCK`] otherwise. After the open, ask the runner
/// (`dflash_serving_block`): the drafter it holds is the answer.
pub(crate) fn dflash_auto_block(
    setting: crate::real_forward_dispatch::Int4Mma8Setting,
    dense: bool,
) -> usize {
    use crate::real_forward_dispatch::dflash_tile_mode;
    match dflash_tile_mode(setting, dense, DFLASH_SERVING_BLOCK_TILE) {
        gpu::Int4Mma8Mode::Off => DFLASH_SERVING_BLOCK,
        _ => DFLASH_SERVING_BLOCK_TILE,
    }
}

const _: () = assert!(DFLASH_SERVING_BLOCK <= DFLASH_BLOCK && DFLASH_SERVING_BLOCK > 0);
const _: () = assert!(DFLASH_SERVING_BLOCK_TILE < DFLASH_BLOCK && DFLASH_SERVING_BLOCK_TILE > 0);

/// The trunk layers whose OUTPUT residual streams the drafter conditions
/// on. A property of the training run, read off the checkpoint's
/// `target_layer_ids` and pinned here as constants; `fc`'s input width
/// (`5 * hidden`) is the install-side cross-check that the count agrees
/// with the bytes.
pub const DFLASH_AUX_LAYERS: [usize; 5] = [5, 19, 33, 47, 61];

/// What the draft pass DIVIDES its residual stream by, so that stream fits
/// FP16.
pub const DFLASH_RESIDUAL_SCALE: f32 = 8.0;

/// The drafter's sliding window (all five layers are sliding_attention).
pub const DFLASH_WINDOW: usize = 2048;

/// Ring slack over the window, the trunk runner's own 128.
pub const DFLASH_RING_SLACK: usize = 128;

/// The mask token the drafter's proposal rows are embedded as.
pub const DFLASH_MASK_TOKEN: i32 = 248_070;

/// The selector's candidate count per proposal step.
pub const DFLASH_TOP_K: usize = 16;

const DFLASH_LAYERS: usize = 5;

/// The drafter's RoPE theta for `Qwen3.8-27B-DFlash2` (full-head NeoX,
/// `rope_type: default`).
pub(crate) const DFLASH_THETA: f32 = 1e7;

/// Where an install keeps the drafter's own `config.json`, relative to the
/// install directory. The same layout Inkling 2's DFlash2 sidecar uses.
pub const DFLASH_CONFIG_SIDECAR: &str = "dflash2/config.json";

/// The scalars that differ between published DFlash2 drafters. The tensors
/// share one layout across every `incoai/*-DFlash2` repository, so shapes
/// come from [`DflashShape::derive`]; these come from the drafter's
/// `config.json` because no tensor records them.
///
/// An install without the sidecar gets [`Self::qwen38_27b`], which is what
/// every install written before the sidecar existed carries. That fallback
/// is DENSE ONLY: an MoE drafter's taps sit at other layers, so a missing
/// sidecar there is an error, not a guess.
#[derive(Clone, Debug, PartialEq)]
pub struct DflashConfig {
    /// Trunk layers whose OUTPUT residual the drafter conditions on
    /// (`dflash_config.target_layer_ids`, used unshifted: docs/DFLASH2.md
    /// section 2).
    pub aux_layers: Vec<usize>,
    /// `dflash_config.mask_token_id`.
    pub mask_token: i32,
    /// `rope_parameters.rope_theta`.
    pub theta: f32,
    /// `rms_norm_eps`: 1e-6 on the Qwen drafters, 1e-5 on Muse's. The Qwen
    /// value where a sidecar does not state one.
    pub rms_eps: f32,
    /// `num_hidden_layers`, cross-checked against the tensors.
    pub layers: usize,
}

impl DflashConfig {
    /// `incoai/Qwen3.8-27B-DFlash2`, the values this port pinned before the
    /// sidecar existed.
    pub fn qwen38_27b() -> Self {
        Self {
            aux_layers: DFLASH_AUX_LAYERS.to_vec(),
            mask_token: DFLASH_MASK_TOKEN,
            theta: DFLASH_THETA,
            rms_eps: super::RMS_EPS,
            layers: DFLASH_LAYERS,
        }
    }

    /// The RMS epsilon for the norms that read the SCALED residual stream, so
    /// they compute what the reference's unscaled norm computes.
    pub(crate) fn residual_eps(&self) -> f32 {
        self.rms_eps / (DFLASH_RESIDUAL_SCALE * DFLASH_RESIDUAL_SCALE)
    }

    /// Parses a published drafter `config.json` and checks it against the
    /// trunk it will run beside.
    ///
    /// Refuses a CAUSAL drafter (`is_causal: true`, the Qwen4-35B-A3B
    /// release): the draft block here is non-causal by construction
    /// (`dflash_draft/layer.rs`), so running one would propose from the
    /// wrong attention pattern. Verification would keep the output lossless,
    /// but every number measured on it would describe a bug.
    pub fn parse(json: &str, arch: &ArchConfig) -> Result<Self, RealForwardError> {
        let bad = |why: String| RealForwardError::Unsupported(format!("DFlash2 config: {why}"));
        let v: serde_json::Value =
            serde_json::from_str(json).map_err(|e| bad(format!("not JSON: {e}")))?;
        let d = v
            .get("dflash_config")
            .ok_or_else(|| bad("no dflash_config object".into()))?;
        let aux_layers: Vec<usize> = d
            .get("target_layer_ids")
            .and_then(|t| t.as_array())
            .ok_or_else(|| bad("no dflash_config.target_layer_ids".into()))?
            .iter()
            .map(|x| x.as_u64().map(|n| n as usize))
            .collect::<Option<_>>()
            .ok_or_else(|| bad("target_layer_ids holds a non-integer".into()))?;
        let mask = d
            .get("mask_token_id")
            .and_then(|m| m.as_i64())
            .ok_or_else(|| bad("no dflash_config.mask_token_id".into()))?;
        let theta = v
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .or_else(|| v.get("rope_theta"))
            .and_then(|t| t.as_f64())
            .ok_or_else(|| bad("no rope_theta".into()))?;
        let rms_eps = match v.get("rms_norm_eps") {
            None => f64::from(super::RMS_EPS),
            Some(e) => e
                .as_f64()
                .filter(|e| e.is_finite() && *e > 0.0)
                .ok_or_else(|| bad(format!("rms_norm_eps {e}")))?,
        };
        let layers = v
            .get("num_hidden_layers")
            .and_then(|n| n.as_u64())
            .ok_or_else(|| bad("no num_hidden_layers".into()))? as usize;
        if v.get("is_causal").and_then(|c| c.as_bool()) == Some(true) {
            return Err(bad(
                "this drafter is causal (is_causal: true) and this port's draft block is \
                 non-causal; causal DFlash2 drafters are not supported yet"
                    .into(),
            ));
        }
        if let Some(w) = v.get("sliding_window").and_then(|w| w.as_u64()) {
            if w as usize != DFLASH_WINDOW {
                return Err(bad(format!(
                    "sliding_window {w}, and this port's drafter KV ring is built for \
                     {DFLASH_WINDOW}"
                )));
            }
        }
        let trunk_layers = arch.num_layers.max(0) as usize;
        if aux_layers.is_empty()
            || aux_layers.windows(2).any(|w| w[0] >= w[1])
            || aux_layers.last().is_some_and(|&l| l >= trunk_layers)
        {
            return Err(bad(format!(
                "target_layer_ids {aux_layers:?} must be strictly increasing and below the \
                 trunk's {trunk_layers} layers"
            )));
        }
        let vocab = arch.vocab_size.max(0);
        if mask < 0 || mask >= vocab {
            return Err(bad(format!(
                "mask_token_id {mask} is outside the trunk vocab {vocab}"
            )));
        }
        if !(theta.is_finite() && theta > 0.0) || layers == 0 {
            return Err(bad(format!(
                "rope_theta {theta}, num_hidden_layers {layers}"
            )));
        }
        Ok(Self {
            aux_layers,
            mask_token: mask as i32,
            theta: theta as f32,
            rms_eps: rms_eps as f32,
            layers,
        })
    }

    /// The install's sidecar if it has one, the 27B values on a dense Qwen
    /// trunk that does not, an error on any other trunk that does not.
    pub fn for_install(
        install_dir: &std::path::Path,
        arch: &ArchConfig,
    ) -> Result<Self, RealForwardError> {
        let path = install_dir.join(DFLASH_CONFIG_SIDECAR);
        match std::fs::read_to_string(&path) {
            Ok(json) => Self::parse(&json, arch),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if arch.num_experts != 0 || arch.family == model_io::ModelFamily::MuseGlimmer {
                    return Err(RealForwardError::Unsupported(format!(
                        "this install carries a DFlash2 drafter but no {}; the drafter's \
                         taps and mask id are read from it (docs/DFLASH2.md)",
                        path.display()
                    )));
                }
                Ok(Self::qwen38_27b())
            }
            Err(e) => Err(RealForwardError::Unsupported(format!(
                "cannot read {}: {e}",
                path.display()
            ))),
        }
    }
}

pub(crate) fn dflash_layer_tensor(layer: usize, suffix: &str) -> String {
    prefixed_layer_tensor(DFLASH_PREFIX, layer, suffix)
}

/// Whether this install carries a DFlash2 drafter, read off the resident
/// index the same way head presence is: no manifest field, so nothing can
/// disagree with the bytes.
pub fn install_has_dflash(index: &ResidentIndex) -> bool {
    index.entries.contains_key("dflash.fc.weight")
}

/// What a caller asked for, mirroring [`super::MtpDraftPolicy`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DflashDraftPolicy {
    /// Build a drafter iff the install carries one.
    Auto,
    /// Never build one. What every MEASURING caller passes.
    Off,
    /// Build one at this block, and ERROR if the install has no drafter.
    Fixed(usize),
    /// [`Self::Fixed`] naming DFlash2. Qwen has only that drafter; Inkling 2
    /// takes it over its DSpark drafter.
    Dflash2(usize),
}

impl DflashDraftPolicy {
    /// Reads `TURBOSPARK_DFLASH_DRAFT`, with unset and unparsable both
    /// meaning `Auto` for the same reason `MtpDraftPolicy` chose it: a typo
    /// should not silently disable a feature the install can serve.
    pub fn from_env() -> Self {
        match std::env::var("TURBOSPARK_DFLASH_DRAFT")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
        {
            None => DflashDraftPolicy::Auto,
            Some(0) => DflashDraftPolicy::Off,
            Some(n) => DflashDraftPolicy::Fixed(n),
        }
    }
}

/// The drafter's shape fields, DERIVED from tensor shapes at build rather
/// than restated, so the synthetic fixture exercises the same code the
/// real install does and a checkpoint that moved a width cannot drift past
/// open.
#[derive(Debug)]
pub(crate) struct DflashShape {
    pub(crate) layers: usize,
    pub(crate) hidden: usize,
    pub(crate) head_dim: usize,
    pub(crate) num_heads: usize,
    pub(crate) num_kv_heads: usize,
    pub(crate) inter: usize,
    /// The conv's per-row projection width: `2 sides * 2 taps * groups`.
    pub(crate) conv_rows: usize,
    /// The selector's bilinear rank.
    pub(crate) rank: usize,
    /// How many aux states `fc` fuses (`fc.cols / hidden`).
    pub(crate) aux_count: usize,
}

impl DflashShape {
    pub(crate) fn derive(
        index: &ResidentIndex,
        hidden: usize,
        vocab: usize,
        expected_layers: usize,
    ) -> Result<Self, RealForwardError> {
        let shape_of = |name: &str| -> Result<(u32, u32), RealForwardError> {
            let e = entry(index, name)?;
            Ok((e.shape.0, e.shape.1))
        };
        let expect = |name: &str, rows: usize, cols: usize| -> Result<(), RealForwardError> {
            let got = shape_of(name)?;
            if got != (rows as u32, cols as u32) {
                return Err(RealForwardError::Unsupported(format!(
                    "{name} has shape [{}, {}], expected [{rows}, {cols}]",
                    got.0, got.1
                )));
            }
            Ok(())
        };
        // The drafter's RMS norms are RANK-1 tensors ([hidden] or [head_dim]),
        // and the index records a rank-1 tensor's second dimension as 0
        // (`shape4` pads absent dims with 0), which is what the pinned real
        // install records: `dflash.hidden_norm.weight` reads [5120, 0]. The
        // ingest cannot produce a [n, 1] spelling -- its rank-2 arm would
        // quantize it and refuse the unit column -- so 0 is the only legal
        // recorded width and the vector check pins exactly that.
        let expect_vector = |name: &str, rows: usize| -> Result<(), RealForwardError> {
            let got = shape_of(name)?;
            if got.0 != rows as u32 || got.1 != 0 {
                return Err(RealForwardError::Unsupported(format!(
                    "{name} has shape [{}, {}], expected a [{rows}] vector",
                    got.0, got.1
                )));
            }
            Ok(())
        };
        let head_dim = {
            let e = entry(index, &dflash_layer_tensor(0, "self_attn.q_norm.weight"))?;
            (e.size_bytes / 2) as usize
        };
        let (q_rows, _) = shape_of(&dflash_layer_tensor(0, "self_attn.q_proj.weight"))?;
        let (k_rows, _) = shape_of(&dflash_layer_tensor(0, "self_attn.k_proj.weight"))?;
        let (gate_rows, _) = shape_of(&dflash_layer_tensor(0, "mlp.gate_proj.weight"))?;
        let (pred_rows, rank) = shape_of("dflash.candidate_selector.predecessor_codebook")?;
        let (succ_rows, succ_rank) = shape_of("dflash.candidate_selector.successor_codebook")?;
        if rank == 0
            || rank as usize > hidden
            || pred_rows as usize != vocab
            || succ_rows as usize != vocab
            || succ_rank != rank
        {
            return Err(RealForwardError::Unsupported(format!(
                "dflash candidate selector codebook shape mismatch: pred [{pred_rows}, {rank}], succ [{succ_rows}, {succ_rank}], expected [{vocab}, {rank}]"
            )));
        }
        let (_, fc_cols) = shape_of("dflash.fc.weight")?;
        let layers = (0..)
            .take_while(|&l| {
                index
                    .entries
                    .contains_key(&dflash_layer_tensor(l, "input_layernorm.weight"))
            })
            .count();
        if layers != expected_layers
            || index
                .entries
                .contains_key(&dflash_layer_tensor(layers, "input_layernorm.weight"))
        {
            return Err(RealForwardError::Unsupported(format!(
                "the DFlash2 drafter has {layers} contiguous layers, expected {expected_layers}"
            )));
        }
        if head_dim == 0 || q_rows as usize % head_dim != 0 || k_rows as usize % head_dim != 0 {
            return Err(RealForwardError::Unsupported(format!(
                "the DFlash2 drafter's shapes do not divide: q {q_rows}, k {k_rows}, head_dim \
                 {head_dim}"
            )));
        }
        let aux_count = fc_cols as usize / hidden;
        if aux_count * hidden != fc_cols as usize || aux_count == 0 {
            return Err(RealForwardError::Unsupported(format!(
                "dflash.fc.weight is [{}, {fc_cols}], not a whole number of {hidden}-wide aux \
                 states",
                shape_of("dflash.fc.weight")?.0
            )));
        }
        // q may exceed hidden (Qwen3.6-35B-A3B's drafter: 32 x 128 heads over
        // hidden 2048): `q` and `attn_out` are allocated at
        // `num_heads * head_dim`, never at `hidden`. k/v stay within q.
        if q_rows as usize > 4 * hidden || k_rows > q_rows || gate_rows as usize > 4 * hidden {
            return Err(RealForwardError::Unsupported(format!(
                "the DFlash2 drafter widths exceed their allocation bounds: q {q_rows}, k {k_rows}, ffn {gate_rows}, hidden {hidden}"
            )));
        }
        expect("dflash.fc.weight", hidden, aux_count * hidden)?;
        expect_vector("dflash.hidden_norm.weight", hidden)?;
        expect_vector("dflash.norm.weight", hidden)?;
        expect(
            "dflash.candidate_selector.hidden_projection.weight",
            rank as usize,
            hidden,
        )?;
        for layer in 0..layers {
            let name = |suffix| dflash_layer_tensor(layer, suffix);
            expect_vector(&name("input_layernorm.weight"), hidden)?;
            expect_vector(&name("post_attention_layernorm.weight"), hidden)?;
            expect_vector(&name("self_attn.q_norm.weight"), head_dim)?;
            expect_vector(&name("self_attn.k_norm.weight"), head_dim)?;
            expect(&name("self_attn.q_proj.weight"), q_rows as usize, hidden)?;
            expect(&name("self_attn.k_proj.weight"), k_rows as usize, hidden)?;
            expect(&name("self_attn.v_proj.weight"), k_rows as usize, hidden)?;
            expect(&name("self_attn.o_proj.weight"), hidden, q_rows as usize)?;
            expect(&name("mlp.gate_proj.weight"), gate_rows as usize, hidden)?;
            expect(&name("mlp.up_proj.weight"), gate_rows as usize, hidden)?;
            expect(&name("mlp.down_proj.weight"), hidden, gate_rows as usize)?;
        }
        let conv_rows = 2 * gpu::DFLASH_TAPS as usize * (hidden / gpu::DFLASH_GROUP_SIZE as usize);
        let (proj_rows, _) = shape_of(&dflash_layer_tensor(
            0,
            "attention_conv.kernel_projection.weight",
        ))?;
        if proj_rows as usize != conv_rows {
            return Err(RealForwardError::Unsupported(format!(
                "attention_conv.kernel_projection.weight has {proj_rows} rows against the \
                 {conv_rows} this port's conv dispatches (2 sides x {} taps x {hidden}/{} \
                 groups); this drafter's conv shape is not the published one",
                gpu::DFLASH_TAPS,
                gpu::DFLASH_GROUP_SIZE
            )));
        }
        for layer in 0..layers {
            for stem in ["attention_conv", "mlp_conv"] {
                expect(
                    &dflash_layer_tensor(layer, &format!("{stem}.kernel_projection.weight")),
                    conv_rows,
                    hidden,
                )?;
                let base = entry(
                    index,
                    &dflash_layer_tensor(layer, &format!("{stem}.base_kernel")),
                )?;
                // Rank 3, recorded as (2, TAPS, hidden, 0): `shape4` pads the
                // absent fourth dimension with 0, which is what the pinned
                // real install carries. There is no writer path that records
                // a 4 there.
                if base.shape != (2, gpu::DFLASH_TAPS, hidden as u32, 0) {
                    return Err(RealForwardError::Unsupported(format!(
                        "{}.layers.{layer}.{stem}.base_kernel has shape {:?}, expected [2, {}, {hidden}]",
                        DFLASH_PREFIX, base.shape, gpu::DFLASH_TAPS
                    )));
                }
            }
        }
        Ok(Self {
            layers,
            hidden,
            head_dim,
            num_heads: q_rows as usize / head_dim,
            num_kv_heads: k_rows as usize / head_dim,
            inter: gate_rows as usize,
            conv_rows,
            rank: rank as usize,
            aux_count,
        })
    }
}

/// Why DFlash2 speculation cannot run on this runner, or `None` if it can.
///
/// **THE MoE ARM IS A CHECKPOINT CHECK, NOT A CAPABILITY.** The batched
/// routed verify runs since ROADMAP Phase 3 (`moe_batch.rs`). An MoE install
/// is refused only when it carries no drafter; one that does (Qwen3.6-35B-A3B
/// with `incoai/Qwen3.6-35B-A3B-DFlash2`) takes the same checks as a dense
/// install. The INT4 arm below is the other kind: that one really is a
/// kernel this engine does not have.
pub fn dflash_speculation_blocker(
    index: &ResidentIndex,
    arch: &ArchConfig,
    has_drafter: bool,
) -> Option<String> {
    // Muse Glimmer verifies on its own driver, whose rows sit at raw
    // positions with or without an image, so a tower blocks nothing: the
    // reply to an image prompt is text, and `verify_real_muse` refuses a row
    // that is not.
    let muse = arch.family == model_io::ModelFamily::MuseGlimmer;
    // The vision arm and its ordering mirror `speculation_blocker`'s exactly:
    // first, because every check below would wave a tower-carrying install
    // through into wrong numbers rather than an error. See that function's
    // comment for the full reasoning; the runner passes its own post-attach
    // `arch`, so a sidecar-attached trunk trips this arm too.
    if arch.vision.is_active() && !muse {
        return Some(format!(
            "{VISION_SPECULATION_BLOCKER_MARKER}: this runner has a vision tower, and the \
             batched verify embeds every row from the token table and rotates at the raw \
             position, so a speculative round past an image would attend and rotate by \
             the wrong values; run text-only or disable speculation (docs/VISION.md)"
        ));
    }
    // An MoE install WITH drafter tensors falls through to the checks every
    // install gets: the batched routed verify runs (`moe_batch.rs`), and
    // `incoai/Qwen3.6-35B-A3B-DFlash2` is a published MoE drafter. Without
    // them the marker stays, because the generic "stream it beside the
    // trunk" advice below names the 27B drafter, which does not fit here.
    if arch.num_experts != 0 && !install_has_dflash(index) {
        return Some(format!(
            "{MOE_SPECULATION_BLOCKER_MARKER}: this install routes to {} experts and \
             carries no DFlash2 drafter; one built for this exact MoE checkpoint must be \
             streamed beside the trunk (incoai publishes one for Qwen3.6-35B-A3B, \
             docs/DFLASH2.md)",
            arch.num_experts
        ));
    }
    // The verify itself refuses such an install, at the first round. Said here
    // so `auto` keeps plain decode instead of failing a generation.
    if let Some(why) = (arch.num_experts != 0)
        .then(|| crate::moe_prefill_pipeline::batched_rank_refusal(arch.top_k_experts as usize))
        .flatten()
    {
        return Some(why);
    }
    let full = (0..arch.num_layers as usize).find(|&l| !arch.layer_is_linear(l));
    let Some(full) = full else {
        return Some(
            "the batched verify needs a full-attention layer to probe and this \
             install declares none"
                .to_string(),
        );
    };
    let probe = prefixed_layer_tensor(TRUNK_PREFIX, full, "self_attn.q_proj.weight");
    match index.entries.get(&probe) {
        None => Some(format!(
            "cannot tell whether the verify can run: {probe} is missing"
        )),
        Some(e) if ![4, 15, 16, crate::int4_strips::DTYPE_INT4_STRIPS].contains(&e.dtype) => {
            Some(format!(
                "the batched verify covers INT4-affine (4) and the 1-bit (15) / 2-bit (16) \
             affine pair, and this install's {probe} is dtype {}",
                e.dtype
            ))
        }
        Some(_) => {
            if !has_drafter {
                // CARRIES THE POINTER `DflashState::build`'s open-time error
                // carries, because since the headless arm landed in
                // `draft_policies` this message is what a named block on a
                // DENSE drafter-less install actually sees. On a dense
                // install the advice is correct and actionable: the published
                // drafter targets this half of the architecture. The MoE arm
                // above is the one where it would be a wild goose chase, and
                // that arm returns first.
                return Some(
                    "this install carries no DFlash2 drafter (dflash.fc.weight is not in the \
                     resident index); stream it beside the trunk (docs/DFLASH2.md)"
                        .to_string(),
                );
            }
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_install_with_no_full_attention_layer_is_refused_by_name() {
        let mut arch = turbospark_repack::tiny_qwen_gdn_dense_arch(256, 4);
        arch.full_attention_layer_mask = vec![2; 4];
        let index = ResidentIndex {
            header: model_io::ResidentIndexHeader {
                index_size: 0,
                resident_size: 0,
                entry_count: 0,
            },
            entries: std::collections::HashMap::new(),
        };
        let reason = dflash_speculation_blocker(&index, &arch, true)
            .expect("should be refused because install declares no full-attention layer");
        assert!(
            reason.contains("declares none"),
            "expected 'declares none' in refusal, got: {reason}"
        );
    }

    /// The vision arm must come FIRST, mirroring `speculation_blocker`'s own
    /// test one file over: the empty index (whose "missing" arm is what fires
    /// without vision) is what lets this fixture tell the arms apart.
    #[test]
    fn a_vision_active_arch_outranks_every_other_refusal() {
        let mut arch = turbospark_repack::tiny_qwen_gdn_dense_arch(256, 4);
        arch.vision = turbospark_repack::tiny_vision_config();
        let index = ResidentIndex {
            header: model_io::ResidentIndexHeader {
                index_size: 0,
                resident_size: 0,
                entry_count: 0,
            },
            entries: std::collections::HashMap::new(),
        };
        let reason = dflash_speculation_blocker(&index, &arch, true)
            .expect("a vision-active arch must be refused");
        assert!(
            reason.contains(VISION_SPECULATION_BLOCKER_MARKER),
            "expected the vision marker first, got: {reason}"
        );
    }

    #[test]
    fn derive_refuses_mismatched_codebook_shape() {
        let mut entries = std::collections::HashMap::new();
        let make_entry = |shape: (u32, u32), size_bytes: u64| model_io::ResidentIndexEntry {
            name: String::new(),
            dtype: 0,
            file_offset: 0,
            size_bytes,
            shape: (shape.0, shape.1, 1, 1),
            scale_offset: 0,
            scale_size: 0,
            bias_offset: 0,
            bias_size: 0,
        };
        entries.insert(
            dflash_layer_tensor(0, "self_attn.q_norm.weight"),
            make_entry((64, 1), 128),
        );
        entries.insert(
            dflash_layer_tensor(0, "self_attn.q_proj.weight"),
            make_entry((64, 64), 8192),
        );
        entries.insert(
            dflash_layer_tensor(0, "self_attn.k_proj.weight"),
            make_entry((64, 64), 8192),
        );
        entries.insert(
            dflash_layer_tensor(0, "mlp.gate_proj.weight"),
            make_entry((128, 64), 16384),
        );
        entries.insert(
            "dflash.candidate_selector.predecessor_codebook".to_string(),
            make_entry((100, 32), 6400),
        );
        entries.insert(
            "dflash.candidate_selector.successor_codebook".to_string(),
            make_entry((200, 32), 12800),
        );
        let mut index = ResidentIndex {
            header: model_io::ResidentIndexHeader {
                index_size: 0,
                resident_size: 0,
                entry_count: entries.len() as u64,
            },
            entries,
        };
        let err = DflashShape::derive(&index, 64, 200, 5)
            .expect_err("should refuse mismatched codebook shape");
        match err {
            RealForwardError::Unsupported(msg) => {
                assert!(
                    msg.contains("codebook shape mismatch"),
                    "unexpected msg: {msg}"
                );
            }
            other => panic!("expected Unsupported error, got {other:?}"),
        }

        for name in [
            "dflash.candidate_selector.predecessor_codebook",
            "dflash.candidate_selector.successor_codebook",
        ] {
            let e = index.entries.get_mut(name).expect("codebook entry");
            e.shape.0 = 200;
            e.shape.1 = u32::MAX;
        }
        let err = DflashShape::derive(&index, 64, 200, 5)
            .expect_err("should refuse a codebook rank wider than hidden");
        match err {
            RealForwardError::Unsupported(msg) => assert!(
                msg.contains("codebook shape mismatch"),
                "unexpected msg: {msg}"
            ),
            other => panic!("expected Unsupported error, got {other:?}"),
        }
    }

    // The published configs' fields this port reads, verbatim from
    // `incoai/Qwen3.8-27B-DFlash2`, `incoai/Qwen3.6-35B-A3B-DFlash2` and
    // `incoai/Qwen4-35B-A3B-DFlash2` (read 2026-12-11).
    const QWEN38_27B_CONFIG: &str = r#"{"dflash_config": {"block_size": 8,
        "mask_token_id": 248070, "target_layer_ids": [5, 19, 33, 47, 61]},
        "is_causal": false, "num_hidden_layers": 5, "sliding_window": 2048,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"}}"#;
    const QWEN36_A3B_CONFIG: &str = r#"{"dflash_config": {"block_size": 8,
        "mask_token_id": 248077, "target_layer_ids": [1, 6, 11, 16, 22, 27, 32, 37]},
        "num_hidden_layers": 6, "sliding_window": 2048, "is_causal": false,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"}}"#;
    const QWEN4_A3B_CONFIG: &str = r#"{"dflash_config": {"block_size": 8,
        "mask_token_id": 248077, "target_layer_ids": [19, 23, 27, 31, 35]},
        "num_hidden_layers": 5, "sliding_window": 2048, "is_causal": true,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"}}"#;

    fn trunk(layers: i64, experts: i64) -> ArchConfig {
        let mut arch = turbospark_repack::tiny_qwen_gdn_dense_arch(248_320, layers);
        arch.num_layers = layers;
        arch.num_experts = experts;
        arch
    }

    fn unsupported(r: Result<DflashConfig, RealForwardError>) -> String {
        match r {
            Err(RealForwardError::Unsupported(msg)) => msg,
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    #[test]
    fn the_27b_config_parses_to_the_pinned_defaults() {
        // The sidecar and the no-sidecar fallback must agree on the one
        // drafter both describe, or adding the sidecar changes 27B output.
        let parsed = DflashConfig::parse(QWEN38_27B_CONFIG, &trunk(64, 0)).unwrap();
        assert_eq!(parsed, DflashConfig::qwen38_27b());
    }

    #[test]
    fn the_35b_a3b_config_carries_its_own_taps_and_mask() {
        let c = DflashConfig::parse(QWEN36_A3B_CONFIG, &trunk(40, 256)).unwrap();
        assert_eq!(c.aux_layers, vec![1, 6, 11, 16, 22, 27, 32, 37]);
        assert_eq!(c.mask_token, 248_077);
        assert_eq!(c.layers, 6);
        assert_eq!(c.theta, 1e7);
    }

    // `meta-models/Muse-Glimmer-1.5-30B-assistant` (read 2026-12-22).
    const MUSE15_CONFIG: &str = r#"{"dflash_config": {"block_size": 16,
        "mask_token_id": 201818, "target_layer_ids": [1, 13, 25, 37, 49]},
        "num_hidden_layers": 5, "sliding_window": 2048, "is_causal": false,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}}"#;

    #[test]
    fn the_muse_config_carries_its_own_epsilon_and_theta() {
        let c = DflashConfig::parse(MUSE15_CONFIG, &trunk(52, 0)).unwrap();
        assert_eq!((c.rms_eps, c.theta), (1e-5, 5e5));
        assert_eq!(c.residual_eps(), 1e-5 / 64.0);
        assert_eq!(DflashConfig::qwen38_27b().residual_eps(), 1e-6 / 64.0);
        let zero = MUSE15_CONFIG.replace("1e-05", "0");
        let msg = unsupported(DflashConfig::parse(&zero, &trunk(52, 0)));
        assert!(msg.contains("rms_norm_eps"), "{msg}");
    }

    #[test]
    fn a_causal_drafter_is_refused_by_name() {
        let msg = unsupported(DflashConfig::parse(QWEN4_A3B_CONFIG, &trunk(40, 256)));
        assert!(msg.contains("causal"), "{msg}");
    }

    #[test]
    fn taps_past_the_trunk_are_refused() {
        // The 27B drafter's taps reach layer 61; a 40-layer trunk has none
        // there, which is the pairing mistake this check exists for.
        let msg = unsupported(DflashConfig::parse(QWEN38_27B_CONFIG, &trunk(40, 0)));
        assert!(msg.contains("target_layer_ids"), "{msg}");
    }

    #[test]
    fn a_missing_sidecar_defaults_only_on_a_dense_trunk() {
        let dir = std::env::temp_dir().join(format!(
            "dflash-sidecar-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(
            DflashConfig::for_install(&dir, &trunk(64, 0)).unwrap(),
            DflashConfig::qwen38_27b()
        );
        let msg = unsupported(DflashConfig::for_install(&dir, &trunk(40, 256)));
        assert!(msg.contains(DFLASH_CONFIG_SIDECAR), "{msg}");

        std::fs::create_dir_all(dir.join("dflash2")).unwrap();
        std::fs::write(dir.join(DFLASH_CONFIG_SIDECAR), QWEN36_A3B_CONFIG).unwrap();
        let c = DflashConfig::for_install(&dir, &trunk(40, 256)).unwrap();
        assert_eq!(c.mask_token, 248_077);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The verify is refused at the first round on such an install, so every
    /// front end has to hear of it when it asks whether to speculate.
    #[test]
    fn an_moe_install_past_the_batched_ranks_is_blocked_by_name() {
        let index = index_with_drafter_and_int4_trunk();
        let mut arch = trunk(4, 256);
        arch.top_k_experts = 8;
        assert_eq!(dflash_speculation_blocker(&index, &arch, true), None);
        arch.top_k_experts = 10;
        let why = dflash_speculation_blocker(&index, &arch, true).expect("ten ranks");
        assert!(why.contains("10 experts"), "{why}");
    }

    fn index_with_drafter_and_int4_trunk() -> ResidentIndex {
        let int4 = || model_io::ResidentIndexEntry {
            name: String::new(),
            dtype: 4,
            file_offset: 0,
            size_bytes: 0,
            shape: (1, 1, 1, 1),
            scale_offset: 0,
            scale_size: 0,
            bias_offset: 0,
            bias_size: 0,
        };
        let mut entries = std::collections::HashMap::new();
        entries.insert("dflash.fc.weight".to_string(), int4());
        for layer in 0..4 {
            entries.insert(
                prefixed_layer_tensor(TRUNK_PREFIX, layer, "self_attn.q_proj.weight"),
                int4(),
            );
        }
        ResidentIndex {
            header: model_io::ResidentIndexHeader {
                index_size: 0,
                resident_size: 0,
                entry_count: entries.len() as u64,
            },
            entries,
        }
    }

    #[test]
    fn an_moe_install_with_a_drafter_is_not_refused_for_being_moe() {
        let arch = trunk(4, 256);
        let mut entries = std::collections::HashMap::new();
        entries.insert(
            "dflash.fc.weight".to_string(),
            model_io::ResidentIndexEntry {
                name: String::new(),
                dtype: 4,
                file_offset: 0,
                size_bytes: 0,
                shape: (1, 1, 1, 1),
                scale_offset: 0,
                scale_size: 0,
                bias_offset: 0,
                bias_size: 0,
            },
        );
        let index = ResidentIndex {
            header: model_io::ResidentIndexHeader {
                index_size: 0,
                resident_size: 0,
                entry_count: 1,
            },
            entries,
        };
        let msg = dflash_speculation_blocker(&index, &arch, false).unwrap_or_default();
        assert!(!msg.contains(MOE_SPECULATION_BLOCKER_MARKER), "{msg}");
    }
}
