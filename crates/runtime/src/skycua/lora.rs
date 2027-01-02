//! The policy's LoRA, applied beside the trunk's INT4 matrices on every pass
//! of the fast route. The slow route leaves it out and runs the plain trunk.

use gpu::{LoraFactors, LoraScratch, MetalBuffer, MetalContext, PassEncoder};
use half::bf16;
use model_io::ArchConfig;

use super::policy::{refused, PolicyConfig, TensorReader};
use crate::real_forward_types::RealForwardError;

/// The trunk matrices an adapter can sit beside.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Site {
    Q,
    K,
    V,
    O,
    GdnQkv,
    GdnOut,
    Gate,
    Up,
    Down,
}

impl Site {
    const ATTENTION: [Site; 4] = [Site::Q, Site::K, Site::V, Site::O];
    const GDN: [Site; 2] = [Site::GdnQkv, Site::GdnOut];
    const MLP: [Site; 3] = [Site::Gate, Site::Up, Site::Down];
    const COUNT: usize = 9;

    pub(crate) fn name(self) -> &'static str {
        match self {
            Site::Q => "self_attn.q_proj",
            Site::K => "self_attn.k_proj",
            Site::V => "self_attn.v_proj",
            Site::O => "self_attn.o_proj",
            Site::GdnQkv => "linear_attn.in_proj_qkv",
            Site::GdnOut => "linear_attn.out_proj",
            Site::Gate => "mlp.gate_proj",
            Site::Up => "mlp.up_proj",
            Site::Down => "mlp.down_proj",
        }
    }

    /// `(rows, cols)` of the trunk matrix.
    fn shape(self, arch: &ArchConfig) -> (usize, usize) {
        let hidden = arch.hidden_size as usize;
        let inter = arch.intermediate_size as usize;
        let q = (arch.num_heads * arch.full_head_dim) as usize;
        let kv = (arch.num_full_kv_heads * arch.full_head_dim) as usize;
        let gdn = &arch.linear_attention;
        match self {
            // The output gate shares the query projection.
            Site::Q => (2 * q, hidden),
            Site::K | Site::V => (kv, hidden),
            Site::O => (hidden, q),
            Site::GdnQkv => (gdn.qkv_dim() as usize, hidden),
            Site::GdnOut => (hidden, gdn.value_dim() as usize),
            Site::Gate | Site::Up => (inter, hidden),
            Site::Down => (hidden, inter),
        }
    }

    /// The sites of `layer` an adapter that starts at `start` covers: every
    /// one from there on, and only the full attention before it.
    fn of_layer(layer: usize, linear: bool, start: usize) -> Vec<Site> {
        let mut sites = match linear {
            false => Site::ATTENTION.to_vec(),
            true if layer >= start => Site::GDN.to_vec(),
            true => Vec::new(),
        };
        if layer >= start {
            sites.extend(Site::MLP);
        }
        sites
    }
}

/// `A` then `B` in one BF16 buffer. Narrowing the published FP32 halves the
/// memory and costs less than the FP16 rounding of the activation it adds to.
struct Adapter {
    factors: MetalBuffer,
    rows: usize,
    cols: usize,
}

pub(crate) struct PolicyLora {
    adapters: Vec<[Option<Adapter>; Site::COUNT]>,
    rank: usize,
    scale: f32,
    scratch: LoraScratch,
}

impl PolicyLora {
    pub(crate) fn load(
        tensors: &mut TensorReader<'_>,
        context: &MetalContext,
        arch: &ArchConfig,
        config: &PolicyConfig,
        batch: usize,
    ) -> Result<Self, RealForwardError> {
        let rank = config.lora_rank;
        let (mut max_rows, mut max_cols) = (0, 0);
        let mut adapters = Vec::with_capacity(arch.num_layers as usize);
        for layer in 0..arch.num_layers as usize {
            let linear = arch.layer_is_linear(layer);
            let mut sites: [Option<Adapter>; Site::COUNT] = Default::default();
            for site in Site::of_layer(layer, linear, config.lora_start_layer) {
                let (rows, cols) = site.shape(arch);
                if !LoraFactors::supported(rank, rows, cols) {
                    return Err(refused(format!(
                        "no kernel for a rank {rank} adapter on {rows} x {cols}"
                    )));
                }
                let name = format!(
                    "backbone.base_model.model.model.language_model.layers.{layer}.{}",
                    site.name()
                );
                let factors = context.new_output_buffer((rank * (rows + cols) * 2) as u64);
                let mut offset = 0;
                for (side, shape) in [("A", [rank, cols]), ("B", [rows, rank])] {
                    let values =
                        tensors.take(&format!("{name}.lora_{side}.default.weight"), &shape)?;
                    let bytes: Vec<u8> = values
                        .iter()
                        .flat_map(|x| bf16::from_f32(*x).to_le_bytes())
                        .collect();
                    gpu::write_buffer_bytes(&factors, offset, &bytes);
                    offset += bytes.len();
                }
                (max_rows, max_cols) = (max_rows.max(rows), max_cols.max(cols));
                sites[site as usize] = Some(Adapter {
                    factors,
                    rows,
                    cols,
                });
            }
            adapters.push(sites);
        }
        Ok(Self {
            adapters,
            rank,
            scale: config.lora_alpha / rank as f32,
            scratch: LoraScratch::new(context, batch, rank, max_rows, max_cols),
        })
    }

    /// Adds the site's delta for `batch` rows of `x` to `y`, which the trunk
    /// matrix has just written. Does nothing where the adapter has no site.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode(
        &self,
        context: &mut MetalContext,
        pass: &PassEncoder,
        layer: usize,
        site: Site,
        x: (&MetalBuffer, u64),
        y: (&MetalBuffer, u64),
        batch: usize,
    ) -> Result<(), RealForwardError> {
        let Some(adapter) = &self.adapters[layer][site as usize] else {
            return Ok(());
        };
        let b = (self.rank * adapter.cols * 2) as u64;
        gpu::encode_lora_delta(
            context,
            pass,
            LoraFactors {
                a: (&adapter.factors, 0),
                b: (&adapter.factors, b),
                rank: self.rank,
                rows: adapter.rows,
                cols: adapter.cols,
            },
            x,
            y,
            &self.scratch,
            batch,
            self.scale,
        )
        .map_err(RealForwardError::Gpu)
    }
}
