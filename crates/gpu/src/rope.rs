//! Host-side dispatch for the `rope_proportional_neox` kernel in
//! `shaders/rope.metal` (vendored verbatim from `Metal/Primitives/rope.metal`).
//! This is Gemma 4's proportional-RoPE convention: NeoX pairing `(i,
//! head_dim/2 + i)` across the full head, frequency divisor `head_dim` —
//! the same convention `turbospark_compute::rope_neox` implements, so this
//! dispatch is parity-tested directly against it.
//!
//! `rope.metal` also ships `rope_default_neox` (full-head NeoX, no partial
//! rotation) and `rope_neox_subdim` (Qwen's rotary-dim-windowed variant,
//! frequency divisor = rotary_dim rather than head_dim); neither has a
//! matching `turbospark_compute` reference yet, so only the kernel that does
//! is wired here.

use half::f16;
use metal::{FunctionConstantValues, MTLDataType};

use crate::bytes::{f32_bytes, half_slice_to_le_bytes, read_half_buffer, u32_bytes};
use crate::context::{dispatch_threads_3d, GpuError, MetalContext, PassEncoder};

pub(crate) static SOURCE: &str = include_str!("shaders/rope.metal");

/// `rope.metal`'s kernels declare function constants `FC_ROPE_HEAD_DIM`
/// (50, uint), `FC_ROPE_NUM_HEADS` (51, uint), `FC_ROPE_ROTATED_PAIRS` (52,
/// uint), and `FC_ROPE_USE_FC` (53, bool). Setting `FC_ROPE_USE_FC = false`
/// keeps every kernel on its normal runtime-argument path.
pub(crate) fn unused_function_constants() -> FunctionConstantValues {
    let values = FunctionConstantValues::new();
    let zero: u32 = 0;
    let use_fc = false;
    values.set_constant_value_at_index((&zero as *const u32).cast(), MTLDataType::UInt, 50);
    values.set_constant_value_at_index((&zero as *const u32).cast(), MTLDataType::UInt, 51);
    values.set_constant_value_at_index((&zero as *const u32).cast(), MTLDataType::UInt, 52);
    values.set_constant_value_at_index((&use_fc as *const bool).cast(), MTLDataType::Bool, 53);
    values
}

/// Encoder-level variant of [`rope_proportional_neox`]: rotates `[1,
/// num_heads, head_dim]` halfs in place at `data` (a `(buffer, byte
/// offset)` view — which may sit inside a persistent KV buffer, rotating
/// the K row directly in its cache slot), appended to `pass`.
/// NeoX rope from a precomputed per-pair frequency table, with a magnitude
/// scale on cos and sin -- ROADMAP M5's YaRN.
///
/// `frequencies` holds `rotated_pairs` floats, built once at open by
/// `turbospark_compute::yarn_frequencies`. See the shader for why a scalar
/// theta cannot express this.
#[allow(clippy::too_many_arguments)]
pub fn encode_rope_neox_freqs(
    context: &mut MetalContext,
    pass: &PassEncoder,
    data: (&metal::Buffer, u64),
    position: u32,
    num_heads: u32,
    head_dim: u32,
    rotated_pairs: u32,
    frequencies: (&metal::Buffer, u64),
    mscale: f32,
) -> Result<(), GpuError> {
    let pipeline =
        context.pipeline(SOURCE, "rope_neox_freqs", &unused_function_constants(), b"")?;
    pass.encode_threads_3d(
        &pipeline,
        &[(data.0, 0, data.1), (frequencies.0, 4, frequencies.1)],
        &[
            (u32_bytes(&position), 1),
            (u32_bytes(&head_dim), 2),
            (u32_bytes(&num_heads), 3),
            (u32_bytes(&rotated_pairs), 5),
            (f32_bytes(&mscale), 6),
        ],
        (rotated_pairs.max(1) as u64, num_heads.max(1) as u64, 1),
        (1, 1, 1),
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn encode_rope_proportional_neox(
    context: &mut MetalContext,
    pass: &PassEncoder,
    data: (&metal::Buffer, u64),
    position: u32,
    num_heads: u32,
    head_dim: u32,
    rotated_pairs: u32,
    theta: f32,
) -> Result<(), GpuError> {
    let pipeline = context.pipeline(
        SOURCE,
        "rope_proportional_neox",
        &unused_function_constants(),
        b"",
    )?;
    pass.encode_threads_3d(
        &pipeline,
        &[(data.0, 0, data.1)],
        &[
            (u32_bytes(&position), 1),
            (u32_bytes(&head_dim), 2),
            (u32_bytes(&num_heads), 3),
            (f32_bytes(&theta), 4),
            (u32_bytes(&rotated_pairs), 5),
        ],
        (rotated_pairs.max(1) as u64, num_heads.max(1) as u64, 1),
        (1, 1, 1),
    );
    Ok(())
}

/// [`encode_rope_proportional_neox`] over `rows` contiguous
/// `[num_heads, head_dim]` rows at positions
/// `start_position..start_position + rows`, in one dispatch. Each row is
/// bit-identical to the single-row dispatch at its position.
#[allow(clippy::too_many_arguments)]
pub fn encode_rope_proportional_neox_rows(
    context: &mut MetalContext,
    pass: &PassEncoder,
    data: (&metal::Buffer, u64),
    start_position: u32,
    rows: u32,
    num_heads: u32,
    head_dim: u32,
    rotated_pairs: u32,
    theta: f32,
) -> Result<(), GpuError> {
    let pipeline = context.pipeline(
        SOURCE,
        "rope_proportional_neox_rows",
        &unused_function_constants(),
        b"",
    )?;
    pass.encode_threads_3d(
        &pipeline,
        &[(data.0, 0, data.1)],
        &[
            (u32_bytes(&start_position), 1),
            (u32_bytes(&head_dim), 2),
            (u32_bytes(&num_heads), 3),
            (f32_bytes(&theta), 4),
            (u32_bytes(&rotated_pairs), 5),
        ],
        (
            rotated_pairs.max(1) as u64,
            num_heads.max(1) as u64,
            rows.max(1) as u64,
        ),
        (1, 1, 1),
    );
    Ok(())
}

/// Encoder-level `rope_neox_subdim`: Qwen 3.6's partial RoPE. Rotates only
/// the first `rotary_dim` elements of each head, pairing
/// `(i, rotary_dim/2 + i)` inside that window with frequency divisor
/// `rotary_dim`. Elements at or past `rotary_dim` are untouched -- which is
/// the whole difference from `rope_proportional_neox`, whose pair partner
/// is `head_dim/2` away and whose divisor is `head_dim`.
#[allow(clippy::too_many_arguments)]
pub fn encode_rope_neox_subdim(
    context: &mut MetalContext,
    pass: &PassEncoder,
    data: (&metal::Buffer, u64),
    position: u32,
    num_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    theta: f32,
) -> Result<(), GpuError> {
    // AGENTS.md/CLAUDE.md S8: `GpuError::PipelineCreate` for a shape
    // violation is this crate's existing spelling (`vision.rs`,
    // `gdn_shape.rs::validate`), not a mis-selected variant -- a bad
    // checkpoint should refuse to dispatch, not abort the process.
    if rotary_dim % 2 != 0 {
        return Err(GpuError::PipelineCreate(format!(
            "rope_neox_subdim rotary_dim {rotary_dim} must be even"
        )));
    }
    if rotary_dim > head_dim {
        return Err(GpuError::PipelineCreate(format!(
            "rope_neox_subdim rotary_dim {rotary_dim} cannot exceed head_dim {head_dim}"
        )));
    }
    let pipeline = context.pipeline(
        SOURCE,
        "rope_neox_subdim",
        &unused_function_constants(),
        b"",
    )?;
    pass.encode_threads_3d(
        &pipeline,
        &[(data.0, 0, data.1)],
        &[
            (u32_bytes(&position), 1),
            (u32_bytes(&head_dim), 2),
            (u32_bytes(&num_heads), 3),
            (f32_bytes(&theta), 4),
            (u32_bytes(&rotary_dim), 5),
        ],
        ((rotary_dim / 2).max(1) as u64, num_heads.max(1) as u64, 1),
        (1, 1, 1),
    );
    Ok(())
}

/// [`encode_rope_neox_subdim`] over `rows` contiguous `[num_heads, head_dim]`
/// rows at positions `start_position..start_position + rows`, in one
/// dispatch. Each row is bit-identical to the single-row dispatch at its
/// position (same `apply_neox_pair`, same `float(position)`).
#[allow(clippy::too_many_arguments)]
pub fn encode_rope_neox_subdim_rows(
    context: &mut MetalContext,
    pass: &PassEncoder,
    data: (&metal::Buffer, u64),
    start_position: u32,
    rows: u32,
    num_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    theta: f32,
) -> Result<(), GpuError> {
    if rotary_dim % 2 != 0 || rotary_dim > head_dim {
        return Err(GpuError::PipelineCreate(format!(
            "rope_neox_subdim_rows rotary_dim {rotary_dim} must be even and at most head_dim {head_dim}"
        )));
    }
    let pipeline = context.pipeline(
        SOURCE,
        "rope_neox_subdim_rows",
        &unused_function_constants(),
        b"",
    )?;
    pass.encode_threads_3d(
        &pipeline,
        &[(data.0, 0, data.1)],
        &[
            (u32_bytes(&start_position), 1),
            (u32_bytes(&head_dim), 2),
            (u32_bytes(&num_heads), 3),
            (f32_bytes(&theta), 4),
            (u32_bytes(&rotary_dim), 5),
        ],
        (
            (rotary_dim / 2).max(1) as u64,
            num_heads.max(1) as u64,
            rows.max(1) as u64,
        ),
        (1, 1, 1),
    );
    Ok(())
}

/// Most rows one [`encode_rope_neox_subdim_rows_positions`] call takes.
pub const ROPE_POSITION_ROWS_MAX: usize = 64;

/// [`encode_rope_neox_subdim_rows`] with row `r` rotated at `positions[r]`
/// instead of `start_position + r`: a tree verify rotates each node at its
/// depth. Each row is bit-identical to the single-row dispatch at its
/// position.
#[allow(clippy::too_many_arguments)]
pub fn encode_rope_neox_subdim_rows_positions(
    context: &mut MetalContext,
    pass: &PassEncoder,
    data: (&metal::Buffer, u64),
    positions: &[u32],
    num_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    theta: f32,
) -> Result<(), GpuError> {
    if rotary_dim % 2 != 0 || rotary_dim > head_dim {
        return Err(GpuError::PipelineCreate(format!(
            "rope_neox_subdim_rows_positions rotary_dim {rotary_dim} must be even and at most \
             head_dim {head_dim}"
        )));
    }
    if positions.is_empty() || positions.len() > ROPE_POSITION_ROWS_MAX {
        return Err(GpuError::PipelineCreate(format!(
            "rope_neox_subdim_rows_positions takes 1..={ROPE_POSITION_ROWS_MAX} rows, got {}",
            positions.len()
        )));
    }
    let pipeline = context.pipeline(
        SOURCE,
        "rope_neox_subdim_rows_positions",
        &unused_function_constants(),
        b"",
    )?;
    let table: Vec<u8> = positions.iter().flat_map(|p| p.to_le_bytes()).collect();
    pass.encode_threads_3d(
        &pipeline,
        &[(data.0, 0, data.1)],
        &[
            (&table[..], 1),
            (u32_bytes(&head_dim), 2),
            (u32_bytes(&num_heads), 3),
            (f32_bytes(&theta), 4),
            (u32_bytes(&rotary_dim), 5),
        ],
        (
            (rotary_dim / 2).max(1) as u64,
            num_heads.max(1) as u64,
            positions.len() as u64,
        ),
        (1, 1, 1),
    );
    Ok(())
}

/// Encoder-level `rope_mrope_interleaved`: Qwen 3.8's interleaved mRoPE
/// (ROADMAP M-V5). [`encode_rope_neox_subdim`]'s element set and frequency
/// divisor, with each pair's position chosen from `(t, h, w)` by the
/// reference's own selector.
///
/// **At `t == h == w` this dispatch is BIT-IDENTICAL to
/// [`encode_rope_neox_subdim`] at that position**, because the two kernels
/// share `apply_neox_pair` and the selector then picks the same number for
/// every pair. That is what keeps a mixed prompt's TEXT tokens byte-exact
/// against the engine that shipped before vision, so the trunk dispatches
/// this one only where the three actually diverge.
///
/// `section` is `mrope_section` from the checkpoint's `text_config`
/// (`VisionConfig::mrope_section`); its first entry is unused, `t` being the
/// component a pair falls back to.
#[allow(clippy::too_many_arguments)]
pub fn encode_rope_mrope_interleaved(
    context: &mut MetalContext,
    pass: &PassEncoder,
    data: (&metal::Buffer, u64),
    positions: (u32, u32, u32),
    num_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    section: (u32, u32, u32),
    theta: f32,
) -> Result<(), GpuError> {
    // AGENTS.md/CLAUDE.md S8: see `encode_rope_neox_subdim`'s identical pair.
    if rotary_dim % 2 != 0 {
        return Err(GpuError::PipelineCreate(format!(
            "rope_mrope_interleaved rotary_dim {rotary_dim} must be even"
        )));
    }
    if rotary_dim > head_dim {
        return Err(GpuError::PipelineCreate(format!(
            "rope_mrope_interleaved rotary_dim {rotary_dim} cannot exceed head_dim {head_dim}"
        )));
    }
    let pipeline = context.pipeline(
        SOURCE,
        "rope_mrope_interleaved",
        &unused_function_constants(),
        b"",
    )?;
    let (pos_t, pos_h, pos_w) = positions;
    let (_section_t, section_h, section_w) = section;
    pass.encode_threads_3d(
        &pipeline,
        &[(data.0, 0, data.1)],
        &[
            (u32_bytes(&pos_t), 1),
            (u32_bytes(&head_dim), 2),
            (u32_bytes(&num_heads), 3),
            (f32_bytes(&theta), 4),
            (u32_bytes(&rotary_dim), 5),
            (u32_bytes(&pos_h), 6),
            (u32_bytes(&pos_w), 7),
            (u32_bytes(&section_h), 8),
            (u32_bytes(&section_w), 9),
        ],
        ((rotary_dim / 2).max(1) as u64, num_heads.max(1) as u64, 1),
        (1, 1, 1),
    );
    Ok(())
}

/// [`encode_rope_mrope_interleaved`] over `positions.len()` contiguous
/// `[num_heads, head_dim]` rows, row `r` rotated at its own `(t, h, w)`, in
/// one dispatch. Each row is bit-identical to the single-row dispatch at its
/// triple (same selector, same `apply_neox_pair`), so a row with
/// `t == h == w` is bit-identical to [`encode_rope_neox_subdim`] at `t`.
/// At most [`ROPE_POSITION_ROWS_MAX`] rows: the table rides `setBytes`.
#[allow(clippy::too_many_arguments)]
pub fn encode_rope_mrope_interleaved_rows(
    context: &mut MetalContext,
    pass: &PassEncoder,
    data: (&metal::Buffer, u64),
    positions: &[(u32, u32, u32)],
    num_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    section: (u32, u32, u32),
    theta: f32,
) -> Result<(), GpuError> {
    if rotary_dim % 2 != 0 || rotary_dim > head_dim {
        return Err(GpuError::PipelineCreate(format!(
            "rope_mrope_interleaved_rows rotary_dim {rotary_dim} must be even and at most \
             head_dim {head_dim}"
        )));
    }
    if positions.is_empty() || positions.len() > ROPE_POSITION_ROWS_MAX {
        return Err(GpuError::PipelineCreate(format!(
            "rope_mrope_interleaved_rows takes 1..={ROPE_POSITION_ROWS_MAX} rows, got {}",
            positions.len()
        )));
    }
    let pipeline = context.pipeline(
        SOURCE,
        "rope_mrope_interleaved_rows",
        &unused_function_constants(),
        b"",
    )?;
    let table: Vec<u8> = positions
        .iter()
        .flat_map(|&(t, h, w)| [t, h, w])
        .flat_map(|p| p.to_le_bytes())
        .collect();
    let (_section_t, section_h, section_w) = section;
    pass.encode_threads_3d(
        &pipeline,
        &[(data.0, 0, data.1)],
        &[
            (&table[..], 1),
            (u32_bytes(&head_dim), 2),
            (u32_bytes(&num_heads), 3),
            (f32_bytes(&theta), 4),
            (u32_bytes(&rotary_dim), 5),
            (u32_bytes(&section_h), 8),
            (u32_bytes(&section_w), 9),
        ],
        (
            (rotary_dim / 2).max(1) as u64,
            num_heads.max(1) as u64,
            positions.len() as u64,
        ),
        (1, 1, 1),
    );
    Ok(())
}

/// Encoder-level `rope_mrope_chunked`: Qwen2-VL and Qwen2.5-VL's mRoPE, where
/// `section` splits the rotary pairs into three contiguous runs (t, then h,
/// then w) instead of interleaving them. At `t == h == w` this is
/// bit-identical to [`encode_rope_neox_subdim`] for the same reason the
/// interleaved dispatch is: both end in `apply_neox_pair`.
///
/// `section` is `rope_scaling.mrope_section` and must sum to `rotary_dim / 2`
/// (16 + 24 + 24 = 64 at head_dim 128), which is checked here: a mismatched
/// split leaves pairs on the w stream that the checkpoint assigned elsewhere.
#[allow(clippy::too_many_arguments)]
pub fn encode_rope_mrope_chunked(
    context: &mut MetalContext,
    pass: &PassEncoder,
    data: (&metal::Buffer, u64),
    positions: (u32, u32, u32),
    num_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    section: (u32, u32, u32),
    theta: f32,
) -> Result<(), GpuError> {
    if rotary_dim % 2 != 0 {
        return Err(GpuError::PipelineCreate(format!(
            "rope_mrope_chunked rotary_dim {rotary_dim} must be even"
        )));
    }
    if rotary_dim > head_dim {
        return Err(GpuError::PipelineCreate(format!(
            "rope_mrope_chunked rotary_dim {rotary_dim} cannot exceed head_dim {head_dim}"
        )));
    }
    let (section_t, section_h, section_w) = section;
    if section_t + section_h + section_w != rotary_dim / 2 {
        return Err(GpuError::PipelineCreate(format!(
            "rope_mrope_chunked sections {section_t}+{section_h}+{section_w} must sum to \
             rotary_dim / 2 = {}",
            rotary_dim / 2
        )));
    }
    let pipeline = context.pipeline(
        SOURCE,
        "rope_mrope_chunked",
        &unused_function_constants(),
        b"",
    )?;
    let (pos_t, pos_h, pos_w) = positions;
    pass.encode_threads_3d(
        &pipeline,
        &[(data.0, 0, data.1)],
        &[
            (u32_bytes(&pos_t), 1),
            (u32_bytes(&head_dim), 2),
            (u32_bytes(&num_heads), 3),
            (f32_bytes(&theta), 4),
            (u32_bytes(&rotary_dim), 5),
            (u32_bytes(&pos_h), 6),
            (u32_bytes(&pos_w), 7),
            (u32_bytes(&section_t), 8),
            (u32_bytes(&section_h), 9),
        ],
        ((rotary_dim / 2).max(1) as u64, num_heads.max(1) as u64, 1),
        (1, 1, 1),
    );
    Ok(())
}

/// Whole-buffer [`encode_rope_mrope_interleaved`], for parity fixtures that
/// have no pass of their own. Mirrors [`rope_proportional_neox`]'s shape:
/// every token takes the same triple, which is the single-position decode
/// call the kernel is built for.
#[allow(clippy::too_many_arguments)]
pub fn rope_mrope_interleaved(
    context: &mut MetalContext,
    data: &[f16],
    positions: (u32, u32, u32),
    num_tokens: u32,
    num_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    section: (u32, u32, u32),
    theta: f32,
) -> Result<Vec<f16>, GpuError> {
    assert!(rotary_dim % 2 == 0, "rotary_dim must be even");
    assert!(rotary_dim <= head_dim, "rotary_dim cannot exceed head_dim");
    let data_bytes = half_slice_to_le_bytes(data);
    let buffer = context.new_buffer_with_data(&data_bytes);

    let pipeline = context.pipeline(
        SOURCE,
        "rope_mrope_interleaved",
        &unused_function_constants(),
        b"",
    )?;
    let (pos_t, pos_h, pos_w) = positions;
    let (_section_t, section_h, section_w) = section;
    dispatch_threads_3d(
        context,
        &pipeline,
        &[(&buffer, 0)],
        &[
            (u32_bytes(&pos_t), 1),
            (u32_bytes(&head_dim), 2),
            (u32_bytes(&num_heads), 3),
            (f32_bytes(&theta), 4),
            (u32_bytes(&rotary_dim), 5),
            (u32_bytes(&pos_h), 6),
            (u32_bytes(&pos_w), 7),
            (u32_bytes(&section_h), 8),
            (u32_bytes(&section_w), 9),
        ],
        (
            (rotary_dim / 2).max(1) as u64,
            num_heads.max(1) as u64,
            num_tokens.max(1) as u64,
        ),
        (1, 1, 1),
    );

    Ok(read_half_buffer(&buffer, data.len()))
}

/// Whole-buffer [`encode_rope_neox_subdim`], the reference arm of the
/// degenerate-equivalence case in `tests/rope_mrope_parity.rs`. That
/// assertion is BIT equality, so it has to run the real kernel rather than a
/// CPU restatement of it.
#[allow(clippy::too_many_arguments)]
pub fn rope_neox_subdim(
    context: &mut MetalContext,
    data: &[f16],
    position: u32,
    num_tokens: u32,
    num_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    theta: f32,
) -> Result<Vec<f16>, GpuError> {
    assert!(rotary_dim % 2 == 0, "rotary_dim must be even");
    assert!(rotary_dim <= head_dim, "rotary_dim cannot exceed head_dim");
    let data_bytes = half_slice_to_le_bytes(data);
    let buffer = context.new_buffer_with_data(&data_bytes);

    let pipeline = context.pipeline(
        SOURCE,
        "rope_neox_subdim",
        &unused_function_constants(),
        b"",
    )?;
    dispatch_threads_3d(
        context,
        &pipeline,
        &[(&buffer, 0)],
        &[
            (u32_bytes(&position), 1),
            (u32_bytes(&head_dim), 2),
            (u32_bytes(&num_heads), 3),
            (f32_bytes(&theta), 4),
            (u32_bytes(&rotary_dim), 5),
        ],
        (
            (rotary_dim / 2).max(1) as u64,
            num_heads.max(1) as u64,
            num_tokens.max(1) as u64,
        ),
        (1, 1, 1),
    );

    Ok(read_half_buffer(&buffer, data.len()))
}

/// Applies Gemma 4's proportional NeoX RoPE in place, dispatched on the
/// GPU via `rope_proportional_neox`. `data` is `[num_tokens, num_heads,
/// head_dim]`; every token uses the same `position` (matching the single-
/// position decode-step call shape the kernel is built for).
#[allow(clippy::too_many_arguments)]
pub fn rope_proportional_neox(
    context: &mut MetalContext,
    data: &[f16],
    position: u32,
    num_tokens: u32,
    num_heads: u32,
    head_dim: u32,
    rotated_pairs: u32,
    theta: f32,
) -> Result<Vec<f16>, GpuError> {
    let data_bytes = half_slice_to_le_bytes(data);
    let buffer = context.new_buffer_with_data(&data_bytes);

    let pipeline = context.pipeline(
        SOURCE,
        "rope_proportional_neox",
        &unused_function_constants(),
        b"",
    )?;
    dispatch_threads_3d(
        context,
        &pipeline,
        &[(&buffer, 0)],
        &[
            (u32_bytes(&position), 1),
            (u32_bytes(&head_dim), 2),
            (u32_bytes(&num_heads), 3),
            (f32_bytes(&theta), 4),
            (u32_bytes(&rotated_pairs), 5),
        ],
        (
            rotated_pairs.max(1) as u64,
            num_heads.max(1) as u64,
            num_tokens.max(1) as u64,
        ),
        (1, 1, 1),
    );

    Ok(read_half_buffer(&buffer, data.len()))
}
