//! The two token mixers. Both read `state.mixer_x` and leave `hidden` halfs in
//! `carry.update`.

use super::state::INDEXER_NORM_EPS;
use super::LayerEncoder;
use crate::kv_write::encode_attention_any;
use crate::real_forward::RealForwardError;

/// Gated DeltaProduct, per token:
///
/// ```text
/// [q|k|v|gate] = wqkv_gate x
/// [q|k|v]      = silu(causal_conv([q|k|v]))          # tail advances
/// [decay|beta] = w_decay_beta x                      # x, not the conv output
/// q, k         = l2(q) * Dk^-0.5, l2(k)
/// S, y         = H delta-rule steps                  # S advances
/// out          = o_proj(rms_group(y * silu(gate)) * o_norm)
/// ```
///
/// The gate multiplies BEFORE the norm (Mamba2 order). Gated DeltaNet norms
/// first, and the two are equally fluent.
pub(super) fn encode_gdp(enc: &mut LayerEncoder<'_>) -> Result<(), RealForwardError> {
    let state = enc.state;
    let gdp = state.gdp;
    let layer = enc.layer;
    let name = |suffix: &str| state.tensor(layer, &format!("self_attn.{suffix}"));
    let (s, tail) = state.gdp_state[enc.layer]
        .as_ref()
        .expect("a GDP layer has recurrent state");
    let channels = gdp.qkv_dim() as usize;
    let value_dim = gdp.value_dim() as usize;
    let heads = gdp.num_heads as usize;

    let rows = enc.rows as u32;
    // The rows' gates follow all their q/k/v, so each half is contiguous. At
    // one row that is the matrix's own output layout: one dispatch.
    let gate = (&state.qkv_gate, (enc.rows * channels * 2) as u64);
    let (wqkv, shape) = (name("wqkv_gate.weight"), (channels + value_dim, enc.hidden));
    let x = (&state.mixer_x, 0);
    if enc.rows == 1 {
        enc.gemv(&wqkv, shape, &state.mixer_x, &state.qkv_gate)?;
    } else {
        enc.gemv_slice(&wqkv, shape, (0, channels), x, (&state.qkv_gate, 0))?;
        enc.gemv_slice(&wqkv, shape, (channels, value_dim), x, gate)?;
    }
    enc.gemv(
        &name("w_decay_beta.weight"),
        (gdp.gate_dim() as usize, enc.hidden),
        &state.mixer_x,
        &state.decay_beta,
    )?;
    let conv_w = enc.bf16(&name("conv1d.weight"), channels * state.conv_taps as usize)?;
    let a_log = enc.fp32(&name("A_log"), heads)?;
    let dt_bias = enc.fp32(&name("dt_bias"), heads)?;
    let o_norm = enc.bf16(&name("o_norm.weight"), value_dim)?;
    if enc.carry.capture_rows > 0 {
        encode_recurrence_capturing(enc, [conv_w, a_log, dt_bias])?;
        return encode_gdp_out(enc, gate, o_norm);
    }
    let (tail, qkv, out) = ((tail, 0), (&state.qkv_gate, 0), (&state.conv_out, 0));
    if enc.rows == 1 {
        gpu::encode_gdp_conv_decode(
            enc.context,
            enc.pass,
            gdp,
            state.conv_taps,
            tail,
            qkv,
            conv_w,
            out,
        )
    } else {
        gpu::encode_gdp_conv_rows(
            enc.context,
            enc.pass,
            gdp,
            state.conv_taps,
            tail,
            qkv,
            conv_w,
            out,
            rows,
        )
    }
    .map_err(RealForwardError::Gpu)?;
    gpu::encode_gdp_qk_l2_norm(enc.context, enc.pass, gdp, out, rows)
        .map_err(RealForwardError::Gpu)?;
    gpu::encode_gdp_delta_step(
        enc.context,
        enc.pass,
        gdp,
        (&state.conv_out, 0),
        (&state.decay_beta, 0),
        a_log,
        dt_bias,
        (s, 0),
        (&state.gdp_y, 0),
        rows,
    )
    .map_err(RealForwardError::Gpu)?;
    encode_gdp_out(enc, gate, o_norm)
}

/// The conv and the delta rule a row at a time, keeping the recurrent state
/// each row but the last leaves. The same bits as the batched pair.
fn encode_recurrence_capturing(
    enc: &mut LayerEncoder<'_>,
    [conv_w, a_log, dt_bias]: [(&gpu::MetalBuffer, u64); 3],
) -> Result<(), RealForwardError> {
    let state = enc.state;
    let gdp = state.gdp;
    let channels = u64::from(gdp.qkv_dim()) * 2;
    let (s, tail) = state.gdp_state[enc.layer]
        .as_ref()
        .expect("a GDP layer has recurrent state");
    let mtp = state.mtp.as_deref().expect("only a verify captures");
    let captured = &mtp.captured[..enc.carry.capture_rows];
    for row in 0..enc.rows {
        let at = row as u64;
        let conv = (&state.conv_out, at * channels);
        gpu::encode_gdp_conv_decode(
            enc.context,
            enc.pass,
            gdp,
            state.conv_taps,
            (tail, 0),
            (&state.qkv_gate, at * channels),
            conv_w,
            conv,
        )
        .map_err(RealForwardError::Gpu)?;
        gpu::encode_gdp_qk_l2_norm(enc.context, enc.pass, gdp, conv, 1)
            .map_err(RealForwardError::Gpu)?;
        gpu::encode_gdp_delta_step(
            enc.context,
            enc.pass,
            gdp,
            conv,
            (&state.decay_beta, at * u64::from(gdp.gate_dim()) * 2),
            a_log,
            dt_bias,
            (s, 0),
            (&state.gdp_y, at * u64::from(gdp.value_dim()) * 2),
            1,
        )
        .map_err(RealForwardError::Gpu)?;
        // The last row's state is the live one.
        let Some(kept) = captured.get(enc.first + row) else {
            continue;
        };
        let (kept_s, kept_tail) = kept[enc.layer]
            .as_ref()
            .expect("captured rows mirror the live state");
        for (from, to) in [(s, kept_s), (tail, kept_tail)] {
            gpu::encode_copy_u32(enc.context, enc.pass, (from, 0), (to, 0), from.length())
                .map_err(RealForwardError::Gpu)?;
        }
    }
    Ok(())
}

/// `o_proj(rms_group(y * silu(gate)) * o_norm)` into `carry.update`.
fn encode_gdp_out(
    enc: &mut LayerEncoder<'_>,
    gate: (&gpu::MetalBuffer, u64),
    o_norm: (&gpu::MetalBuffer, u64),
) -> Result<(), RealForwardError> {
    let state = enc.state;
    let gdp = state.gdp;
    let value_dim = gdp.value_dim() as usize;
    gpu::encode_gdp_gated_norm(
        enc.context,
        enc.pass,
        (&state.gdp_y, 0),
        gate,
        o_norm,
        (&state.gdp_y, 0),
        value_dim as u32,
        gdp.value_head_dim,
        state.rms_eps,
        enc.rows as u32,
    )
    .map_err(RealForwardError::Gpu)?;
    let update = enc.update();
    enc.gemv_at(
        &state.tensor(enc.layer, "self_attn.o_proj.weight"),
        (enc.hidden, value_dim),
        (&state.gdp_y, 0),
        update,
    )
}

/// Multi-query attention with no positional encoding and no q/k norm. Dense
/// while the context fits the indexer's budget; past it, each token attends to
/// the `index_top_k` keys the indexer scores highest. At or below the budget
/// dense is what the reference computes, not a stand-in for the sparse path.
pub(super) fn encode_mqa(
    enc: &mut LayerEncoder<'_>,
    position: usize,
) -> Result<(), RealForwardError> {
    let (kv, scratch) = (enc.kv, enc.scratch);
    let state = enc.state;
    let arch = enc.arch;
    let layer = enc.layer;
    let (heads, kv_heads) = (arch.num_heads as u32, arch.num_full_kv_heads as u32);
    let head_dim = arch.full_head_dim as u32;
    let q_dim = (heads * head_dim) as usize;
    let kv_dim = (kv_heads * head_dim) as usize;
    let scale = arch.attention_scale as f32;

    // One packed matrix, three targets: the K and V rows are projected
    // straight into their cache slots.
    let qkv = state.tensor(layer, "self_attn.qkv_proj.weight");
    let shape = (q_dim + 2 * kv_dim, enc.hidden);
    let queries = (&state.attn_q, 0);
    enc.gemv_slice(&qkv, shape, (0, q_dim), (&state.mixer_x, 0), queries)?;

    // A row attends to the cache up to itself, so the rows after it being
    // there already changes nothing.
    encode_mqa_cache(enc, position)?;
    encode_indexer_query(enc, position)?;
    let (k_buf, v_buf) = (kv.k_slot(layer, position).0, kv.v_slot(layer, position).0);
    for row in 0..enc.rows {
        let seq_len = position + row + 1;
        let at = (row * q_dim * 2) as u64;
        let (q, out) = ((&state.attn_q, at), (&state.attn_out, at));
        if seq_len > arch.mistral5.index_top_k as usize {
            encode_key_selection(enc, row, seq_len)?;
            gpu::encode_attention_decode_indexed_from_count(
                enc.context,
                enc.pass,
                q,
                k_buf,
                v_buf,
                (&state.index_positions, 0),
                (&state.index_count, 0),
                arch.mistral5.index_top_k as u32,
                &scratch.attn,
                out,
                head_dim,
                heads,
                kv_heads,
                scale,
            )
            .map_err(RealForwardError::Gpu)?;
        } else {
            encode_attention_any(
                enc.context,
                enc.pass,
                q,
                kv,
                scratch,
                out,
                layer,
                seq_len - 1,
                head_dim,
                heads,
                kv_heads,
                seq_len as u32,
                0,
                0,
                scale,
                None,
            )?;
        }
    }
    let update = enc.update();
    enc.gemv_at(
        &state.tensor(layer, "self_attn.o_proj.weight"),
        (enc.hidden, q_dim),
        (&state.attn_out, 0),
        update,
    )
}

/// Everything later tokens read of these rows: K, V and the indexer key. All
/// three come from the mixer's input alone, so a row can be cached without
/// attending.
///
/// The key is cached on every token: the first sparse step scores all of them.
pub(super) fn encode_mqa_cache(
    enc: &mut LayerEncoder<'_>,
    position: usize,
) -> Result<(), RealForwardError> {
    let (kv, state, layer) = (enc.kv, enc.state, enc.layer);
    let arch = enc.arch;
    let q_dim = (arch.num_heads * arch.full_head_dim) as usize;
    let kv_dim = (arch.num_full_kv_heads * arch.full_head_dim) as usize;
    let qkv = state.tensor(layer, "self_attn.qkv_proj.weight");
    let shape = (q_dim + 2 * kv_dim, enc.hidden);
    let last = position + enc.rows - 1;
    let (k_buf, k_off) = kv.k_slot(layer, position);
    let (v_buf, v_off) = kv.v_slot(layer, position);
    let span = (enc.rows - 1) * kv_dim * 2;
    if kv.k_slot(layer, last).1 != k_off + span || kv.v_slot(layer, last).1 != v_off + span {
        return Err(RealForwardError::Unsupported(format!(
            "mistral_large5 layer {layer}: cache rows {position}..={last} are not contiguous"
        )));
    }
    let x = (&state.mixer_x, 0);
    let (k, v) = ((q_dim, kv_dim), (q_dim + kv_dim, kv_dim));
    enc.gemv_slice(&qkv, shape, k, x, (k_buf, k_off as u64))?;
    enc.gemv_slice(&qkv, shape, v, x, (v_buf, v_off as u64))?;

    let dim = arch.mistral5.index_head_dim as usize;
    let name = |suffix: &str| state.tensor(layer, &format!("self_attn.indexer.{suffix}"));
    let key = (index_keys(state, layer), (position * dim * 2) as u64);
    enc.gemv_at(&name("wk.weight"), (dim, enc.hidden), x, key)?;
    enc.layer_norm(&name("k_norm"), key, key, dim, INDEXER_NORM_EPS)
}

/// Once any row is past the budget, projects the queries
/// [`encode_key_selection`] scores with.
fn encode_indexer_query(
    enc: &mut LayerEncoder<'_>,
    position: usize,
) -> Result<(), RealForwardError> {
    let state = enc.state;
    let m = &enc.arch.mistral5;
    let (heads, dim) = (m.index_n_heads as usize, m.index_head_dim as usize);
    let layer = enc.layer;
    let name = |suffix: &str| state.tensor(layer, &format!("self_attn.indexer.{suffix}"));
    if position + enc.rows <= m.index_top_k as usize {
        return Ok(());
    }

    enc.layer_norm(
        &name("q_input_norm"),
        (&state.mixer_x, 0),
        (&state.index_x, 0),
        enc.hidden,
        INDEXER_NORM_EPS,
    )?;
    enc.gemv(
        &name("wq_b.weight"),
        (heads * dim, enc.hidden),
        &state.index_x,
        &state.index_q,
    )?;
    // The head weights read the UN-normed mixer input.
    enc.gemv(
        &name("weights_proj.weight"),
        (heads, enc.hidden),
        &state.mixer_x,
        &state.index_w,
    )
}

/// Picks the `index_top_k` of the first `seq_len` positions that `row` of the
/// block attends to.
fn encode_key_selection(
    enc: &mut LayerEncoder<'_>,
    row: usize,
    seq_len: usize,
) -> Result<(), RealForwardError> {
    let state = enc.state;
    let m = &enc.arch.mistral5;
    let (heads, dim) = (m.index_n_heads as usize, m.index_head_dim as usize);
    gpu::encode_dsa_score_keys(
        enc.context,
        enc.pass,
        (&state.index_q, (row * heads * dim * 2) as u64),
        (index_keys(state, enc.layer), 0),
        (&state.index_w, (row * heads * 2) as u64),
        (&state.index_scores, 0),
        heads as u32,
        dim as u32,
        seq_len as u32,
        ((dim * heads) as f32).powf(-0.5),
    )
    .map_err(RealForwardError::Gpu)?;
    gpu::encode_qsa_topk_positions_radix(
        enc.context,
        enc.pass,
        &state.index_scores,
        &state.index_positions,
        &state.index_count,
        &state.index_status,
        seq_len as u32,
        seq_len as u32,
        m.index_top_k as u32,
        1,
    )
    .map_err(RealForwardError::Gpu)
}

fn index_keys(state: &super::RealMistral5State, layer: usize) -> &gpu::MetalBuffer {
    state.index_keys[layer]
        .as_ref()
        .expect("a full-attention layer has an indexer key cache")
}
