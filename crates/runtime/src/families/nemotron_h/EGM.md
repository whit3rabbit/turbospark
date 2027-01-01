# Nemotron-H Decode Flow

## Overview
The `nemotron_h` decode flow for `RealForwardRunner` (Nemotron Labs Cascade 3 30B-A3B). Every layer is `x = x + mixer(rms_norm(x))` with one mixer: Mamba-2, NoPE grouped-query attention, or a gateless sparse MoE with one shared expert. Decode and chunked prefill are one driver. Facts and real-model results: `docs/NEMOTRON_H_PHASE0.md`.

## Interface
- `RealNemotronHState` [state.rs:RealNemotronHState]: recurrent state, carries and scratch; `build` validates the arch and every tensor, `reset` zeroes the recurrent state
- `run_nemotron_h` [mod.rs:run_nemotron_h]: one or more tokens, raw f16 logits for the last when asked
- `prefill_chunk_real_nemotron_h` [mod.rs:prefill_chunk_real_nemotron_h]: a prompt chunk through the same driver
- `encode_mamba2`, `encode_attention` [mixer.rs]: the two sequence mixers
- `encode_router`, `encode_nemotron_h_moe` [ffn.rs]: router, shared expert and routed experts

## Invariants
- A chunk gives the same bits as its tokens one at a time, so a projection needs a multi-row kernel whose rows equal the one-row kernel's [state.rs:projection]
- Attention has no positional encoding; the checkpoint's rope keys reach nothing [mixer.rs:encode_attention]
- The Mamba-2 gate multiplies before the group norm [mixer.rs:encode_mamba2]
- The router selects on score plus bias and weighs by the unbiased score; each row's terms are summed in router rank order [ffn.rs:encode_nemotron_h_moe]
- The Mamba-2 state, its parameters, the router and its bias are FP32, checked by name [state.rs:fp32_view]
- The read-out is stored times `Y_SCALE` and the shared expert squares its input times 2^-`SHARED_SHIFT`; measured peaks set both [state.rs]
- Expert kernels and offsets are chosen per layer, because a GGUF's `down` type differs between layers [state.rs:expert_blobs]
- A pass that fails after its first command buffer sets `mid_token`, and only `reset` clears it
- The recurrent state has no snapshot: a prompt that does not extend the last one is reread

## Side Effects
- Expert `pread` streaming, router histogram, phase counters, KV advance; no Metal buffer is allocated after open

## Verification
- Run: `cargo test -p turbospark-runtime --test real_forward_nemotron_h`
