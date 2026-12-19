# Mistral 5 Decode Flow

## Overview
The `mistral_large5` decode flow for `RealForwardRunner` (Mistral 5 Nano, NemoChonk-Nano-95B-A7B). Each layer reads its input from three residual streams, runs gated DeltaProduct or NoPE multi-query attention, writes back, then does the same for a dense, latent-MoE or absent FFN. Decode runs one token; prompts and speculative verifies run a chunk, bit-identical to it. The checkpoint's multi-token-prediction head drafts when a depth is named.

## Interface
- `RealMistral5State` [state.rs:RealMistral5State]: streams, GDP states, indexer key caches and scratch; `build` validates the arch and every tensor, `reset` zeroes the recurrent state
- `expert_offsets` [state.rs:expert_offsets]: gateless `up`/`down` MXFP4 plane offsets per routed layer
- `produce_real_mistral5` [mod.rs:produce_real_mistral5]: one token, raw f16 logits
- `prefill_chunk_real_mistral5` [prefill.rs:prefill_chunk_real_mistral5]: a prompt chunk, experts read once
- `mistral5_mtp_step`, `verify_real_mistral5`, `mistral5_settle_verify` [mtp.rs:mistral5_mtp_step]: draft a token, verify drafts, keep the accepted rows
- `encode_gdp`, `encode_mqa` [mixer.rs:encode_gdp]: the two mixers, `mixer_x` to `update`
- `encode_crelu2_mlp`, `encode_router`, `select_experts`, `encode_moe` [ffn.rs:encode_moe]: the FFN half

## Invariants
- `shortcut_x` (router and expert input) is read before the mixer writes the streams [mod.rs:read_mixer_inputs]
- The GDP gate multiplies before the norm [mixer.rs:encode_gdp]
- The indexer key is cached on every token; selection starts when the context exceeds `index_top_k`, and at or below it dense attention is the reference result [mixer.rs:encode_indexer]
- `routed_expert_down_proj` is the projection into the latent, `routed_expert_up_proj` the one out of it [ffn.rs:encode_router]
- Cache slots are bound in router rank order, which is reduction order [ffn.rs:select_experts]
- `auto` takes at most 32 cache slots on this family; a named count is kept [expert_cache_policy.rs:cap_for]
- Streams are FP32; parameters without a `.weight` suffix are FP32 (dtype 3) and checked by name [state.rs:fp32_view]
- A token that fails after its first command buffer sets `mid_token`, and only `reset` clears it [mod.rs:produce_real_mistral5]
- The recurrent state is copied per row of a verify and nowhere else, so prefix reuse is continuation only
- The MTP head caches rows made from the trunk's hidden state only; a drafted row is overwritten once the trunk has verified it [mtp.rs:trunk_ran]
- After a verify nothing runs until it settles on how many rows to keep [mod.rs:refuse_mistral5_call]

## Side Effects
- One command buffer per MoE layer plus a final one, each waited on; no Metal buffer is allocated after open
- Expert `pread` streaming, `scratch.routing_w` writes, router histogram, phase counters, KV advance

## Verification
- Run: `cargo test -p turbospark-runtime --test real_forward_mistral5 --test mistral5_mtp`
