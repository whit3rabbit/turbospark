# turbospark-gpu

Metal compute device context (`MetalContext`), MSL pipeline state caching, command pass encoders (`PassEncoder`, `CommittedPass`), per-kernel GPU dispatches, persistent KV cache management (`KvCacheManager`), and zero-copy resident weight buffer wrappers (`ResidentGpuWeights`).

Downstream workspace crates import this package via the `gpu` alias:

```toml
[dependencies]
gpu = { package = "turbospark-gpu", path = "../gpu" }
```

## Purpose & Role

`turbospark-gpu` encapsulates all Apple Silicon Metal GPU interaction for the inference engine. It compiles and caches Metal Shading Language (MSL) compute pipelines, binds device buffers, encodes compute command dispatches, and manages GPU-resident memory buffers (such as the persistent KV cache and zero-copy mmap weight allocations).

## Platform Requirements

- **macOS only**: All source code is platform-gated with `#[cfg(target_os = "macos")]`. On non-macOS platforms, this crate compiles to nothing but a `TokenId` re-export.
- Requires a Metal-capable Apple Silicon device (M1/M2/M3/M4) and the Xcode Metal toolchain (`xcrun -sdk macosx metal`) for compiling shaders and running tests.
- M1 and M2 get safer handling from `gpu_policy.rs` (shorter prefill command buffers, precise RoPE, thread limit checks). It has only run on an M4 Max, through `TURBOSPARK_GPU_FAMILY`. Nothing has been measured on an M1 or M2. See [SPLASH_KERNELS.md](../../docs/SPLASH_KERNELS.md).

## Key Modules

- `context/`: `MetalContext` managing `MTLDevice`, `MTLCommandQueue`, static pointer-keyed pipeline caching, and command pass wrappers (`PassEncoder`, `CommittedPass`).
- `kv_cache.rs`, `kv_cache_mem.rs`, `kv_cache_rewind.rs`: `KvCacheManager` managing persistent per-layer Metal KV buffers with sequence rollback/rewind support.
- `kv_quantize.rs` & `kv_quant_tables.rs`: TurboQuant KV cache quantization dispatches, and the read-back to FP16 rows.
- `kv_cache_recent.rs`: The first and most recent rows a quantized Qwen2 cache also holds in FP16, and the one-layer scratch attention reads.
- `attention_decode.rs`: Split-KV causal decode attention dispatch (`chunks_for`, up to 16 splits).
- `attention_indexed.rs` & `attention_tq.rs`: Indexed block attention and TurboQuant quantized attention dispatches.
- `vision.rs` (`shaders/vision.metal`): Vision tower dispatches for the qwen, Gemma 4, and Unlimited-OCR-2 (SAM and CLIP) towers. Projections run on the 64x64 `simdgroup_matrix` FP16 GEMM (`TURBOSPARK_VISION_MMA=0` restores the per-output kernel) and bidirectional attention on a flash-style matrix-unit kernel (`TURBOSPARK_VISION_ATTN_MMA=0` restores the scalar one).
- `moe_decode.rs`: Mixture-of-experts dispatches: router GEMV, phase 1 expert GEMVs, host router wait, and phase 2 down reduction.
- `moe_gguf/`: GGUF format MoE expert GEMV and reduction dispatches.
- `moe_prefill_batch.rs` & `moe_prefill_batch_gguf.rs`: Batched prefill MoE dispatches.
- `rms_norm.rs`: RMSNorm dispatches (`rmsnorm_no_scale`, `rmsnorm_bf16w`, headwise norm).
- `rope.rs`: Rotary positional embedding dispatches (`rope_proportional_neox`, `rope_neox_subdim`, 2D spatial RoPE, YaRN).
- `gdn.rs`, `gdn_shape.rs`, `gdn_state.rs`: Gated-DeltaNet linear attention dispatches (conv, SiLU, delta recurrence, gated norm) and persistent state buffers.
- `dequant_int4_gemv.rs`, `dequant_int8_gemv.rs`, `dequant_int4_batch.rs`, `dequant_int8_batch.rs`: INT4/INT8 affine GEMV and batch GEMM dispatches.
- `dequant_int4_fused.rs`, `dequant_int4_steel.rs`, `dequant_int4_mma8.rs`: fused INT4 FFN chains (gate/up plus activation, down plus residual epilogue), the vendored MLX Steel qmm (prefill only), and the small-M INT4 matrix-unit GEMM for 1 to 8 token rows, which the runtime selects through `TURBOSPARK_INT4_MMA8` (see `docs/INT4_SMALL_M_MMA.md`).
- `dequant_int4_strips.rs`: the same tile, a one-row GEMV and the Steel prefill tile on weights in 64-row strips. No install is stored that way: the runtime rearranges weights at open under `TURBOSPARK_INT4_STRIPS=1` (see `docs/designs/int4-strips.md`).
- `dense_bf16_steel.rs`: dense GEMMs on the same vendored Steel template for the ACE Music V1 Flash DiT: F32 activations against BF16 weights (`Music3Weight::steel_for_f32`) and F32 attention as two GEMMs and a row softmax (`Music3Device::attention_gemm_f32`). Tested by `tests/music3_steel_f32.rs`, timed by `examples/ace_flash_dit_bench.rs`.
- `dequant_1bit_gemv.rs`, `dequant_1bit_gemm_batch.rs`, `dequant_2bit_gemv.rs`, `dequant_2bit_gemm_batch.rs`: 1-bit and 2-bit affine GEMV and speculative verification batch GEMM dispatches.
- `dequant_iq_gemv.rs` & `dequant_q2_k_gemv.rs`: GGUF importance-quantized (IQ) codebook and Q2_K dispatches.
- `dequant_q3_k_gemv.rs`, `dequant_q4_k_gemv.rs`, `dequant_q5_k_gemv.rs`, `dequant_q6_k_gemv.rs`, `dequant_q8_0_gemv.rs`: Standard GGUF k-quant dispatches. Q4_K and Q8_0 each have a wide-load GEMV paired with a batched verify GEMM (`dequant_kquant_gemm_batch.rs`); the pair is the default and `TURBOSPARK_GGUF_KERNEL=current` restores the previous kernels (see Environment switches).
- `dequant_affine_bits.rs`: MLX affine matrices at 3, 5 or 6 bits and group 64 or 128, one row or a batch, from one kernel.
- `dequant_affine_steel.rs`: the Steel prefill tile for 5, 6 and 8-bit affine and Q4_1 matrices. Prefill only, not bit-exact.
- `dequant_ext_gemv.rs` & `dequant_legacy_gemv.rs`: further GGUF block-type GEMV dispatches.
- `lamq.rs`, `moe_inkling2.rs`, `moe_inkling2_lamq.rs`, `inkling2_*.rs`: LookAtMyQuant (`docs/LAMQ.md`) coded GEMVs and the Inkling 2 routed-expert, batched, DSpark drafter, and layer-op dispatches.
- `keep_warm.rs`: opt-in bounded `KeepWarm` thread that re-names resident buffers so macOS keeps their GPU mappings (default off, started by the caller).
- `submit_probe.rs`, `touch.rs`, `launch_count.rs`, `dispatch_profile.rs`, `power_state.rs`: lab and diagnostic probes (command-buffer start delay, idle-stall probes, launch counting, per-dispatch timing) and thermal/low-power state reads. None changes decode output.
- `dflash_conv.rs`: DFlash block drafter grouped dynamic depthwise convolution dispatches.
- `qsa_indexer.rs` & `qsa_indexer_state.rs`: QSA sparse attention indexer dispatches.
- `ple.rs`: Per-layer n-gram embedding table dispatches.
- `minimax_router.rs`: MiniMax FP32 sigmoid router dispatches.
- `hyper_connection.rs`: Multi-stream residual connection dispatches.
- `whisper_conv.rs` & `whisper_encoder.rs`: Metal compute dispatches for Whisper speech-to-text 1D convolution and transformer encoder blocks.
- `moonshine_frontend.rs`: Moonshine speech encoder preprocessing Metal dispatches (conv1d, groupnorm, RoPE, embedding, SwiGLU, tanh).
- `conformer_stream.rs` & `nemotron_diar.rs`: cache-aware streaming Conformer kernels for the Multitalker Parakeet encoder and the Nemotron-3 diarization kernel beyond the whisper f32 set.
- `ane_split.rs` (cargo feature `ane-prefill`, off by default): the Metal half of the ANE+Steel dense prefill split, wrapping Core ML F16 IOSurface planes as resident buffers.
- `resident_metal.rs`: `ResidentGpuWeights` zero-copy `MTLBuffer` creation over memory-mapped weight slices (`newBufferWithBytesNoCopy`).
- `shaders/`: Metal Shading Language sources (`.metal`), one or more per kernel module. `build.rs` compiles them with `-ffast-math`.

## Environment switches

Read once per process unless noted. See `docs/KERNEL_MODES.md` before adding one.

| Variable | Effect |
| --- | --- |
| `TURBOSPARK_GGUF_KERNEL` | `wide` or `current` forces the Q4_K and Q8_0 GEMV and verify GEMM pair together. Unset keeps each format's default (wide for both). Other values warn and act as unset. |
| `TURBOSPARK_ATTN_DECODE_KERNEL` | `barrier` or `gqa` overrides the split-KV decode attention kernel. |
| `TURBOSPARK_GDN_DK128` | `0` restores the runtime-Dk GDN delta kernels. |
| `TURBOSPARK_VISION_MMA`, `TURBOSPARK_VISION_ATTN_MMA` | `0` restores the scalar vision kernels. |
| `TURBOSPARK_METAL_PRECOMPILED` | `1` loads precompiled libraries. |
| `TURBOSPARK_METAL_PRECISE_MATH` | Any value (even `0`) compiles without fast math. |
| `TURBOSPARK_METAL_PIPELINE_CACHE`, `TURBOSPARK_METAL_CACHE_DIR` | `1` enables on-disk pipeline archives (macOS 15+); the directory must not be writable by other users. |
| `TURBOSPARK_DISPATCH_PROFILE`, `TURBOSPARK_LAUNCH_COUNT` | `1` enables per-dispatch timing and launch counting. |

## Development & Test Commands

```sh
# Run all GPU unit and parity tests (macOS only)
cargo test -p turbospark-gpu

# Run a single parity test suite with debug output
cargo test -p turbospark-gpu --test rms_norm_parity -- --nocapture
```

## Tests

This crate keeps its integration test suites in `tests/`, the parity ones comparing GPU kernel outputs against CPU reference calculations in `crates/compute`:
- Quantization parity: `dequant_1bit_gemv_parity.rs`, `dequant_1bit_gemm_parity.rs`, `dequant_2bit_gemv_parity.rs`, `dequant_2bit_gemm_parity.rs`, `dequant_int4_gemv_parity.rs`, `dequant_int4_gemm_parity.rs`, `dequant_int4_fused_parity.rs`, `dequant_int4_mma_parity.rs`, `dequant_int4_mma8_parity.rs`, `dequant_int4_steel_parity.rs`, `dequant_int8_gemv_parity.rs`, `dequant_int8_gemm_parity.rs`, `dequant_iq_gemv_parity.rs`, `dequant_q3_k_gemv_parity.rs`, `dequant_q4_k_gemv_parity.rs`, `dequant_q5_k_gemv_parity.rs`, `dequant_q6_k_gemv_parity.rs`, `dequant_q8_0_gemv_parity.rs`, `dequant_q4_k_wide_parity.rs`, `dequant_q8_0_wide_parity.rs`, `dequant_q8_0_wide_pair_parity.rs`, `lamq_parity.rs`.
- Attention and KV cache: `attention_decode_parity.rs`, `attention_indexed_parity.rs`, `attention_tq_parity.rs`, `attention_sinks.rs`, `attention_swa.rs`, `kv_cache.rs`, `kv_cache_quant.rs`, `kv_quantize_parity.rs`.
- Normalization and activations: `rms_norm_parity.rs`, `rms_norm_grouped_parity.rs`, `rms_norm_rows_as_heads.rs`, `scaled_norm_and_embed.rs`, `unary_activation_parity.rs`, `logit_softmax_parity.rs`.
- Linear attention and MoE: `gdn_parity.rs`, `gdn_conv_dilated_parity.rs`, `gdn_gated_norm_sigmoid_parity.rs`, `gdn_lazy_fold.rs`, `moe_decode.rs`, `moe_gguf_parity.rs`, `moe_prefill_batch_parity.rs`, `moe_prefill_batch_gguf_parity.rs`.
- Speculative decoding: `qwen38_decode_verify_parity.rs` (decode-side against verify-side INT4 kernel forms at real qwen3.8-27B shapes) and `gdn_conv_order_parity.rs` (prefill conv taps summed in decode's order).
- Vision and architecture components: `vision_parity.rs`, `vision_block_parity.rs`, `rope_parity.rs`, `rope_mrope_parity.rs`, `rope_yarn_parity.rs`, `hyper_connection_parity.rs`, `qsa_indexer_parity.rs`, `ple_gate_parity.rs`, `minimax_router.rs`.
- Speech kernels: `whisper_conv_parity.rs`, `whisper_encoder_parity.rs`, `moonshine_frontend_parity.rs`, `conformer_stream_parity.rs`, `nemotron_diar_parity.rs`.

The bench-style suites are `#[ignore]`d and report rather than assert; run them with `--ignored` on a real Metal device (for example `int4_mma8_reg_bench.rs`, `small_n_gemm_bench.rs`, `tree_verify_cost_bench.rs`, `gemv_bandwidth_bench.rs`).

## Crate Gotchas

1. **Address-Keyed Pipeline Cache**: `MetalContext::pipeline` keys its function and pipeline caches on the static shader string's memory address (`&'static str`, not its contents) plus the function name, and then on a `constants_key` byte fingerprint of the function constants. Callers must pass identical `include_str!` static constants, and every function constant a kernel specializes on must be in `constants_key`.
2. **Autorelease Pool Wrapping**: Metal command buffer and encoder allocations create autoreleased objects (~6 KiB per buffer). Tight decode loops must wrap dispatches inside `gpu::autorelease_pool` to avoid memory accumulation.
3. **Threadgroup Limit**: a dispatch asking for more threads per threadgroup than the compiled pipeline allows on this chip is refused. `PassEncoder::commit_and_wait_checked` and `commit_checked` return `GpuError::InvalidInput` without committing; the plain commits panic.
4. **MoE Phase 2 Reduction Top-K**: `moe_phase2_down_reduce_k8` dynamically dispatches up to runtime `top_k` slots (supporting architectures like `qwen4_exp` with `top_k=10`), while standard GGUF MoE kernels require exactly matching slot buffers.
