# turbospark-compute

CPU reference mathematical kernels and compute strategy marker type (`ComputeStrategy`). These reference implementations serve as the numerical ground truth against which `crates/gpu` Metal kernels and real hardware dispatches are validated for parity.

Downstream workspace crates import this package via the `compute` alias (`crates/gpu` depends on the plain package name):

```toml
[dependencies]
compute = { package = "turbospark-compute", path = "../compute" }
```

## Purpose & Role

`turbospark-compute` implements portable, unvectorized or reference-vectorized CPU mathematical kernels for all supported model layers, quantization formats, and attention mechanisms. Parity test suites across `crates/gpu` compare GPU buffer outputs directly against the functions defined in this crate.

## Safety

- `#![forbid(unsafe_code)]` is enforced in `lib.rs`.
- No device-specific or platform-locked assembly.
- Depends only on `turbospark-core` (aliased `foundation`). Must not depend on `crates/gpu`, Metal, or any platform-only code.

## Key Modules

- `attention.rs`: CPU reference causal attention, sliding window attention, and sink token attention (`causal_attention_with_sinks`).
- `dash.rs`: Unlimited-OCR-2 decoder routing: page2d RoPE angles, page bookkeeping, and DASH block selection. Host arithmetic the decode flow calls at each layer commit, not only a reference.
- `encoder.rs`: FP32 reference for BERT and XLM-RoBERTa encoder architectures (BGE, Snowflake Arctic Embed): embedding lookup, Post-LN encoder block, CLS pooling, and cosine similarity.
- `gdn.rs`: `GdnReference`, reference implementation of Qwen 3.6 gated-DeltaNet linear attention chain (causal conv + SiLU, per-head q/k RMSNorm, FP32 delta recurrence, gated output norm).
- `gating.rs`: Activation gating operations (`sigmoid_gate_mul`, `sigmoid_scalar_mul`, `split_q_gate`).
- `hyper_connection.rs`: Multi-residual connection mixing and scatter operations used in deep model architectures.
- `inkling2.rs` & `inkling2/forward.rs`: Inkling 2 Mini building blocks (NVFP4/MXFP8 dequant, depth attention, loop controllers). Transcribed from public references, not yet logit-checked against a real checkpoint.
- `kv_quant.rs`: TurboQuant KV-cache codec reference (per-row norm, Randomized Hadamard Transform, Lloyd-Max codebook quantization).
- `kv_quant_attention.rs`: CPU reference causal attention over TurboQuant-compressed K/V cache rows.
- `lamq.rs`: LookAtMyQuant trellis and level weight codes under a Kronecker Hadamard rotation (CPU reference, f64 accumulation).
- `mla.rs`: CPU reference for the `deepseek2` multi-head latent attention (MLA) decode kernels in absorbed form.
- `moe.rs`: Reference mixture-of-experts feed-forward network execution (`run_ffn`).
- `oracle.rs`: FP64 references and the pass rule for kernel oracles (KERN-13).
- `ple.rs`: Per-layer n-gram embedding (PLE) table lookup, dequantization, and dilated depthwise causal convolution.
- `qsa_indexer.rs`: QSA block indexer: block pooling, scoring, and top-k block selection.
- `quant.rs`: INT4 and INT8 affine block quantization, dequantization, and GEMV arithmetic.
- `quant_1bit.rs` & `quant_2bit.rs`: 1-bit and 2-bit (ternary) affine quantization formats matching MLX reference conventions.
- `quant_gguf/`: GGUF block decoders (Q1_0, Q2_0, Q2_K, Q3_K, Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0, TQ1_0, TQ2_0, NVFP4), a few quantizers, and Pearson correlation metrics.
- `quant_gguf_iq.rs`: GGUF importance-quantized codebook reference (IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS).
- `quant_gguf_iq1_narrow.rs` & `quant_gguf_iq1_narrow_tables.rs`: Unsloth fork IQ1_XS, IQ1_XXS, and IQ1_XXXS (ggml ids 64 to 66) and their grid tables.
- `quant_gguf_iq_tables.rs` & `quant_gguf_iq_lowbit_tables.rs`: Precomputed IQ codebook lookup tables.
- `quant_gguf_mxfp4.rs`: GGUF MXFP4 microscopic floating-point quantization reference.
- `quant_mlx.rs`: Bit-exact port of MLX `mx.quantize` affine mode, used by quantize-on-install.
- `rms_norm.rs`: Reference Root Mean Square Normalization with optional learned weight scaling.
- `rope.rs`: Rotary positional embeddings (RoPE), proportional NeoX RoPE, interleaved mRoPE (`mrope_component_selector`, `rope_mrope_interleaved`), and YaRN frequency table generation.
- `sampling.rs`: Logit soft-cap softmax reference (`logit_softcap_softmax`).
- `short_conv.rs`: LFM3 gated short convolution reference.
- `steering.rs`: Directional steering operations on residual streams (`Ablate`, `Add`, `Clamp`, `Renorm`).
- `steering_extract.rs`: Difference-of-means direction extraction and per-layer diagnostics for trait steering.
- `tolerance.rs`: NaN-sticky relative error metrics (`rel_error`, `bounded_rel_error`, `max_abs_diff`) and tolerance comparisons (`Tolerance`).
- `uocr2_tower.rs`: CPU references and host arithmetic for Unlimited-OCR-2's SAM and CLIP towers (`conv2d`, `relpos_attention`, and the per-view-size position tables).
- `vision.rs`: Vision tower reference kernels (LayerNorm, erf and tanh GELUs, 2D RoPE, bidirectional attention).
- `vision_gemma4.rs`: FP32 reference for the Gemma 4 vision tower and its projector, held to mlx-vlm by `tests/gemma4_vision_reference.rs` (`docs/GEMMA4_VISION_PHASE0.md`).
- `whisper.rs`: FP32 reference kernels for the whisper speech family: conv front end, Pre-LN encoder blocks, and incremental decoder with KV cache.
- `wht.rs`: Fast Walsh-Hadamard Transform reference.

## Development & Test Commands

```sh
# Run all tests for turbospark-compute
cargo test -p turbospark-compute

# Portable cross-target check
cargo check --target x86_64-unknown-linux-gnu -p turbospark-compute
```

## Tests

- `tests/kernels.rs`: Validates attention, RMSNorm, RoPE, and standard activation math.
- `tests/kv_quant.rs`: Verifies TurboQuant compression error bounds and Hadamard transforms.
- `tests/quant_1bit.rs` & `tests/quant_2bit.rs`: Validates 1-bit and 2-bit dequantization and GEMV math.
- `tests/quant_gguf.rs`, `tests/quant_gguf_ggml_golden.rs`, `tests/quant_gguf_iq.rs`, `tests/quant_gguf_mxfp4.rs`, `tests/quant_gguf_q1_0.rs`, `tests/quant_gguf_q2_0.rs`, `tests/quant_gguf_q4_0.rs`, `tests/quant_gguf_q5_0.rs`: Validates GGUF and IQ codebook unpacking against reference fixtures.
- `tests/generated/`: Generated oracle fixtures `include!`d by the quantization tests above; regenerate with the generating scripts rather than hand-editing.
- `tests/encoder_reference.rs`: Validates Post-LN transformer encoder math and CLS pooling.
- `tests/vision_reference.rs`: Validates vision patch embedding and 2D spatial RoPE.
- `tests/dash_oracle.rs`: Pins DASH routing and page2d RoPE to mlx-vlm.
- `tests/gemma4_vision_reference.rs`: Pins the Gemma 4 vision reference to mlx-vlm.
- `tests/smoke.rs`: Quick sanity checks across foundational math routines.

## Crate Gotchas

1. **BF16 Conversion NaN Quieting**: `f32_to_bf16` explicitly quiets signaling NaNs rather than allowing round-to-nearest additions to overflow the mantissa into the exponent.
2. **GDN FP16 Rounding Points**: `gdn.rs` rounds to FP16 at four precise points (`conv_out`, normed q/k slices, conv tail rows, output `y`) to reproduce hardware numerics while maintaining FP32 state recurrence.
3. **NaN-Sticky Tolerance Checks**: `tolerance.rs` uses a custom `worst()` fold instead of `f32::max` so that NaN values cannot be masked by `f32::max(NaN, x) == x`.
4. **Precision Over Speed**: Algorithms in this crate prioritize reference correctness over vectorization.
