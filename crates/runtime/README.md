# turbospark-runtime

Raw-completion prefill and decode generation loops (`run_raw_completion`, `run_raw_completion_chunked`), `LogitProducer` trait definition, `ScriptedLogitProducer` test mock, and `RealForwardRunner` GPU forward-pass engine (macOS).

Downstream workspace crates import this package via the `runtime` alias:

```toml
[dependencies]
runtime = { package = "turbospark-runtime", path = "../runtime" }
```

## Purpose & Role

`turbospark-runtime` is the central execution engine of the workspace. It binds tokenization, KV cache management, model forward passes, candidate token selection, and streaming detokenization into a unified generation pipeline. On macOS with Apple Silicon, `RealForwardRunner` orchestrates GPU compute dispatches for all supported model architectures.

## Safety

- `#![forbid(unsafe_code)]` is enforced in `lib.rs`.
- Zero raw pointer manipulation or unchecked buffer casts.

## Key Modules

- `producer.rs`: `LogitProducer` trait definition and `ScriptedLogitProducer` deterministic test mock.
- `raw_completion.rs` & `raw_completion_chunked.rs`: Generation loop drivers orchestrating prefill chunking, step-by-step decode, stop token matching, and streaming callbacks.
- `real_forward.rs`: `RealForwardRunner` struct definition, execution lifecycle, and dispatch routing.
- `real_forward_open.rs`: Model open routines mapping `.gturbo` weight files and initializing device contexts.
- `real_forward_init.rs`: Architecture baseline validation, weight buffer binding, and expert streamer setup.
- `real_forward_api.rs` & `real_forward_traits.rs`: Public API abstractions for single-token decode and multi-token prefill.
- `real_forward_dispatch.rs` & `real_forward_dispatch_moe.rs`: Metal kernel dispatch orchestrators (`encode_gemv_any`, `encode_embed_any`, `encode_moe_phase1_any`, `encode_moe_phase2_any`).
- `real_forward_layout.rs`: Quantization dtype translation, block sizes, and MoE blob offset calculations.
- `moe_prefill_pipeline.rs`: Routed-expert prefill pipelining shared by the MoE chunked drivers: host route encoding, expert-union sub-batching, and slot-cache `pread` overlap.
- `real_forward_rollback.rs`: Atomic rollback of KV cache and recurrent state for speculative rejection.
- `real_forward_types.rs`: `RealForwardError`, `PhaseCounters`, `dispatch_profile_report`, and `DecodeScratch`.
- `real_forward_vision_api.rs` & `vision/`: Vision tower forward pass dispatches and multimodal token injection. `vision/gemma4.rs` is the Gemma 4 tower and `vision/unlimited_ocr2.rs` the SAM + CLIP tower, each a sibling of the qwen tower; `families/gemma4/vision_prefill.rs` handles Gemma 4 image spans in chunked prefill.
- `unlimited_ocr2_reader.rs` & `families/unlimited_ocr2/`: Document reading with Unlimited-OCR-2 on Metal (page layout, towers, prefill, greedy decode with a 35-gram no-repeat) behind `turbospark-ocr` and `ts_ocr_*`, over a DeepSeek-V2-shaped MoE decoder with DASH block-sparse attention.
- `families/qwen4/batched.rs` & `moe_batch.rs`: Opt-in multi-row prefill seams for `qwen4_exp` (`TURBOSPARK_BATCHED_GEMV`, `TURBOSPARK_ROUTED_BATCH`).
- `families/`: Dedicated per-architecture forward flows:
  - `deepseek2/`: DeepSeek V2 multi-head latent attention plus fine-grained MoE with a fused shared expert.
  - `flint/`: Recursive Flint flow: learned attention sinks, per-head QK norm before RoPE, NoPE by layer mask, an INT8 sigmoid router, an ungated shared expert, a dense lead, and top-6 routed experts streamed through the slot cache.
  - `gemma4/`: Gemma 4 attention, MoE routing, and layer norms.
  - `gptoss/`: GPT-OSS architecture, served through the Harmony chat dialect.
  - `inkling2/`: Inkling 2 looped-core Metal flow: resident-expert fused decode, chunked matrix-unit prefill, multi-row speculative verify, LookAtMyQuant and GGUF installs, and the DSpark and DFlash2 block drafters.
  - `lfm3/`: LFM3 hybrid of gated short-convolution and GQA layers, with an INT4 chunked prefill.
  - `llama/`: Plain-GQA flow shared by Llama 2/3, Mistral, Mixtral MoE, Qwen 2/2.5, Qwen3 dense, Qwen3-MoE, Qwen3-VL, and MiniMax-M2.
  - `museglimmer/`: Muse Glimmer architecture.
  - `qwen/`: Qwen GDN hybrid families: `qwenGdnMoe` (Qwen 3.6) and the dense `qwen35` GDN (checkpoints named 3.5, 3.6, and 3.8).
  - `qwen4/`: `qwen4_exp` QSA indexer and PLE n-gram routing flow.
  - `spark/`: Spark-X2.5-4B fused QKV and headwise gated architecture.
  - `synthetic/`: Synthetic fallback flow for headless unit tests.
- `steering.rs`: Multi-vector composed directional steering applied directly to residual streams during forward passes.
- `speculative.rs`, `speculative_adaptive.rs` & `speculation_policy.rs`: Speculative decoding drivers supporting DFlash block drafting and MTP multi-token prediction heads, adaptive draft depth, and the draft policy. `prompt_copy.rs` drafts by copying earlier prompt spans, and `dflash_tree.rs` holds the host half of DFlash2 tree verify.
- `whisper/`: Whisper speech-to-text runner (`WhisperRunner`), audio mel frontend windowing, encoder dispatches, cross-attention cache, and greedy decode.
- `moonshine.rs`: Moonshine speech encoder and frontend runner.
- `session_pool.rs`: Thread-safe session pooling for concurrent or reused model runners.
- `turn_stream.rs`: Push-callback stream adapter bridging generation loops with async channels and FFI callbacks.
- `resid_capture.rs`, `router_hist.rs`, `ffn_hist.rs`: Diagnostic inspection capturing internal activations, routing weights, and neuron firing histograms.
- `kv_prefix.rs` & `kv_write.rs`: Prefix KV cache matching and incremental KV cache writing.
- `pacing.rs` & `power.rs`: Decode pacing loops and Apple Silicon thermal/power throttling controls.
- `config.rs`: Runtime generation configuration and runner parameter tuning.

## Development & Test Commands

```sh
# Run all unit and integration tests for turbospark-runtime
cargo test -p turbospark-runtime

# Run a specific family integration test
cargo test -p turbospark-runtime --test real_forward_gemma4
```

## Tests

This crate contains 130 integration test suites in `tests/`, including:
- Model family forward passes: `real_forward_flint.rs`, `real_forward_gemma4.rs`, `real_forward_gptoss.rs`, `real_forward_llama.rs`, `real_forward_llama_dense.rs`, `real_forward_minimax.rs`, `real_forward_muse.rs`, `real_forward_qwen.rs`, `real_forward_qwen2.rs`, `real_forward_qwen35.rs`, `real_forward_qwen3moe.rs`, `real_forward_qwen4.rs`, `real_forward_spark.rs`.
- Chunked prefill & prefix reuse: `chunked_prefill.rs`, `chunked_prefill_refusal.rs`, `prefix_reuse_real.rs`, `real_forward_flint_prefill.rs`, `real_forward_gemma4_chunked.rs`, `real_forward_qwen35_chunked.rs`, `real_forward_qwen_moe_chunked.rs`.
- Quantized KV cache forward tests: `real_forward_gemma4_kv_quant.rs`, `real_forward_gptoss_kv_quant.rs`, `real_forward_llama_kv_quant.rs`, `real_forward_qwen2_kv_quant.rs`, `real_forward_qwen35_kv_quant.rs`, `real_forward_spark_kv_quant.rs`.
- Directional steering: `real_forward_gemma4_steered.rs`, `real_forward_gptoss_steered.rs`, `real_forward_llama_steered.rs`, `real_forward_museglimmer_steered.rs`, `real_forward_qwen35_steered_batched.rs`.
- Speculative decoding & drafting: `real_forward_qwen35_dflash.rs`, `real_forward_qwen35_mtp.rs`, `real_forward_inkling2_speculative.rs`, `speculative.rs`.
- Vision tower integration: `vision_tower_parity.rs`, `vision_tower_synthetic.rs`, `vision_inject_synthetic.rs`, `vision_chunked_synthetic.rs`, `vision_sidecar_synthetic.rs`.
- Memory residency & eviction: `mapped_expert_residency.rs`, `mapped_vision_residency.rs`.

## Crate Gotchas

1. **Logit Producer Contract**: `LogitProducer::produce` must return raw, unnormalized logits. `selection::select` performs softmaxing internally. Returning probabilities destroys sampling temperature scaling (`softmax(softmax(z))`).
2. **Family Selection via ArchConfig**: Model execution flow keys strictly on `ArchConfig.family`, never on weight file names or tensor prefixes.
3. **GDN State Reset**: Calling `reset()` on a runner must rewind both the KV cache and `GdnStateManager` recurrent state (delta rule state `S` and conv tail buffer) to avoid state bleeding across independent conversation turns.
4. **Speculative Rollback Atomicity**: In speculative decoding with rejection, rollback must restore the KV cache position, GDN state, and step counter in a single atomic operation before evaluating subsequent draft tokens.
