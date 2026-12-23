# Archived module guide: repack

This is the detailed module guide moved from `crates/repack/AGENTS.md`. The active entry point is the short guide at `crates/repack/AGENTS.md`; this page preserves the deeper directory map, commands, gotchas, and evidence notes for on-demand reading.

# turbospark-repack

Safetensors and GGUF header parsing, ranged HTTP/in-memory downloads (`RangeSource`), INT4/INT8 quantization repack, `.gturbo` directory installation assembly (`gturbo_writer/`), synthetic install generation (`synthetic_model/`, `synthetic_real.rs`, `synthetic_gguf/`), Hugging Face Llama repacker (`hf_checkpoint.rs`), Gemma 4 checkpoint repacker (`gemma4_checkpoint/`), and the GGUF intake (`gguf_*`, `gguf_checkpoint/`, ROADMAP Phase G, landed in full 2026-08-08; six real families install from published bytes).

## Safety

- `#![forbid(unsafe_code)]` is enforced in this crate.

## Directory & File Structure

```
crates/repack/
+-- Cargo.toml                      # Crate manifest
+-- src/
|   +-- lib.rs                      # Library root
|   +-- safetensors_header.rs       # Pure safetensors JSON header parser
|   +-- ranged_download/            # RangeSource trait and ranged HTTP downloader
|   |   +-- mod.rs                  # RangeSource trait and range fetchers
|   |   +-- chunks.rs               # Chunk arithmetic and concurrent fill_chunks
|   |   \-- http.rs                 # HttpRangeSource implementation
|   +-- control_vector.rs       # Control vector GGUF parser & SteeringSet construction
|   +-- control_vector_tests.rs # Unit tests for control vector parsing and layer normalization
|   +-- repack.rs                   # Quantization repack algorithms (FP32/BF16 to INT4/INT8)
|   +-- gturbo_writer/              # Writes .gturbo directory tree and manifest/layout JSON
|   |   +-- mod.rs                  # Entry points and re-exports
|   |   +-- layers.rs               # packed_experts/layer_NN.bin writing
|   |   +-- manifest.rs             # build_manifest_json (see Gotcha on unconditional fields)
|   |   +-- streaming.rs            # The streamed, layer-at-a-time walk
|   |   \-- types.rs                # Writer inputs and layout records
|   +-- resident_writer.rs          # Writes model_weights.bin resident tensor blob and index
|   +-- resident_reader.rs          # Reads an install's model_weights.bin back (MTP head graft)
|   +-- synthetic_model/            # Synthetic model generator (build_synthetic_gemma4_install)
|   |   +-- mod.rs                  # Entry points and re-exports
|   |   +-- arch.rs                 # The ArchConfig the fixtures declare
|   |   +-- dense.rs                # Dense install builder
|   |   \-- moe.rs                  # MoE and streamed-expert variants
|   +-- synthetic_real.rs           # Real-named synthetic generator (build_synthetic_gemma4_real_install)
|   +-- synthetic_llama.rs          # Real-named synthetic Mixtral / Qwen3-MoE / DENSE llama generators
|   +-- synthetic_muse.rs           # Real-named synthetic Muse Glimmer 30B generator
|   +-- synthetic_tensors.rs        # Synthetic tensor generation utilities
|   +-- synthetic_qwen/             # Real-named synthetic Qwen generators (MoE and dense)
|   |   +-- mod.rs                  # Re-exports synthetic Qwen builders
|   |   +-- dense.rs                # Dense sub-4-bit Qwen generator (build_synthetic_qwen_gdn_dense_install)
|   |   +-- dense_arch.rs           # Architecture definitions and shapes for dense Qwen fixtures
|   |   +-- dense_tensors.rs        # Synthetic tensor fixture construction helpers for dense Qwen
|   |   +-- moe.rs                  # MoE Qwen 3.6 generator (+ the `_with_mtp` variant Phase 3 is gated by)
|   |   +-- qwen4.rs                # `qwen4_exp` n-gram-table fixture, both writer entry points
|   |   +-- vision.rs               # A tiny `qwen3_5` vision tower fixture, dimensions mutually indivisible on purpose
|   |   \-- qwen4_decode/           # Decode-capable tiny `qwen4_exp` install (hyper-connection, GDN/attn, MoE, PLE)
|   |       +-- mod.rs              # Entry points and re-exports
|   |       +-- arch.rs             # Architectural constants and config builders
|   |       +-- ngram.rs            # PLE and n-gram table tensors, group-32 quantization
|   |       \-- tensors.rs          # Tensor generators for the decode layers
|   +-- gemma4_checkpoint/          # Gemma 4 / Qwen 3.6 mlx-community safetensors converter & streamer
|   |   +-- mod.rs                  # Module root and install writer entrypoints
|   |   +-- classify.rs             # Tensor classification (resident vs routed)
|   |   +-- config.rs               # config.json & quantization spec parsing
|   |   +-- dflash.rs               # DFlash2 draft model shard extraction and repacking
|   |   +-- expert_blobs.rs         # Packed expert blob packing & layout calculation
|   |   +-- manifest_quant.rs       # Manifest quantization spec generation
|   |   +-- mtp.rs                  # The MTP head's ingest: the walk's one QUANTIZING arm
|   |   +-- narrow.rs               # F16/F32 to BF16 lossy narrowing
|   |   +-- ngram.rs                # `qwen4_exp` n-gram PLE table: writer + streamed ingest
|   |   +-- orchestrate.rs          # Repack orchestration & layer planning
|   |   +-- shards.rs               # Multi-shard reader & classification
|   |   \-- vision.rs               # The qwen3_5 vision tower's ingest: the walk's one TWO-DESTINATION arm
|   +-- arch_registry.rs            # Architecture strings: what runs, what is only recognized
|   +-- gguf_header/                # Pure GGUF v3 header/metadata/tensor-table parser
|   |   +-- mod.rs                  # Entry points and re-exports
|   |   +-- parser.rs               # The walk itself
|   |   +-- types.rs                # Metadata value and tensor-entry types
|   |   \-- ggml.rs                 # ggml_type_block: block size and byte size per type
|   +-- gguf_names/                 # GGUF tensor names -> canonical HF-style names
|   |   +-- mod.rs                  # Name mapping router and types
|   |   +-- deepseek2.rs            # DeepSeek-V2 MLA GGUF tensor name mappings
|   |   +-- gemma4.rs               # Gemma 4 GGUF tensor name mappings
|   |   +-- gpt_oss.rs              # gpt-oss GGUF tensor name mappings
|   |   +-- llama.rs                # Llama/Mixtral GGUF tensor name mappings
|   |   +-- minimax.rs              # MiniMax-M2 GGUF tensor name mappings
|   |   +-- qwen.rs                 # Qwen GGUF tensor name mappings
|   |   \-- spark.rs                # Spark-X2.5-4B GGUF tensor name mappings
|   +-- gguf_config/                # GGUF metadata -> ArchConfig (arch_from_gguf)
|   |   +-- mod.rs                  # arch_from_gguf entry point
|   |   +-- attention.rs            # Attention & head dimension resolvers
|   |   +-- masks.rs                # Attention mask & layer type decoders
|   |   \-- meta.rs                 # GGUF metadata helper accessors
|   +-- gguf_checkpoint/            # GGUF repack walk (verbatim bytes, F32 transcode)
|   |   +-- mod.rs                  # Module root and streamed install writer
|   |   +-- types.rs                # Error types & ggml dtype mappings
|   |   +-- plan.rs                 # Tensor classification & layer planning
|   |   +-- transcode.rs            # Resident F32 transcode & V-head conventions
|   |   +-- conventions.rs          # V-head layout conventions and RoPE unpermutation
|   |   +-- sizing.rs               # Slot sizing and footprint calculations
|   |   \-- manifest.rs             # GGUF manifest quantization spec generator
|   +-- gguf_set.rs                 # Multi-shard GGUF set header fetch and reader
|   +-- synthetic_gguf/             # In-memory GGUF writer for fixtures
|   |   +-- mod.rs                  # Module root and re-exports
|   |   +-- builder/                # GgufBuilder and GGUF value serialization
|   |   +-- gemma4.rs               # SyntheticGgufShape, QuantMix & build_synthetic_gemma4_gguf
|   |   +-- gemma4_shape.rs         # SyntheticGgufShape and QuantMix helper types
|   |   +-- gptoss.rs               # SyntheticGptOssShape: the M5 layer's SHAPE, not just its types
|   |   +-- minimax.rs              # SyntheticMiniMaxShape for split-GGUF MiniMax-M2 fixtures
|   |   \-- qwen2.rs                # SyntheticQwen2Shape for GGUF Qwen2 fixtures
|   +-- synthetic_deepseek2.rs      # Synthetic DeepSeek-V2 MLA install generator
|   +-- synthetic_spark.rs          # Synthetic Spark-X2.5-4B install generator
|   +-- qwen2_config.rs             # Qwen 2 dense config.json -> ArchConfig parser
|   +-- qwen36_config.rs            # Qwen 3.6 config.json -> ArchConfig (parse_qwen_gdn_moe_config)
|   +-- qwen3vl_config.rs           # Qwen3-VL config parser and stream writer
|   +-- museglimmer_config.rs       # Muse Glimmer config.json -> ArchConfig parser
|   +-- trained_context.rs          # Trained context resolution from checkpoint metadata
|   +-- hf_checkpoint.rs            # Hugging Face Llama checkpoint converter
|   +-- install_verifier.rs         # Validates repacked install directory structure & receipt
|   \-- manifest_peek.rs            # Pre-fetches remote checkpoint manifests without full download
\-- tests/
    +-- arch_registry.rs            # Architecture string registry unit tests
    +-- arch_registry_network.rs    # Live architecture registry witness validator (ignored)
    +-- control_vector_file.rs      # Control vector GGUF file parsing integration tests
    +-- deepseek2_gguf.rs           # DeepSeek V2 GGUF name mapping & metadata tests
    +-- dflash2_checkpoint_network.rs # Real DFlash2 drafter checkpoint streamed repack (ignored)
    +-- gemma4_checkpoint.rs        # Gemma 4 repack pipeline unit tests
    +-- gemma4_checkpoint_network.rs# Real Gemma 4 checkpoint download integration test (ignored)
    +-- gguf_checkpoint.rs          # GGUF walk: byte identity of every expert slice, plus the F32 transcode
    +-- gguf_checkpoint_network.rs  # Real GGUF header fetch + cross-checks (ignored)
    +-- gguf_config.rs              # GGUF metadata -> ArchConfig
    +-- gguf_f32_transcode_network.rs # Evidence for the transcode decision (ignored)
    +-- gguf_fused_gate_network.rs  # Settles FUSED_GATE_FIRST by correlation (ignored)
    +-- gguf_gptoss_install_network.rs # Same for the real gpt-oss-20b MXFP4 (ignored)
    +-- gguf_header.rs              # GGUF parser round trip + rejection cases
    +-- gguf_install_network.rs     # Streams the real Q8_0 GGUF into a full install (ignored)
    +-- gguf_iq_install_network.rs  # Real IQ-quantized GGUF install streamer (ignored)
    +-- gguf_iq_network.rs          # IQ3_XXS/IQ4_NL/IQ4_XS vs the Phase S candidate, by correlation (ignored)
    +-- gguf_llama_rope_patch.rs    # The rotary pair convention: in-place diagnostic + the walk's inverse (ignored)
    +-- gguf_mixtral_install_network.rs # Same for the real Mixtral Q4_K_M, plus the two DENSE llama installs (ignored)
    +-- gguf_names.rs               # GGUF name mapping, all families
    +-- gguf_norm_convention_probe.rs # GGUF install's resident BF16 core vs the MLX install's (ignored)
    +-- gguf_q4_k_network.rs        # Q4_K dequant vs the real Qwen Q4_K_M, by correlation (ignored)
    +-- gguf_qwen3moe_install_network.rs # Same for the real Qwen3-30B-A3B Q4_K_M, the FINE-GRAINED MoE (ignored)
    +-- gguf_qwen_convention_patch.rs # The V-head convention on every layer, and the in-place patch loop (ignored)
    +-- gguf_qwen_core_probe.rs     # A GGUF install's resident core vs the MLX one, tensor by tensor (ignored)
    +-- gguf_qwen_install_network.rs# Same for the real Qwen Q4_K_M, the mixed-block-type case (ignored)
    +-- gguf_qwen_quant_probe.rs    # The same question for the QUANTIZED V-head tensors, by correlation (ignored)
    +-- gguf_set.rs                 # Multi-shard GGUF set parser unit tests
    +-- gturbo_writer.rs            # .gturbo layout writer unit tests
    +-- hf_checkpoint.rs            # HF Llama converter unit tests
    +-- hf_checkpoint_network.rs    # Real HF checkpoint download integration test (ignored)
    +-- install_verifier.rs         # Install verifier unit tests
    +-- minimax_network.rs          # MiniMax-M2 network verification test (ignored)
    +-- mtp_graft.rs                # resident_reader + graft_qwen_gdn_dense_mtp_head: MTP head onto an on-disk install
    +-- mtp_head_network.rs         # The MTP head's inventory off the official BF16 header (ignored)
    +-- mtp_install_fidelity_network.rs # MTP head install fidelity vs official weights (ignored)
    +-- mtp_quantize_network.rs     # Its INT4 round trip against real bytes, by correlation (ignored)
    +-- museglimmer_checkpoint_network.rs # Real Muse Glimmer checkpoint streamer (ignored)
    +-- museglimmer_config.rs       # Muse Glimmer config parsing tests
    +-- ornith_config.rs            # Ornith architecture config parsing tests
    +-- ornith_gguf_network.rs      # Ornith GGUF metadata and tensor probe (ignored)
    +-- ornith_install_network.rs   # Ornith GGUF install streamer (ignored)
    +-- ornith_mlx_install_network.rs # Ornith MLX install streamer (ignored)
    +-- ornith_tensor_probe.rs      # Ornith tensor layout and dtype probe (ignored)
    +-- qwen2_checkpoint_network.rs # Qwen 2 checkpoint download test (ignored)
    +-- qwen2_config.rs             # Qwen 2 config parser tests
    +-- qwen2_header.rs             # Qwen 2 safetensors header tests
    +-- qwen35_checkpoint_network.rs# The REAL Bonsai-27B 1-bit checkpoint, streamed (ignored)
    +-- qwen35_config.rs            # parse_qwen_gdn_dense_config vs the pinned qwen3_5 baseline, BOTH checkpoints
    +-- qwen36_checkpoint_network.rs# Real Qwen 3.6 checkpoint download integration test (ignored)
    +-- qwen36_config.rs            # parse_qwen_gdn_moe_config vs the pinned Qwen 3.6 baseline
    +-- qwen38_checkpoint_network.rs# The REAL Qwen3.8-27B INT4 checkpoint, streamed (ignored)
    +-- qwen38_gsq_rco_iq2_xs_allocation.rs # IQ2_XS allocation and layout test
    +-- qwen38_gsq_rco_iq2_xs_network.rs # Real Qwen3.8 IQ2_XS download integration test (ignored)
    +-- qwen3vl_config.rs           # Qwen3-VL config parser unit tests
    +-- qwen4_classify.rs           # classify_for_family vs qwen4_exp's real tensor-name inventory (pattern-complete)
    +-- qwen4_config.rs             # parse_qwen4_exp_config vs both published qwen4_exp checkpoints
    +-- qwen4_manifest_roundtrip.rs # qwen4_exp's manifest fields through all three consumers: writer, validator, peeker
    +-- qwen4_ngram_install.rs      # qwen4_exp's n-gram table through the real repack walk, end to end
    +-- qwen4_ngram_store.rs        # NgramTableWriter end to end: the interleave, the reader, the refusals
    +-- repack.rs                   # Quantization repack unit tests
    +-- safetensors_header.rs       # Safetensors header parsing unit tests
    +-- synthetic_model.rs          # Synthetic install builder unit tests
    +-- synthetic_muse.rs           # Synthetic Muse Glimmer install builder unit tests
    +-- synthetic_qwen.rs           # Synthetic Qwen MoE builder unit tests
    +-- synthetic_qwen35.rs         # The dense 1-bit install, end to end through the walk
    +-- synthetic_qwen35_vision.rs  # M-V3 stage 1: the vision tower through both writers, and the BF16->FP16 arm
    +-- ternary_checkpoint_network.rs# The REAL Ternary-Bonsai-27B 2-bit checkpoint, streamed (ignored)
    +-- vision_sidecar.rs           # The vision-tower sidecar: a tower installed as its own <alias>.gturbo-vision/ dir
    \-- zimage_mlx_source_network.rs # Z-Image-Turbo MLX source test (ignored)
```

## Key Modules

- `safetensors_header.rs`: Pure safetensors header parser.
- `ranged_download/`: Ranged HTTP download engine (`RangeSource`). A call is split into `MAX_RANGE_BYTES` chunks, `RANGE_CONCURRENCY` of them in flight, each under the `RANGE_ATTEMPTS` retry ladder. **The concurrency is not the optimization; `http1_only()` on the client is** (AGENTS.md Gotcha 46). Every one of these URLs redirects to the Xet LFS bridge, which speaks HTTP/2, and reqwest will multiplex all the concurrent chunk GETs onto ONE connection -- one CloudFront edge, one per-edge rate cap, and therefore the old wall clock with no error and nothing in a log to say so. Two more things about the shape. `fill_chunks` hands each worker a DISJOINT `&mut [u8]` carved out of the caller's buffer rather than concatenating returned `Vec`s: that is what keeps this `#![forbid(unsafe_code)]` (unlike `crates/streaming/src/read_pool.rs`, which is the same idea in a crate that permits unsafe), makes ordering structural, and keeps peak memory where it was, since eight 64 MiB buffers in flight would add half a gigabyte to an allocation the caller already made. And a SINGLE-chunk range is the common case, not a degenerate one -- `fetch_gguf_header` reads a megabyte per growth step and every norm is well under the cap -- so it runs on the calling thread and is asserted to. **The concurrency therefore helps MoE walks and not dense ones**: `read_tensor` issues one `read_range` per TENSOR, so a routed tensor (the whole expert table for a layer, ~410 MiB on Gemma) chunks and parallelizes while a dense model's largest tensor sits under the cap and does not. Measured 3.4x on a 512 MiB span; TinyLlama's re-stream was unchanged at 3:28, correctly.
- `repack.rs`: Quantization repack pipelines converting FP32/BF16 weights to INT4/INT8.
- `gturbo_writer/`: `.gturbo` directory layout and binary file writer (`layers.rs` for the packed experts, `manifest.rs` for `manifest.json`, `streaming.rs` for the layer-at-a-time walk).
- `resident_writer.rs`: `model_weights.bin` resident tensor index writer.
- `synthetic_model/`: Synthetic dense (`dense.rs`) and MoE (`moe.rs`) model generators (`build_synthetic_gemma4_install`).
- `synthetic_real.rs`: Synthetic Gemma 4 real-named model generator (`build_synthetic_gemma4_real_install`); its tensor helpers are `pub(crate)` and shared with `synthetic_qwen/`.
- `synthetic_qwen/`: Synthetic Qwen generators for MoE (`moe.rs`: `build_synthetic_qwen_gdn_moe_install`) and dense sub-4-bit (`dense.rs`: `build_synthetic_qwen_gdn_dense_install`, `build_synthetic_qwen_gdn_dense_install_at_bits`). For the dense sibling, **the WIDTH is a parameter, not a fork**: the two real checkpoints are one architecture at two quantizations, so one fixture covers both and neither gets a second copy of the dense-path assertions. What varies with it is the quantizer and the packed word count; what does not is anything about being dense. Two things differ from the Qwen 3.6 fixture and both come off the real checkpoints: it is dense (one `mlp.{gate,up,down}_proj` per layer, no router or shared or routed experts, so ZERO packed-expert files), and it is 1- or 2-bit at group 128 with FP16 companions -- all three axes together, because that is how a checkpoint carries them. **It earned its place on its first run**, catching both of the dense-path bugs Gotcha 8 records the GGUF walk having had, which this walk had kept because its dense path wrote no quant block at all. Note the shape constraint that decided its constants: only COLUMN counts must be a whole number of groups (`pass_through_packed` checks `cols % group` and leaves rows free), so it is the Qwen 3.6 fixture with `HIDDEN` doubled from 64 to 128 and nothing else moved. **FIVE DRAFTER VARIANTS HANG OFF IT** (`_with_mtp`, `_with_mtp_streamed`, `_with_dflash`, `_with_dflash_streamed`, `_with_both_drafters`), separate entry points rather than a widened signature for the reason Gotcha 8's streamed sibling gives. The last one carries a combination NO REAL CHECKPOINT SHIPS and exists to make a discriminating fixture possible: `crates/cli`'s `resolve_drafter` picks between the two off the resident index, and its load-bearing clause is that an install carrying BOTH keeps the pre-existing MTP behaviour with no DFlash2 note. A dflash-only fixture cannot see that clause -- dropping it leaves every dflash-only case green, which is a mutation that survived until this builder existed -- and the consequence of losing it is not cosmetic, since the note outranks the engine's blocker and a spurious one would report speculation off on an install whose MTP head works.
- `gemma4_checkpoint/`: Gemma 4 / Qwen 3.6 safetensors checkpoint repacker and streamed expert pipeline builder (`config.rs`, `shards.rs`, `orchestrate.rs`, `classify.rs`, `expert_blobs.rs`, `manifest_quant.rs`, `narrow.rs`). **THREE THINGS IN IT STOPPED BEING CONSTANTS FOR ROADMAP's 1-BIT ENTRY, and each was a true statement about every install that existed.** `is_supported_affine_shape` in `config.rs` now validates the effective `(bits, group_size)` pair for the default AND every per-tensor override, as ONE conjunction: `(4|8, 64)`, `(1, 128)` and -- since the ternary entry -- `(2, 128)` are the shapes with kernels, and the cross-products are combinations no real file has. `AFFINE_1BIT_GROUP_SIZE` and `AFFINE_2BIT_GROUP_SIZE` are two constants of equal value on purpose: they agree because one publisher chose 128 twice, not because sub-4-bit implies 128. `pass_through_packed` reads the group size off the checkpoint rather than assuming 64, and requires the companion dtype PER WIDTH -- F16 at one and two bits, BF16 at four and eight. That reads as a threshold and is a TABLE of what each published file carries; a future 2-bit checkpoint in BF16 would be a third row rather than a moved boundary. That last one is the axis that fails silently: the two planes are the same width and share no exponent field, so accepting either produces an install of exactly the right SIZE whose scales are wrong by orders of magnitude (0.0271 read as 1.7e-16). And `manifest_quant` writes the companion dtype and group size it actually wrote, where it used to emit `bf16` and `64` literals; `model_io::validate_quant` reads those three fields together, so a literal is an install that cannot open. Keying the manifest's dtype on the DEFAULT bits is sound only because the shape check has already refused every mixture that would straddle the two groups. Family-parameterized: `classify_for_family` and `manifest_quant` take a `ModelFamily`, so `write_qwen_gdn_moe_install` / `write_qwen_gdn_moe_install_streamed` are the same walk with a different routed-expert marker (`.mlp.switch_mlp.`) and different quant probe names, plus a guard that `arch.family` really says Qwen.
- `gemma4_checkpoint/mtp.rs`: the multi-token-prediction head's ingest (`docs/MTP_SPECULATIVE.md`, step 1), and **the walk's only QUANTIZING arm**. Every other resident tensor is either passed through already-packed (`pass_through_packed`) or narrowed to BF16 (`narrow_raw_to_bf16`); the head takes neither, because it comes from a DIFFERENT REPOSITORY than the trunk around it. `mlx-community/Qwen3.8-27B-4bit` drops `mtp.*` in conversion, so the head can only be read from the official `Qwen/Qwen3.8-27B`, where it is BF16 at full width. Narrowing it would leave 849 MB of BF16 matrices in an install whose engine dispatches no unquantized GEMV, failing at the first draft dispatch four layers from the cause. **Quantizing a drafter is not a numerics compromise** -- its output is verified by the target and either accepted or discarded, so its quality is a throughput axis and can never change what the engine emits. Three implementation notes. The MATRIX/NORM split is by RANK (2 quantizes, 1 narrows, anything else is refused by name), not by a name list that a differently-shaped head would invalidate. **No new `RangeSource` parameter was needed**: `Gemma4Shards::new` already takes a `(header, source)` pair PER SHARD, so a shard from another repository is expressible today -- the cross-repo case fell out of the multi-shard registry that multi-shard checkpoints had already paid for. And the head is kept out of `resident_bases` rather than merged into it, because `lm_order_key` sorts on `layer_index`, which finds `.layers.` inside `mtp.layers.0.*` and would interleave the head's block with TRUNK LAYER 0's tensors. Whether an install has a drafter is answered by whether `mtp.fc.weight` is in the resident index -- there is no manifest field and no flag, so nothing can disagree with the bytes. **THE INGEST HAS TO EXIST IN BOTH WRITERS AND FOR ONE RELEASE IT DID NOT.** It landed in `orchestrate_gemma4_checkpoint_sharded` alone, which is the NON-streamed path that every fixture takes; every REAL install goes through `write_gemma4_install_streamed`, which classified `mtp.*` correctly into `plan.mtp_bases` and then never read it. So the first real stream that asked for a head wrote a byte-identical HEADLESS install -- the same 851 resident tensors and the same 15,132,916,736-byte region -- with no error and nothing in the progress log to say so, and it cost a 15-minute stream to find. Gotcha 8 says to build the fixture before the download; the clause this adds is that **the fixture has to exercise the WRITER the download will use**, which is why `build_synthetic_qwen_gdn_dense_install_with_mtp_streamed` exists beside its sibling and why `both_writers_carry_the_mtp_head` asserts the two agree tensor for tensor. That test is the only one of fourteen that reddens when the streamed arm is removed.
- `gemma4_checkpoint/ngram.rs`: `qwen4_exp`'s hashed n-gram PLE table (`NgramTableSpec`, `NgramTableWriter`, `NgramPlan`, `write_ngram_table`), and **the walk's only STREAMED-READ arm**: at 32 GB the table cannot be held in memory at all, where the MTP head's and the vision tower's bytes both are. `orchestrate_gemma4_checkpoint_sharded` therefore does not read it -- it classifies the table's names into `ClassifiedNames::ngram_shards`/`ngram_meta` and carries them as an owned `Gemma4RepackOutput::ngram: Option<NgramPlan>` (names only, never bytes). The actual shard-by-shard read-then-write happens in `write_ngram_table`, called directly from BOTH `write_gemma4_install` and `write_gemma4_install_streamed` in `mod.rs` -- the same "both writers" shape `mtp.rs`'s Gotcha above describes, for a different structural reason: the head's arm was duplicated because its non-streamed home could not see the streamed path, while this one is duplicated because NEITHER writer's non-streamed data structure (`Gemma4RepackOutput`) can hold what it would need to carry.

  **THE `.scales`/`.biases` COMPANION SKIP IN `classify_all` ALSO ATE THE TABLE'S OWN SCALE AND BIAS PLANES, AND ONLY A FIXTURE THAT BUILT ALL THREE PLANES COULD SEE IT.** `classify_all`'s loop drops any name ending `.scales`/`.biases` before classification, because a trunk tensor's companions are read alongside its `.weight` by `pass_through_packed` and must never become independent resident entries. The n-gram table's shard tensors are role-named `weight`/`scales`/`biases` (`Gemma4Bucket::NgramShard`), so its `scales`/`biases` planes matched that same suffix and were silently dropped before `classify_for_family` ever saw them -- `write_ngram_table` then failed every shard with `MissingTensor("... scales")`. The exemption is `!name.contains(NGRAM_CONTAINER)` added to the skip condition. `both_writers_carry_the_ngram_table` (`tests/qwen4_ngram_install.rs`) is what caught it, and it is the fixture-before-download instance of Gotcha 8's rule one gate earlier than usual: the bug never reached a real writer at all, because the OLD code refused every n-gram tensor by name before this skip could matter, so nothing before this fixture had ever asked whether the skip was even scoped correctly.

  `synthetic_qwen/qwen4.rs`'s fixture deliberately builds only ONE ordinary layer plus a PLE layer carrying nothing but the table -- it exists to prove the writer wiring, not `qwen4_exp`'s hyper-connection/GDN/QSA decode flow (a later phase's fixture). Its n-gram bytes are deterministic filler rather than valid quantized data, matching `NgramTableWriter`'s own contract that it copies planes VERBATIM and reads no value; what `the_installed_table_places_each_shard_at_its_own_rows` checks is PLACEMENT (each shard's weight plane is filled with its own shard index), the same property `tests/qwen4_ngram_store.rs` checks for the writer in isolation.
- `gemma4_checkpoint/vision.rs`: the `qwen3_5` vision tower's ingest (ROADMAP M-V3), and **the walk's only arm with TWO destinations**. Every other name group lands entirely in the resident index (`mtp.*`, `dflash.*`) or entirely in packed blobs (the routed experts); the tower splits its 27 blocks into `packed_vision/blobs.bin` and its 9 non-block tensors (`patch_embed.*`, `pos_embed`, `merger.*`) into `model_weights.bin`. That is why it is read BESIDE the drafter arms rather than beside the `write_packed_vision` call: `resident.entries` is consumed a few lines below, and reading the tower after that point writes one whose merger and patch embedding are simply missing -- an install that validates, opens, and cannot turn an image into tokens. The blocks reuse `PackedExpertsLayout` VERBATIM, which is not a pun: `StreamLayout` interprets nothing, so a "layer" is a file and an "expert" is a fixed-stride blob inside it, and a double-buffered block loop wants exactly that -- the tower is one layer of `depth` experts and gets `PreadExpertStreamer`, `ExpertCache` and the read pool with no new I/O code. `model_io::load_packed_layout_from` and `StreamLayout::from_packed_layer_in` take the subdirectory as a PARAMETER for this, rather than growing a second copy of the stride fallback and the missing-entry check that Gotcha 2 is already about one of. **It is also the walk's only FP16 destination** (Gotcha 12).
- `qwen36_config.rs`: `parse_qwen_gdn_moe_config` AND `parse_qwen_gdn_dense_config`, the family-specific piece of the Qwen repack path. **One parameterized body serves both, which is the opposite of how this module relates to the Gemma parser and for the opposite reason**: against Gemma almost every key name differs, so that one is a separate function; against each other almost none does, because `qwen3_5` and `qwen3_5_moe` share a behavioural profile entirely. Exactly four fields fork, all about the FFN -- `intermediate_size` (the DENSE width) against `shared_expert_intermediate_size`, `moe_intermediate_size` / `num_experts` / `num_experts_per_tok` against zeros, and `shared_expert_gated`. A dense config that ALSO declares `num_experts > 0` is REFUSED rather than half-read: half-reading yields an `ArchConfig` whose FFN width and expert count disagree, which validates structurally and then dispatches the wrong branch. `refuse_foreign_config` keeps the two from parsing each other's files, which matters more here than anywhere else in the registry -- the two `model_type` strings are one suffix apart. Shares only the `text_config` wrapper with `parse_gemma4_config`; every other key name differs (see its module header for the mapping table). `attention_scale` has no config key and is `head_dim ** -0.5` from the reference implementation.
- `hf_checkpoint.rs`: Hugging Face checkpoint layout converter.
- `install_verifier.rs`: Verifies checksums and directory layout of repacked installs.
- `manifest_peek.rs`: Inspects remote checkpoint manifests without full downloads.
- `gguf_header/`: Pure GGUF v3 parser (`parser.rs`, with the per-type block table in `ggml.rs`). Unlike safetensors there is no length prefix, so `TooShort` carries the offset the walk wanted and `ranged_download::fetch_gguf_header` grows geometrically toward it (following `needed` literally would be one HTTP round trip per metadata field). `ggml_type_block` is DELIBERATELY PARTIAL: only types whose block size was read off the ggml spec are listed, and everything else is named in the error rather than guessed at. It is WIDER than the executable set on purpose (Q5_0 and Q5_1 are sizeable and still have no kernel; the other parse-only rows have since grown one -- Q2_K in ROADMAP Phase S's wake, Q3_K with the Dense Qwen2 kernels of 2026-09-19, MXFP4 most recently before that in ROADMAP M5 -- which is the point of the split, since M5's Phase 0 survey could not have sized gpt-oss's experts at all without a parse-only row for a type nothing could yet decode), so a candidate checkpoint can be header-probed without a download; adding a row buys parsing only, and reddens `names_an_unsupported_but_real_ggml_type`, whose exemplar has to be re-picked.
- `arch_registry.rs`: the architecture STRING tables (ROADMAP Phase M1), GGUF `general.architecture` and HF `model_type`, split into `Supported` (baseline + name mapping + metadata mapping) and `Planned` (recognized, refused, carries a one-clause `needs` and the witness URL its key was read off). Same admission rule as `gguf_names.rs` -- every key comes off a real published file, and `tests/arch_registry_network.rs` re-reads each witness. Planned rows get NO `ModelFamily` variant on purpose: `known_architecture` is exhaustive and `arch_validation` compares its baseline field by field, so a placeholder would validate installs against invented numbers. `family_for_architecture` therefore still returns `None` for them. **ROADMAP's 1-bit entry added the closest pair in the HF table and it is worth knowing why the lookup is exact equality**: Bonsai-27B reports `model_type: qwen3_5` while Qwen 3.6 reports `qwen3_5_moe`, and a prefix match would resolve every Bonsai checkpoint to the MoE family -- a baseline with 256 experts and a decode flow with a router in it, i.e. fluent wrong output rather than an error. `tests/arch_registry.rs::the_two_qwen_model_types_do_not_collapse_into_one_family` pins both directions. **`Supported` does NOT imply a decode flow, and two rows prove it**: `llama`'s dense half was refused at `open()` for a whole phase after promotion, and ROADMAP M5 promoted `gpt-oss` with its kernels landed and its flow still pending. The registry answers "which family is this string"; `RealForwardRunner::open` answers "can it run", and they have been separate gates since M2. Promoting ahead of the flow is what lets `arch_from_gguf` derive an `ArchConfig` from the real header and be checked against the baseline BEFORE a multi-GB stream -- the check that saved M3 a second download and that M4 skipped, at two re-streams.
- `gguf_names/`: GGUF-to-canonical name tables (`gemma4.rs`, `gpt_oss.rs`, `llama.rs`, `qwen.rs`), one per family, every row read off a real published file and cross-checked against the corresponding real install's resident index. ROADMAP M5's `gpt-oss` table differs from the `llama` one next door in three ways that would each surface as an unmapped name mid-walk: the post-attention norm is spelled `post_attention_norm` rather than `ffn_norm`, EVERY projection and the router carry a `.bias`, and `attn_sinks.weight` has no counterpart in any other family. Its PER-EXPERT biases map to the ROUTED roles `gate_biases` / `up_biases` / `down_biases`, which the INT4-affine layout already defines and every GGUF install so far has left empty -- so they land in `MoeExpertOffsets`' three unused bias fields with no new plumbing, and the affine-vs-GGUF discriminator still keys on `gate_scales`. Mapping them `Resident` instead would have been silent rather than fatal (the offsets would simply stay 0), which is why that row has its own test.
- `gguf_config/`: `arch_from_gguf` (`attention.rs`, `masks.rs`, `meta.rs`). Starts from `known_architecture(family)` and overrides ONLY the fields GGUF actually determines, because behavioral fields are hardcoded in llama.cpp's graph builder and absent from the metadata.
- `gguf_checkpoint/`: the GGUF repack walk (`types.rs`, `plan.rs`, `transcode.rs`, `manifest.rs`). Expert bytes are sliced per expert and copied through with no quantization step. Splits Gemma's fused `ffn_gate_up_exps` at `FUSED_GATE_FIRST`, which is now MEASURED against the real file rather than assumed (gate is the first half; `tests/gguf_fused_gate_network.rs`). The one thing it does NOT carry verbatim is the resident F32 core: `transcode_f32` narrows norms to BF16 and quantizes the router to INT8 affine, because no F32 kernel exists here (Gotcha 6). It also un-does Qwen's V-head ordering (`v_head_axis`, Gotcha 7) and, for the `llama` family, llama.cpp's ROTARY PAIR permutation of `attn_q`/`attn_k` (`unpermute_rotary_rows`, ROADMAP Phase M2) -- both move bytes without changing any.
- `synthetic_gguf/`: `GgufBuilder` (`builder/`) plus `build_synthetic_gemma4_gguf` (`gemma4.rs`), carrying every name and metadata key the real Gemma 4 GGUF has. `SyntheticGgufShape::mix` picks the block-type mixture (`QuantMix`). `iq_mixed()` is ROADMAP Phase S's, and it is the only fixture mixed along TWO axes: IQ3_XXS gate/up over an IQ4_NL down (the phases of one expert differ) with the LAST layer at IQ4_XS over Q8_0 (the layers differ). Its odd layer is last, not first, because a resolve-once bug would take layer 0's answer and a first-layer difference would hide it. Its IQ tensors are random VALID CODE POINTS rather than quantized weights, since this port has no IQ encoder and will not grow one. `mxfp4()` is ROADMAP M5's: MXFP4 routed experts over a Q8_0 everything-else, the first fixture whose expert type has NO resident GEMV, which is what makes it exercise the split between the manifest gate and the resident dtype backstop. It carries none of gpt-oss's FLOW differences -- it is a Gemma-shaped install with gpt-oss's block types, exactly as `iq_mixed()` is one with the Phase S candidate's -- so it proves the MXFP4 pair dispatches inside a whole forward pass and nothing about the gpt-oss layer. Its `moe_intermediate` is 32 rather than 256 on purpose: MXFP4's block is 32, and a fixture whose every dimension is the largest block in the file cannot catch a kernel striding by the wrong one. `k_quant()` switches it to the mixture a real `Q4_K_M` carries (Q4_K experts and embedding, Q6_K attention, the rest Q8_0), which is the only in-repo way to exercise a MIXED install; `q3_k()` (Dense Qwen2, 2026-09-19) is the Q3_K_M's census on the same carrier -- Q3_K attention and dense FFN, Q4_K embedding and routed experts, so the fixture never puts Q3_K on the routed pair it does not have; its dimensions are all 256 because a K-quant row cannot be a partial superblock, and its weights go through the CPU quantizers at [-0.5, 0.5) for the dynamic-range reason below. Its Q8_0 quants deliberately span only `[-8, 7]` at a scale of 0.0625: at full byte range the weights reach +/-32 and a fixture install overflows FP16 before it reaches the head, which reads as a kernel bug and is not one. The default shape's `moe_intermediate` is 16, which is NOT a whole Q8_0 block, so a test that wants to RUN a fixture install has to widen it (`crates/runtime/tests/gguf_install_refused.rs` does). **`gptoss.rs` is a different KIND of fixture from all of those and that is the point** (ROADMAP M5): the three `QuantMix` variants are Gemma-shaped installs carrying another model's block TYPES, which proves a kernel dispatches and nothing about the layer. `SyntheticGptOssShape` reproduces gpt-oss's tensor INVENTORY instead -- unfused gate/up, a bias beside every projection, a sink vector per block, RANK-2 per-expert biases in the routed blob, an untied head, an alternating window with no published pattern -- so it can be built before the 12.1 GB stream rather than after it. It found two walk holes in milliseconds each that would each have cost a 25-minute re-stream (Gotcha 16). Its gate/up and down bias widths are deliberately UNEQUAL (32 against 64) where the real 20b has both at 2880: the published file cannot distinguish the bias of a projection that outputs `n_ff` from one that outputs `n_embd`, and a fixture that copied its proportions could not either.

## Development & Test Commands

```sh
# Run fast unit tests for turbospark-repack
cargo test -p turbospark-repack

# Run network checkpoint integration tests (ignored by default, downloads large files)
cargo test -p turbospark-repack --test gemma4_checkpoint_network --release -- --ignored --nocapture
cargo test -p turbospark-repack --test hf_checkpoint_network --release -- --ignored --nocapture

# Qwen 3.6: ~20.4 GB across four shards. The ONLY test that covers the
# multi-shard walk on this family (the synthetic fixture is one shard).
TURBOSPARK_QWEN36_INSTALL_DIR=~/models/qwen36.gturbo \
  cargo test -p turbospark-repack --test qwen36_checkpoint_network --release -- --ignored --nocapture

# GGUF intake: reads only the HEADER of the real published GGUFs (a few MB
# off a 20-27 GB file, ~4 s each). With the install vars set it also asserts
# every tensor name maps and that the ArchConfig derived from GGUF metadata
# equals the one the .gturbo install declares.
TURBOSPARK_GEMMA4_INSTALL_DIR=~/models/gemma4.gturbo \
TURBOSPARK_QWEN36_INSTALL_DIR=~/models/qwen36.gturbo \
  cargo test -p turbospark-repack --test gguf_checkpoint_network --release -- --ignored --nocapture

# Which half of Gemma's fused ffn_gate_up_exps is the gate, by correlating a
# dequantized layer 0 expert 0 against the MLX install. Few KB, ~5 s.
TURBOSPARK_GEMMA4_INSTALL_DIR=~/models/gemma4.gturbo \
  cargo test -p turbospark-repack --test gguf_fused_gate_network --release -- --ignored --nocapture

# The evidence behind Gotcha 6's transcode decision. Needs no install.
cargo test -p turbospark-repack --test gguf_f32_transcode_network --release -- --ignored --nocapture

# The Q4_K reference against real published bytes: a dequantized layer 0
# expert 0 gate row of the real Qwen 3.6 Q4_K_M against the same row in the
# install. Few KB, ~5 s. AGENTS.md Gotcha 30 before reading a low number.
TURBOSPARK_QWEN36_INSTALL_DIR=~/models/qwen36.gturbo \
  cargo test -p turbospark-repack --test gguf_q4_k_network --release -- --ignored --nocapture

# The same, for Phase S's three IQ types against the candidate checkpoint.
# Covers all three in one run because the file puts a different one in each
# half of a routed expert, and a THIRD on layer 29 alone. Few KB, ~5 s.
TURBOSPARK_GEMMA4_INSTALL_DIR=~/models/gemma4.gturbo \
  cargo test -p turbospark-repack --test gguf_iq_network --release -- --ignored --nocapture
```

## The MTP head's fidelity check

`tests/mtp_install_fidelity_network.rs` correlates the INSTALLED head against
the published BF16 shard, dequantizing exactly as `dequant_int4_gemv_simd`
does (0.992-0.996 on 2026-08-18). It exists because
`tests/mtp_quantize_network.rs` answers a narrower question than its name
suggests: it quantizes a freshly-fetched row and dequantizes it with its OWN
helper, so it validates the quantizer against itself and passes whenever the
writer and the reader share a mistake (AGENTS.md Gotcha 48). Only a check
against an independent source can see a walk that wrote well-formed,
distinct, non-zero bytes that are not the RIGHT bytes -- which is the shape of
the failure this head has already had once.

## Crate Gotchas

1. **Synthetic Model Weight Meaning**: Synthetic models built by `build_synthetic_gemma4_install` use deterministic pseudo-random numbers rather than trained weights. Generated text on synthetic installs is structurally valid but semantically gibberish (and short generations may yield empty strings).
2. **`build_manifest_json` writes every family-extension field unconditionally.** `arch_validation` resolves omitted ones against the GEMMA baseline whatever family the manifest claims, so a Qwen install that leaves them out can never load. Gemma installs are unaffected (those are its own fallbacks). Do not make any of them conditional. Float fields additionally have to be binary fractions to survive serde_json's ~1-ULP default parser -- see AGENTS.md Gotcha 24.
3. **Synthetic Model Uniform Routing**: Synthetic MoE routers feature near-uniform routing logits. Expert slot permutation bugs cannot be caught by testing synthetic models alone; routing assignments must be validated structurally.
4. **The walk writes an install for every block type it can parse; whether that install RUNS is decided elsewhere, per block type.** As of Phase G Stage 2 a Q8_0 or Q4_K install opens and decodes (each has a resident GEMV, an embedding lookup and a routed-expert decode pair, all parity-tested), and so does a Q6_K one; ROADMAP Phase S adds IQ3_XXS, IQ4_XS and IQ4_NL, each with a resident GEMV plus the HALF of the routed pair its real file asks for (phase 1 for the first two, phase 2 for the third). IQ4_XS also has a selected-row embedding lookup for the Swift Qwen3.8 tier. Q4_0, Q5_0, Q4_1 and Q5_1 (tags 9, 26, 27, 28) have a resident GEMV and an embedding lookup from one shared kernel file and NO routed pair, so a dense install of one opens and a MoE install with legacy-typed experts is refused (the catalog probe checks the role: `model_io::RESIDENT_ONLY_GGUF_TYPES`). Q1_0 (41), TQ2_0 (35), TQ1_0 (34) and NVFP4 (40) join them from `dequant_ext.metal` (dtype tags 29 to 32), on the same resident-only footing; their block sizes and decode rules were read from Homebrew ggml, and `crates/compute/tests/quant_gguf_ggml_golden.rs` holds the CPU decoders bit-exact to ggml's `to_float`. Q2_0 (tag 25) and MXFP4 (tag 14) gained the same resident GEMV and embedding lookup from that file, so EVERY GGUF block tag the writer defines now has a resident kernel, and the open-time `GGUF_BLOCK_DTYPES && !EXECUTABLE_GGUF_DTYPES` guard has no live exemplar (its three old tests were re-pointed at a forged-tag size check; the guard is kept for the next type tagged ahead of its kernel and is untested until then). The Q8_0-oracle whole-model test asserts finiteness first because `f32::max` drops NaN. The Unsloth fork's IQ1_XS, IQ1_XXS and IQ1_XXXS (ggml ids 64 to 66, dtype tags 33 to 35) run resident and routed too (grids generated by `scripts/gen_iq1_narrow_grids.py`, decoders held to a build of the fork). EVERY type in `EXECUTABLE_GGUF_TYPES` now has a resident GEMV, an embedding lookup and BOTH routed phases (`moe_gguf.metal` hand-written halves, `moe_gguf_ext.metal` generated ones), so `RESIDENT_ONLY_GGUF_TYPES` is empty; Q2_0's phase 2 serves a top_k of 10 (hand-written) or at most 8 (generated), and batched prefill stays gated on the Affine layout so these fall back to the per-token path. Q8_1 and Q8_K are ggml's activation formats and never appear in a model file, so they stay named-and-refused. The two gates are `model_io::validate_quant` reading the manifest's `ggmlType` against `model_io::EXECUTABLE_GGUF_TYPES`, and `RealForwardRunner::open` reading the resident index's dtype tags against its own copy of that set. Do not widen either without landing kernels: both directions are asserted in `crates/runtime/tests/gguf_install_refused.rs`, which also decodes a Q8_0 install. AGENTS.md Gotchas 29 and 30 list the traps in the format and in checking it against real files.
5. **The ranged GGUF `*_network` tests cost KB or MB, not GB, and none downloads a checkpoint. The two INSTALL tests are the exception and stream instead.** `gguf_install_network.rs` (Gemma Q8_0) and `gguf_qwen_install_network.rs` (Qwen Q4_K_M) each read the published file over HTTP a layer at a time and write only the install, 25 GB and 19 GB respectively, in about 24 minutes. What they buy over the ranged tests is everything the fixture cannot show: every hole the real files exposed was in the SHAPE of the model rather than the block format (a rank-1 INT8 transcode target, a manifest slot probe anchored to `blk.0.` on a hybrid model whose layer 0 has no `attn_q`, an INT4-only fused kernel, and Qwen's gated-DeltaNet convention gap -- ROADMAP item 10). `gguf_qwen_core_probe.rs` is the diagnostic that followed, comparing a GGUF install's resident core against the MLX one tensor by tensor. The rest read ranges off a 20-27 GB remote file and finish in seconds. `gguf_checkpoint_network.rs` reads the header and is the only place a name-mapping hole or a converter disagreement can surface, because a synthetic fixture only ever contains names its author already knew: run it after touching `gguf_names.rs` or `gguf_config.rs`. Its three `scopes_phase_s_*` cases survey candidate sub-4-bit checkpoints for ROADMAP Phase S and print a ggml type histogram in BYTES; read the UNSIZED rows before the percentages, because a type with no `ggml_type_block` row is one this port cannot ingest and on a mixed file that is usually the routed experts (printing it as 0 bytes once made an imatrix file look 76% Q8_0, and the sized total not matching the published file size is what catches it). `gguf_fused_gate_network.rs` reads two output rows (a Q8_0 row of `hidden` elements is `hidden / 32 * 34` CONTIGUOUS bytes) and `gguf_f32_transcode_network.rs` reads whole norm and router tensors, which are vectors and a small matrix, and `gguf_q4_k_network.rs` reads 16 consecutive Q4_K rows (`hidden / 256 * 144` contiguous bytes each) to hold the Q4_K reference against real bytes. Before budgeting a download for the next GGUF question, check whether the answer is a contiguous byte range; the block layout makes more of them so than the planar affine layout would. `scopes_the_dense_llama_candidates` (ROADMAP M4 Phase 0) is the same trick applied to CHOOSING a checkpoint rather than decoding one: three headers decide which dense `llama` file the dense half should target, by reading whether it carries `rope_freqs.weight` and whether every block type in it already has a kernel. It uses `try_fetch` rather than `fetch`, because a candidate this parser REFUSES is itself a result and must not kill the survey -- TheBloke's 2023 Llama 2 is GGUF v2 and reports as a row. Note the gate it must NOT apply: F32/F16/BF16 are transcoded at repack (Gotcha 6) and never reach a dispatch, so checking them against `EXECUTABLE_GGUF_TYPES` (a set of BLOCK types) marks every candidate blocked, which is what its first run did.

   **Pin a new network test from HEADERS, no download.** `curl -sI` on `.../resolve/main/<any file>` returns `x-repo-commit`, which is the revision to pin instead of `main`; `curl -sI` on a shard returns `x-linked-size` and `x-linked-etag`, the published byte size and the file's SHA-256. Seconds, no bytes, and it is how `qwen38_checkpoint_network.rs`'s MTP arm pinned `Qwen/Qwen3.8-27B`. Note a content GET needs `-L`: a `resolve/` URL without it returns a ~300-byte redirect page that fails as invalid JSON rather than as an HTTP error.

   **A streamed install writes its resident region ONCE, at the end.** `read_resident_entries` accumulates the whole region in memory before `build_resident_weights_bin_mixed` writes it, so the target directory stays 0 bytes for the entire walk (~15 min on qwen38). `du` on it is not a progress signal; watch the process RSS and `nettop -P -l 1 -n -x` instead.

6. **GGUF's F32 norms and F32 router are TRANSCODED at repack time, and nothing F32 reaches the install.** `gguf_checkpoint/transcode.rs::transcode_f32` narrows F32 to BF16 by default and INT8-affine-quantizes the router. The decision rests on measurement, not preference (`tests/gguf_f32_transcode_network.rs`): llama.cpp UPCAST norms that are BF16 in the original checkpoint, so narrowing them back is bit-exact and costs nothing, and the router transcode applies the same INT8 affine the MLX path already applies to the same tensor without moving the routing decision. Do not re-open this as a tradeoff; it was measured to a conclusion. See AGENTS.md Gotcha 29. Three things to know about the implementation. The INT8 set is keyed by CANONICAL NAME per family (`int8_transcode_targets`), not by rank: Qwen's `linear_attn.conv1d.weight` is a rank-2 F32 tensor the runtime reads as BF16 while `mlp.gate.weight` is rank-2 and must be dtype 5, so rank does not decide. BF16 is the safe default because a mis-targeted tensor fails LOUDLY at `open()` (`norm_view`'s byte-size check, or `encode_gemv_any`'s "no dispatched GEMV kernel"). And the manifest's `router` slot consequently says `affine`/8/group-64, which is not a relaxation of the Stage 1 refusal but a true statement about the bytes: the other four slots still say `"gguf"` and are what `load_manifest` refuses on. A converter that did NOT upcast is not rejected (there is nowhere else to put the values), but every lossy value is counted into `GgufRepackOutput::lossy_narrowing` and reported through the streamed writer's `progress` callback.

7. **A Qwen GGUF's V-HEAD AXIS is ordered llama.cpp's way, and the convention belongs to the AXIS rather than to a list of tensors.** llama.cpp interleaves V heads where MLX keeps them contiguous: GGUF head `h` is MLX head `2h` for the first half and `2(h - heads/2) + 1` for the second, which is Qwen's two-V-heads-per-K-head grouping written one way by each side. `v_head_axis` in `gguf_checkpoint/transcode.rs` owns the table and `apply_source_convention{,_bytes}` apply it; `ssm_a` additionally holds `-exp(A_log)` where the install carries `A_log`, so that one tensor takes a value transform as well. All measured, never read off the converter (`tests/gguf_qwen_core_probe.rs`, `tests/gguf_qwen_quant_probe.rs`). THE COSTLY MISTAKE WAS SCOPING IT AS THREE TENSORS: the three GGUF ships as F32 were characterized first only because a BF16 probe can compare them directly, and fixing just those left the model generating gibberish, because five more tensors index the same axis and are QUANTIZED (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`). Ask whether a new tensor has a V-head dimension, never whether it is F32. Two implementation notes. The SPAN differs per tensor (one element of `A_log`, `value_head_dim` rows of `in_proj_z`, `value_head_dim` COLUMNS of `out_proj`), so one shared helper call with one stride is wrong in a way that still correlates high. And the quantized ones are permuted AS BYTES, never dequantized: every block layout here tiles along the fastest-varying dim, so a row is a contiguous run and a V head is a whole number of blocks. **THAT SENTENCE WAS FALSE UNTIL Ornith-1.5, AND THE GAP IS BYTES-VERSUS-BLOCKS**: the guard checked `row_bytes * span % cols == 0`, which a Q4_K `out_proj` at 4096 columns PASSES (a 128-column head is 72 bytes) while being exactly half a 144-byte superblock, so the permutation cut through the packed 6-bit scale header. The tensor dequantized to non-finite values and the install wrote, validated, opened, and died at the sampler four layers from the cause. The condition is on ELEMENTS (`span % block_elements == 0`) and Q8_0 is the only type that satisfies it at a 128-element head (block 32); Q4_K and Q6_K are both 256 and are refused AS BYTES (`apply_source_convention_bytes` stays as the backstop), which is not recoverable by any byte rearrangement. **THE WALK NOW RE-ENCODES INSTEAD OF REFUSING** for the dense and MoE GDN families: `gdn_out_proj_needs_q8_0_requant` (shared with the catalog probe, which warns on the same tensors) selects a K-quant or IQ `out_proj` whose block is wider than a V head, and `resident_entries` dequantizes that one tensor, applies `apply_source_convention` in f32, and stores Q8_0 (counted in `lossy_narrowing`; about 0.4% of the block maximum per element, far under the K-quant's own step; the install grows by 34/32 bytes per element minus the source's). Evidence: `a_k_quant_ssm_out_narrower_than_a_block_is_requantized_to_q8_0_in_v_head_order` (independent oracle, mutation-checked by dropping the permutation) and a real `netprojects/Qwen3.8-27B-pi-adapted-GGUF` Q4_K_M install that decodes coherently under the chat template (2026-11-19, 8-9 tok/s, speculation off: the GGUF's MTP head `blk.64.nextn.*` is excluded from the trunk). Q3_K, Q5_K, Q6_K and the IQ types take the same path and are NOT yet run on a real file -- the de-interleave draws output heads `2k` and `2k+1` from source heads `k` and `k + H/2`, i.e. two different source superblocks. Every Qwen install before Ornith passed because `Q4_K_M` puts Q8_0 on the attention and gated-DeltaNet tensors (Gotcha 29) and only Ornith's converter put `ssm_out` at Q4_K.

   The measurements, against the real `Qwen3.6-35B-A3B-Q4_K_M` install and the MLX one, both local and both deterministic (no error bars; treat movement as a real change). Mean |Pearson| per tensor over all 30 gated-DeltaNet layers, from `tests/gguf_qwen_convention_patch.rs`:

   | tensor | as-is | de-interleaved |
   |---|---|---|
   | `A_log`, `dt_bias`, `conv1d.weight` | exact after their transform | -- |
   | `in_proj_a.weight` | 0.23927 | 0.99372 |
   | `in_proj_b.weight` | 0.22200 | 0.99359 |
   | `in_proj_qkv.weight` | 0.08339 | 0.99514 |
   | `in_proj_z.weight` | 0.09297 | 0.99525 |
   | `out_proj.weight` (COLUMNS) | 0.12832 | 0.99542 |

   Correlation and not equality because the two installs hold different quantizations of the same trained weights; the three BF16 rows ARE exact, at worst relative error 0.000000 for the pure permutations and worst ABSOLUTE 0.003783 for `A_log` (against a BF16 double-rounding bound of `(1 + max|A_log|) / 512 = 0.0111`). Relative error is the wrong metric for `A_log` because it passes through zero, which reads 0.196 and means nothing -- the same trap the router transcode hit at 166. Coverage: norms bit-identical on all 40 layers (110 tensors), the de-interleave exact on all 60 permutation-only tensors. Where a tensor has one row per head the permutation is RECOVERABLE outright by argmax over a 32x32 row correlation matrix, which is stronger than confirming a guess; `in_proj_b` recovers `[0, 2, ..., 30, 1, 3, ..., 31]` exactly while `in_proj_a` scatters four entries because those rows are near-constant and `pearson` returns 0.0 by contract (Gotcha 30 again).

   Repacking the real file reports 130 lossy-narrowing warnings: 101 norms (40 `attn_norm`, 40 `post_attention_norm`, 10 `attn_q_norm`, 10 `attn_k_norm`, 1 `output_norm`) plus 29 of the 30 `ssm_a`. That count moved from 131 when this transform landed and is NOT a regression: `ssm_a` is now narrowed as `ln(-ssm_a)`, so what is measured is the logarithm's BF16 alignment rather than the source's. Layer 0's 32 values happen to land on the grid; the rest lose 3 to 14 each.

   VERIFY THIS CLASS OF FIX BY PATCHING THE INSTALL, NOT BY REPACKING. The tensors sit at fixed `file_offset`/`size_bytes`, every transform preserves length, and `RealForwardRunner::open` runs no receipt or SHA-256 check (`model_io` has a verifier; the open path never calls it), so a whole-model coherence test costs seconds against a streamed repack's ~21 minutes. Run the repack ONCE at the end as the proof that the walk writes what the patch wrote. `tests/gguf_qwen_convention_patch.rs` is idempotent (it patches only a tensor whose transform agrees with the MLX install better than the bytes already on disk), so a second run is a no-op rather than a double permutation.

8. **A DENSE checkpoint takes the same walk, and every place the walk assumed routed experts turned out to be a DEFAULT stated wrong rather than a missing branch** (ROADMAP M4). `write_gguf_install_streamed` already had a `plan.routed.is_empty()` arm, so the shape was there; what was not there was what the empty case should SAY.
   - **`manifest.quant` has five fixed slots and no architecture fills all five.** A probe that finds nothing answers `absent`, `validate_quant` refuses `absent` because it is not a block type with a kernel, and a perfectly runnable install fails to open with a message about a component it never had. Three slots did this on a dense model (router, routed expert, shared expert), each found by one five-minute re-stream of the real Mistral. Every inapplicable slot now falls back to the ATTENTION type, as one rule (`or_attention`) rather than three patches: it is executable exactly when the install is. These are DEFAULTED statements, not measured ones, so anything resolving a DISPATCH must read the resident index or `packed_experts/layout.json` (Gotcha 10 in `crates/runtime` already requires that).
   - **The dense branch goes through `StreamingGturboWriter` at ZERO layers**, not through `write_gturbo_install_with_resident_index`, purely because the latter cannot carry a quant block and writes `"quant": null`. The two produce a byte-identical `layout.json`. It matters as soon as the model's `(num_layers, hidden_size)` collides with a shipped baseline, which `is_production_arch` keys on: Mistral 7B's `(32, 4096)` is Mixtral 8x7B's exactly.
   - **`head_dim` fell back to the family BASELINE when `attention.key_length` was absent**, where llama.cpp's own default is `embedding_length / head_count`. See AGENTS.md Gotcha 39; the general rule is that an optional key's fallback belongs to the FORMAT, never to a neighbouring model.
   - **`rope_freqs.weight` is REFUSED, not ignored.** It was an `Ignored` row until this phase made dense installs runnable and so made a Llama 3.1 checkpoint reachable. Dropping learned RoPE scaling gives a model wrong only past the training length.
   `tests/gguf_checkpoint.rs::a_dense_llama_gguf_installs_and_its_manifest_loads` is the fixture that catches all of it in milliseconds, and its absence is why the real file found the slots one per round trip: every other GGUF fixture is MoE, so nothing had ever asked what the walk writes when `plan.routed` is empty.

   **THE SAFETENSORS WALK HAD THE SAME TWO BUGS AND KEPT THEM UNTIL ROADMAP's 1-BIT ENTRY**, because its dense path wrote no quant block at all so nothing could read one. `write_gemma4_install` and `write_gemma4_install_streamed` both routed an empty-layer install through `write_gturbo_install_with_resident_index`, which writes `"quant": null`; both now go through `StreamingGturboWriter` at zero layers with `set_quant`, exactly as the GGUF side does. That immediately exposed the second half: `manifest_quant`'s router probe answers the model's DEFAULT width for a model with no router, and `validate_quant`'s router row accepts 8 only, so the dense `llama` fixture stopped opening the moment it started declaring its quantization. `manifest_quant_for(quant, family, has_experts)` now mirrors the ATTENTION slot into the three MoE slots when there are no experts -- `or_attention` on this side -- and `validate_quant` accepts a slot byte-identical to the attention one as the DEFAULTED statement it is. Found by a fixture in milliseconds; it would have been a 20-minute stream.

9. **The walk NARROWS every unquantized tensor to BF16 and records what that cost, because BF16 is the only unquantized width this port can dispatch.** `narrow_raw_to_bf16` replaced a `raw_dtype_tag` that mapped `BF16`/`F16`/`F32` onto three raw tags, of which `crates/runtime` reads exactly one: every consumer of an unquantized tensor (`norm_view`, `read_bf16_host`, every kernel binding a `device const bfloat*`) identifies it by BYTE SIZE and decodes it as BF16. F16 is the same width, so a verbatim F16 norm is misread rather than refused -- no error, values wrong by up to 2^112. Nothing found it for four checkpoints because all four are BF16 throughout; `prism-ml/Bonsai-27B-mlx-1bit` writes F16 for every unquantized tensor. **This is the GGUF side's `transcode_f32` decision made on the OPPOSITE measurement**, which is why both are worth reading together: that one narrows F32 that llama.cpp had upcast from BF16 and is exactly lossless (Gotcha 6), this one narrows real F16 and is not. Measured off the real header before any code: the five RMS-norm families lose 19.5% of their values at a worst relative error of 0.003891 (2^-8, BF16's quantum) and the gated-DeltaNet tensors lose nothing, because that QAT checkpoint stores them on a grid coarse enough to be exact in both. The real repack reproduces it: 161 tensors narrowed lossily, 546,190 values, 192 GDN tensors clean, reported through the streamed writer's `progress` callback rather than counted in silence. Gotcha 9 states the rule and the judgement; `tests/synthetic_qwen35.rs`'s two narrowing cases pin it, and the fixture had to be changed to write F16 for them to mean anything -- it was forked from the Qwen 3.6 one and had inherited BF16 norms beside correctly-F16 companions.

10. **`block_count` COUNTS THE MULTI-TOKEN-PREDICTION BLOCK, and the trunk is `block_count - nextn_predict_layers`.** llama.cpp writes a drafter head as one more `blk.<n>.` block: `Ornith-1.5-35B-A3B` reads 41 and 1 for a 40-layer model. Taking `block_count` verbatim derives a 41-layer config whose mask calls index 40 LINEAR when the head is full attention -- structurally valid, wrong graph. Absent means 0 (AGENTS.md Gotcha 39: the default belongs to the FORMAT), so every file installed before Ornith is unchanged. `plan::classify` takes the trunk count for the same reason and skips the head's blocks by name.

    **THE CHEAPEST REFERENCE FOR "WHICH TENSOR IS WRONG" IS THE PUBLISHED BF16 REPO, READ BY RANGE** (`tests/ornith_tensor_probe.rs`). `gguf_qwen_quant_probe.rs` correlates two INSTALLS, which needs a second multi-GB artifact and is unavailable for any model published only as GGUF plus BF16. A row of an `[out, in]` matrix is contiguous on both sides -- safetensors is row-major and every block layout tiles along the fastest-varying dim -- so a few KB per tensor settles it with no download. Rank the results WORST FIRST and the ranking is the diagnosis: it named `out_proj` as non-finite against 0.997-1.000 for twenty-one siblings, in one run, after a day of guessing at conventions one at a time.

11. **A CONTROL VECTOR'S `direction.N` IS llama.cpp's BLOCK `N`, and this crate read it as block `N - 1` until 2026-08-24.** The format is borrowed so that files interchange with `repeng` and llama.cpp, and for the life of the surface they did not: every vector written here sat one block early elsewhere, and every foreign vector read here was applied one block early. Settled by READING rather than measuring, from sources that agree -- `common.cpp` writes `direction.N` to buffer offset `n_embd * (N - 1)`, `llama-adapter.cpp` reads block `il` from `n_embd * (il - 1)` looping from `il = 1`, and `llama.h`'s own comment says the buffer starts "from layer 1". Confirmed afterwards against a published Llama-3-8B vector, which reads **31 covered of 32 spanned** (blocks 1..31, exactly llama.cpp's apply range) where the old reader made the same bytes 31 of 31.

    **THE FAILURE WAS AN INFERENCE, NOT A MISSING FACT, which is what makes it worth a gotcha.** The module recorded correctly that llama.cpp rejects `direction.0` by name and that its apply loop never reaches block 0, then concluded the indices must shift down by one. They do not: block 0 goes unsteered precisely BECAUSE the lowest direction lands on block 1. The old mapping steered block 0 first, contradicting the invariant it cited two sentences earlier -- so the refutation was internal and available from the first commit. A true fact about a reference is not a reading of it, and an honest `UNVERIFIED` beside a derived convention makes it look measured-open rather than reasoned-and-wrong. It survived five sessions on that.

    Two consequences for the code. `turbospark.layer_base` is READ now (1 or absent is llama.cpp's numbering, 0 is this port's old one, anything else refused) where it had been stamped since the first commit and honoured by nothing -- Gotcha 9's shape, and giving it a consumer is what let the correction land without reinterpreting the vectors already on disk or moving a frozen row. And `write_control_vector` takes a `BTreeMap<usize, Vec<f32>>` rather than a dense slice, because a dense 0-based slice ALWAYS has a block 0 and this format cannot name one; a block-0 entry is refused rather than dropped.

12. **A COMPONENT'S CONFIG SAYS WHAT THE ARCHITECTURE HAS; ONLY THE TENSORS SAY WHAT THE ARTIFACT SHIPS -- AND FOR THE VISION TOWER THE TWO DISAGREE ON A PUBLISHED CHECKPOINT.** ROADMAP M-V3 ingests `vision_tower.*` for the `qwen3_5` family. FIVE published checkpoints declare a `vision_config`, and all five declare the IDENTICAL tower: depth 27, hidden 1152, intermediate 4304 (**not** the 4608 the planning table guessed by analogy with the merger's width), `num_position_embeddings` 2304, `mrope_section` [11, 11, 10] and the same four token ids -- `Qwen/Qwen3.8-27B`, `prism-ml/Bonsai-27B-mlx-1bit`, `prism-ml/Ternary-Bonsai-27B-mlx-2bit`, `ornith-ai/Ornith-1.5-35B-A3B` and `-9B`, read off the published files rather than inferred. **`ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit` ships NO `vision_tower.` tensor at all.** It is `ornith_config.rs`'s own "DECLARED AND UNSHIPPED" note, one component over from `mtp.*`.
    Three consequences, each of which would break something that works today.
    **`ArchConfig.vision` describes the INSTALL, not the checkpoint**, so `parse_qwen_gdn_dense_config` deliberately leaves it `NONE` and `parse_vision_config` is a SEPARATE parse the install driver calls. Folding it in would compare 27 against the 0 every existing install declares -- AGENTS.md Gotcha 24 exactly, refusing every qwen35 and qwen36 install ever written -- and would redden `every_published_checkpoint_parses_to_one_baseline` and both Ornith cases, which assert `derived == baseline` on the whole struct.
    **`vision_should_ingest` is a CONJUNCTION** of the caller's request (`arch.vision.is_active()`) and the artifact's answer (`!vision_bases.is_empty()`), and the terms fail in opposite directions: the first keeps every existing text-only walk byte-identical, the second stops a correct request from writing a manifest that claims a tower whose `packed_vision/` files do not exist, which would stop a WORKING install from opening.
    **`vision_arch_for_manifest` zeroes the declaration when nothing was written**, so the manifest states what the install HAS. That is the MTP head's rule -- whether an install carries a drafter is answered by whether `mtp.fc.weight` is in the resident index, with no flag that could disagree with the bytes -- applied to a component that does have a manifest field.

13. **THE TOWER IS THE ONE COMPONENT HELD AT FP16, WHICH IS `narrow_raw_to_bf16`'s RULE POINTING THE OTHER WAY -- AND THE TWO PUBLISHED CHECKPOINTS DISAGREE ABOUT THE SOURCE DTYPE.** Gotcha 9 narrows every unquantized TEXT tensor to BF16 because BF16 is the only unquantized width the text kernels dispatch. M-V2's vision kernels bind `half` and are alone in `crates/gpu` in doing so, so `convert_raw_to_fp16` exists beside it and sending the tower through the BF16 narrowing would throw away three mantissa bits to store a precision nothing then reads.
    **Both arms are needed and a fixture only reaches one.** `prism-ml/Bonsai-27B-mlx-1bit` ships the tower F16 (verbatim copy); `mlx-community/Qwen3.8-27B-4bit`, the artifact the real M-V3 gate streams, ships the SAME 333 tensors at the SAME shapes in **BF16** (a real conversion). A walk handling F16 alone passes every fixture built from the 1-bit file and refuses the very checkpoint the milestone exists to ingest. The synthetic tower is F16 like the dense fixture it hangs off, so `a_bf16_tower_converts_to_fp16_exactly_in_the_normal_range` covers the other arm offline.
    **BF16 to FP16 is EXACT in FP16's normal range, measured rather than argued**: the mantissa WIDENS (7 bits to 10) so it cannot round, and all 7,680 BF16 values in [2^-14, 65504] round-trip bit-for-bit. Only the EXPONENT can fail, and the two ends are treated differently on purpose. Above 65504 the value is **REFUSED by name, never clamped**: BF16 reaches 3.4e38, and an `inf` weight is AGENTS.md Gotcha 59's failure mode -- it does not crash, it becomes NaN in the activations, and NaN then reads as a PERFECT score on every rank and top-k instrument downstream. Below FP16's smallest normal it degrades into subnormals and is COUNTED, because a weight that small contributes nothing a norm can see and refusing one would reject a checkpoint over a value it does not use.
    **MEASURED ON THE REAL CHECKPOINT** (`mlx-community/Qwen3.8-27B-4bit`, 2026-08-27): 333 tensors ingested as 27 blocks plus 9 resident, the overflow refusal NEVER fired, and 126 of the 333 carried values in FP16's subnormal range totalling 167,167 -- so the loss is confined to values a norm cannot see, and the other 207 tensors are exact. The per-block stride is 30,490,624 bytes, which is the 30,479,008 the twelve roles' shapes predict rounded up to the 16 KiB page. Note that page: it is `GTURBO_PAGE_BYTES`, not the OS's 4 KiB, and an assertion hardcoding 4096 reads as a plausible near-miss (the 11,616-byte gap is one 16 KiB page and not three 4 KiB ones).
    **`shape4` TRUNCATES AND THE PATCH EMBEDDING IS RANK 5.** `patch_embed.proj.weight` is `[1152, 2, 16, 16, 3]`, so recording it through `shape4` drops the channel count and leaves an index whose shape's PRODUCT no longer equals the tensor's element count -- bytes intact, every length check passing, and a later reader computing `rows * cols` simply getting a smaller number than the tensor has. `resident_shape` flattens the trailing dims instead, which is also the shape the tensor is USED at: the conv has kernel == stride, so it is a plain GEMM matrix and no conv kernel exists or is wanted. It records `(1152, 1536)`, verified on the real install.
    **The runtime's half is a NAME-SCOPED gate.** `readable_resident_dtype` takes the tensor's name and accepts tag 2 only under `vision.`, because `norm_view` and `read_bf16_host` are dtype-BLIND and decode by byte width -- so an FP16 tensor either reaches is misread rather than rejected. Granting tag 2 outright is not a narrower bug than the one the refusal prevents, it is the same one; `an_fp16_resident_tensor_is_refused_unless_it_is_the_vision_tower` is the half that could otherwise rot, since nothing else says the exception did not widen.


14. **A 429 IS THE ONE STATUS THAT MEANS "TRY AGAIN", AND THE RETRY LADDER TREATED IT AS PERMANENT.** `read_chunk_retrying` returned on ANY non-206 (`Err(e @ UnexpectedStatus { .. }) => return Err(e)`), under a comment whose reasoning was sound for the case it was written for: "a range the server will not serve at all is not going to start working" is true of 404 and 416. It swept in 429 and 5xx, which are the server saying "not now" -- so a rate limit aborted the whole walk on its FIRST occurrence, and this walk CANNOT RESUME, so a twenty-minute 16 GB stream restarted from zero.
    Found by M-V3's own network gate: three consecutive `qwen38` streams died this way. `throttled_status` (429 plus 500/502/503/504) now retries under `throttle_backoff`, which honours the server's `Retry-After` when it sends one and otherwise grows from ONE SECOND rather than the transport ladder's 250ms -- re-hammering a limiter four times a second spends all eight attempts before the window moves, which is how a transient limit reads as a permanent refusal. Capped at 30s, so eight attempts span about two minutes against a walk that already takes twenty. The fourth run passed.
    **THE DIAGNOSIS THAT WAS WRONG IS WORTH KEEPING.** `huggingface.co/resolve` publishes `ratelimit: "resolvers";r=...;t=...` against a `q=3000;w=300` policy, and the dense `qwen38` walk issues roughly 2,900 ranged GETs (851 resident tensors at three planes each, plus 333 vision ones), so "the walk trips the 3000-per-5-minute cap" fits the arithmetic exactly and is FALSE. That bucket read 2,998 of 3,000 remaining at the moment of failure. The 429 comes from the Xet CDN bridge the 302 redirects to, which has a separate quota that no response header here exposes -- so the observable limit and the binding one are different limits, and a number that fits is not evidence that it is the number. Gotcha 30's shape on a network axis.
    A LIST rather than `>= 500`, so a future status stays fatal until someone establishes otherwise: the bug being fixed came from a rule that was too broad, and widening it back by default repeats that mirrored. `a_rate_limit_is_throttled_and_a_missing_range_is_fatal` pins both directions, and a 404 must still fail on the first attempt rather than eight times.

15. **Qwen's `linear_attn.A_log` and `linear_attn.dt_bias` have NO `.weight`
    suffix**, unlike every other tensor in the checkpoint. They are plain
    BF16 `[num_v_heads]` parameters, not projections. Appending `.weight` by
    analogy gets a `MissingTensor` at open, which is the GOOD case; the bad
    case is a name filter keyed on `.weight` quietly dropping them. Qwen's
    routed experts also live under `.mlp.switch_mlp.` rather than Gemma's
    `.experts.switch_glu.`, and THAT one fails silently in the other
    direction: an unrecognized routed marker makes every expert a resident
    tensor, which loads and generates fine, just with the whole expert table
    pinned. `routed_marker` in `gemma4_checkpoint/` owns the mapping, and
    `tests/synthetic_qwen.rs` pins both families' markers.

16. **A ROUTED SUB-TENSOR IS NOT ALWAYS A MATRIX, AND NOT EVERYTHING IN AN
    EXPERT BLOB IS A QUANTIZATION SCHEME.** `gpt-oss` is the first checkpoint
    to put a per-expert BIAS in the routed blob, and both halves of the walk
    had assumed otherwise since Phase G. Neither assumption was wrong when
    written; both were unstated defaults one new model turned into refusals.
    - **`plan.rs` demanded RANK 3.** Every routed tensor before this was
      `[in, out, experts]`, a matrix per expert. A bias is `[out, experts]`,
      a VECTOR per expert, and the walk refused it by name. `routed_body_dims`
      drops the trailing expert axis and takes whatever is left, so the two
      ranks are one case. The nastier half was the shape RECORD rather than
      the refusal: `out_total` was read as `dims[1]`, which on a rank-2 bias
      is the EXPERT COUNT, a plausible number that would have written a
      correctly-sized blob with a nonsense logical shape. No byte assertion
      catches that.
    - **`gguf_manifest_quant` counted the F32 bias planes as routed BLOCK
      TYPES**, so `validate_quant` refused a runnable install for "F32 has no
      kernel". A bias is a COMPANION: `moe_gguf.metal` reads it as a plain
      `device const float*` off an offset the weight's kernel already
      resolved, exactly as the affine layout's `gate_scales` relates to its
      packed run. These escaped notice only because an affine blob's sources
      are not GGUF tensors, so the histogram never saw one. Excluded by ROLE
      rather than by `dtype != F32`, so a future BF16 bias is classified by
      what the sub-tensor IS.

    Both cost milliseconds against `SyntheticGptOssShape` and would have cost
    a 25-minute re-stream apiece against the real 12.1 GB file: Gotcha 8's
    fixture-before-download rule paying off a second time. Note the fixture
    had to DIFFER from the real file to be useful. gpt-oss's `hidden` and
    expert width are both 2880, so the published checkpoint cannot tell a
    gate/up bias from a down bias, and a fixture copying its proportions
    could not either.

17. **Two GGUF header facts that bite and are not covered by the transform
    gotchas above.** The data region is ALIGNED, not adjacent: tensor offsets
    are relative to the end of the tensor table rounded UP to
    `general.alignment` (default 32), and skipping the rounding shifts every
    tensor in the file by up to 31 bytes. And `general.architecture` is the
    CONVERTER's name rather than the family's: Qwen 3.6 GGUFs say
    `qwen35moe`, so deriving the string from `ModelFamily::as_str()`
    recognizes no real Qwen GGUF.

18. **A FIELD ADDED TO THE MANIFEST AND TO `arch_validation` IS NOT YET
    READABLE, AND `peek_manifest_arch` IS THE THIRD PLACE THAT HAS TO LEARN
    IT.** M-V3 taught `gturbo_writer` to WRITE the tower's fifteen `vision*`
    fields and `arch_validation` to CHECK them, and stopped there. The
    peeker -- which is how `crates/cli`'s real generation path and
    `crates/bench`'s harness reconstruct an `ArchConfig` from an installed
    directory -- never read them back, so both resolved a vision install to
    `VisionConfig::NONE`. The install opened, decoded text correctly, and
    refused an image as though it were headless: no error, no warning, and a
    manifest that plainly declares `visionDepth: 27` two feet away.

    Found by M-V4's real-checkpoint parity gate on its first run, minutes into
    a 15 GB install. `the_manifest_peeker_reads_the_tower_back`
    (`tests/synthetic_qwen35_vision.rs`) now finds it in milliseconds and
    mutation-checks clean.

    **Its fallback is `unwrap_or(0)` and NOT the family baseline every other
    extension field in that function uses**, which is the one place the
    peeker's own rule does not apply. `arch_validation` compares
    `a.vision_depth.unwrap_or(0)` for the reason its own comment gives: an
    absent field means the install declares no tower, and another family's
    answer about ITS tower is not evidence (AGENTS.md Gotcha 24's shape). The
    two happen to agree today because every shipped baseline carries `NONE`,
    so writing it correctly costs nothing now and is what keeps the next
    multimodal baseline from resolving every other family's installs to its
    own tower.

    The general rule: a new manifest field has THREE consumers, not two --
    the writer, the validator, and the peeker -- and only the first two fail
    loudly when one is missed.

19. **`vision_tower.*` IS NOT CONTIGUOUS IN EVERY CHECKPOINT, AND
    `fetch_vision_tower.py`'s OVER-FETCH WARNING IS NOW MEASURED RATHER THAN
    HYPOTHETICAL.** That script issues ONE ranged GET spanning the min..max
    byte offset of every `vision_tower.` tensor, and its docstring says a
    future checkpoint interleaving them with trunk tensors would make it
    over-fetch rather than miss data. `mlx-community/Qwen3.8-27B-4bit` is
    that checkpoint: the span is 4,885 MiB for 879 MiB of tensors, where
    `prism-ml/Bonsai-27B-mlx-1bit`'s is 879 for 879. The over-fetch is
    correct and costs disk, not accuracy.

    It also takes an optional REVISION now, and that is load-bearing for any
    comparison rather than a convenience. The published towers have IDENTICAL
    shapes across checkpoints, so pairing a revision-pinned install with a
    tower fetched at `main` compares two different models and fails nothing
    loudly -- the same class of silence as Gotcha 12's declared-but-unshipped
    case.

20. **BOUND THE FILE BEFORE TRUSTING GGUF METADATA.** A control-vector loader
    that reads an entire caller-selected file before parsing lets file size
    become a memory-allocation input, before `direction.N` or other checked
    ranges can help. Read only a fixed maximum plus one byte, reject an
    oversized file before parsing, and keep the metadata range checks as a
    second layer. The regression must use a sparse file larger than the cap so
    it proves the refusal happens before parsing or allocation.

21. **CHECK SAFETENSORS SHAPES BEFORE DECODING OR SLICING.** Header-provided
    dimensions are attacker-controlled inputs, so validate `u64` to `usize`
    conversions, architecture shape equality, checked element and byte counts,
    and payload length before allocating or taking row slices. Keep special
    cases such as shared gates explicit, and test an overflowing shape as well
    as an ordinary architecture mismatch.

22. **VALIDATE ROUTED GGUF ROLES BEFORE SIZING EXPERT SLOTS.** Packed expert
    layout assumes architecture-sized rows for each gate, up, down, fused, and
    bias role. Check rank, dimensions, and bias dtype by role before computing
    per-expert bytes or page strides; otherwise a malformed but sizeable tensor
    can produce a blob whose Metal indexing contract is already broken.

23. **PRESERVE TOKENIZER AND TEMPLATE SIDECARS DURING STAGED REPACK PUBLISH.**
    A staged repack writes to `install/` inside a locked, hidden sibling
    (`.<name>.staging.<pid>.<n>/`, `gemma4_checkpoint/staging.rs`) before
    renaming it to replace the target directory. If the existing directory already
    contained sidecar files (such as `tokenizer.json`, `tokenizer_config.json`,
    or `chat_template.jinja`), the staged writer must preserve those regular
    files by copying them into staging before atomic rename, while skipping
    generated targets like `manifest.json` and `model_weights.bin`.
