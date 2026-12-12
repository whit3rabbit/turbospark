---
description: Understanding MoE streaming, slot cache math, process memory footprint, and context window capacity.
icon: memory
---

# Memory and Capacity

One of TurboSpark's primary architectural advantages is fine-grained Mixture-of-Experts (MoE) streaming: routed expert weights remain on SSD until required by the active token, allowing 20B to 35B parameter models to run with a small bounded process memory footprint on Apple Silicon.

## Key Concepts: Footprint vs. Size

Understanding memory in TurboSpark requires distinguishing four metrics:

1. **On-Disk Size**: The compressed download or packed file size on SSD (e.g., ~18 GB for Qwen 3.6 35B INT4, ~69 GB for Swift-1.5 IQ2_XS).
2. **Process Peak Footprint (`phys_footprint`)**: The physical dirty memory allocated by the TurboSpark process during inference, measured by macOS task diagnostic counters.
3. **Working Set**: The total system memory including file-backed memory-mapped pages managed dynamically by the macOS virtual memory subsystem.
4. **Resident vs. Streamed Weights**: Dense layer weights (embeddings, attention projections, norms) stay resident in memory, while routed MoE experts stream through the slot cache.

---

## MoE Expert Streaming & Slot Cache

In an MoE model, only a fraction of total experts are activated per token (e.g., top-8 of 256 experts in Qwen 3.6, top-10 of 512 experts in Qwen 3.8-Flash-Next).

Instead of holding all experts in RAM:
* TurboSpark allocates a bounded **Metal Slot Cache** (default: 16 slots per layer).
* Active experts are loaded into cache slots via asynchronous memory-mapped reads.
* Experts are processed in router ranking order (reduction order).
* Unused slots are recycled with an LFU policy: the least-frequently-used expert leaves its slot.

### Slot Tiers and the `auto` Policy

`--expert-cache-slots` accepts 8, 16, 24, 32, 48, 64, 96, 128, 192, or 256. The default `auto` resolves to 16 on small machines and reaches the larger tiers only when a quarter of free memory covers the slot memory: 192 when free memory is at least 64 GiB and 256 when free memory is at least 128 GiB. On the 512-expert `qwen4exp` install streamed from an external SSD, 192 and 256 raised replayed routing hit rates to 90.5% and 94.4% against 84.1% at 128, while at 128 the page cache already absorbed what extra slots would hold.

Two memory-side knobs refine the policy:

* `TURBOSPARK_EXPERT_CACHE_DECAY=N` (a positive integer) halves every LFU count each N plans, so a workload change is not shadowed by stale favorites. Output is unchanged; only which experts stay resident moves.
* `TURBOSPARK_EXPERT_RESIDENCY=mapped` reads routed experts straight from the page cache instead of the slot cache. A mapped residency that would exceed Metal's wired budget is refused with the reason rather than opened: under memory pressure the driver unwires layers, and an in-order decode then re-wires a whole layer on every pass, which measured 70 to 180 times slower for Drama 3 and MiniCPM-V. `auto` resolves down to `streamed`.
* `--expert-residency resident` (Inkling 2 and Qwen 3.6) keeps every routed expert in GPU memory and, on Qwen 3.6, routes on the GPU. It needs the resident weights, the expert table and a 9 GiB reserve to fit Metal's working set. `auto` picks it when that fits on Inkling 2. On Qwen 3.6 `auto` also needs memory held by other processes at open to leave 5 GiB of headroom, and no DFlash2 drafter, because under memory pressure resident decode slows below streamed (`docs/EXPERT_RESIDENCY.md`).

### Why Expert Granularity Matters

Slot cache size is determined by **expert granularity**, not overall model file size:

* **Fine-Grained MoE (Qwen 3.6 35B-A3B, Gemma 4 26B-A4B)**:
  * Each expert is small (~12 to 18 MiB per expert).
  * 16 slots per layer require only ~1.5 to 2.1 GiB of total GPU slot-cache capacity.
  * Runs smoothly on 16 GB and 36 GB Macs.

* **Coarse-Grained MoE (Mixtral 8x7B)**:
  * Each expert is massive (~3.5 GiB per expert).
  * 16 slots per layer would require ~55 GiB of cache capacity.
  * Consequently, Mixtral carries a `caveat` status because it cannot stream within typical consumer Mac RAM limits.

---

## Dense Models (Memory-Mapped)

Dense models (e.g. Qwen 3.8 27B, Bonsai 27B, Mistral 7B) do not stream experts. Every parameter is required for every token.

For dense models:
* Budget for the **full model size on disk** in unified memory.
* Plus **KV Cache memory**: scales linearly with context length and layer count.
* Plus **Scratch & Activation buffers**: depends on batch size and hidden dimensions.

The low process peak reported for dense models in benchmarks is a memory-leak sentinel: memory-mapped file pages do not count toward process dirty footprint until paged in by macOS.

---

## Context Window Scaling

As you increase the conversation context window, KV-cache memory expands:

| Model | 2,048 Tokens | 4,096 Tokens | 8,192 Tokens | 16,384 Tokens |
| --- | ---: | ---: | ---: | ---: |
| **Gemma 4 26B-A4B** | ~1.6 GB | ~2.1 GB | ~3.2 GB | ~5.8 GB |
| **Qwen 3.6 35B-A3B** | ~1.2 GB | ~1.6 GB | ~2.6 GB | ~4.9 GB |
| **DeepSeek-V2 Lite 16B (MLA)** | ~2.2 GB | ~2.9 GB | ~4.1 GB | ~6.5 GB |
| **Qwen 3.8 27B Dense** | ~16.2 GB | ~16.9 GB | ~18.5 GB | ~21.8 GB |

*Note: DeepSeek-V2's absorbed Multi-Head Latent Attention (MLA) compresses the KV-cache to a single 576-half row per layer, significantly reducing context memory growth compared to standard MHA/GQA.*

---

## Load Guardrails & Memory Pressure Watcher

TurboSpark actively protects your Mac from system freezing or out-of-memory (OOM) kernel panics:

1. **AutoFit Floor**: When starting generation, TurboSpark checks current system free memory. If free memory is below safety thresholds, the runtime refuses allocation with a descriptive error rather than crashing.
2. **Pressure Watcher**: An asynchronous monitor tracks macOS dispatch memory pressure events (`DISPATCH_MEMORYPRESSURE_WARN` and `CRITICAL`). If pressure reaches critical levels, caches are purged and active generations stop cleanly.
3. **Load Guard Settings**: You can configure cache slot counts using `--expert-cache-slots <N>` to adapt memory consumption to available RAM.
