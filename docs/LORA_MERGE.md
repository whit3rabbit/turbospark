# LoRA adapter merge at install

Two cases: an adapter repository over a full-precision base, and a repository
that ships an already-quantized base with its adapter in a folder
([below](#merging-into-an-already-quantized-base)).

A PEFT LoRA repository (`adapter_config.json` plus `adapter_model.safetensors`,
no `config.json`) installs by merging the adapter into its base model while
the base streams. Example:
`harness-hub/Qwen3.8-27B-pi-adapted` (r=32, alpha=64) on `Qwen/Qwen3.8-27B`.

```sh
turbospark-model probe harness-hub/Qwen3.8-27B-pi-adapted
turbospark-model pull --repo harness-hub/Qwen3.8-27B-pi-adapted --alias qwen38-pi
```

If the merged MLX build exists, prefer it: `tozuo/Qwen3.8-27B-pi-adapted-MLX-4bit`
(catalog alias `qwen38-27b-pi`) is a 16 GB download. The adapter path downloads
the BF16 base (about 52 GiB) plus the 0.6 GB adapter, and needs that much
transfer, not that much disk: the install is about 15 GB.

## How it works

- `crates/repack/src/lora_merge.rs`: `LoraMergedSource` wraps each base
  shard's `RangeSource`. A read that overlaps a targeted tensor returns
  `base + scaling * (B @ A)`, computed in f32 and rounded to the base dtype.
  Headers are unchanged, so no writer changes.
- It stacks BEFORE `quantize_on_install`, so the quantizer sees merged
  weights, as `mlx_lm.convert` does for a merged checkpoint.
- `catalog::probe` recognizes an adapter repo, probes the BASE named in
  `base_model_name_or_path`, and sets `ProbeReport::adapter`. `InstallPlan`
  carries `adapter`; its sidecars default to the adapter repo's own tokenizer
  and chat template. `stream_mlx` downloads the adapter once, checks every
  module against the base headers, and refuses an unmatched or mis-shaped one.

## Refused, by name

DoRA, `lora_bias`, `fan_in_fan_out`, non-empty `rank_pattern` or
`alpha_pattern`, `modules_to_save`, any adapter tensor that is not a
`lora_A`/`lora_B` weight. A partial merge would read as a fluent, wrong model.

Also refused: an `init_lora_weights` that names an init which changes the base
weights (`pissa`, `pissa_niter_N`, `olora`, `corda`, `astra`, `loftq`,
`lora_ga`) or one this list does not know. Such an adapter is a delta on the
changed base, so adding it to the published one is wrong. PEFT can save a
PiSSA, CorDA or OLoRA adapter as a plain LoRA first
(`path_initial_model_for_weight_conversion`). `true`, `false`, `gaussian`,
`eva`, `orthogonal`, `mica` and `nora` leave the base alone and are accepted.

## Evidence

`crates/repack/tests/lora_merge_parity_network.rs` (ignored, network): merging
the pi adapter into the base and quantizing with the install's quantizer
reproduces the `.weight`, `.scales` and `.biases` bytes of
`tozuo/Qwen3.8-27B-pi-adapted-MLX-4bit` exactly for 64 rows each of
`layers.0.mlp.down_proj`, `layers.3.self_attn.o_proj` and
`layers.0.mlp.gate_proj`; the unmerged base differs on up to 1.0% of bytes.

Not run: a full adapter install (about 52 GiB of transfer), and no decode or
quality gate against either install. The `qwen38-27b-pi` row is `runs`, not
`verified`.

## Merging into an already-quantized base

`pewdsiepie/Ajax-9B-MLX-4bit` and `-8bit` ship quantized weights and an MLX
adapter in `ajax-adapter/` (`adapters.safetensors`, rank 32, scale 2.0, 248
modules) that the card calls "always needed". There is no float base in the
repository to merge into, so `crates/repack/src/lora_merge_quantized.rs` merges
into the quantized matrices as they stream. Only a catalog row does this: its
`adapter` field names the repository, commit and folder. A `--repo` pull of
such a repository still installs the weights alone, and the probe says so.

The recipe was chosen by teacher-forced KL against the publisher's own setup
(the same weights with the adapter live in mlx-lm 0.31.3), over 716 positions
of eight chat and tool prompts, 2027-01-02, mean nats and top-1 agreement:

| Recipe | 8-bit repository | 4-bit repository |
| --- | ---: | ---: |
| Adapter left out | 0.0020, 99.4% | 0.0024, 99.2% |
| Keep the publisher's grid, move codes by whole steps | 0.0008, 99.6% | 0.0018, 98.6% |
| Requantize at the same width and group | **0.0005, 99.7%** | 0.0234, 96.5% |
| Requantize 4-bit matrices at 4-bit group 64 | - | 0.0266, 96.7% |
| Requantize 4-bit matrices at 6 bits | - | 0.0046, 98.5% |
| Requantize everything at 8 bits | - | 0.0008, 98.9% |

So an 8-bit group-64 matrix is dequantized, summed in f32 and requantized. Any
other matrix keeps its scales and biases, and a code moves only where the
delta is over half a step.

- **Requantizing a 4-bit matrix is worse than skipping the adapter.** The
  publisher's codes are calibrated (GPTQ), and a fresh min/max fit throws that
  away. It costs ten times what the adapter adds.
- **The 4-bit repository loses the part of the adapter that falls on its 105
  4-bit matrices.** The delta there is under half a step almost everywhere, so
  practically no code moves. The other 143 targets are 8-bit. The loss (0.0018)
  is small beside the 4-bit build's own distance from the 8-bit one (0.025).
- **Widening everything to 8 bits would keep the adapter** and make the install
  as large as the 8-bit repository's, which is the better download for that.
- These are short prompts. They say nothing about how the adapter changes long
  agent runs, which is what the publisher trained it for.
