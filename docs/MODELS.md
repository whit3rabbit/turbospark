# Getting a model: catalog, probe, and `pull`

Use `turbospark-model` to find, inspect, and install models. The catalog and
probe answer different questions:

- **The catalog** lists repositories and revisions that have real evidence in
  this tree, with the gate targets that assert each row.
- **The probe** estimates whether a checkpoint could run here. It reads
  headers, costs KB and seconds, and checks architecture, block types or
  affine width, expert granularity, and tokenizer sidecars.
- **`recommend`** combines the two and ranks catalog entries for this
  machine. See [What should this machine run?](#what-should-this-machine-run).

Qwen3-VL is represented by the `qwen3_vl` family -- the trunk of the
multimodal checkpoint. The catalog row streams the text trunk and is what the
frozen gates assert. The same pinned repo's shard bytes also carry the
depth-24 vision tower plus its three deepstack mergers, and image input is
verified end to end on that combined install (2026-09-19); the mechanics
live in [`VISION.md`](VISION.md). The text-trunk row:

```sh
turbospark-model pull qwen3vl-4b
turbospark-check --model qwen3vl-4b --messages-file p.json
```

The verified combined multimodal install is re-pulled from the pinned
revision by name:

```sh
turbospark-model pull --repo "mlx-community/Qwen3-VL-4B-Instruct-4bit@2fd8dacbdb8f1e54b8c005f081ec5bf79c56376b" --alias qwen3vl-4b-vision
```

Gemma 4 image input is real-gated (2026-11-01) on
`mlx-community/gemma-4-26b-a4b-it-4bit@0d77464eeb233a2da68ebf9d7dc4edaac7db956d`,
the same revision as the text install, when the install is repacked with its
tower (manifest `visionTower: "gemma4"`). The catalog `gemma4` row is the text
install and carries no tower. The tower has no sidecar and no soft-token
budget above the 280 default. See
[`GEMMA4_VISION_PHASE0.md`](GEMMA4_VISION_PHASE0.md).

Unlimited-OCR-2 is the `unlimited_ocr2` family and a catalog row. It reads page
images only (no chat), through `turbospark-ocr`, `ts_ocr_*`, or image parts on
the server endpoints. See [`UNLIMITED_OCR2_PHASE0.md`](UNLIMITED_OCR2_PHASE0.md).

```sh
turbospark-model pull unlimited-ocr-2-4bit
turbospark-ocr --model unlimited-ocr-2-4bit page1.png
```

Muse Glimmer 1.5 is a checkpoint of the `museGlimmer` family. The catalog row
`museglimmer-1.5` is `mlx-community`'s 4-bit conversion with its vision tower.
`museglimmer-1.5-optiq` is their OptiQ conversion, also with vision, which
gives each matrix its own width from 3 to 8 bits. It decodes slower than the
uniform 4-bit one. An install made by this version does not open in an older
TurboSpark, which refuses it by name.
The QAD INT4 repack also runs, without vision: its tower is quantized and the
install says so. It has no catalog row, so it is pulled by name:

```sh
turbospark-model pull museglimmer-1.5
turbospark-model pull museglimmer-1.5-optiq
turbospark-model pull --repo "seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit@d9104ae7bbff869ab182e12ae97e244d275c18b5" --alias museglimmer-1.5-qad
```

LFM3 is represented by the `lfm3` family: LiquidAI's dense 1.7B hybrid of
gated short-convolution, full-attention and sliding-window layers. Two
artifacts are cataloged and both are `verified`: the 4-bit MLX conversion
and the Q8_0 GGUF each carry frozen memory and quality gates. The Q8_0
file's greedy output matches llama.cpp on the same bytes token for token.
Its tokenizer comes from the HF checkpoint. Prefill is sequential
([`LFM3_PHASE0.md`](LFM3_PHASE0.md)).

```sh
turbospark-model pull lfm3-1.7b
turbospark-model pull lfm3-1.7b-q8
turbospark-check --model lfm3-1.7b --messages-file p.json
```

Qwen2/Qwen2.5 is represented by the `qwen2` family, and it runs on both
intake paths. Three artifacts are cataloged and gated: the 4-bit MLX
safetensors conversion, the official single-file Q3_K_M GGUF (whose attention
and FFN projections run on the Q3_K resident kernels), and a single-file
Q4_K_M GGUF:

```sh
turbospark-model pull qwen25-7b-4bit
turbospark-model pull qwen25-7b-q3km
turbospark-model pull qwen25-7b-q4km
turbospark-check --model qwen25-7b-q3km --messages-file /tmp/p.json
```

This is not an "MLX GGUF" format. MLX checkpoints are safetensors and use
the HF intake path; GGUF is the separate single-file intake path, and both
are real-artifact gated for this family. The official
`Qwen/Qwen2.5-7B-Instruct-GGUF` repo splits its Q4_K_M and Q8_0 into shards,
and split GGUF is not supported by the dense qwen2 walk, so the Q4_K_M row
streams mradermacher's single-file conversion of the same base checkpoint.
Qwen2-MoE and Qwen2-VL are different families.

### SimeronAI Marlin 4B and 9B

Marlin-4B and Marlin-9B are Qwen3.5 fine-tunes and run as the `qwen35` family.
Four rows, all `verified`:

| Row | Format | Download | Install |
| --- | --- | ---: | ---: |
| `marlin4b-mtp` | INT4 group 64 + MTP head | 8.4 GB | 2.5 GB |
| `marlin9b-mtp` | INT4 group 64 + MTP head | 17.9 GB | 5.2 GB |
| `marlin4b` | GGUF Q4_K_M | 2.7 GB | 2.9 GB |
| `marlin9b` | GGUF Q4_K_M | 5.7 GB | 5.9 GB |

Prefer the `-mtp` rows. They decode faster and read long prompts about ten
times faster ([numbers](BENCHMARKS.md#marlin-4b-and-9b-qwen35)). The GGUF rows
are the smaller download. No MLX conversion of Marlin was published when these
were added, so the `-mtp` rows quantize the publisher's BF16 weights during the
install. Marlin ships no MTP head either: it is read from `Qwen/Qwen3.5-4B` or
`Qwen/Qwen3.5-9B`, and the trunk checks every draft, so it affects speed only.

```sh
turbospark-model pull marlin4b-mtp
turbospark-check --model marlin4b-mtp --messages-file p.json --reasoning medium --temperature 0
```

The publisher recommends the system prompt "Think concisely and directly inside
<think>. Give a clear final answer." Its soft decoding (`k=8`) is not
implemented; TurboSpark uses standard decoding. Marlin-4B-Dory is a different,
looped architecture (`dory2`) and is refused.

These repositories hold safetensors and GGUFs side by side. A `--repo` pull
takes a GGUF unless `--file model.safetensors` asks for the full-precision
weights.

### pewdsiepie Ajax 9B

Ajax-9B is a Qwen3.5-9B agent fine-tune (Apache-2.0) and runs as the `qwen35`
family, text only, with its own MTP head. Its publisher removed the model's
refusals. Two rows:

| Row | Format | Download | Install |
| --- | --- | ---: | ---: |
| `ajax-9b-4bit` | 8-bit, with 4-bit in most MLP matrices and some linear-attention outputs, + MTP head | 8.4 GB | 6.9 GB |
| `ajax-9b-8bit` | INT8 group 64 + MTP head | 11.3 GB | 9.7 GB |

`ajax` and `ajax:9b` pull the 4-bit row, which decodes faster. The 8-bit row
(`ajax:9b-8bit`) holds the weights and the adapter more precisely.

```sh
turbospark-model pull ajax-9b-4bit
turbospark-check --model ajax-9b-4bit --messages-file p.json --temperature 0
```

- **The publisher recommends it for one app only.** The card says Ajax was made
  for Odysseus, trained for that app's tools, and is not recommended elsewhere.
  Its benchmark scores were measured there. TurboSpark did not reproduce them.
- **Pull it by alias, not by repository.** Both repositories keep a LoRA adapter
  in `ajax-adapter/` that the card calls always needed. The catalog rows merge
  it during the install ([how, and what it costs](LORA_MERGE.md#merging-into-an-already-quantized-base)).
  A `--repo` pull leaves it out and the probe warns about that.
- The repositories also hold a vision tower and a separate router model. These
  rows install neither.

### Swift-1.5 Qwen3.8-Flash-Next GSQ-RCO (GGUF IQ2_XS)

The verified, text-only GGUF is cataloged as `qwen4exp-swift-iq2-xs`. The
upstream payload is about 68.15 GB (63.47 GiB); reserve 69 GB (64.3 GiB) for
the packed install. The separate BF16 vision projector is not included.

```sh
turbospark-model info qwen4exp-swift-iq2-xs
turbospark-model pull qwen4exp-swift-iq2-xs
turbospark-model recommend --context 2048
```

Its frozen M4 Max row is 12.23-12.77 decode tok/s and a 1,633.7-1,633.8 MiB
process peak at 2,048 context and 16 expert-cache slots. This is measured
`phys_footprint`, not a universal RAM minimum. See the [benchmark row and
quality evidence](BENCHMARKS.md#every-install-side-by-side) and
[`QWEN4_EXP.md`](QWEN4_EXP.md) for the gate boundaries.

The desktop welcome screen and Model Hub rank the catalog against the active
machine, context, and cache-slot settings; there is no separate static startup
allowlist. This artifact remains in the catalog and All Models. Its frozen
resource measurement applies only at 2,048 context and 16 slots, so it does not
establish a fit at a fresh app's 4,096-context default. Do not treat the
measurement as evidence for a universal startup recommendation.

```sh
turbospark-model list                    # the catalog
turbospark-model recommend               # ...ranked for this machine
turbospark-model info gemma4             # one row in full
turbospark-model pull gemma4             # install it
turbospark-check --model gemma4 --messages-file /tmp/p.json
```

```sh
turbospark-model probe TheBloke/SomeModel-GGUF --file some-model.Q4_K_M.gguf
```

---

## Image-generation installs are separate

Z-Image-Turbo is not a text model row. Do not add a Diffusers or MLX image
export to the ordinary text catalog as an `Mlx` model. Text installs go under
`~/.turbospark/models/text`, image installs under
`~/.turbospark/models/image`, and the image route writes its own manifest,
component owners, packed tensors, and verification receipt. Audio is reserved
under `~/.turbospark/models/audio` for the future transcription runtime.

The image route accepts either a pinned local Diffusers-style source directory
or an immutable Hugging Face repository revision:

```sh
turbospark-model pull-image \
  --source /path/to/Z-Image-Turbo \
  --alias z-image-turbo \
  --model-id Tongyi-MAI/Z-Image-Turbo \
  --model-revision f332072aa78be7aecdf3ee76d5c247082da564a6
turbospark image generate --model z-image-turbo \
  --prompt "A red rabbit under a moonlit sky" --output image.png
```

`pull-image` streams a pinned remote source into temporary staging, or packs
the local source atomically, and records the image install separately from text
rows. A stopped download stays on this Mac so the same command resumes it, and
`turbospark-model rm <alias>` deletes it. Already-quantized MLX exports such as
[`andrevp/Z-Image-Turbo-MLX-4bit`](https://huggingface.co/andrevp/Z-Image-Turbo-MLX-4bit)
and [`uqer1244/MLX-z-image`](https://huggingface.co/uqer1244/MLX-z-image) are
accepted through the image-only source adapter. The pinned andrevp 2-bit,
4-bit, 8-bit, and fp16 variants are also available as image aliases:
`z-image-turbo-mlx-2bit`, `z-image-turbo-mlx-4bit`,
`z-image-turbo-mlx-8bit`, and `z-image-turbo-mlx-fp16`. The Qwen-Image-2.1
family installs from the same image namespace as
`qwen-image-2.1-mlx-4bit` (pinned `mlx-community` 4-bit export; Swift app
generation only in this first cut, see
[QWEN_IMAGE_21_MLX.md](QWEN_IMAGE_21_MLX.md)). The distilled
`qwen-image-2.1-turbo-mlx-mixed-4bit` row (pinned `Sawfwair` mixed 4-bit and
8-bit export, 8 steps, non-commercial Qwen Research License) installs the same
way and is recorded in [QWEN_IMAGE_21_TURBO.md](QWEN_IMAGE_21_TURBO.md). The
`anima-turbo-mlx-8bit` row (pinned `mflux-community` 8-bit export, 8 steps,
non-commercial CircleStone Labs license) also runs only in the Swift app and is
recorded in [ANIMA.md](ANIMA.md). The Z-Image installer recognizes MLX affine U32
weight planes and F16 or BF16 `.scales` and `.biases` companions at 2, 3, 4,
5, 6, and 8 bits, with group size 64, then writes the repository's separate
image install format. The full installer gates pass for the published 2-bit,
4-bit, and 8-bit variants; the FP16 full install remains open because it is an
unquantized source path. Image quality, resource, and real-install Swift
generation gates remain open for the non-INT4 variants. These are the complete
widths accepted by upstream MLX; upstream rejects 1-bit quantization. The
closed IG2 evidence is still only for the pinned INT4 profile. Do not register
these artifacts as ordinary text `Mlx` rows.

The Swift package exposes the same image rows through
`TurboSparkCatalog.imageAvailable()` and the same shared-store install through
`TurboSparkCatalog.installImage(_:)`. The macOS Images destination offers the
curated rows, progress, cancellation, and native generation after install.

---

## Before anything else: a pull cannot resume

`crates/repack`'s ranged downloader retries a chunk eight times and then gives
up, and giving up costs the whole walk. A `pull` that dies 19 GB into a 26 GB
stream starts again from zero. This is stated in the usage text and again by
`pull` itself before it begins, because it is the property nobody discovers
until it costs them twenty minutes.

Adding resume is a change to the walks in `crates/repack`, not to
`crates/catalog`.

---

## The store

| | |
|---|---|
| root | `$TURBOSPARK_HOME`, default `~/.turbospark` |
| installs | `$ROOT/models/text/<alias>.gturbo` for text, `$ROOT/models/image/<alias>.gturbo` for image, or wherever an explicit output flag says |
| record | `$ROOT/installed.json` |

`--model <name>` takes a path or an alias, on **both** `turbospark-check` and
`turbospark-server`; the two call one `resolve_model_arg`, so an install has
one name whichever binary opens it. **An existing directory always wins.** A
bare name that silently preferred an alias would run a different model than
the one on the command line, fluently and with no error, so the fallback only
applies to a string that is not a directory. The server prints the resolved
directory beside the alias at startup, because it is the one of the two that
runs unattended.

`turbospark-model path <alias>` prints the directory and fails if the model is
not installed. `--model <alias>` is the shorter form; reach for `path` in a
script that would rather fail before starting than serve the wrong model, and
note `--model $(turbospark-model path x)` cannot quietly expand to
`--model ''`.

---

## Status tiers

A row's status is evidence, not intent.

| status | means |
|---|---|
| `verified` | has a frozen quality-gate and/or memory-oracle row in [`BENCHMARKS.md`](BENCHMARKS.md). Some number about it is asserted by a test that can go red. |
| `runs` | installed and generated coherent text here, with no frozen row. |
| `caveat` | installs and runs, and the notes disqualify it. Kept BECAUSE the disqualification is invisible otherwise. |

The one `caveat` row is `mixtral`, and it is worth reading as an example of
what the probe is for: Mixtral 8x7B installs correctly, decodes correctly, and
wants **54.5 GiB of pinned expert-slot cache** at the default 16 slots. It is
the smaller model by parameter count than several rows that run fine. What
decides whether a model fits this engine is how finely it splits its experts,
not how big it is, and that number is one multiplication off the header
(AGENTS.md Gotcha 36). `probe` prints it.

---

## What should *this* machine run?

```
turbospark-model recommend
turbospark-model recommend --context 8192
turbospark-model recommend --probe          # reads every row's header, ~60 s
turbospark-model recommend --discover 20    # and Hugging Face at large
```

```
machine: 36.0 GiB of memory on Apple M4 Max, 28.1 GiB of Metal working set
fitting against a 4096-token context

  MODEL        EVIDENCE       ALLOCS    ON DISK      TOK/S          PEAK  VERDICT
  gemma4       verified     ~3.3 GiB   12.1 GiB      33-46   2.1 GiB @4k  fits, fully resident
  qwen36       verified     ~2.2 GiB   16.8 GiB      33-38   1.6 GiB @4k  fits, fully resident
  ...
  mixtral      caveat      ~55.0 GiB   27.0 GiB          -             -  does not fit
```

**PEAK** is the frozen peak this chip was measured at, with its context. It
is shown even when the fit cannot apply it (a different context or slot
count, so ALLOCS stays `?` or `~`), because the number is the evidence a
reader needs. It is never counted into ALLOCS. A dash means nothing was
measured on this chip.

**The two size columns answer different questions and that is the point.**

- **ALLOCS** is what the engine allocates and what `phys_footprint` charges
  for: the expert-cache slot cache plus the KV cache. Exceeding memory here
  is a failed `open()`. On Qwen 3.6 MoE and Inkling 2 it counts the whole expert
  table instead of the slot cache when an automatic open keeps the experts in
  memory on this Mac ([expert residency](EXPERT_RESIDENCY.md)). With `--budget`
  they are always priced streamed.
- **ON DISK** is the whole install, weights included. Exceeding memory here is
  not an error at all -- it is the streaming this engine is built around, and
  it costs throughput rather than correctness.

A single "size" column would have to be wrong for one of the two: a 13 GB
install on a 16 GB machine *runs* (it streams), and a 27 GB one that "fits" by
file size can still be refused on its slot cache. `mixtral` above is refused
at 55 GiB of ALLOCS against 27 GiB on disk, which is AGENTS.md Gotcha 36 in
one line.

The marker on ALLOCS says where the number came from: `*` measured on this
chip, `~` estimated from the checkpoint's shape, `?` nothing has read the
header yet. **TOK/S is only ever quoted, never estimated** -- decode rate does
not track weight bytes on this engine (one architecture reads 18.3 / 14.2 /
19.0 tok/s at 1 / 2 / 4 bits), so a row nobody has measured shows a dash
rather than a guess.

Ordering is: it fits, then how much is known about it, then its measured rate,
then its size. **A discovered repository never outranks a curated row that
fits**, however big or popular, because nothing here has run it.

### What the default arm cannot tell you

Offline, a row that has been through a memory oracle carries its measured
peak and gets an exact answer; a row that has not reports `unknown`. The gap
is not laziness -- the slot cache and the KV are functions of the
checkpoint's **shape**, and nothing offline knows it. Filling it from the
family's baseline would be wrong: one architecture string covers several
checkpoints, `llama` alone covers Mixtral 8x7B, Mistral 7B and TinyLlama
1.1B, and reading a baseline as a checkpoint's own shape is what once shipped
a `head_dim` of 128 to a model with 64. `--probe` reads the real header.

A measured peak is also a peak at **one context and one slot count**, so it
is reported rather than applied when either differs, with a line saying which
one. Gemma 4 is 2,175 MiB at 4,096/16 and 3,654 MiB at 4,096/32; quoting the
first for the second is not an approximation.

### Discovery

`--discover N` pulls the N most-downloaded GGUF text-generation repositories
and puts each through the **same probe** the command above uses, so a
discovered row is refused in the same words and for the same reasons. Where a
repository publishes ten quantizations it picks the largest whose block types
have kernels here; the name is only a pre-filter, and the header decides. It
goes below 3 bits only when the repository publishes nothing better. A
complete sharded GGUF counts as one file, an incomplete one is skipped rather
than partially installed, and vision projectors and draft heads are not
candidates.

The usual reason a plausible repository still cannot be installed is the
tokenizer: a GGUF carries llama.cpp's representation and this port loads an HF
`tokenizer.json`, so discovery reads the card's `base_model` and, failing
that, tells you to pass `--sidecar-repo`.

---

## Reading a probe

```
RUNNABLE  mradermacher/Mixtral-8x7B-Instruct-v0.1-GGUF@main
  declares    llama
  family      llama
  shape       32 layers, 4096 hidden, 32000 vocab, 8 experts top-2
  block types
    Q4_K       113 tensors  20.0 GiB (75.6%)     has kernels
    F32         97 tensors  5.0 MiB (0.0%)       transcoded at repack
  experts     one expert is 108.9 MiB, so the pinned slot cache would be
                 8 slots: 27.2 GiB  <-- will not fit
                16 slots: 54.5 GiB  <-- will not fit
  tokenizer   tokenizer.json, tokenizer_config.json, generation_config.json
  template    tokenizer_config.json:chat_template
```

Four things to read, in this order:

1. **The verdict.** `RUNNABLE` or `REFUSED` with a reason. A refusal names the
   first gate that failed, which is the most fundamental one; a later gate
   overwriting it produces messages that are true and useless.
2. **The block types.** `transcoded at repack` is not the same claim as `has
   kernels`: F32/F16/BF16 are narrowed at install time and reach no dispatch
   at all. A type shown as `UNSIZED` is one this port cannot even measure, and
   it is reported rather than rendered as zero bytes, because a zero sorts to
   the bottom of a share column and that is the exact inverse of its real rank.
3. **The expert arithmetic.** Gates nothing. Decides everything about fit.
4. **The tokenizer line.** `template NONE FOUND` on an instruction-tuned model
   means it will be framed by its dialect's fallback, which produces fluent
   output that is not an answer (AGENTS.md Gotcha 41).

`probe` exits 0 only on `RUNNABLE`, so `probe X && pull --repo X ...` works.

---

## Installing something not in the catalog

```sh
turbospark-model pull --repo owner/name --alias myname \
  --sidecar-repo owner/original-checkpoint
```

`pull` probes first and refuses on a red verdict; `--force` overrides.

**A GGUF pull almost always needs `--sidecar-repo`.** A GGUF carries its
tokenizer as llama.cpp metadata and this port loads an HF `tokenizer.json`, so
the sidecars have to come from the checkpoint the GGUF was converted from.
Nothing about the weights repo says which one that is, which is why every GGUF
row in the catalog names it explicitly.

**Unquantized (BF16/FP16) `--repo` pulls** are quantized on install to MLX
affine 4-bit by default (`--quantize 2|4|8` picks the width) for the families
`family_admits_quantize_on_install` admits: Qwen GDN dense and MoE, Qwen2,
Qwen3, Qwen3-VL, the dense Gemma 4 text trunk, and Muse Glimmer. Gemma 4
variants with per-layer embeddings, shared KV layers, an MoE block or a
`gemma4_unified` root are refused. A PEFT LoRA adapter repo is probed through
its base and merged into the BF16 base while the walk streams
(`repack::lora_merge`).

### What `pull` does, in order

The order is the design, and it inverts how the `crates/repack/tests/*_network.rs`
tests do it:

1. Probe, and refuse on a red verdict.
2. **Fetch the tokenizer sidecars and verify them**: load them with
   `MfTokenizer`, render a one-turn conversation, encode it. A few MB and
   milliseconds.
3. Stream the weights through the repack walk.
4. Read the install back through `model_io`'s real loaders.
5. Record it in `installed.json`.

Pinned downloads keep completed HTTP ranges in `.download-cache` until the
install verifies, so an interrupted walk can reuse the source bytes. The
cache and final install coexist during the write. On a disk-constrained host,
set `TURBOSPARK_DISABLE_DOWNLOAD_CACHE=1` to stream without retaining that
second copy; an interrupted install then fetches the ranges again.

A row whose head is a separate GGUF keeps the trunk's ranges until the head
is grafted, so a failed head download does not cost the trunk. They wait in
`<install>.trunk-ranges` during the graft, and are dropped if the drive fills.

Step 2 comes before step 3 because `Qwen3.8-27B`'s bring-up failed on a 404
for `merges.txt` **after** a 20-minute stream had written a perfectly good
install (AGENTS.md Gotcha 47). By the time a byte of weight data moves, the
install is known to have a tokenizer that loads and a template that renders.

### Inkling 2 rows download whole, then convert

No Inkling 2 Mini source has a streamed walk: the LookAtMyQuant intake reads
npz members, the GGUF intake reads the file end to end, and the checkpoint
and MLX intakes read every expert of a layer to write its blobs. So an
`inkling2_loop` row (`inkling2-mini`, `inkling2-mini-mlx4`,
`inkling2-mini-lamq54`, `inkling2-mini-ud-q4kxl`) skips the steps above:
`catalog::install_inkling2_row` resolves the repository at the row's pinned
commit (refusing a Hub answer for any other), downloads its files into a
hidden folder beside the install's staging, converts, verifies, records the
install under the row's status, and removes the download. The download and
the install exist side by side for a while, so the free-space check asks for
both: about 1.5x the download for LAMQ and GGUF, the download plus 1 GiB for
the checkpoint and MLX conversions. A failed conversion keeps the download,
so a retry skips it. The rot guard measures these rows by the same file list
(`detect_inkling2_repo`), not the generic shard sum. The original
checkpoint's DSpark block drafter (`mtp.safetensors`, 636 MB) comes with
it and lands in `<install>/dspark/` beside the `config.json` whose
`mtp_config` describes it. An MLX conversion drops that file, so the
`inkling2-mini-mlx4` row names the original as its `mtp` source and the row
route fetches the two files from there; for these rows `mtp` means "where
the DSpark drafter comes from", not the MTP head the walk reads for Qwen.

A row may also set `dflash2` (a repository, as `mtp` does), which fetches the
DFlash2 block drafter into `<install>/dflash2/` (see
[`DFLASH2.md`](DFLASH2.md)). Inkling 2 images go through a separate
tower-only sidecar row, `inkling2-mini-vision-tower` (kind `vision-tower`,
installed with `turbospark-model pull-vision inkling2-mini-vision-tower`);
see [`VISION.md`](VISION.md).

### A row can pull a second repository for a drafter head

`CatalogEntry.mtp` (`repo`, `revision`) is optional and names a repository
SEPARATE from `source.repo`, for a checkpoint whose own conversion drops a
multi-token-prediction head (`docs/MTP.md`). Step 3 above reads that
repository's own shard index, keeps only the shard(s) whose tensors are
`mtp.`-prefixed, and merges them into the same multi-shard registry the trunk
streams through -- one install, one resident index, no second artifact.
`qwen38-27b-mtp` is the one row that carries it; see `docs/MTP.md`'s
"Installing a headed checkpoint" for what was verified against real bytes.
Leave the field out entirely for every other row -- it exists only where the
weights repository and the head repository genuinely differ.

A GGUF row may instead name a head FILE: `mtp.file` is a standalone head GGUF
in `mtp.repo` at `mtp.revision`, which may be the trunk's own repository at a
later revision. The walk installs the trunk, then
`repack::graft_qwen4exp_mtp_head_from` grafts the head onto it (read over HTTP
ranges, no staged copy). With `pull --reuse-trunk-from <alias>` only the head
is fetched and the named install is cloned, never written.
`qwen4-35b-a3b-q4kxl-mtp` is the one such row; validation refuses a file on a
non-GGUF row or a name that does not end in `.gguf`.

---

## The `measured` block

Eleven rows carry one, and it is what `recommend` quotes:

```json
"measured": [{
  "chip": "Apple M4 Max", "context": 4096, "expert_cache_slots": 16,
  "peak_footprint_mib": 2175,
  "decode_tok_s_min": 33.039, "decode_tok_s_max": 45.648,
  "measured_on": "2026-08-16", "source": "this port, four readings, ..."
}]
```

**These are observations; the ceilings and floors that guard them stay in the
oracle targets**, with the paragraph of provenance that justifies each margin
(JSON has nowhere to put a paragraph, and the margins differ per row on
purpose). The two are tied together by
`oracle_common::assert_agrees_with_catalog`, which is NOT `#[ignore]`d and
needs no install: edit either side into disagreement and `cargo test
--workspace` fails on the edit.

The convention is **worst-observed**: the slowest reading of the slowest
protocol case, the fastest of the fastest, and the highest peak. So the pair
brackets what to expect rather than advertising a best case, and
`decode_tok_s_min` is comparable with the oracle's floor by construction.
Pasting a favourable number in silently loosens that check.

Two fields look redundant and are not. `context` is there because every
footprint is a footprint at one window -- on a dense install the window is
most of it. `expert_cache_slots` is there because on a streamed MoE the slot
cache is the dominant term, and `--expert-cache-slots auto` may well resolve
to a different one on your machine than the protocol pinned.

---

## Adding a catalog row

Same admission rule `crates/repack/src/arch_registry.rs` states for its
architecture strings: **a row exists only if that exact repository and
revision were streamed and run here.** A model somebody expects to work is not
a row; a model somebody ran is.

If the model is a new architecture rather than another checkpoint of one that
already runs, the row is the last step rather than the first: see
[`NEW_MODEL.md`](NEW_MODEL.md) Phase 7, which lists the probe and install-driver
match sites a new family has to be wired into before `pull` can reach it at
all. A new GGUF-source family needs none of them -- both halves of that path
are family-agnostic and read `arch_registry.rs`.

1. Install it with `pull --repo ... --alias ...` and generate with it.
2. Add the row to `crates/catalog/src/models.json`. Pin a commit sha where the
   publisher offers one. Take `download_bytes` from the network guard rather
   than from a listing page; see below.
3. Run the offline tests: `cargo test -p turbospark-catalog`.
4. Run the guard: `cargo test -p turbospark-catalog --test catalog_network
   --release -- --ignored --nocapture`, and paste its published byte figure
   back into the row.
5. Set `status` honestly. `verified` needs a frozen row in `BENCHMARKS.md`.

### Local rows without a rebuild

`$TURBOSPARK_HOME/models.json` merges over the curated table by alias, using
the same schema and the same validation. `list` marks the rows it introduced.

---

## The rot guard

```sh
cargo test -p turbospark-catalog --test catalog_network --release -- --ignored --nocapture
```

Reads file lists, HEAD responses, and GGUF headers, without downloading weight
payloads. It checks that every named sidecar exists, that the complete weights
set exists at the recorded size, and that every GGUF's `general.architecture`
still resolves to the row's family. Split GGUF rows name the first shard and
record the total `download_bytes` across all shards; verification uses the
same shard discovery and validation as probe and install.

**Why the size matters more than it looks.** For a GGUF row pinned at
`main`, frozen numbers stop meaning anything the moment the file is re-uploaded, and
`download_bytes` is the only fingerprint that would notice. That is why the
tolerance is 2% and why every figure in the table was read off this test's own
HEAD requests: an earlier draft carried round numbers at 10%, under which
`mixtral`'s recorded "26 GB" sat 9.4% from its real 28,448,468,384 and would
have absorbed an entire re-quantization.

---

## Gated repositories

Set `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`). Without one a gated repository
answers 401, and the error says so by name rather than leaving it to look like
a bug here.

---

## See also

- [`MODEL_FAMILY.md`](MODEL_FAMILY.md): which architectures run, which are
  recognized and refused, and the parity matrix
- [`NEW_MODEL.md`](NEW_MODEL.md): the bring-up checklist for an architecture
  the probe refuses
- [`GTURBO.md`](GTURBO.md): the install format `pull` writes
- [`BENCHMARKS.md`](BENCHMARKS.md): the frozen rows a `verified` status
  refers to
