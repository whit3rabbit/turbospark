# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Every publishable crate in the workspace shares one version number
(`workspace.package.version` in the root `Cargo.toml`), so a single entry
here covers a release even when only some crates changed in it. See
[`docs/RELEASE.md`](docs/RELEASE.md) for how a release is cut, including
when this file gets updated relative to the version bump and the tag.

## [Unreleased]

### Added
- pewdsiepie's Ajax 9B, a Qwen3.5-9B agent model with its refusals removed, as
  `ajax-9b-4bit` (tags `ajax`, `ajax:9b`) and `ajax-9b-8bit`. The install merges
  the publisher's LoRA adapter into the weights and adds the MTP head for
  speculative decoding. The 4-bit build is in the app's Featured list. Text only.
  The publisher recommends the model only for the Odysseus app.
- Qwen3.5 and Qwen3.8 installs with 8-bit weights and an MTP head now use
  speculative decoding. Before, only other widths did.
- `turbospark-model probe` and `pull --repo` warn when a repository ships a LoRA
  adapter beside its weights, which a `--repo` pull does not apply.
- Nemotron Labs Cascade 3 30B-A3B (`nemotron-cascade3`), NVIDIA's Mamba-2,
  attention and MoE hybrid, with thinking and tool calls. Its experts stream
  from disk, so it peaked at 2.3 GiB at 8,192 context on an M4 Max.
  `nemotron_h_moe` GGUFs install too, and the Q4_K_M one is
  `nemotron-cascade3-q4km`. Editing an earlier message rereads the whole
  prompt. See `docs/NEMOTRON_H_PHASE0.md`.
- Muse Glimmer 1.5 OptiQ (`museglimmer-1.5-optiq`), a conversion that gives
  each matrix its own width from 3 to 8 bits, with image input. Installs made
  from it need this version or later. Text prompts read at about 160 tokens per
  second on an M4 Max.
- Anima Turbo (`anima-turbo-mlx-8bit`), a 2B anime and illustration model, in
  the macOS app and its image API. A 1024 x 1024 image took 17 to 21 seconds
  with a 9.6 GiB peak on an M4 Max. The model is for non-commercial use, and
  the images it makes may be used commercially. See `docs/ANIMA.md`.
- `turbospark image` draws with Anima Turbo and Qwen-Image 2.1 Turbo through a
  helper in the macOS app.
  The app must be installed. `turbospark pull` keeps the weights it needs, and
  the app can use the same install.
- LoRAs for Anima Turbo, Z-Image Turbo and Qwen-Image 2.1 Turbo, up to 8 at
  once, each with its own strength. Add them from the LoRA menu on the Images
  page, which files each one under the model it was made for. Or pass
  `turbospark image --lora PATH[:STRENGTH]`, or name them in the image API's
  `loras`. Changing one needs no model reload, and the PNG records which were
  used. See `docs/IMAGE_LORAS.md`.
- Swift bindings: `TurboSparkMLXImageSession` draws with those three models and
  LoRA files through the helper in the macOS app.
- The macOS app describes each music, voice cloning and voice design model and
  each ACE-Step variant: what sets it apart, its limits, and the month its
  makers released it. The text is on the Music, Voice Cloning and Voice Design
  pages and in the model's details in Installed and Discover, in all 21
  languages.

### Changed
- A chat with no project can now read, write and search files, run shell
  commands, and use your custom tools and app-level MCP servers. They work in a
  private folder that belongs to the chat, never in your home folder. Shell
  commands and file writes still ask first by default. Deleting the chat moves
  a folder with files in it to the Trash. Worktree and code-diagnostic tools
  still need a project.

### Fixed
- A tool call approved in a chat with no project no longer runs in the folder
  of the project selected in the sidebar.
- The approval mode shown in the Chats view is the one its chats use. With a
  project selected, it showed and changed that project's mode.
- The composer and window title no longer name a project in the Chats view,
  where messages do not use one. The composer's MCP server switch there now
  changes the server itself instead of a setting in that project.
- A model that calls a tool it was not offered is told which tools it has,
  instead of leaving raw tool markup as its reply.
- OmniVoice's install terms say its weights are for non-commercial use only
  (CC BY-NC). They called the model Apache-2.0, which covers only its code.
- Retry works on a failed audio download whose Hugging Face owner has since
  been renamed, such as ACE-Step 1.5 (`ACE-Step` is now `ACE-Music`). It kept
  sending the old name, which the catalog refuses. It follows the new name only
  when the revision and file hashes are the same.
- `turbospark pull` keeps the source weights of Qwen-Image 2.1 Turbo, Krea 2
  Turbo and Anima Turbo, so the app can run them. It deleted them, which left an
  install nothing could open. `turbospark image` says that it cannot draw with
  Krea, in place of a missing-tensor error.
- New installs of those three models no longer store a second, packed copy of
  the weights that nothing read. Anima Turbo takes about 4 GB, not 7.
- `turbospark rm` deletes an installed image model, on this Mac or in a library,
  with the source weights kept beside it. It said the model was not installed.
- The image model recommendation sheet shows license terms for restricted
  models, as the model manager does. The quick download menu, which cannot show
  them, no longer lists those models.
- The packaged app runs its MLX image and audio models on the GPU kernels they
  were built with. Since 0.8.0 it loaded the OpenKind daemon's, from another MLX
  version, because the two shared a folder. The same seed can now give a
  slightly different image.

## [0.20.0] - 2026-12-30

### Added
- SimeronAI's Marlin 4B and 9B in the catalog, with frozen quality and memory
  gates. `marlin4b-mtp` and `marlin9b-mtp` (tags `marlin`, `marlin:4b`,
  `marlin:9b`) are quantized to MLX INT4 during the install and speculate with
  the MTP head of the Qwen3.5 model they were tuned from. `marlin4b` and
  `marlin9b` are the Q4_K_M GGUFs, a smaller download that decodes and reads
  prompts more slowly. The publisher's `k=8` soft decoding is not implemented.
- `turbospark-model probe` and `pull --repo` accept `--file model.safetensors` to
  pick the full-precision weights of a repository that also publishes GGUFs.

### Fixed
- Music, Text-to-Speech, Voice Cloning, Voice Design, Clean Up and Advanced keep
  Load Model and Unload in view for an installed audio model. They were inside a
  collapsed section.
- App chats: images in a queued prompt, in a Temporary chat draft, or in a chat
  this build cannot decode are no longer deleted from storage. A failed open
  export keeps the export it was replacing.
- App agent turns: Stop during a hook or an Agent mode check keeps the tool from
  running, and Stop reaches a tool started by the previous turn's tail. An
  approval stays with its own chat when you switch chats, and comes back when
  the open chat is deleted. `continue: false` from a PermissionRequest hook also
  stops a batch of calls. A subagent report cut off at the token limit says so.
- A turn could use another chat's prompt, or crash, when the chat list changed
  while it started.
- Prompts can be queued in a chat that uses a remote model with no local model
  loaded, and a chat whose first prompt starts in the background gets a title.
- Deleting a model unloads that model, not whichever one the picker shows.
- App tools: `grep` works on a single file, unindexed search works in a project
  under a folder named `target`, `node_modules` or `.build`, a failed edit keeps
  the undo backup, `apply_patch` accepts a stripped blank context line,
  `edit_file` no longer writes copied line numbers into the file, and
  `http_request` HEAD is not refused for a large resource.
- App audio: live text survives a quick second recording, speaking over the
  persona's goodbye keeps the call open, muting during call setup no longer
  breaks the call, a transcript edit is not overwritten by Retry, Generate during
  a model load does not open a second model, and an emptied custom vocabulary
  stays empty.
- App browser: links that open a new tab work, replacing a page that is still
  loading does not report a failure, an address with a `#fragment` of the open
  page does not load forever, and Reload or a new address recovers a crashed tab.
- App server: the Claude Code launch command no longer sends requests to
  `/v1/v1/messages`, serving speech and attaching an audio model no longer freeze
  the app, and agents are launched on a text model, never an audio one.
- Remote replies may pause for the documented 90 s. They were cut off at 60 s.
- The remaining time of a resumed download uses the current speed, and it and
  the install warnings are translated. The menu bar's About panel shows the ACE
  Music credit.
- Protect Profile no longer locks you out when one stored file is damaged. A
  profile already locked this way opens with its passphrase.
- Auto mode asks before `sort`, `tree` or `awk` writes a file or runs a program
  through a joined, shortened or quoted flag (`sort -oout.txt`), before `uniq`
  writes an output file, and before a shortened git flag such as `--forc`.
- A hook's `if` pattern works on file tools: `Read(*.ts)` and `Edit(src/**)` used
  to be skipped silently. Hooks that never ran because of this start to run.
- Computer use: Stop or Escape while the target app comes to the front blocks
  the input that was waiting. The helper app changed, so macOS asks for its
  Accessibility and Screen Recording access once more.
- Recording one app includes the helper processes inside its bundle, which is
  where browsers and Electron apps play sound. A recording stops with a message
  when its sound output goes away, where it used to go on in silence.
- GGUFs of Qwen3.5 models made with a recent llama.cpp converter are no longer
  refused. They merge two pairs of weights per layer, and some pad every shape
  to four dimensions. Checked on SimeronAI's Marlin-4B and Marlin-9B.
- `turbospark-model probe` and `pull --repo` no longer refuse a Qwen3.5 or
  Qwen 3.6 K-quant GGUF with "a 128-column V head is not a whole number of
  256-element blocks". The installer re-encodes that tensor as Q8_0; only the
  probe's check was out of date.
- A catalog row for safetensors weights installs when its repository also holds
  GGUFs. The pre-install check looked at the GGUFs instead.
- `unlimited-svg` and `unlimited-svg-vision-tower` install again. Their
  publisher rewrote the repository's history and removed the pinned commit. The
  rows now pin its current one, which carries Baidu's December weights. Existing
  installs keep working with the earlier weights.
- The download sizes shown for `dsocr` (2.45 GB, not 1.66 GB) and
  `unlimited-svg-vision-tower` (0.80 GB, not 2.71 GB) are right.

## [0.19.0] - 2026-12-24

### Added
- Muse-Glimmer 1.5 30B with image input, in the catalog as `museglimmer-1.5`
  (tag `muse-glimmer1.5`), with frozen memory and quality gates.
- Muse-Glimmer 1.5's vision tower can be read at install: its adapter and
  projection are BF16 instead of 4-bit, and its
  `vision_config.use_ij_pos_encoding` is stored in the manifest as
  `visionUseIjPosEncoding`. A 1.5 install pulled by 0.18.0 or earlier lacks
  that key, reads as the 1.0 order, and must be pulled again.
- Handling for M1 and M2 GPUs: shorter prefill command buffers, precise RoPE
  trig, and a fallback where multi-row attention does not fit. It is written
  from another engine's reports and has not run on an M1 or M2.
  `TURBOSPARK_GPU_FAMILY=7` runs it on a newer Mac. See
  `docs/SPLASH_KERNELS.md`.
- DFlash2 on Qwen3.8-27B decodes about 10% faster at the median (+1%, +14% and
  +10% on the three protocol prompts, M4 Max). It drafts 7 tokens a round with a
  matrix-unit verify kernel that is on only during speculative runs.
  `TURBOSPARK_INT4_MMA8=0` restores the old behavior.
- DFlash2 speculative decoding on Muse Glimmer 1.5 with Meta's drafter, for
  greedy output. On an M4 Max a 512-token reply decodes at 28 tok/s against 20
  on a short prose prompt and 50 against 20 after a 2,916-token one, with the
  same tokens as plain decode. Select it with `--speculative-drafter dflash`. No
  catalog entry carries the drafter yet, so an install has to be built from the
  two checkpoints. See `docs/DFLASH2.md`, section 11.
- `tslab kernel --bench int4_matmul` times the INT4 tile on weights stored in
  64-row strips, so `tslab project` can price that layout.
- `tslab kernel --bench moe_kquant` times Qwen4's K-quant expert kernels against
  their earlier byte-wide reads and two weight layouts. `--model shape:<family>` runs a
  kernel bench with nothing installed.
- A Qwen3.8 install opened with the DFlash2 drafter at temperature 0 rearranges
  its INT4 weights in memory when enough is free. DFlash2 decode on the 27B is 10
  to 13% faster on an M4 Max, on top of the gain above. The process holds about
  16 GiB instead of 1 GiB, and the model takes several seconds longer to open.
  Turn it off in Settings, Engine, "Faster DFlash2 Weights", or with
  `TURBOSPARK_INT4_STRIPS=0`. Installs are not changed. See
  `docs/designs/int4-strips.md`.

### Changed
- The Mac app's macOS theme uses the current system blue, a cooler dark page
  and quieter sidebar and card shades. Your messages have a light blue tint,
  controls in a row share one height, and a sent message, its reply and the
  Send button's change to Stop are animated. Reduce Motion turns that off.
  The bar under the composer no longer has an Eject button: use the toolbar's.
  A profile from 0.18.0 that still has the old macOS colors moves to the new
  ones once. Colors you edited and themes you saved by name stay as they are.
- Qwen4's matrix-unit expert kernels read GGUF K-quant weights 16 codes at a
  time. The expert kernels take 11 to 18% less GPU time in a synthetic bench on
  an M4 Max, with bit-identical output. Whole-model speed was not measured. See
  `docs/QWEN4_EXP.md`.
- Building from source needs Rust 1.91 or newer. The declared minimum was 1.82,
  which the dependencies had already outgrown. The pinned toolchain is 1.100.1.
- `turbospark-server` returns an axum 0.8 router. A host that merges it must be
  on axum 0.8 too.
- Downloads check certificates against the system trust store instead of a
  bundled root list (reqwest 0.13), so a certificate authority installed on the
  Mac is accepted.
- Dependencies are on their current releases: clap 4.6, minijinja 3, ndarray
  0.17, sha2 0.11, base64 0.23, anyllm_translate 0.17 and tokenizers 0.23.
  tokenizers 1.0, a rewrite with another regex engine, is not taken yet.
- Muse Glimmer text prompts prefill in micro-batches of up to 64 tokens
  through the Steel matrix kernels, and decode uses the GQA-shared attention
  kernel. On an M4 Max with Muse Glimmer 1.5, a 2,916-token prompt prefilled
  at 149.7 tok/s against 42.4 for the 16-token exact arm, and decode after it
  ran at 20.6 tok/s against 15.8. Neither is bit-identical to the previous
  path: mean KL is under 5e-5 nats, with the same top token at every position
  checked. `TURBOSPARK_PREFILL_STEEL=0` selects the 16-token arm,
  `TURBOSPARK_ATTN_DECODE_KERNEL=barrier` the previous attention kernel, and
  both together reproduce the per-token loop bit for bit. Image prompts and a
  quantized KV cache keep the per-token loop, and
  `TURBOSPARK_BATCHED_GEMV=0` restores it everywhere.
- Ollama requests without `num_predict` run to the end of the context, as Ollama
  does. They used to stop at 256 tokens.
- Some models that installed and then ran wrongly are refused by name: GGUF and
  Qwen2 models with linear or YaRN RoPE scaling that is not supported (Yi 1.5
  and DeepSeek-Coder GGUFs among them), and LoRA adapters trained against a
  modified base (PiSSA, OLoRA, CorDA, LoftQ, LoRA-GA).
- An embedding model given to `turbospark-server` as a path is listed under its
  folder name, not the full path.
- `--image-batch` without `--image`, and `--humanize-file` with `--image`, are
  refused.

### Fixed
- `unsloth/Muse-Glimmer-30B-GGUF` (Q8_0) is no longer refused with "GGUF
  metadata has no muse-glimmer.attention.sliding_window_pattern". It writes
  the window pattern as one number instead of a list, and both are now read.
  Checked on its header and sampled tensors, not on a full install.
- Text generation stops with an error when macOS aborts a GPU command buffer.
  It used to print a warning and continue on incomplete data.
- `turbospark-check` and `turbospark-server` keep to `--max-tokens-per-sec` and
  to the `balanced` and `efficiency` power profiles on an install with a
  drafter. They decoded speculatively, which ignored the cap and the thermal and
  memory stepping. Speculative decoding is now off while any of these is active,
  including a block size named with `--speculative`, and the startup line says
  why. Low Power Mode selects `efficiency` when no profile is named.
- The app's API server keeps to the loaded model's token rate cap and power
  profile when a drafter is open, as the app's chat already did.
- Muse-Glimmer 1.5 vision refused every image tried with "the FP16 tower
  overflowed". Its last block writes activations past FP16's range; that
  block's residual is now carried at 1/32 scale, which `ln_post` cancels.
- Muse-Glimmer 1.0 vision sampled its position table in the wrong order on
  non-square images (`ij` instead of the trained `xy`, mlx-vlm
  `0d3ed9eeaa`). Existing installs pick up the fix without a repack. Checked
  against the reference transcription, not yet on a real install.
- Muse Glimmer MLX intake reads checkpoints that spell the output head bare
  `lm_head.*` (the Muse Glimmer 1.5 QAD INT4 repack), and reads the MLX block
  from `quantization_config` when `quantization` is absent. A text-only
  install ignores the vision tower's own quantization entries, which used to
  refuse the whole checkpoint. A vision install of a checkpoint with a
  quantized tower is refused by name, and a `--repo` pull of one installs
  text-only with a warning that says vision is left out and why.
- `turbospark-server` opens BERT embedding models (BGE, arctic-embed v1). It
  used to refuse them because their tokenizer has no chat tokens.
- `turbospark-server` and the app's server open the catalog's EmbeddingGemma 2
  Core ML models. They stopped with "tokenizer missing required special token:
  <bos>", because those installs have no `tokenizer_config.json`.
- `turbospark bench` says that releases do not include `turbospark-bench` and
  how to build it, instead of advising a reinstall.
- BERT and XLM-RoBERTa embedding models run on the portable encoder in
  `turbospark-embeddings`, with the same vectors as the scalar one. Passages
  run over 30 times faster, short queries several times faster. Text is cut to
  the model's own limit, as sentence-transformers does. A text over the limit
  used to fail its whole batch (BGE), and arctic-embed-l-v2.0 dropped
  everything past 512 of its 8192 tokens, so re-embed stored vectors of longer
  texts from that model.
- Card repair no longer removes parts of a card. When the model's answer was
  empty or fixed only some of a card's errors, the parts that did not parse
  were deleted and the shorter card was kept as repaired. They now stay as
  written, and an answer that drops parts of the card is refused.
- Chats with Muse Glimmer 1.5 get an automatic title instead of staying "New
  Chat". The model thinks even with reasoning off, which used up the title's
  64 tokens. The app now asks such a model again at its lowest reasoning
  level, with room to answer.
- With Muse Glimmer 1.5, conversation compaction, `/recap`, meeting notes and
  questions, image prompt Enhance, tool output reduction, card repair, the
  goal check and the Agent (classifier) permission check get an answer instead
  of an empty or cut-off one, for the same reason. The goal and permission
  checks have time limits that this model can still exceed. The permission
  check then asks you, as before.
- A new chat takes the first line of its first message as its title right away.
  The generated title still replaces it. Before, a chat stayed "New Chat" when
  no title could be generated.
- The automatic title no longer throws away a new chat's processed prompt,
  which made the second message wait while the model read the whole chat again.
  The title is now asked for on top of the chat. Models whose state cannot step
  back (Qwen 3.5 and later, Mistral Large 5, Inkling 2) and models opened with
  a drafter still use a separate request. On Muse Glimmer the chat can still be
  read again after a long reply or a lot of thinking.
- The reasoning picker no longer offers Off for models that cannot stop
  thinking. On Muse Glimmer 1.5, Off ran at the model's highest level, and that
  level (Extra High) was missing from the list. A saved Off now runs as the
  lowest level there, and is Off again on the next model.
- Image generation, Whisper, Moonshine and Fish Drama 3 stop with an error when
  macOS aborts a GPU command buffer. They used to return a damaged image, or
  text or speech from the previous request, as a success.
- A chat that continues an earlier turn no longer stops with an error when a
  drafter is open. Reusing the last turn's work left the drafter (a dense Qwen
  MTP head, DFlash2, or Inkling 2's) one row behind the model.
- Models with a sliding attention window (Gemma 4, gpt-oss, Muse Glimmer) no
  longer read overwritten state after several edited, cancelled or very short
  turns in a row in a long chat, which could change the reply without an error.
- `turbospark-server` refuses a prompt that cannot fit the context before
  tokenizing it. Four 23 MB prompts sent at once to a 4,096-token model used to
  take 12 GB before all were refused. The answer is a 400 that starts "prompt
  needs at least", also for a streamed `/v1/completions`, which used to answer
  200 and then send an error. `/v1/messages/count_tokens` still counts a prompt
  that is too long, up to 16 times the context. A few tokenizer types are not
  covered and are checked after tokenizing, as before.
- Memory no longer grows each time a model is loaded again. The tokenizer kept
  up to 3.5 MB per load on every thread that had used it. Tokenizing takes up to
  twice the CPU time without that cache, about 0.1 s for a 400 KB prompt.
- Streaming chat requests with images no longer hold the decoded pictures, up to
  128 MiB each, while they wait for another reply to finish.
- One client that reads streamed speech slowly, or stops reading, no longer
  blocks other native audio models, or chat in the app. The server holds up to
  128 MiB of unread audio for it and ends the stream after 180 seconds without a
  read.
- Audio uploads share a 512 MiB limit and get a 429 past it, instead of all
  being held in memory while they wait to be decoded. An upload that sends
  nothing for 60 seconds gets a 408.
- `/v1/embeddings` stops work when the client disconnects, and requests past
  `--max-queued` get a 429. Retries from clients that had given up used to pile up.
- Installing a text model that is already installed is refused, with "already
  holds an install. Remove it first." The C interface used to write over the
  working files in place, which lost the model if the install was then cancelled.
- The next install of a model removes the hidden, partly built copy that an
  interrupted one left in the models folder, up to the size of the model.
  Copies left by 0.18.0 or earlier are not removed, because nothing shows
  whether they are in use. They are the `.<name>.staging.*` and
  `.<name>.backup.*` folders in the models folder. A `.backup.` folder can be
  the only copy of a model, so check that the model is there before deleting it.
- A download stops soon after one of its files fails for good. It used to
  fetch everything that was left first.
- A background server that quits at startup (a port in use, a rejected option)
  is reported as failed, with the end of its log. The app used to say it had
  started, and showed a server that crashed later as running.
- The app's API server keeps answering while image requests wait for a reply in
  progress. Enough of them at once used to stall every request.
- A model that a request loads into the app's API server follows that server's
  prefix reuse setting. It always had reuse on.
- ACP: an editor can open more than 32 chats in one run (the oldest idle one is
  closed), and `session/close` is supported. An unknown session is answered
  with error -32002 instead of -32602.
- ACP: one very long chat no longer turns off file and terminal tools for every
  chat until the agent restarts.
- ACP: Stop works at once on a prompt that is waiting for another chat or for
  the model to load.
- ACP: reading a file over 1 MiB through the editor fails at once with the
  reason, instead of a 30 second wait and a false timeout. A line range asked
  for is now passed to the editor.
- `turbospark image generate --output image.png`, with no folder in the name, no
  longer throws the finished image away. `clone`, `speak`, `music` and `enhance`
  also check where they will write before they start.
- LFM3 no longer reuses part of an earlier prompt when a chat is edited or
  regenerated. The reply could follow text that had been removed.
- Tool calls: Gemma arguments with backslashes (code, Windows paths, regexes)
  arrive unchanged, Gemma tool names can contain "-", gpt-oss calls that name
  the tool in the role header are recognized, and a call cut off by the token
  limit is shown as text instead of vanishing.
- Chat templates render as in `transformers`, which changes stray line breaks in
  prompts for Zephyr, TinyLlama, MiniMax-M2, GLM and Flint with tools. Long
  Gemma 4 and gpt-oss tool chats no longer fail to render, and a truncation
  setting left in `tokenizer.json` no longer cuts prompts.
- Photos with an EXIF rotation reach vision models the right way up. Two images
  in one turn work on Gemma 4 and Pixtral, and the server accepts Muse Glimmer
  image sizes it used to refuse.
- Image generation accepts every size it lists. Many failed only after the whole
  run, and 80 others placed the caption at the wrong position.
- Whisper transcripts of audio over 30 seconds drop the words repeated where two
  windows overlap. A repeat can remain when the cut falls inside a word. Long
  Qwen3-ASR transcripts are no longer cut at 512 tokens without a sign.
- Speech and music models follow their reference code in many places where they
  did not, among them MOSS-Music, Granite Speech, ECAPA, CAMPPlus, Confucius4,
  Echo, DramaBox, Irodori, SAM-Audio, DialogueSidon, DeepFilterNet and
  VoxCPM2. Kokoro, KittenTTS, MegaTTS3 and Soprano read amounts, commas,
  abbreviations and possessives correctly. A saved seed gives different audio on
  Confucius4 and Echo. These were checked on small fixtures, not on real models.
- GGUF models with ten routed experts no longer crash on the first token, F16
  GGUFs open after they install, and merged GGUFs and more quantization types
  are accepted.
- Memory checks count the whole expert table of a resident expert model and all
  of Inkling 2's cache, so an open that would not fit is refused or gets a
  smaller context.
- Memory estimates for Qwen 3.6 MoE and Inkling 2 count the whole expert table
  on a Mac where an automatic open keeps it in memory. They showed the streamed
  size, more than 10 GB too low. Where the experts stream, the estimate is
  unchanged. `turbospark-model recommend --budget` always prices them streamed.
- A dense Qwen model with a drafter open no longer reads a prompt one token at a
  time when the turn does not use the drafter. A quantized KV cache with an MTP
  head no longer fails on the first reply.
- `turbospark-server`: `/v1/responses` accepts its own reasoning items, messages
  without `type` and array tool outputs, and follows `reasoning.effort`. A
  strict `json_schema` or `n` above 1 there is refused, as in chat completions.
  Ollama requests accept null options and follow `stop`, `min_p` and the
  penalties. An image in a tool result keeps the tool call it answers.
- `turbospark-server`: a guardrail retry that does not fit keeps the first
  answer, a crash in one request no longer turns prefix reuse off, and requests
  whose client left give up their place in the queue.
- The API servers stop waiting for a busy GPU when the client leaves or the
  server stops. Detaching a model that is in use reports it as busy.
- `turbospark restart` keeps the running server's options (it asks for the API
  key again if there was one), `stop` no longer ends
  another program that has taken over an old process id, and a background server
  can still be stopped after an update replaced its program file.
- `turbospark launch codex` works with current Codex, and `launch` reports a
  server that quits while it opens instead of waiting ten minutes.
- Installs: a cancelled or failed Unlimited-OCR-2 or MTP head install keeps the
  finished part, a file replaced on the Hub during a download is noticed, a
  stalled download can be cancelled, and `rm`, `path` and `list-audio` see
  models in a library. `recommend --discover` finds models again.
- ACP: an overwrite shows as one in the permission prompt, long edits are marked
  as clipped, files are replaced in one step, and trimming a long tool chat
  keeps your request.
- Codex and other clients that send developer messages work with Qwen models. A
  developer message made Qwen 3.6 fail, Qwen 2.5 and 3 ignore it, and gpt-oss
  drop it after a system message. A developer message in the middle of a gpt-oss
  chat is still ignored by the model's own template.
- `/v1/responses` passes images to vision models, including images in tool
  results. On a text-only model the `x-anyllm-degradation` header reports them.
- `turbospark restart` without options works for a server the app started: it
  asks for the API key when there was one and keeps the working folder.
- Trimming a very long chat to the context window measures it a handful of times
  instead of once per dropped message.
- SAM-Audio separation matches the reference model. Attention heads were written
  back in the wrong order and the anchor strength was not limited. Checked
  against the reference on small test weights, not on the real checkpoint.
- Fun-ASR-Nano pads clips under one second as the reference does, and accepts
  very short clips that it refused.
- Parakeet, Canary and Nemotron say how long a recording may be, and to split
  it, when one is too long.
- Kokoro reads possessives of abbreviations such as "King Jr.'s" and "the
  U.S.'s". Kokoro and MegaTTS3 no longer say "dollars" twice in "a $5
  million-dollar house". Irodori reports a zero or invalid duration instead of
  returning empty audio.
- Models that route more than 8 experts per token no longer crash with batched
  routed prefill or DFlash2 speculation. The unsupported path is refused by name
  and automatic speculation stays off.
- GGUF files that declare a RoPE scaling this engine does not apply are refused
  for every model family, not only the Llama-like ones. They decoded at the
  wrong frequencies.
- `turbospark-model rm` also deletes what an interrupted download left beside
  the model, and removes a stopped `pull-image` download. `pull-image` names its
  download folder at the start.
- An interrupted GGUF `pull --out` resumes when the same command is run again,
  and `turbospark-model path` names the drive to connect when the model's
  library is unplugged.
- A vision tower install reads every file at one commit, even if the repository
  changes during the download.
- The GGUF quantizer refuses a weight too large for the target format instead of
  writing a damaged block.
- An Inkling 2 drafter whose setup fails on the GPU fails to open instead of
  drafting from wrong data.
- `tslab`'s verify ladder prices the matrices that Qwen MoE and `qwen4_exp` run
  one row at a time. It understated wide verifies on those models.
- `tslab`: `confirm` no longer discards a kernel for a busy Mac, `release-gate`
  fails when the new build crashes, `workflow --step` runs steps with `needs`,
  and `xengine-kl` no longer reports another model's result.
- App: a chat template that refuses a conversation now shows its own error. The
  app said the conversation no longer fits and gave a meaningless token count.
- App: an embedding model chosen by folder shows as attached once it is served,
  instead of offering Attach again.
- App: an audio model that needs attention can be deleted from Installed.
- App: Read aloud on the Text-to-Speech page works before a speech model is
  installed. The button was always disabled there.
- App: the note under a GGUF list says that the files left out belong to
  multi-part sets with missing parts. It still said multi-part files were not
  supported.
- Swift: cancelling an image stream that waits behind another no longer stops
  the running one, and `GGUFQuantizer.Report` has `provenanceError`.

### Security
- The Hugging Face token is only sent when the address the download client will
  contact is Hugging Face. A crafted address with a backslash could send it to
  another host.
- Audio models in a model library on another drive are checked against their
  SHA-256 each time they are opened, as models on this Mac are. Large ones take
  longer to open.
- An audio model in a model library whose `library.json` is missing is refused
  as not connected, also when the drive is mounted under another name or an
  older TurboSpark dropped the library from the model's record. It opened
  without the SHA-256 check. Models you keep elsewhere open as before.
- ACP: a folder that contains the home folder, such as `/Users`, is refused as a
  workspace. The agent could read private files in it without asking.
- The SVG safety check finds external links written with spaces, namespace
  prefixes, animation or CSS escapes. It may flag some harmless drawings, which
  are then not previewed.

## [0.18.0] - 2026-12-20

### Added
- ACE Music V1 Flash, a third music model, by [ACE Music](https://acemusic.ai):
  a language model writes the song and a transformer renders it in 48 kHz
  stereo, up to 10 minutes. It is in the app's Music page, `turbospark-music`
  and music sessions as `ace-music-v1-flash-4bit`. ACE-Step 1.5 stays the
  default. Its license terms are shown before the download. Metal only, and
  slower than real time.
- The app's audio downloads that convert files on this Mac (ACE Music V1 Flash,
  Drama 3) now check for the space the conversion needs, not only the
  download's size.
- Interactive cards have 24 components instead of 11: rows, columns, grids and
  boxes, badges, lists, quotes, Markdown and code, text and number fields,
  radio buttons, and bar, line, area, pie, donut and scatter charts. Models
  write them in a `ui` fence. Cards already saved in chats draw as before.
- Interactive cards accept all 59 functions of OpenUI's Intelligent UI library
  and the arguments of those 24 components that the prompt leaves out, such
  as wrapping rows, timelines, slider marks, disabled buttons and badges
  inside a sentence or a table.
- Charts show their values under the pointer, and name their series in a
  legend with shapes as well as colors.
- A card with a problem in a local chat is sent back to the model once, after
  the reply, to be fixed. A card that stays broken says that a value may be
  wrong. New C ABI: `ts_genui_cards_system_prompt`, `ts_genui_cards_render`,
  `ts_genui_cards_repair_prompt`, `ts_genui_cards_apply_repair`.
- New model family `mistral_large5` (Mistral 5 Nano, NemoChonk 95B-A7B):
  install from the MLX oQ4e checkpoint, with experts streamed from disk. Text
  only: the vision tower is skipped. The catalog pins it as `nemochonk-nano`.
- `mistral_large5` speculative decoding with the checkpoint's own
  multi-token-prediction head. Installs carry the head by default. Drafting
  waits for a named depth: `--speculative 1 --speculative-drafter mtp`. On
  streamed experts it was faster on one test prompt of three.
- `--expert-cache-slots auto` stops at 32 slots on `mistral_large5`. On a
  36 GB Mac that nearly halves peak memory against 64 slots and was slightly faster
  on two test prompts of three. A number you pass is used as given.
- Mistral 5 chat format: `[THINK]` reasoning and named `[TOOL_CALLS]`.
- macOS app: on the Music page, Generate becomes **Download and generate**
  when the model or a chosen ACE-Step add-on is not installed. One press
  downloads what is missing and then generates the song with the settings of
  that press. A download that stops drops the song and says so.

### Fixed
- macOS app: buttons, menus, pickers and segmented controls follow Text Size.
  They stayed at their Default size at every setting.
- macOS app: at large text sizes in a narrow window, the New chat button, the
  "No model installed" banner, the image composer and the model table move
  their controls to another line or a shorter form instead of breaking words.
- macOS app: the cursor starts on the same line as "Ask anything" instead of
  above it, and the empty text box no longer shows a scroll bar.
- macOS app: tables in replies show code, bold, italic and links instead of the
  Markdown characters.
- macOS app: the sidebar's navigation no longer moves when Chat is opened or
  left, and a long user name no longer pushes a narrow sidebar past its edges.
- macOS app: the label on blue buttons is readable on every built-in theme. It
  was as low as 2.7:1 in Spark Blue dark. Send, Stop and the Humanize button
  now use the same blue as every other primary button.
- macOS app: Browser, Whiteboard, Chat summary, Downloads, Share and Unload
  Audio Model are in the menu bar as well as the toolbar.
- macOS app: no text is smaller than 10 points, the macOS minimum. Badges, the
  Small text size and code in cards and lists went down to 7.
- macOS app: the badges beside a model's name no longer break mid-word in a
  narrow window.
- macOS app: the collapsed sidebar marks the open section the same way for
  every section. Audio, Image, Models and API had no indicator bar.
- macOS app: window titles follow the language picked in the app, and picking a
  right-to-left language no longer misplaces the toolbar before a relaunch.
- macOS app: destructive buttons are red again instead of the accent color.
- Tool calls from Qwen2, Qwen2.5 and Qwen3 work in the app and the CLI. The
  decoder read only the XML format of Qwen 3.5 and later, so their JSON calls
  showed up as text.
- Qwen2.5 7B (`qwen25-7b-4bit`) installs with the corrected chat template. The
  pinned copy had a mistake in its tool-call example, which the model repeated.
  The weights are the same; reinstall the model to get the new template.
- macOS app: ACE-Step add-on downloads (model variants, ScragVAE, the planner)
  check free space first and offer Retry and Cancel, as model downloads do.
- Qwen2 and Qwen2.5 models answer correctly with `--kv-bits` on. They repeated
  one word before, because the cache quantized a large learned key bias along
  with each key.
- With `--kv-bits` on, Qwen2 and Qwen2.5 read long prompts at full speed and
  stay closer to the uncompressed answer. At 4-bit, writing is about 15% slower
  than with compression off, and accuracy still drops on very long prompts.
- `--kv-bits` is refused at open for `gemma2`, which failed on its first token
  with it, and for `unlimited_ocr2`, whose cache rows would have overlapped.

### Changed
- ACE Music V1 Flash: the transformer renders a 750-frame window in 59 s
  instead of 91 s on an M4 Max. Its projections run on a Steel GEMM, and its
  attention runs as two GEMMs instead of one threadgroup per query. Both stay
  in float32 and still match upstream's recorded outputs.
  `TURBOSPARK_ACE_FLASH_STEEL=0` brings back the old kernels.
- macOS app: interactive cards in replies are on by default, for existing
  installs too. Turn them off with the Cards button beside Tools under the
  message box, or in Settings > General. The prompt section costs about 4,200
  tokens per request, up from 2,300, so it is left out when the context window
  is under 16,800 tokens, and the button says so. Its example is now a whole
  reply with the card in its fence, because small models copied the bare
  example and the program showed up as text.
- macOS app: the window uses the system's own toolbar, sidebar and title.
  macOS 26 draws them in Liquid Glass, earlier versions in their own material.
  The sidebar can be dragged to any width from 220 to 360 points, and every
  section shows its name in the title bar. Memory, CPU and generation progress
  moved from the top bar to the status strip.
- macOS app: the sidebar starts with a Chat, Image and Audio selector and shows
  only that mode's pages and history under it. Projects and Humanize are pages
  of Chat. Models, API and Files moved to one line at the bottom. Sections can
  still be hidden, and the three at the bottom reordered, but no longer pinned.
- macOS app: Settings is laid out like System Settings, with search at the top
  of its sidebar.
- macOS app: new default theme, macOS: neutral surfaces and the system blue.
  Spark Blue is still in Settings > Appearance, and installs that already have
  a saved appearance keep their theme.
- macOS app: sidebar text is 13pt by default instead of 11pt, the size macOS
  uses. It still follows Text Size.
- macOS app: replies have more space around paragraphs, lists, code blocks and
  tables, and table text is larger.
- macOS app: pictures attached to a message show as thumbnails in the text box
  instead of 16pt icons.
- macOS app: secondary buttons, menus and pickers are neutral, so blue marks
  the main action. Sidebar selection is gray with a blue icon.
- Charts use eight colors chosen to stay apart for color-blind readers, in
  light and dark, instead of shades of the accent.
- `gen_ui_render` takes a `card` argument, and rejects a card that the parser
  had to cut or skip part of. Saved calls with `source` still draw.
- `genui-lang` 0.4.0 (from 0.2.0). Its `fence` option makes the card
  instructions ask for the `ui` block throughout.
- `--kv-bits 6` is a new KV cache width. On Qwen2.5 it stays accurate on long
  prompts where 4-bit does not, for about half the memory of no compression.
  The app's KV-Cache Width menu offers it as 6-bit.
- The app's KV-Cache Width setting leaves compression off on Auto. It used to
  pick 4-bit, which made long prompts much slower to read. A width you chose
  yourself is kept.

## [0.17.0] - 2026-12-14

### Added
- macOS app: the welcome screen leads with the newest model that runs on this
  Mac and lists the others in a table, one row per model, with Released,
  Memory, Disk, Speed and Context columns. Click a column to sort, or pick
  Latest, Fastest, Lightest or Most context.
- Catalog rows carry `upstream` (the source repository) and a `released` date,
  and the Swift binding decodes both.

### Changed
- macOS app: the welcome screen no longer has the MoE spotlight card or the
  Recommended/All filter. A fit label appears only for a model that streams or
  is tight on memory.

### Fixed
- macOS app: while newer models are still being checked, the welcome screen
  says which ones instead of naming an older model as the newest.
- macOS app: models sized by the welcome screen no longer show as unsized in
  the Model Hub and model pickers.
- macOS app: the Audio Models count includes local, found-on-disk and
  uncatalogued models, with broken installs counted apart, instead of reading
  0 above listed rows. Long model names wrap instead of being cut off.

## [0.16.0] - 2026-12-12

### Added
- DFlash2 speculative decoding on Qwen3.6-35B-A3B (MoE) with
  `incoai/Qwen3.6-35B-A3B-DFlash2`. Drafter taps, mask token, RoPE theta and
  layer count now come from the install's `dflash2/config.json`; a dense
  install without one keeps the Qwen3.8-27B values, and a causal drafter is
  refused by name. Greedy output is identical to plain decode. With the
  drafter on, `auto` expert cache sizing is capped at 32 slots, and a named
  count above 32 or any expert residency other than streamed is refused at
  open. See `docs/DFLASH2.md` section 10.
- `--expert-residency resident` on Qwen3.6-35B-A3B: experts stay in the
  mapped buffers and decode routes on the GPU, one command buffer per token.
  About 1.85x streamed decode on an M4 Max 36 GB with memory free (100.1
  against 54.1 tok/s). `auto` picks it only when memory held by other
  processes at open still leaves 5 GiB of headroom and no DFlash2 drafter
  will verify; otherwise it streams. Not
  bit-identical to streamed over long outputs (GPU `exp` rounding in the
  routing weights); it passes a KL gate against streamed. See
  `docs/EXPERT_RESIDENCY.md`.

### Fixed
- The per-token MoE layer now writes the DFlash2 aux capture. Before this
  fix, a drafter on an MoE trunk read zeros.
- `--speculative-drafter dflash` at the default `--speculative auto` on
  Qwen3.6-35B-A3B no longer fails at the first verify. That open took the
  drafter's auto policy, which skipped the 32-slot cap, so `auto` sizing
  kept 96 slots; the cap and the streamed-only rule now apply to it too.
- macOS app: when Resident fits Qwen 3.6 but `auto` keeps it streamed
  because other apps hold memory, the Engine pane says so, instead of
  saying Resident needs more than the GPU can use.
- Gemma 4 GGUF installs work again. Every Gemma 4 GGUF carries
  `rope_freqs.weight`, which had been refused by name since 2026-08-10. It
  is now checked by value as llama.cpp's zero-tail partial-rotation encoding
  (as for LFM3) and refused if it is anything else. The catalog probe now
  runs the install's header-only name pass, so it no longer reports RUNNABLE
  for a GGUF whose tensor names the install refuses.

### Changed
- The mapped and resident expert reserve is 9 GiB, down from 10, so
  Qwen3.6-35B-A3B fits on a 36 GB Mac. Drama 3 and MiniCPM-V are still
  refused.
- Dense Qwen GDN (`qwen3_5`) chunked prefill now takes the batched arm for
  INT8-affine installs and for image prompts, which used to prefill one
  token at a time. On Lumine2 (Qwen3.5-9B, 6-bit MLX installed as INT8) a
  1,830-token image prompt prefills in 9.0 s instead of 51.7 s.
  `TURBOSPARK_BATCHED_GEMV=0` keeps the per-token arm.
- The INT8 batched GEMM picks its row block from its own measurement
  instead of the INT4 kernel's table, about 4x faster at 16 rows. Outputs
  are unchanged.

## [0.15.0] - 2026-12-09

### Added
- Gen UI cards now use OpenUI Lang (through the `genui-lang` crate). A reply
  can carry an `openui-lang` fence that the chat draws as a native card
  (sliders, steppers, toggles, pickers, tables, bar charts, buttons that
  fill the message box), with no tool calling needed. Off by default:
  Settings > General > Interactive cards in replies adds the prompt section
  (about 2,300 tokens per request). New C ABI: `ts_genui_system_prompt`,
  `ts_genui_render`.
- Image to SVG with baidu's Unlimited-SVG (catalog rows `unlimited-svg` and
  `unlimited-svg-vision-tower`, from `Xylolabs/Unlimited-SVG-MLX-4bit`), as
  the Image Generation window's SVG mode with Diagram and Photo presets. The
  tower runs at its trained 2048 px view; the 1024 px OCR path is unchanged.
  An SVG is drawn only when no unsafe construct (script, foreign HTML, event
  handlers, external or `javascript:` references) is found; otherwise only
  its code is shown. New C ABI: `ts_vectorize`. See
  `docs/UNLIMITED_SVG_PHASE0.md`.
- Qwen4-35B-A3B MLX conversions: mlx-community's oQ3e/oQ4e/oQ5e, plain
  3-bit and 4-bit (and `-text`), and unsloth's MLX 4-bit are accepted at
  intake, and each was installed and gated (catalog rows for all but the
  plain 3-bit, whose uniform 3 bits cost twice oQ3e's perplexity). Routed experts run at 3, 4, 5, 6 and 8
  bits, wider resident tensors are re-expressed losslessly onto the INT4
  and INT8 kernels, the plain layouts' fused hyper-connection inject rows
  are split at intake, and their per-head PLE tables are concatenated into
  the usual table.
- Every PLE table type unsloth's Qwen4-35B-A3B GGUF files ship (IQ4_NL,
  Q5_1, Q8_0, BF16) is read. The BF16 file still cannot run: its routed
  experts are BF16, which has no decode pair.
- Catalog rows `qwen4-35b-a3b-ud-iq1-s`, `qwen4-35b-a3b-ud-iq1-m`,
  `qwen4-35b-a3b-oq3e`, `qwen4-35b-a3b-oq4e`,
  `qwen4-35b-a3b-oq5e`, `qwen4-35b-a3b-unsloth-mlx-4bit`,
  `qwen4-35b-a3b-mlx-4bit` and `qwen4-35b-a3b-mlx-4bit-text`, plus one row
  per unsloth UD GGUF from UD-IQ2_XXS through UD-Q6_K_XL
  (`qwen4-35b-a3b-ud-iq2-xxs` ... `qwen4-35b-a3b-ud-q6-k-xl`), Q8_0
  (`qwen4-35b-a3b-q8-0`) and UD-Q8_K_XL (`qwen4-35b-a3b-ud-q8-k-xl`), status `runs`,
  each quality-gated on Apple M4 Max.
  The oQ conversions' MTP head is not used: see `docs/QWEN4_EXP.md` for why
  it would not speed up decode on this engine.
- `TURBOSPARK_ROUTED_BATCH` (opt-in) runs Qwen4 GGUF installs with K-quant
  routed experts (Q4_K, Q5_K and Q6_K, mixed per layer) through the batched
  prefill pair instead of refusing them. The pair is bit-identical to the
  decode kernels at top-8 (top-10 for Q5_K). It stays opt-in until a
  quiet-host A/B gives a verdict; see `docs/QWEN4_EXP.md`.
- `TURBOSPARK_QWEN4_GROUPED_MOE` (opt-in, with `TURBOSPARK_ROUTED_BATCH`)
  groups each prefill sub-batch's routes by expert, so an expert's rows are
  decoded once for all of its tokens, over a binding table as wide as the
  slot cache. Bit-identical to sequential prefill on the 35B-A3B
  UD-Q4_K_XL install. `TURBOSPARK_QWEN4_PREFILL_MMA` (opt-in, with the
  grouped switch) runs that pair on matrix units; it is KL-bounded, passes
  its real-install KL gate, and is on by default (see Changed). See
  `docs/QWEN4_EXP.md`.
- Qwen4 chunked prefill under `TURBOSPARK_BATCHED_GEMV` runs both
  hyper-connections' projections once per micro-batch, and under
  `TURBOSPARK_ROUTED_BATCH` the shared expert once per sub-batch, instead of
  once per token. Bit-identical to sequential prefill. With the grouped pair
  this reads about 2x the default prefill rate on the 35B-A3B UD-Q4_K_XL
  install, and about 2.6x with `TURBOSPARK_QWEN4_PREFILL_MMA`.
- `TURBOSPARK_QWEN4_PREFILL_Q8_MMA` (opt-in, experimental): the same Q8_0
  GEMMs on matrix units. It is slower than the scalar kernel and fails its
  KL gate's top-1 bound; kept for kernel work, see `docs/QWEN4_EXP.md`.
- A composer chip beside Tools turns Interactive cards in replies on and off
  without opening Settings. Its tooltip says what the cards are and what they
  cost per request.
- New York (the system serif) and Atkinson Hyperlegible Next (bundled, built
  for legibility) are interface font choices in Appearance.
- Qwen4-35B-A3B speculative decoding through its multi-token-prediction
  head. Catalog row `qwen4-35b-a3b-q4kxl-mtp` (status `caveat`) pulls the
  pinned head GGUF and grafts it onto the UD-Q4_K_XL install;
  `turbospark-model graft-mtp` grafts a head onto an existing install.
  Context sizing and the catalog fit count the head where it fits and drop
  it where it would not.
- Sampled turns (the app's T=0.2 default) speculate on step drafters such as
  the MTP head, through exact rejection sampling. Block drafters (DFlash2,
  DSpark) stay greedy-only.

### Changed
- Qwen4 chunked prefill takes the batched routed half, the batched GEMMs
  and, on all-K-quant installs, the expert-grouped pair by default when
  `TURBOSPARK_ROUTED_BATCH`, `TURBOSPARK_BATCHED_GEMV` and
  `TURBOSPARK_QWEN4_GROUPED_MOE` are unset. Output is bit-identical to the
  previous default. Where an arm does not qualify (mapped residency, an
  image prompt, a prefill bank experiment) it falls back to the per-token
  arm; set a switch to `0` to opt out.
- Where the expert-grouped pair runs, Qwen4 prefill also takes its
  matrix-unit form (`TURBOSPARK_QWEN4_PREFILL_MMA`) by default: about 34%
  faster on the 35B-A3B UD-Q4_K_XL install, and KL-bounded rather than
  bit-identical (it passes the real-install KL gate).
  `TURBOSPARK_QWEN4_PREFILL_MMA=0` restores the bit-exact pair.
- Every vision tower now installs into `<alias>.gturbo-vision`; the app's
  install and plain `pull` used `.gturbo`. `pull` refuses a tower row and
  points at `pull-vision`. Existing installs still resolve by their
  recorded path.
- `gen_ui_render` takes an OpenUI Lang `source` instead of the JSON `spec`.
  Cards saved from the old argument show as a plain tool row.
- The composer's left controls wrap to a second line instead of squeezing
  when the window is narrow or the text size is large.
- Interactive cards in the transcript: one border instead of a card inside
  the code block frame, steppers beside their value, no tick marks on sliders
  with many stops, grouped control values (300,000), whole bar values without
  decimals, and a row of controls that stacks instead of truncating.
- An interactive card keeps the values you set when its reply is redrawn
  (text size change, scrolling, switching chats) for the rest of the app
  session, instead of snapping back to the model's defaults.
- Atkinson Hyperlegible Next replaces Geist as a bundled interface font, and
  Courier New is no longer offered as a code font. A profile that chose either
  falls back to System default.
- `genui-lang` 0.2.0 (from 0.1.0). The update adds a runtime for actions,
  queries and mutations; the app uses the same parser, validator and
  evaluator calls as before.
- A qwen4_exp install that carries an MTP head opens it by default at depth
  2 with the matrix-unit verify (decode about +13% to +34% over plain on
  chat, code and review prompts; see `docs/QWEN4_EXP.md`). That verify
  fails its KL gate's top-1 bound: `TURBOSPARK_QWEN4_VERIFY_MMA=0` gives the
  exact verify and `--speculative off` gives plain decode. The default never
  fails an open: when the head cannot fit or build, the open is plain and
  says why. Other families and installs without a head are unchanged.

### Fixed
- `Cargo.lock` moves off the yanked `pin-project-lite` 0.2.17 to 0.2.19.
- `Cargo.lock` moves `serde_json` to 1.0.157 (RUSTSEC-2026-0649, -0650,
  -0659) and `serde` to 1.0.230, off the yanked 1.0.229.
- Qwen4-35B-A3B GGUF files with BF16 attention (unsloth's UD-Q8_K_XL) install
  and run. The install declared the attention and shared-expert slots as
  GGUF `BF16`, which has no kernel, and was refused after the download; they
  are now declared raw BF16. The runtime also stopped deciding the norm
  convention from the attention slot alone, which would have read such an
  install as MLX and offset every norm twice.

## [0.14.0] - 2026-12-04

### Added
- Qwen4-35B-A3B (`qwen4-35b-a3b-q4kxl`, about 36 GB): unsloth's UD-Q4_K_XL
  GGUF installs and runs on the qwen4exp path. The tokenizer and chat
  template come from unsloth's MLX repo, because the GGUF's `qwen4`
  pre-tokenizer is not implemented. GGUF merged weights are split at repack,
  the multi-token-prediction block is ignored, and `token_embd` at IQ4_NL
  gets its own embedding kernel. Catalog status is `runs`.
- `qwen4_moe` configs (transformers PR 51678) parse as qwen4exp, and a
  qwen4exp install with no PLE layer opens.

### Fixed
- Context sizing for qwen4exp installs counts the QSA indexer cache, about
  16% on top of the KV cache, which went uncounted before.

## [0.13.0] - 2026-12-01

### Fixed
- ACE-Step 1.5 Turbo downloads again. Hugging Face moved the checkpoint
  from `ACE-Step/Ace-Step1.5` to `ACE-Music/Ace-Step1.5` (same pinned
  revision), and the source identity check refused the renamed repository.
- Voice isolator, MossFormer2 and Mel-Band RoFormer installs now count as
  installed in the app. The install report checked enhancement and separation
  rows against legacy record rules that listed no metadata for those tasks, so
  every such install showed under "Installs that need attention" while the CLI
  listed it as installed.

### Added
- Voice Cloning and live text offer the voice isolator download in place of
  Clean reference and Reduce background noise, which were hidden until the
  model was installed. The control replaces the download when it lands.
- `scripts/expert_policy_replay.py` prices two lossy MoE routing policies on
  route traces, reads only: `--drop-cold F` skips a cold routed expert with a
  small gate share, and `--substitute L` gives resident experts a score bonus
  before the top-k is re-taken. `TURBOSPARK_ROUTER_TRACE_TOPM=M` records each
  routed pass's top-M router logits for it (`qwen` and `qwen4` families), and
  tslab gains the `router_trace_topm` knob. No quality gate has run for either
  policy (`docs/EXPERT_ROUTING.md`).

## [0.12.0] - 2026-11-29

### Added
- The macOS app's Music page offers ACE-Step 1.5 Turbo beside MiniMax Music 3
  Turbo, chosen in a Music model menu that lists both before download.
  ACE-Step has a vocal language, BPM, musical key, time signature, seed,
  timestep shift and DCW, and a duration of 10 to 600 s limited by memory
  (computed, not measured: roughly 4 minutes on a 36 GB Mac; 16 GB Macs do not
  fit it). A notice appears when the model cuts the caption or lyrics. Repaint,
  reference audio and flow edit are not included. Both models gain an
  Instrumental switch that keeps the lyrics draft, and section tag buttons.
- The Music page has a Styles menu: ten styles that fill the description and,
  for ACE-Step, tempo, key and time signature, and four complete examples with
  lyrics. An example asks before replacing lyrics you wrote.
- ACE-Step restyle (upstream "cover" / Remix): a source song plus a new
  caption and lyrics renders a take that follows the source's melody, rhythm
  and arrangement at the same length. `turbospark-music generate --source
  <wav>` takes `--cover-strength` (default 0.5) and `--cover-noise-strength`
  (default 0). Audio sessions (Rust, C ABI, Swift `AudioRequest`) take the
  source as the job's PCM, 5.12 to 300 s, with `cover_strength` and
  `cover_noise_strength`, and report a `source` progress stage.
- The Music page has a Create / Restyle switch for ACE-Step. Restyle takes a
  dropped, imported or library song of 6 to 300 s and two sliders, Keep
  structure and Start from the original. Typed lyrics keep it sung; empty
  lyrics give an instrumental. The model is released after a restyle, and
  24 GB and smaller Macs are refused. No listening test yet, and no promise
  that the singer's voice survives. The HTTP API has no restyle.
- Audio sessions (Rust, C ABI, Swift `AudioRequest`) take ACE-Step-only `bpm`,
  `key_scale`, `time_signature`, `shift` and `dcw`, and results report
  `caption_truncated` and `lyrics_truncated`. The HTTP music API is unchanged.

### Changed
- The Music page selects ACE-Step 1.5 Turbo when no choice is saved and
  neither of its two models is installed. An installed model is preferred over
  a download, and each model remembers its own duration.
- Speech-to-Text centers Start recording on Voice Notes, Meeting and Any
  Audio, and moves the model button beside it, labeled "Model:".
- Any Audio and the recording access sheet explain system audio in plain words,
  with a picture of where to allow it in System Settings.

### Fixed
- ACE-Step songs longer than 330.75 s in an audio session no longer fail after
  generation: the family has its own output limit.
- The Discover list no longer keeps a second model highlighted after switching
  from Featured to another tab.
- Chat sidebar and Inbox rows redraw after they move: an unpinned chat no
  longer keeps its pin icon, and a chat that changed Inbox section no longer
  keeps its old title.
- System audio recording on macOS 14.2+ no longer asks for Screen Recording.
  The app reported "Off in System Settings" after TurboSpark was allowed under
  System Audio Recording Only. macOS cannot report that grant, so a take that
  hears no system audio now says so. Not yet run against a real grant.

## [0.11.0] - 2026-11-28

### Added
- Inkling 2 Mini oQ4e MLX checkpoints install with `turbospark model
  pull-local`. The drafter still has to be copied into `dspark/` by hand. See
  `docs/INKLING2_PHASE0.md`.
- The macOS app attaches an installed vision sidecar when it loads a matching
  model that has no tower of its own, and no longer offers the sidecar itself
  as a loadable model. A sidecar that cannot attach leaves the model text-only
  with a notice. Not yet run with real weights in the app.
- `mage_vl` still-image input for MLX conversions installed with `pull --repo`; synthetic tests only, no video. See `docs/MAGE_VL_VISION_PHASE0.md`.
- LLaVA 1.6 (`llava_next`) image input as a `pull-vision` sidecar of its GGUF
  `llama` trunk (CLI, server, C ABI); tested on synthetic weights only. See `docs/LLAVA_NEXT_VISION_PHASE0.md`.
- Vision for Inkling 2 Mini: an `inkling2-mini-vision-tower` sidecar
  (`turbospark-model pull-vision`, about 636 MB range-read from the HF
  original) that pairs with every Inkling 2 Mini install, through the CLI, the
  server and the C ABI. Image turns decode without a speculative drafter. The
  macOS app does not attach vision sidecars yet. See
  `docs/INKLING2_VISION_PHASE0.md`.
- Audio: Breeze TTS 2 (`breeze-tts-2-mxfp4`, mlx-community 4-bit) in the app
  through Swift MLX, on Voice Cloning (clone and voice direction), Voice Design,
  and Text-to-Speech with speakers S0 to S9. Non-commercial license, accepted
  before download. See `docs/BREEZE_TTS.md`.
- Fluid Speech Pro speech-to-text (FluidVoice, CC-BY-4.0, a Parakeet Ultra
  fine-tune with an extra FrameCleaner block). CPU port in
  `audio::stt::parakeet` for the pinned MLX export (fp32 or 8-bit) with
  verbatim and clean styles (`TranscriptStyle`, `--clean` in the
  `parakeet_transcribe` example), and a `fluid-speech-pro-coreml` audio
  catalog row run by the Rust Core ML Parakeet runner on the Neural Engine
  (verbatim only; the export has no clean mode). A second row,
  `fluid-speech-pro-mlx-8bit` (family `fluid_speech_pro`), runs the CPU port
  in the native audio session in 15 s windows and takes a new request field,
  `transcript_style` (`verbatim` or `clean`; other models refuse it). The app
  lists both under Final Transcript (Core ML after Parakeet Ultra, CPU after
  Redux) and shows a "Remove fillers and repeats" switch when the CPU row is
  the final model; it applies to the Transcribe page and the Record page's
  final pass. CPU-declared rows now open on the CPU from the Record page too.
  The Glade (Core AI) bundle is not supported: it needs macOS 27.
- Music: ACE-Step 1.5 Turbo text2music (`ace-step15-turbo`, 48 kHz stereo,
  Metal): a native port of the Oobleck VAE, Qwen3-Embedding text encoder,
  condition encoder, 24-layer flow-matching DiT, FSQ cover tokenizer and
  upstream's DCW sampler correction, gated against the upstream PyTorch
  reference on the real checkpoint. Served by audio music sessions, the
  catalog (`turbospark-model pull-audio ace-step15-turbo`) and
  `turbospark-music generate`; the silence latent is read from the pinned
  `silence_latent.pt` without unpickling.
- `gemma4_unified` (Gemma 4 12B) image input with its encoder-free embedder,
  combined MLX installs; audio is left out by name. Synthetic tests only, no
  real weights run. See `docs/GEMMA4_UNIFIED_VISION_PHASE0.md`.
- LFM3-Omni image input (`lfm3_omni`, image subset only; the audio tensors
  are dropped by name and reported, and D1 decision models are refused). See
  `docs/LFM3_OMNI_VISION_PHASE0.md`.
- InternVL image input (`internvl_chat` over Qwen2, `internvl` over Qwen3)
  with an InternViT tower, combined installs, in the CLI, the C FFI and the
  server. The CLI was smoked on InternVL3-1B 4-bit (dense text pages read
  poorly); the FFI and server paths are tested on a synthetic install only.
  See `docs/INTERNVL_VISION_PHASE0.md`.
- Qwen2-VL image input (`qwen2_vl`), smoked on the 2B 4-bit build. See
  `docs/QWEN2VL_VISION_PHASE0.md`.
- Idefics3 and SmolVLM image input over a Llama trunk, combined installs
  from MLX conversions. Smoked on SmolVLM-256M only. See
  `docs/IDEFICS3_VISION_PHASE0.md`.
- MiniCPM-V 4.6 image input intake (`minicpmv4_6`, dense Qwen3.5 trunk, new
  `minicpm_v46` tower kind with sequential positions), combined installs from
  MLX-quantized conversions only. Smoked once on the 4-bit build. See
  `docs/MINICPMV_VISION_PHASE0.md`.
- Server: llama.cpp-style `timings` and `usage.prompt_tokens_details.cached_tokens`
  on chat completion and completion responses, and `turbospark_text_*` series on
  `GET /v1/metrics`, which every server now serves behind the usual auth.
- Tool calling on Inkling 2 installs.
- Opt-in DSpark verify-width cut for Inkling 2 (`TURBOSPARK_INKLING2_VERIFY_CUT`,
  off by default). It showed no measured speed gain, so the default is
  unchanged. See `docs/INKLING2_PHASE0.md`.
- tslab: a teacher-forced decode quality gate, golden-answer, tool-call and
  long-context checks, server bench and soak, and the other items in
  `docs/TSLAB_IMPROVE.md`.
- DFlash2 block drafter for Inkling 2 (`incoai/Inkling-2-Mini-DFlash2`), a new
  `dflash2` speculative drafter value in the CLI, server, C ABI, Swift package
  and app, and catalog download on `inkling2-mini-mlx4` and
  `inkling2-mini-ud-q4kxl` (about 1 GB more per install). See
  `docs/DFLASH2.md` section 9.
- Embeddings: `embeddinggemma-2-coreml-int8`, an int8 EmbeddingGemma 2 Core ML
  profile (text and image, 471 MB against 1.48 GB), status `runs`. The Core ML
  host now reads int8 token tables with per-row fp16 scales and opens installs
  without an audio tower. See `docs/COREML.md`.
- tslab: `idle-gap` cause arms (`TURBOSPARK_LAB_IDLE_PRESTEP=wake|touch|prewarm|touch-all`)
  and keep-warm arms (`TURBOSPARK_LAB_IDLE_KEEPWARM_MS`,
  `TURBOSPARK_LAB_IDLE_KEEPWARM`) with GPU power-state, energy and memory
  readings, and `kernel --bench gdn_delta --oracle on`, which
  checks the GDN delta kernels against an FP64 reference.
- Inkling 2: an opt-in bounded keep-warm for resident installs
  (`TURBOSPARK_INKLING2_KEEPWARM_MS=<50..5000>`, window
  `TURBOSPARK_INKLING2_KEEPWARM_WINDOW_S`, default 120 s). Off by default.
  While the runner is idle it names the resident buffers so macOS keeps them
  mapped, which removes most of the first-pass stall after 1 to 2 s idle; it
  stops after the window and pauses under memory pressure.

### Performance
- Qwen2 and Qwen2.5 prompt processing multiplies each projection once per
  group of tokens instead of once per token. INT4 (MLX) installs use the
  matrix-unit kernels at 64 tokens: 5x to 6x faster on Qwen2.5 7B (M4 Max),
  with logits within a mean KL of 2e-5 nats of the old loop, not bit-identical.
  `TURBOSPARK_PREFILL_STEEL=0` selects a bit-identical 16-token form (about 2x;
  GGUF installs always use it) and `TURBOSPARK_BATCHED_GEMV=0` the old loop.
  Peak memory rises by about 13 MiB (9 MiB for the bit-identical form).
- The repetition penalty and top-p sampling with top-k off cost far less on
  large vocabularies and long contexts, with the same results.

### Changed
- macOS app sidebar: visible groups (Chat, Humanize, API, Models, then Image
  Generation and Audio, then Files) replace the "More" menu. "Installed" is now
  "Models", with Discover inside it. Rows can be pinned, reordered and hidden,
  and the layout can be reset.
- macOS app Models workspace: an Installed | Discover switcher, search first in
  both filter bars, one Filter button in place of the row of menus, shorter
  rows, and Select mode with one confirmed bulk delete. Delete is also on row
  hover, the context menu and the detail pane.
- GGUF Q4_K tensors decode and verify through new wide-load kernels by default:
  1.5x to 1.9x the previous kernel's bandwidth on real Q4_K bytes, and 1.4x to
  2.4x for speculative verify. Output moves within a mean KL of about 1e-5 nats
  (Qwen3 8B Q4_K_M), so it is not bit-identical to the previous kernel.
  `TURBOSPARK_GGUF_KERNEL=current` restores it.
- GGUF Q8_0 tensors also decode and verify through wide-load kernels by
  default: Qwen3 8B Q8_0 decodes about 1.4x to 1.5x faster, with a mean KL of
  about 1.5e-5 nats and the same greedy tokens. `TURBOSPARK_GGUF_KERNEL=current`
  restores the previous Q4_K and Q8_0 kernels together.
- `/v1/chat/completions` now answers 400 to `n` greater than 1 and to a
  `json_schema` response format with `strict: true`. Both were accepted before
  with only the `x-anyllm-degradation` header, so a client got one choice, or
  unconstrained text, where it asked for something else. `n: 1`,
  `strict: false` and `json_object` are still accepted.
- The macOS app's server now queues generation requests in arrival order and
  answers 429 past 64 waiting requests. It had no queue before.
- With prefix reuse on (off by default), `cached_tokens` shows a client how much
  of its prompt matched a cache shared with other clients.
- A tslab spec's arms may differ only in `knob_env` unless declared in
  `also_changes`, and a decoding workload is now gated on its decode path too.
- The app's `dflash` drafter choice is now labelled "Block Drafter".
- A GPU dispatch that asks for more threads per threadgroup than the device
  allows now fails the generation with an error naming the kernel, instead of
  panicking the process. Device-fault handling is unchanged.

### Fixed
- Inkling 2 with a speculative drafter reads the prompt through the chunked
  prefill instead of one token at a time. It was 2 to 4 times slower to read
  the prompt, and on native-expert installs its text could differ from plain
  decode's.
- INT8 batched matrix kernel now sums in the same order as the one-row
  kernel; its rounding differed, which could change greedy text between
  speculative and plain decode.
- macOS app: Rewind's destructive button is no longer the default action, so
  Return cannot drop conversation history.
- macOS app UI audit: small controls have a 20 pt minimum hit target, toasts
  wrap instead of truncating, dense models no longer show an MoE badge, and
  Settings and Discover rows adapt to large text.
- Qwen3-TTS streaming decode no longer adds the codec's transposed-conv
  bias twice at every chunk boundary (mlx-audio PR 1003), so streamed speech
  matches a one-call decode.
- Qwen2-VL and Qwen2.5-VL images now get the vision memory budget:
  `max_pixels` is clamped (or vision refused) like the other towers instead of
  passing through unchecked. It bounds scratch memory, not GPU time.
- Inkling 2 tool requests failed to render (`tojson` arguments the template
  engine refused).

## [0.10.2] - 2026-11-24

### Added
- Steering support across `spark2_5`, `flint`, `lfm3`, `unlimited_ocr2`, and
  `inkling2_loop` families, with steered forward tests and updated Swift
  capability checks.
- Prefetched ranged downloads in `crates/repack` and updated download manager
  documentation.

### Changed
- Improved Inkling 2 repository resolution and verification, GGUF/Gemma 4
  checkpoint transcoding, and LoRA merge handling.
- Moved the macOS app memory-pressure warning from the popup strip above the
  chat composer to the bottom status bar in red (`.appDanger`).

## [0.10.1] - 2026-11-24

### Added
- GGUF support for Gemma 2, Phi-3 LongRoPE/dialect, Gemma 3 linear RoPE,
  Qwen3-Next k10 MoE, and GGUF tokenizer (#324).
- Apple Speech (built-in) zero-download final-pass STT, macOS system voice
  TTS fallback, and Help-menu Welcome tour popup (#325).

### Fixed
- `inkling2_loop` KV-cache quantization auto-selection: `AppKvBitsOption.auto`
  now queries `kvQuantSupported` per family so `Auto` stays off on
  `inkling2_loop` instead of sending `--kv-bits 4`.
- Cleared stale model load failure banners when starting a new install or
  deleting the failed model.
- Cleaned up unused Cargo workspace package fields, unread
  `MiniCpmScratch.seq`, SwiftPM unhandled `EGM.md` warnings, and Swift 6
  concurrency/compiler warnings.
- Removed stale root reports and outdated kiro spec (#323).

## [0.10.0] - 2026-11-24

### Added
- Inkling 2 Mini from LookAtMyQuant packed releases
  (`shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-*`), with the trellis and
  Lloyd-Max codes kept native (`docs/LAMQ.md`): a stored-only `.npz` reader,
  the `compute::lamq` CPU reference, resident tag 36, Metal kernels for the
  Kronecker Hadamard rotation, the coded GEMVs and a mixed-format expert pair,
  and `examples/inkling2_lamq_install.rs`. On the 5.4 GB release: 19/19 and
  183/232 top-1 against the BF16 install (mean KL 2.8e-2 and 0.154), and
  80% top-1 at mean KL 0.25 to 0.31 on 450-token English and Rust windows.
  That loss is in the release's weights: every coded tensor decodes within
  its code's error band, and a CPU f32 forward on the same weights matches
  the Metal path at mean KL 1.4e-3. The authors' lower KL (0.0895) comes from
  their own harness, which is not public.
- Catalog rows for Inkling 2 Mini at status `verified`: `inkling2-mini`
  (the original checkpoint at `ed40e7da`), `inkling2-mini-mlx4`
  (`mlx-community/Inkling-2-Mini-4bit`) and `inkling2-mini-lamq54` (the
  LookAtMyQuant 5.4 GB release). Each was pulled by alias and chatted here,
  and each has a frozen memory oracle and quality gate (below).
  `inkling2-mini-mlx4`, the fastest of the three, is featured at rank 9,
  after the existing eight.
- The original Inkling 2 checkpoint and its MLX conversions install from the
  Hub: the probe reports them runnable and `pull --repo` takes the
  whole-file route (download at a pinned commit, then convert). The
  original's DSpark block drafter (`mtp.safetensors`, 636 MB) lands in the
  install's `dspark/`, and the `inkling2-mini-mlx4` row fetches the same
  drafter from the original through its `mtp` source (an MLX conversion
  drops it). Speculative decoding stays opt-in. A first battery reading
  (not quotable) has DSpark-7 about 24% faster on the original and 14%
  slower on the MLX build, whose verify does not batch its 4-bit
  projections (`docs/INKLING2_PHASE0.md`, Stage 5b). `pull-local` takes such a
  directory too. Catalog rows of the family install the same way from the
  CLI and the app (`catalog::install_inkling2_row`, which refuses a Hub
  answer for any commit but the row's and records the row's status).
- Memory oracles for the three Inkling 2 installs
  (`inkling2_memory_oracle`, `inkling2_mlx4_memory_oracle`,
  `inkling2_lamq54_memory_oracle`), streamed at 16 slots and 8,192 context:
  peaks of 2,662, 2,663 and 1,587 MiB, frozen from two sessions each. The
  catalog rows carry these as `measured`, so `recommend --context 8192` fits
  them. The LookAtMyQuant oracle drives two of the three protocol cases: on
  the long one that release reasons past the 4,096-token budget.
- Quality gates for the three Inkling 2 installs (`inkling2_quality_gate`,
  `inkling2_mlx4_quality_gate`, `inkling2_lamq54_quality_gate`): the
  reference answer scored in the `<|message_model|><|content_text|>` slot
  (perplexity 4.7024, 4.8026 and 5.7391), greedy and sampled digests frozen
  from two fresh processes each, and the 8-slot digest equal to the 16-slot
  one on all three.
- unsloth GGUFs for Inkling 2: every expert type unsloth ships runs (the
  sub-IQ1_S types IQ1_XS, IQ1_XXS and IQ1_XXXS, and MXFP4 as a down
  projection), GGUF NVFP4 expert layers run the native Inkling pair (about
  1.5x decode and 2.6x chunked prefill on UD-Q4_K_XL; off with
  `TURBOSPARK_INKLING2_GGUF_NATIVE_NVFP4=0`), and a new verified catalog row
  `inkling2-mini-ud-q4kxl` for unsloth's recommended UD-Q4_K_XL, with its own
  memory oracle and quality gate. A GGUF source takes a `dspark/` folder
  beside it as its DSpark drafter, or converts unsloth's old-layout drafter
  GGUF (`dspark-*_Old.gguf`) beside it into one.
- `tslab xengine-kl`: this port against llama.cpp on the same GGUF bytes,
  with llama.cpp's own shape and backend floors, in one command.
- The app shows Inkling 2 rows with their own family tile, and Discover
  marks them as MoE before they are installed.
- Inkling 2 LookAtMyQuant diagnostics in the runtime crate:
  `examples/inkling2_lamq_weight_err.rs` (every coded matrix against the
  original weights on random probes) and
  `examples/inkling2_lamq_reference_logits.rs` (the CPU reference forward on a
  LAMQ install). `compute::inkling2::forward::WeightSource` gains default
  `matvec`, `embed_row`, `expert_gate_up` and `expert_down` hooks for coded
  sources; existing sources are unchanged.
- Ignored GPU microbenches `gemv_bandwidth` (`lamq_parity`) and
  `expert_pair_bandwidth` (`moe_inkling2_lamq_parity`), for telling a
  bandwidth-bound LAMQ kernel from a lookup-bound one. Not gates.
- Inkling 2 Mini from GGUF (`inkling2_loop` and the older `inkling2` arch),
  `examples/inkling2_gguf_install.rs`: block-quantized matrices kept, experts
  run by a new Inkling mode of the shared GGUF routed pairs (function
  constants 112-114; other families' pipelines unchanged). On a local IQ2_M
  file: 19/19 and 228/232 top-1 against llama.cpp on the same file.
- Inkling 2 LookAtMyQuant releases and GGUFs install from the CLI, the
  FFI and the app: `turbospark model pull-local <PATH>` (with
  `--tokenizer-from DIR` for a GGUF), `pull --repo` of such a repository
  (whole-file download at the pinned commit, resumable), Swift
  `TurboSparkCatalog.install(localPath:)` and `localInstallKind(path:)`, and
  Discover > Install from Files in the app. The probe reports these
  repositories as runnable (`SourceKind::Lamq` for a LAMQ release).
- The expert residency preflight reports `residentSupported` per install
  (Swift `ExpertResidencyPreflight.residentSupported`); auto residency streams
  an Inkling GGUF install, whose experts have no resident kernels.
- Speech enhancement and voice isolation. The audio task `enhancement` runs
  in a session (any input rate, 48 kHz mono out), with three pinned profiles:
  `voice-isolator-v1` and `voice-isolator-v1-realtime` (inworld Voice
  Isolator v1, Apache-2.0, ported from the reference with real-checkpoint
  parity of 2.7e-7; projections, attention and the Mamba scan on Metal) and
  `mossformer2-se-48k-fp16` (CPU). The app's Clean Up page offers "Enhance
  speech", and `turbospark enhance` (new `turbospark-enhance` binary, in the
  release archive and cask) cleans a WAV and can write the removed
  background.
- "Clean reference" on the Voice Cloning reference card removes background
  noise from the selected region and uses the cleaned copy, saved as a new
  take, as the reference. The source take is kept, and consent must be given
  again for the cleaned reference.
- Live voice isolation streams (`ts_audio_enhance_stream_*`): 48 kHz mono in,
  the voice out as it becomes final, with per-push timing. They run a
  stateful Core ML step when it is installed, else Metal, which is not real
  time on its own.
- `SafetensorsFile::metadata` exposes a checkpoint's header metadata.
- PEFT LoRA adapter repositories install by merging into their base while it
  streams (`repack::lora_merge`, `docs/LORA_MERGE.md`):
  `harness-hub/Qwen3.8-27B-pi-adapted` probes runnable and merges into
  `Qwen/Qwen3.8-27B`, then quantizes to INT4. Merge parity with
  `tozuo/Qwen3.8-27B-pi-adapted-MLX-4bit` is byte-exact on sampled rows.
- Catalog row `qwen38-27b-pi` (`tozuo/Qwen3.8-27B-pi-adapted-MLX-4bit`, status
  `runs`).
- Hugging Face search also lists `image-text-to-text` repositories (Qwen3.8,
  Gemma 4, their MLX builds and adapters), which a `text-generation` query
  never returned. FFI/app searches opt in with `HubQuery::with_vision_language`.
- Catalog rows can carry `featured_rank`. Only a `verified` model row may be
  featured, and the embedded table must feature at least one row with
  distinct ranks. Nine rows are featured, from LFM3 1.7B to Qwen 3.6 35B and
  Inkling 2 Mini MLX 4-bit.
- The app's Discover section opens on a Featured tab: the featured rows that
  are not too large for this Mac, grouped by fit and ordered by rank. It
  replaces the Recommended tab; every other row is under All models.
- Speculative decoding on K-quant GGUF trunks. New batched Q4_K, Q5_K, Q6_K,
  Q8_0 and raw BF16 GEMM kernels serve the MTP verify, held bit-identical to
  the GEMVs at every batch width 1..16. BF16 covers the F32 `ssm_alpha`/
  `ssm_beta` that Q4_K_M and Q6_K `qwen35` files ship. The MTP gate admits
  dtypes 1, 6, 7, 8 and 13 and, on a GGUF trunk, refuses at open when any
  verify projection has another block type (Q3_K, for example).
- Dense `qwen35` GGUFs ingest llama.cpp's `blk.<n>.nextn.*` MTP head under
  `mtp.*` when all 15 tensors are present, removing the converter's `+1` from
  the head's seven norms. A partial or unrecognized head is skipped whole, as
  before. On `unsloth/Qwen3.5-2B-MTP-GGUF`, the Q8_0, Q6_K, Q4_K_M and Q4_K_S
  files speculate with greedy output identical to non-speculative decode, and
  the accept-length probe is lossless at blocks 2 to 15 on Q4_K_S. Single
  unwarmed runs, not benchmark rows (`docs/MTP.md`).
- `mtp_accept_length_probe` now ends each batched round the way the product
  loop does (round checkpoint, retaining rollback, `commit_pending`). Under
  the default lazy GDN tape it previously never committed and diverged.
- Speculation is known before a model loads. The GGUF probe and Hub check
  report whether a dense `qwen35` file's install would speculate, read off its
  header with the open-time gate's rules (`repack::gguf_speculation`; the
  verify list and batched dtype set now live in `model_io::mtp_verify`, shared
  with the runtime). `ts_install_speculation_json` /
  `TurboSparkCapabilities.speculation(forInstallAt:)` answers the same for an
  install from its resident index, with no weights loaded
  (`runtime::install_speculation_blocker`). The app's MTP badge on installed
  models now follows that answer instead of the model's name, so a headless or
  Q3_K GGUF named "MTP" is no longer badged, and the Hub detail shows the badge
  for a file that would speculate.
- Meetings: your own notes sit beside the transcript, generated notes
  stream in as they are written, and Ask answers questions across meetings.
  Generated notes only fill `item.summary`; transcript segments are never
  changed (`swift/docs/SWIFT_AUDIO_MEETING_NOTES.md`).
- Agent chat: artifact version history with a "Compare with Current" diff,
  a hover peek on artifact chips, "View file" on file-tree rows, and an
  "Other" answer on question cards. A plan waiting for approval blocks the
  turn and counts as a pending approval in voice calls.
- Checkpoint and restore for a turn's file changes. Restore is confirmed,
  stays inside the project root and refuses sensitive paths.
- Shell approvals can be edited before they run. An edited command is
  re-checked as a new request, is approved once, and never gets a saved
  grant.

### Changed
- The app renders the offline Voice Isolator (`voice-isolator-v1`) on a
  vendored MLX port (VoiceIsolatorMLX, Apache-2.0) instead of the Rust Metal
  path, for Clean Up's "Enhance speech" and "Clean reference". It loads the
  same verified `denoiser.safetensors`, so installs are unchanged. The CLI
  and FFI keep the Rust engine; live noise reduction is covered below.
- Live "Reduce background noise" runs on the vendored MLX port first, with
  the realtime denoiser at float16 and up to 10 frames per network call. The
  Rust live stream runs only when the MLX model fails to load. A verification
  or finding error does not fall back. Each take logs its push timings.
- The chat transcript, composer, model picker, MCP settings and image
  attachments were reworked. MCP env values are scrubbed from the command
  summary and from stderr.
- Rust API, source-breaking for struct literals: `catalog::ProbeReport` gains
  `speculation: Option<repack::GgufSpeculation>` (add `speculation: None`).
  FFI/Swift: the probe and Hub check JSON gain `speculation`
  (`{available, reason}` or null), exposed as `speculation:
  SpeculationPreflight?`. Existing keys are unchanged.
- Rust API, source-breaking for code that builds these with struct literals
  (neither is `#[non_exhaustive]`): `catalog::ProbeReport` and
  `catalog::InstallPlan` gain a public `adapter: Option<RepoRef>`, and
  `catalog::HubQuery` gains `vision_language: bool` (default false, set with
  `with_vision_language`). Add `adapter: None` to literals. New public items:
  `repack::lora_merge` and `repack::gdn_out_proj_needs_q8_0_requant`.
- FFI/Swift: the probe and Hub check JSON carry `adapterBaseRepo` (null unless
  the repository is a LoRA adapter); the Swift types expose it as
  `adapterBaseRepo: String?`. Existing keys are unchanged.
- Discover and Installed draw their accents, selection and badges from the
  theme instead of system colors, so custom themes and light mode apply.
  Badge labels use the theme text color for contrast.
- Discover's search box says Search, a search with no catalog match leads
  with the Hugging Face search, and the header badge reads Tested on Mac
  instead of Online catalog (the catalog ships with the app).
- Inkling 2 LookAtMyQuant decode on the 5.4 GB release went from about 17.8
  to a 30.5 tok/s median on an M4 Max (tslab dev profiles, not frozen rows):
  batched input rotations, 16-column chunk decode, per-format expert decode
  specialized at compile time, a staged ht2/ht3 table, and rotations split
  across threadgroups (`docs/LAMQ.md` steps 10 to 14). Output moves by
  summation order and FMA contraction only (48-token mean KL 1.3e-3 against
  the first bit-exact kernels).

### Fixed
- The catalog rot guard measures Inkling 2 rows by the files their install
  route downloads, and no longer panics on a `lamq` row (it had no branch
  for that kind).
- Inkling 2 chat failed on every install ("score vector must not contain a
  non-finite entry"): the padded vocabulary rows were -inf. They are now the
  most negative finite f16.
- A standard llama.cpp K-quant GGUF of a Qwen gated-DeltaNet model (Q4_K_M and
  friends store `ssm_out` at Q4_K/Q6_K) no longer fails mid-install with "a
  128-column V head is not a whole number of 256-element blocks". The walk
  dequantizes that one tensor, restores the V-head order and stores it as Q8_0
  (counted as lossy), and the probe warns about it. Checked on a real
  `netprojects/Qwen3.8-27B-pi-adapted-GGUF` Q4_K_M install (coherent chat
  decode, and with speculation on, greedy output identical to plain decode)
  and on the 2B MTP Q4_K_M and Q4_K_S (Q5_K `ssm_out`). Q3_K, Q6_K and IQ
  `ssm_out` take the same path and have no real-file run yet.

### Security
- `url` 2.5.9 and `form_urlencoded` 1.2.3 in `Cargo.lock` for
  RUSTSEC-2026-0592.

## [0.9.0] - 2026-11-15

### Added
- Gemma 3 text GGUFs (`gemma3`, the 1B witnessed) install and decode:
  `turbospark-model pull --repo ggml-org/gemma-3-1b-it-GGUF --file
  gemma-3-1b-it-Q4_K_M.gguf --sidecar-repo mlx-community/gemma-3-1b-it-bf16`
  (the official `google/gemma-3-*` repos are gated, so the tokenizer sidecars
  come from a public bf16 copy). A new `ModelFamily::Gemma3` runs the Gemma 4
  flow's dense arm behind family-keyed switches: no V norm, no layer scalar,
  centered norms, attention scale from `query_pre_attn_scalar`. The walk
  removes llama.cpp's baked norm `+1` from every norm (final one included),
  q/k rows are NOT permuted (read off bytes), and the Q4_K_M's 117 Q5_0
  matrices are dequantized to BF16 at repack (no Q5_0 kernel). A new Gemma 3
  tokenizer dialect resolves `<start_of_turn>`/`<end_of_turn>`. 4B and up
  (linear rope scaling), the 27B and any other `key_length` are refused by
  name; the MLX `gemma3_text` path is not implemented and is refused. Checked
  against the public bf16 copy on bytes (norms exact after `-1`, q/k order,
  embedding) and by a real Q4_K_M and Q8_0 decode; no logit parity yet.
- Plain dense Qwen3 installs from safetensors: pre-quantized MLX conversions
  (`mlx-community/Qwen3-4B-4bit` and siblings) and, through quantize-on-install,
  the unquantized `Qwen/Qwen3-4B` (4-bit group 64 by default). The quantizer was
  checked against the published 4-bit file: every norm, bias plane and tensor
  layout matches, and weights and scales match its half-to-even rounding
  exactly. The install uses the Metal tie rule, so it differs from that file on
  exact ties only (0.35 percent of weight and scale bytes). No qwen3
  safetensors memory, quality or paired-performance gate has been run. The
  byte check is the local test `crates/repack/tests/qwen3_quantize_parity_local.rs`.
  It needs the two public repos downloaded again to run (`Qwen/Qwen3-4B` at
  `1cfa9a7208912126459214e8b04321603b3df60c` into `TS_QWEN3_BF16_DIR` and
  `mlx-community/Qwen3-4B-4bit` at `4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25`
  into `TS_QWEN3_Q4_DIR`). The earlier local copies were deleted.
- Granite 4.x GGUF files (`ibm-granite/granite-4.x-*-GGUF`) install on the Llama
  flow with their 1/head_dim attention scale; Granite 3.x, whose residual,
  embedding and logit multipliers are not identity, refuses. The ChatML
  tokenizer dialect accepts a table with no `<|endoftext|>` when its config
  declares an EOS. Checked against the real GGUF and official BF16 bytes, and a
  real 3B install decodes correctly.
- Qwen3-VL GGUF files (`Qwen/Qwen3-VL-*-GGUF`) install their text trunk: the
  `qwen3vl` architecture, the dense Qwen3 tensor names, and a guard on the
  multimodal rope sections. The vision projector (`mmproj`) is not read. Checked
  against the real GGUF, MLX and official BF16 bytes; a real 4B install matched
  the MLX reference on greedy prompts at Q8_0.
- Muse Glimmer GGUF files (`ggml-org`, `unsloth`, `meta-models`) are recognized
  and walked: the `muse-glimmer` architecture, its tensor names, the
  converter's baked-in norm `+1`, its interleaved RoPE row order and its
  synthesized q/k norms are all handled, and a conversion whose q scale,
  epsilon or output multiplier disagrees with the runtime's refuses instead of
  installing. Checked against the real GGUF, MLX and official BF16 bytes, and a
  real Q4_K_M install decodes coherently; no parity or frozen quality row yet.
- `turbospark-model pull --repo` installs unquantized (BF16, FP16 or F32)
  Qwen 3.5 dense, Qwen 3.6 MoE, dense Gemma 4, Muse Glimmer, Qwen2 and Qwen3-VL checkpoints, such as fine-tunes
  published only in full precision. The weights are quantized to MLX affine
  4-bit at group 64 as they stream, 8-bit with `--quantize 8`, or 2-bit at
  group 128 with `--quantize 2`. For Qwen 3.5 the 4-bit install is
  byte-identical to what `mlx_lm.convert` produces on Metal; the Qwen MoE is
  4-bit only and matches a published conversion made with the CPU tie rule
  (see `compute::quant_mlx::Rounding`); dense Gemma 4 (`gemma-4-31B-it`)
  matches its published 4-bit conversion byte for byte on the text trunk,
  installs text-only, and refuses the per-layer-embedding (E2B, E4B), MoE
  (26B-A4B) and `gemma4_unified` (12B) variants; Muse Glimmer
  (`meta-models/Muse-Glimmer-30B`) likewise matches its 4-bit conversion byte
  for byte on the text trunk and installs text-only; Qwen2 and Qwen3-VL are
  not yet byte-checked against a published conversion, and 2-bit matches
  `mlx_lm.convert` only for a float16 source. Both the MLX and the Hugging
  Face transformers tensor layouts are accepted. Plain dense Qwen3 also
  quantizes on install (see the first entry). Other families still refuse an
  unquantized checkpoint.
- Every quantized GGUF block type now runs in TurboSpark, in every role. Q1_0,
  Q2_0, TQ1_0, TQ2_0, MXFP4 and NVFP4 gained resident kernels (attention, FFN,
  embedding, head), and all of them, plus Q4_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K,
  Q5_K, IQ1_S, IQ2_XS and IQ3_S, gained routed-expert kernels for both phases. A
  Mixtral-style Q4_0 file and the Q5_K and IQ experts in Unsloth mixes now
  decode instead of being refused. Q2_0 experts work at any top_k up to 8, not
  only 10. Unsloth's IQ1_XS, IQ1_XXS and IQ1_XXXS (ggml ids 64 to 66) read and
  run too. Stock llama.cpp refuses those three by design.
- The GGUF quantizer writes 31 types. New targets are Q1_0, Q2_0, TQ1_0, TQ2_0,
  MXFP4, NVFP4, Q4_1, Q5_1 and the three Unsloth IQ1 types, each byte-identical
  to ggml's own output (the Unsloth ones to a build of their fork), so
  `--recipe-from` now follows Unsloth DeepSeek and Flash-Next mixes. The new
  kernels are checked against ggml on synthetic installs only. No real file has
  been run against llama.cpp and the kernels are not timed yet. In Swift,
  `GGUFQuantizer.TypeInfo` gains `readableByStockLlamaCpp`, false for the three
  Unsloth types, so a UI can warn before offering them.
- Music and Voice Cloning ask for a model before they open. While none of the
  page's curated models is on the Mac, a card over the page lists each one with
  its download size and estimated memory, flags a model that may not fit this
  Mac, and downloads the one the user picks. The sidebar and the Audio library
  stay usable. The card lifts when an install lands.
- Voice Cloning offers four models: OmniVoice 8-bit, Qwen3-TTS 1.7B Base, Fish
  Audio Drama 3 and MegaTTS3. They also appear in Discover under Voice
  Cloning. Fish Audio Drama 3 downloads a large source checkpoint (about
  23.8 GB) and converts it to a smaller install.
- Parity program with two reference desktop agents (ZP-01..ZP-23 and
  OC-01..OC-14). Chat and workspace:
  - Workspace tabs and session tabs. Session tabs keep draft tabs, a Recently
    Closed list and the scroll position of each chat. Back and forward walk the
    section and chat history, and a collapsed sidebar shows a peek on hover.
  - Sidebar rows carry unread, running and waiting-for-you badges, and an Inbox
    sidebar mode groups chats by what needs attention. Chats can run in the
    background next to the one you are reading (partial: the turn-level lease
    shipped, but one chat still decodes at a time).
  - A command palette jumps to commands and chats. Keyboard shortcuts can be
    rebound in Settings.
  - Notifications and sounds for four events (turn finished, needs approval,
    has a question, error), all off by default. The agent PushNotification tool
    is opt-in and shares that path (partial: the dock badge is deferred to the
    desktop-shell-hardening spec).
  - First-run onboarding, a splash screen shown only when launch is slow, and
    Help > Show Welcome Tour.
  - A hang watchdog notices 90 seconds without stream activity and offers
    Restart, Keep Waiting or Stop. Restart is limited to two relaunches in 10
    minutes. If the last run did not exit cleanly, the app says so once. The
    menu bar shows a warning when the running daemon is an older engine than
    the app (partial: no HTTP health fields yet).
- Agents and tools:
  - Off-peak tasks (opt-in, off by default) queue prompts that run one at a
    time in the chat that queued them, while it is open and idle. A running
    task keeps the Mac from sleeping on idle.
  - Subagents can message the coordinator that launched them
    (`respond_to_coordinator`), and the coordinator can continue a finished
    subagent with `send_message`.
  - Image search and image fetch tools. `document_write` creates .docx, .xlsx,
    .pptx and .pdf files from a JSON spec, and the file pane previews docx,
    xlsx and pptx, with Quick Look as the fallback.
  - Sources panel lists the web sources a reply used (from web search and
    fetch calls). Reveal scrolls to and expands the tool card that produced
    the source.
  - Language-server diagnostics and symbol tools, and a formatter pass after
    edits, both off by default. A per-project setting can only narrow them, and
    the built-in swift-format row starts off. Partial: the formatter has no
    per-process network isolation yet.
  - Remote providers (OpenAI-compatible and Anthropic APIs) use API keys only,
    never OAuth. Nothing is contacted until you add a provider.
- Skills and plugins: bundled skills `plugin-creator`, `turbospark-guide`,
  `visualize`, `ios-simulator`, `android-emulator`, `docx`, `xlsx`, `pptx` and
  `pdf`. Builtin plugin seeding is in place but the app bundles no builtin plugin
  yet, and a marketplace entry can point at a `cdnZip` plugin installed on
  your Install click. UI plugin
  pages run in a sandboxed web view and need a per-plugin opt-in. Gen UI cards
  render a closed native schema, not HTML.
- Canvas and files: a whiteboard pane, image annotation in the image preview,
  and an activity treemap tab in the Git inspector. Dev builds wear an icon
  badge so they are not mistaken for a release.
- Browser: per-site permission decisions and recording of a tab to a local MP4
  file (stitched page snapshots).
- Rollout trajectory logs record each model call for a trajectory viewer. They
  are plaintext and off by default.
- Local voice call (off by default). Start Voice Call is Shift+Cmd+Y and Toggle
  Talk is Shift+Cmd+Space, a toggle rather than a hold. Experimental
  push-to-talk auto-send is also off by default. It considers only speech
  heard while Talk is on. A pre-filter and a local model then decide whether
  it is a plain informational question, and anything else stays in the
  composer for you to press Send.
- `turbospark acp` and the new `turbospark-acp-agent` binary speak the Agent
  Client Protocol over stdio so an editor can drive local checkpoints. Verified
  with a scripted client only, not a real editor.
- Known limits of this program: per-tab pane layout is deferred, translations
  for the new strings are machine-written and not native-reviewed, and the
  hardware and manual app passes (real editor, real remote provider, live hang
  soak, voice call on hardware) were not run.

### Changed
- The app and CI bundle `openkindd` 0.6.0 and build against the OpenKind Swift
  package at its v0.6.0 commit, up from 0.5.1.
- The tokenizer notes record why `fancy-regex` was rejected as a bound on
  hostile split patterns: its limits are per match, it moves tokens on long
  whitespace runs, and the only zero-drift bound found is a reviewed list of
  allowed patterns, which needs sign-off as a policy change. The two ignored
  tests stay as the acceptance bar. Docs and test comments only.
- The Music page uses one fixed model, MiniMax Music 3 Turbo, and shows its
  install state before it is downloaded. Other music checkpoints stay
  reachable from Advanced.
- The chat transcript follows a streaming reply only while you are at the
  bottom. Scrolling up to reread stays put until you scroll back down, send a
  message, or press the new "Jump to latest" button. Split panes follow new
  messages the same way.
- `gradle` is no longer on the Terminal Auto-mode build allow list, because
  running it executes the workspace's build scripts. It now asks like any
  other command.
- The new crate `turbospark-acp` is published ahead of `turbospark-cli`.
  `turbospark-acp-agent` now ships in the app bundle, the DMG, the CLI zip and
  the Homebrew casks.

### Fixed
- The chat sidebar row compiles on Xcode 16.4. Its `body` modifier chain was too
  complex for that compiler's type checker and failed the oldest-toolchain
  package leg of CI. The background and the selection bar are now separate
  typed helpers; the view is unchanged.

### Security
- The agent PushNotification tool is opt-in and never requests notification
  authorization at call time. Only the Settings switch asks the user.
- UI plugin pages are sandboxed and need a per-plugin opt-in. A `cdnZip`
  install requires a SHA-256 digest in the marketplace entry and is refused,
  with nothing extracted, on a mismatch.

## [0.8.0] - 2026-11-09

### Added
- `turbospark-server --max-queued N` (default 64) bounds the generation
  queue. A full queue answers 429 with `Retry-After: 2` before any response
  starts, on the OpenAI, Anthropic, Ollama and embeddings endpoints. `0`
  keeps it unbounded.
- A new `Audit` CI workflow runs `cargo audit` on dependency changes and
  every Monday. `.cargo/audit.toml` ignores `paste` (unmaintained, build-time
  only through `metal`) with the reason written down.
- `model_weights.bin` ends its index region with a 16-byte format trailer
  (`GTURBIDX`, format version 1) inside the page padding, and the manifest
  loader now checks `versionMinor`. A trailer naming a format this build does
  not read fails with `UnsupportedIndexFormat`, and a manifest newer than
  `MANIFEST_VERSION_MINOR` fails with `UnsupportedVersion`, so an install
  written by a later turbospark is refused by name instead of misread.
- `.gturbo` `manifest.json` carries an optional `producer` block
  (`{tool, version, gitRev?}`) recording which turbospark build wrote the
  install. The repack writer emits `turbospark-repack` and its crate
  version. The loader reads it as `Manifest.producer` and never refuses on
  it, so every existing install still loads.

### Changed
- New installs are written as manifest 1.1. Installs written before (1.0, no
  trailer) still load, and the Swift reader and turbospark 0.7.x open 1.1
  installs unchanged because the header and entry offsets did not move.
- `turbospark-model pull --out DIR` refuses a folder holding files
  TurboSpark did not write, before any network request, because an install
  replaces that folder whole. A new, empty, interrupted or installed folder
  still works.
- `turbospark-model pull --repo ... --alias` and `pull-vision --alias` now
  apply the same alias charset as `pull-image` and refuse `../` style names.
- `turbospark rm DIR` removes a directory only when it is a recorded install.
- The agent launchers (`turbospark` with Claude Code, Codex and the other
  connectors) refuse to start a server when something that is not their own
  daemon already answers `/health` on the port.
- A non-https `HF_ENDPOINT` prints a warning.

### Security
- "Automatically start server on app launch" no longer starts a server
  without an API key. On a new install, where the key is not saved in the
  Keychain, the app skips the start and shows a warning toast that says how
  to set one (#150). Starting the server by hand is unchanged.
- Bumped `rustls-webpki` to 0.103.16 and `webpki-roots` to 1.0.10 in
  `Cargo.lock` (RUSTSEC-2026-0382, RUSTSEC-2026-0381: distrusted emSign
  certificates). This is the TLS stack every Hugging Face download uses.
- Server: with no API key, a request whose `Host` is not a loopback name
  gets 403, which stops DNS-rebinding pages. Audio WebSockets check
  `Origin`. Stream
  backlogs, concurrent audio decodes and HTTP-attached audio models are
  bounded.
- Model intake and open: crafted checkpoints, manifests and configs are
  refused instead of driving huge allocations, panics or path escapes. This
  covers size caps on every small metadata file read (JSON configs, indexes,
  manifests, tokenizer sidecars, Hugging Face small files), checked shape
  arithmetic in repack, image, embeddings, Core ML and GPU dispatch, open-time
  ceilings on manifest dimensions, shard and package names that must stay
  inside the checkpoint, and GGUF array nesting depth.
- FFI: pointer and length arguments are checked before any slice is formed,
  out pointers are cleared first, and the daemon pid is matched to the
  server binary before it is signalled.
- NaN-safe sorts and checked arithmetic replace panicking paths in sampling,
  audio, the bench harnesses and `tslab`.
- Documented, not changed: a crafted `tokenizer.json` regex can stall
  encode (#250), and message text that spells chat-template control markers
  encodes to the real marker ids, as in HF transformers, vLLM and llama.cpp.
  Clients that put untrusted text into messages must sanitize it (see the
  server README).

### Fixed

- The app bundle now includes the OpenKind daemon's MLX Metal library and
  verifies that the bundled daemon can run the MLX backend.

## [0.7.1] - 2026-11-03

### Changed
- The bundled `openkindd` daemon and the OpenKind Swift package move from
  0.3.0 to 0.4.0 (commit `b9061ee3`, the `v0.4.0` tag). The app builds
  against it and the release job still checks both pins inside the DMG.
- Crates.io: 0.7.0 was the first publish since 0.3.0 and added
  `turbospark-coreml` and `turbospark-embeddings` to the publish order, because
  `catalog` and `runtime` depend on them. 0.7.1 publishes the same 19 crates.

## [0.7.0] - 2026-11-02

### Added
- LLaVA-OneVision-Qwen2-7B image input: a `siglip_ov` tower sidecar with anyres
  tiling and newline packing on a GGUF trunk (`llavaov-7b` and
  `llavaov-7b-vision-tower` catalog rows). Images reach generated output from
  the CLI and both server endpoints; a dense multi-tile page still degenerates
  and is listed as a known limit. ChatML tokenizers without a `<tool_call>`
  pair now load. See `docs/LLAVA_ONEVISION_VISION_PHASE0.md`.
- DeepSeek-OCR image input in base mode (one 1024 px view, 273 rows) on the
  `deepseek2` family: a new SAM-ViT-B plus CLIP-L tower sidecar, three new
  Metal kernels for SAM's windowed attention, and the existing plain-attention
  trunk. The small page transcribes 24 of 24 lines exactly through the CLI and
  both server endpoints. Gundam mode and Unlimited-OCR-2 are not supported.
  See `docs/DEEPSEEK_OCR_VISION_PHASE0.md`.
- DeepSeek-VL2-tiny image input: a plain-attention arm of the `deepseek2` flow
  for the non-MLA MoE trunk, a SigLIP tower sidecar with dynamic tiling, and
  an embedding blit in the deepseek2 produce path (image positions used to
  carry the untrained placeholder row). Gated on the real 4-bit checkpoint
  through the CLI and both server endpoints. See
  `docs/DEEPSEEK_VL2_VISION_PHASE0.md`.
- Pixtral-12B image input on the `llama` family: a `pixtral` tower sidecar
  (RMSNorm blocks, 2-D rope, SwiGLU) on a GGUF trunk, with the `[IMG]`,
  `[IMG_BREAK]` and `[IMG_END]` prompt layout. Gated on the real checkpoint
  through the CLI and both server endpoints. Text parts now carry `content`
  as well as `text`. See `docs/PIXTRAL_VISION_PHASE0.md`.
- MiniCPM-V 4.7 image input (the 448-area global view): a new `minicpm_v`
  tower with its window-mean merger, ingested from the checkpoint instead of
  dropped, with the Qwen3.6 MoE trunk's image path. Gated on the real
  checkpoint through the CLI and both server endpoints. Detail slices are not
  built and a prompt carrying them is refused. See
  `docs/MINICPMV_VISION_PHASE0.md`.
- Muse-Glimmer image support: its 50-block tower is ingested into the same
  install (adapter and projection dequantized from 4-bit), with PIL Lanczos
  and a token-cap resize, and a front-end wrap of the bare `<|patch|>`
  placeholder. A text page and a shapes image read through the CLI and both
  server endpoints; the tower agrees with a numpy transcription at cosine
  0.99998 to 0.99999879. See `docs/MUSEGLIMMER_VISION_PHASE0.md`.
- Qwen3-VL-30B-A3B image support on the `qwen3moe` family: the official
  Q4_K_M GGUF trunk (`qwen3vlmoe`) plus the Qwen3-VL tower and its three
  deepstack mergers as a `pull-vision` sidecar (`qwen3vl-30b-a3b` and
  `qwen3vl-30b-a3b-vision-tower` catalog rows). Images reach generated output
  from the CLI and both server endpoints. The llama MoE chunked driver still
  has no image injection, so an image turn prefills sequentially and text
  turns keep the chunked driver. The shard fetcher now scans a repo's real
  shards when its index is stale.
- LLaVA-1.5 image support for the `llama` family: a CLIP vision tower
  (`VisionTowerKind::Clip`), a `pull-vision` sidecar from
  `llava-hf/llava-1.5-7b-hf` attached to a GGUF trunk, `--image` in the CLI,
  and both server endpoints. Adds a quick-GELU vision kernel and a BOS fix for
  the BOS-less llava template. See `docs/LLAVA_VISION_PHASE0.md`.
- LFM3-VL image support: the `lfm3` flow takes images through a new tower kind
  (RMSNorm blocks alternating a gated depthwise 3x3 convolution and
  grouped-query attention, a SwiGLU MLP, a pixel-unshuffle projector).
  `turbospark-model pull --repo LiquidAI/LFM3-VL-2B-MLX-8bit` installs the
  tower from the shard bytes (`lfm3-vl-2b-8bit` catalog row). Tower stages
  agree with an independent numpy implementation at cosine 0.9999965, and a
  text page is read through the CLI and both server endpoints. Combined
  install only. See `docs/LFM3_VL_VISION_PHASE0.md`.
- Qwen2.5-VL image support on the Qwen2 family. A plain Qwen2 dense trunk
  plus a new `qwen25_vl` tower (RMSNorm blocks, a gated SiLU MLP, window
  attention on 28 of 32 blocks, an RMSNorm merger) ingested into the same
  install, with the trunk's chunked mRoPE as a new `rope_mrope_chunked`
  kernel that is bit-identical to the plain rope at equal positions. Images
  reach generated output from the CLI and both server endpoints on
  `mlx-community/Qwen2.5-VL-7B-Instruct-4bit` (`qwen25vl-7b`). The tower
  agrees with an independent numpy transcription of the reference at merger
  cosine 0.99998 to 0.99999660. The tokenizer and probe now read
  `chat_template.json`, which is where this checkpoint keeps its vision
  template. mlx-vlm itself was not executed. See
  `docs/QWEN25_VL_VISION_PHASE0.md`.
- Unlimited-OCR-2 on Metal (`mlx-community/Unlimited-OCR-2-4bit`, family
  `unlimited_ocr2`, alias `unlimited-ocr-2-4bit`): DASH block-sparse attention
  over page2d RoPE on a DeepSeek-V2-style MoE decoder, with SAM and CLIP towers.
  It reads pages through `turbospark-ocr`, `ts_ocr_*`, `turbospark-check
  --messages-file`, and image parts on the server's OpenAI and Anthropic
  endpoints. A chat template that prints `content` raw now receives image parts
  as `<image>` plus text rather than their JSON. See
  `docs/UNLIMITED_OCR2_PHASE0.md`.
- macOS app: computer use for local vision models (Settings > Computer Use,
  off by default). Nine `computer_*` tools let the main agent read and
  operate native apps through accessibility-tree refs, with pixel clicks
  mapped through the app's latest screenshot. They appear only when the
  loaded model has active vision, never to subagents, and each app needs a
  `computer_request_access` approval that asks in every permission mode.
  TurboSpark itself, System Settings, Keychain Access and password managers
  are refused, browsers are read-only, and terminals and IDEs are click-only.
  A bundled helper, `TurboSpark Computer Use.app`, owns the Accessibility
  and Screen Recording grants so they survive app updates. It talks to the
  app over a token- and signature-checked Unix socket and has a menu bar
  Stop item and an Escape kill switch. A change to the helper's sources
  ships a new helper, and users grant it again once. See
  `docs/COMPUTER_USE.md`.
- Gemma 4 vision: image prompts on a Gemma 4 install repacked with its tower
  (`mlx-community/gemma-4-26b-a4b-it-4bit`), through the CLI
  (`--messages-file`), both server endpoints, `ts_generate` and
  the macOS app. A second tower kind (`visionTower: "gemma4"` in the
  manifest; older installs read as the Qwen tower) with its own Metal tower
  (axial 2-D rope, 3x3 pooling, the `embed_vision` projector), a bidirectional
  image span on the sliding layers (the transformers rule), and a KV ring
  sized for the 280-token default budget. Gated on the real checkpoint
  against mlx-vlm: tower cosine 0.99998 to F32, and the trunk's median KL
  closest to the transformers mask. No sidecar and no larger budgets yet.
  See `docs/GEMMA4_VISION_PHASE0.md`.
- macOS app: Settings > Network controls which hosts tool calls can reach,
  with Ask for new domains (the new default), Allow all, Block all and
  Custom modes, allowed and blocked domain lists, an Allow localhost toggle
  (on) and an Allow local network toggle (off). The policy is a ceiling over
  project permissions, including Full access. A web tool asks with an
  "Allow access to <host>?" card (Deny, Allow Once, Allow for This Chat,
  Always Allow or Always Block), and the decision is remembered per host,
  never per tool. Block all runs shell commands
  and custom tools in a Seatbelt sandbox with networking off. Cloud metadata
  endpoints are always refused. Behavior change: web tools that used to run
  silently in Approve for me now ask once per new domain, and a subagent's
  request to a domain that is not allowed is refused; choose Allow all to
  keep the old behavior.
- Trait steering (`turbospark-steer`, `turbospark steer`): five built-in
  trait packs (refusals, slop, humor, sycophancy, emotional tone), each a
  contrastive prompt corpus plus held-out prompts and keyword markers, and
  two verbs over them. `extract` captures both corpora against a model's own
  activations (one open per side, one snapshot per prompt), reduces them to
  a difference-of-means control vector through
  `turbospark-compute::steering_extract` (the Rust twin of
  `scripts/extract_direction.py`'s reduction half), prints the four
  per-layer ranking columns, and writes a llama.cpp-layout `.gguf`. `check`
  runs the held-out prompts unsteered and steered and prints the
  keyword-marker rate both times, with the documented short-response
  collapse warning. Packs ship prompts, never directions: the vector is
  extracted from the user's own checkpoint, so the app's "nothing ships a
  direction" provenance rule holds. Verified end to end on the real
  `tinyllama` install: extraction, steered open
  (`ablate at alpha 0.3 over 21 of 22 layers`), and a live null-controlled
  edit.
- macOS app: the model detail pane's Steering card can extract a trait
  direction from the installed model (Extract from this model). The sheet
  runs the bundled `turbospark-steer` as a child process, then creates or
  updates the preset for that file, selected and enabled. It requires the
  model to be unloaded first, since extraction opens its own copy.
  Cancelling terminates the child and leaves any previous vector intact
  (the write goes through a `.partial` file and a rename). `extract` now
  refuses a capture with fewer snapshots than prompts and cleans its temp
  capture directory on every exit path.
- macOS app: the composer's Steering pill is now a menu: Off, every
  registered direction (one whose shape the selected model would refuse is
  listed but not pickable), each built-in trait not yet extracted for the
  selected model (opens the extract sheet with that trait chosen), Reload
  to apply when the loaded model is not running the selection, and
  Steering Settings. It is disabled with the engine's reason on a family
  that does not dispatch steering.
- macOS app: an Expert Residency setting (Auto, Streamed, Mapped) in Engine
  settings, with Cache Slots beside it (previously only in the Inspector) and
  a Resolved row. Mapped is sent only to models whose open would take it, and
  other models open as Auto with the reason shown, because one global setting
  must not stop qwen4exp or an oversized MoE install from loading. A family
  without a mapped memory and speed measurement (all but Gemma 4) is marked
  with an info icon. The speculation picker gains Adaptive.
- FFI: `ts_expert_residency_for_install_json` answers what an open would do
  with a residency request on one install, and the family capabilities gain
  `mappedResidencySupported` and `mappedResidencyMeasured`.
- Expert slot cache wiring: a new `expertSlotsWiring` open option (`auto`,
  `on`, `off`), reported in session info, with a Lock Expert Cache picker
  in the app's Engine settings and `TURBOSPARK_EXPERT_SLOTS_WIRED` (`1`,
  `0`) as an override. A wired cache is locked with `mlock` so macOS cannot
  compress it. On qwen4_exp an unwired cache above the auto size lost to
  memory compression (96 slots: -18% decode) while a wired one won (96:
  +6.7%, 128: +16.9%), with identical tokens.
- tslab records the macOS compressor's page counts per run
  (`host.compressions_delta`, `decompressions_delta`), registers the
  `expert_slots_wired` and `qwen4_tap_file` knobs, and the qwen4exp profile
  gains a `slots_wired` sweep.
- qwen4_exp: opt-in multi-row prefill seams (`TURBOSPARK_ROUTED_BATCH`,
  `TURBOSPARK_BATCHED_GEMV`), exact but no faster on real text, and
  `TURBOSPARK_QWEN4_TAP_FILE` capture of DFlash2 drafter features.
- tslab: `kernel --bench vision_encode` times the vision tower per stage on
  three synthetic pages (patches/s, stream share, peak footprint) and writes a
  `vision_encode` ledger record. `--vision-sidecar DIR` attaches a tower-only
  sidecar to a text-only trunk. `ane_matmul` gains `vision_qkv`, `vision_proj`,
  `vision_fc1` and `vision_fc2` cases against programs from
  `crates/coreml/tools/bake_ane_vision_programs.py`, and `ane-plan` gains
  `--function` for multifunction packages.

### Changed
- The vision tower on the Neural Engine is not pursued. The ANE gate for a
  tower block passed only against the old per-output matmul (ane/gpu 0.04 to
  0.16) and ties or loses against the matrix-unit GEMM (0.60 to 1.20), and the
  tower is compute bound, not bound by reading its blocks. See
  `docs/SPEEDUP_PLAYBOOK.md`.
- Vision towers (the Qwen SigLIP tower and the Gemma 4 tower) run their
  projections on a matrix-unit FP16 GEMM and their attention on a
  matrix-unit flash attention kernel (FP32 accumulators, head_dim in the
  pipeline cache key, a head_dim not divisible by 4 falls back to the scalar
  kernel). On an M4 Max with a busy host the Qwen3-VL-4B tower block drops
  from about 0.5 s to 0.13 s per page at 1,280 patches and the Gemma 4 tower
  from about 7 s to 0.7 s per image, so read these as ratios. The Gemma 4
  real-trunk gate passes on both arms with identical greedy streams. The
  `vision_inject_synthetic` frozen digest moves to `471bf949` (argmax and
  top-5 unchanged, and the scalar arm still gives the old digest).
  `TURBOSPARK_VISION_MMA=0` and `TURBOSPARK_VISION_ATTN_MMA=0` restore the
  scalar kernels. See `docs/VISION.md`.
- qwen4_exp wires its expert slot cache by default, at twice the auto slot
  budget (96 slots on a 36 GB M4 Max, 12.4 GiB peak, against 48 unwired). The
  open checks `RLIMIT_MEMLOCK` and `vm.user_wire_limit` first and falls back
  to the unwired 48 when the limit or the lock refuses. The CLI, server, FFI
  and catalog fit size memory against the same request. Other families are
  unchanged.
- Docs: `docs/BENCHMARKS.md` gains "Qwen4Exp at default settings", a paired
  `tslab sweep` of the wired default on REAP-288 (M4 Max 36 GB, medium-review,
  3 clean pairs per arm). 96 wired slots decode 16.59 tok/s at a 12.5 GiB
  peak, against 15.23 for the previous 48 unwired (-7.4%), 14.63 at 16 slots
  and 11.80 for 96 unwired (-23.4%, 4.7-5.1M compressions per run). 128 wired
  won by 9.8% at 16.5 GiB on a quiet host but fell to noise beside another
  process's working set, so the budget stays at 96. It is a reading, not a
  frozen row. `docs/QWEN4_EXP.md` adds a paired reading of an external drive:
  a Samsung T7 over USB decoded 4.32 tok/s against 17.48 from the internal
  SSD, because cache-miss expert reads run at the drive's speed.
- Music 3 Turbo runs its DiT about 10x faster on Metal. Its dense FP16
  adapted matrices promote BF16 activations to F32 stages, which took a
  per-element kernel and ran each block op by op. A Turbo checkpoint at
  checkpoint precision now uses the tiled MMA kernels for those stages and one
  device submission per block, with F32 forms of the residual add, rotary and
  gated SiLU. Output changes by float32 rounding only (correlation
  0.99999999997 with the previous WAV). `--precision float32` and other
  checkpoints keep their previous kernels. On an M4 Max, with the pinned Turbo
  profile, seed 0 and 8 steps, DiT time for a 2 s take went from 97 s to
  9.5 s and an 8 s request from 414 s to 88 s. These were single interleaved
  `turbospark-music --timings` runs under swap with the app loaded, not
  protocol rows (see the Music 3 README, "Turbo F32 stages").

### Fixed
- macOS app: stdio MCP servers named `npx`, `uvx`, `node` or `bun` now start
  when the app is launched from Finder or the Dock. A GUI launch only gets
  `/usr/bin:/bin:/usr/sbin:/sbin`, so a node from nvm, volta or asdf was
  never found. The first stdio spawn now reads `PATH` once from the user's
  login shell (4 s timeout, run in the home folder, nothing else taken from
  the shell) and searches it first. The child environment is still an
  allowlist. Relative PATH entries are dropped, so a cloned repository
  cannot supply its own `node`, and the probe shell must be listed in
  `/etc/shells`. The fallback list now follows nvm's `alias/default` instead of
  a `current` symlink that nvm does not create by default, and adds volta,
  bun, deno, `~/.local/bin` (uv, pipx), mise and asdf.
- Session info no longer reports the ANE+Steel prefill split as active on a
  model that never uses it. The app's global Prefill Mode "On" sends `split`
  to every model, and a MoE or non-Qwen session read "Active (ANE+Steel)"
  while prefill ran on Steel. `anePrefill.active` now needs a dense Qwen
  model and a build with the `ane-prefill` feature, and the reason names the
  actual cause (not in this build, dense Qwen only, Auto needs M4 or newer,
  the `break` diagnostic). An explicit `split` on an older chip still runs
  and reports active. The family capability `anePrefillSupported` also
  reports false on a build without the feature.
- App tool permissions: a PreToolUse hook that rewrites a call's arguments
  now has the rewritten call re-rated, so a rewrite to a destructive command
  is no longer judged as the safe one it replaced. Full Access honors a
  category set to Deny and MCP deny rules. A session "Always Allow" on a
  shell call grants that command, not every allowlisted command, and the
  button is hidden on high-risk cards where it never applied. Session grants
  are dropped when the mode or category settings change. A projectless
  chat's mode now reaches batch children, subagents, `tool_call` and
  codemode calls, and is saved across launches. A batch can no longer run a
  tool the active tool profile removed.
- App project settings: the Read Only preset shows Web as Deny, matching the
  engine; picking an Execution Mode applies its preset; notes say which rows
  a mode ignores; saving the sheet keeps REPL file roots and site grants
  made while it was open.
- App browser automation: agent tabs block page requests (fetch, XHR,
  images, WebSockets) to loopback, LAN, link-local and metadata hosts unless
  the page itself is on a private host, and use their own website data
  store, so a site grant no longer exposes the user's signed-in sessions.
  Origins with a trailing dot match their grant.
- App build: every compiler warning in the app and its tests (Swift 6
  actor-isolation and async-unavailable calls, redundant `await`s, an unused
  value, a deprecated trailing closure) and the unhandled test resource.
- qwen4_exp MLX installs decode correctly again. Since 00247a7f (2026-09-26)
  every RMSNorm was applied as a direct weight, but MLX and Hugging Face store
  these as offsets from one, so MLX installs decoded fluent-looking garbage.
  The convention now follows the install's quant scheme (`gguf` direct,
  otherwise centered). The real-install quality gate now reads perplexity
  8.42 against the frozen 8.72 and needs a re-freeze.
- macOS app: Music 3 now follows the checkpoint's flow profile when the Steps
  control is untouched, so the Turbo install runs 8 steps and an ordinary
  checkpoint 21, instead of 30 for both. The runtime filled the step count
  Swift leaves out with `AudioRequest::default()`'s 30. A step count the user
  sets is still honored. OmniVoice on Voiceover with no reference takes its
  own 32-step default for the same reason.

## [0.6.5] - 2026-10-29

### Added
- `crates/coreml/tools/bake_ane_prefill_programs.py` bakes an install's INT4
  weights into Core ML programs for the ANE prefill split (shift-scale or
  `--lut`), and the split reads them from a format 2 `manifest.json`, mixed
  with the F16 programs if wanted (`--shared-f16`). `tslab kernel --bench
  ane_matmul` gains queue-depth, token-split, baked and `real:` arms. Opt-in
  and measured: the baked form is no faster than the F16 split on a 36 GB
  Mac (`docs/SPEEDUP_PLAYBOOK.md`), so the F16 split stays the default.
- macOS app: tool profiles. Default (every tool, unchanged), Minimal and
  Read-only are built in, and custom profiles are edited in a new Settings
  Tools tab. A profile only removes tools, and a removed tool is refused at
  execution as well as left out of the prompt. A Tools status chip in Chat
  and Projects shows whether tools are on and how many are enabled, and
  opens the master switch, the profile picker and per-tool toggles (a
  session override over the profile). The TodoWrite and Subagents prompt
  sections appear only when those tools are offered.
- `tslab` documentation: a TurboSpark Lab section in the README,
  `crates/lab/README.md`, and guide pages for `tslab` and the lab crate.
  `TURBOSPARK_LAB_DIR` is in the environment variable reference.
- Lab tooling for MoE and energy questions: `tslab expert-census` (one
  router capture run reduced to expert reuse within batches, the union per
  batch against slot counts, and the routed sub-batch replay), an IOReport
  energy meter (modeled whole-machine joules,
  `energy_model: ioreport_whole_machine`, comparable within one experiment
  only), the `ane_matmul` kernel bench (Steel against the Neural Engine per
  shape, with the row split, placement and modeled joules), and a
  `moe_bound` class (`io_bound`, `loop_bound`, `compute_bound`) in the MoE
  profile's phase summary.

### Changed
- Flint decode takes the GQA-shared decode attention kernel, which serves
  a group's 8 Q heads from one K/V read. In `tslab kernel` at Flint's shape
  a full layer drops from 1.49 to 0.40 ms at 512 positions and 91.3 to 3.6
  ms at 32K. Not bit-exact: mean KL against mlx-vlm on
  `flint-mixed-3-4bit` is 0.0072 nats (barrier 0.0070, mlx-vlm's own floor
  0.0066), and peak footprint is unchanged. The paired decode tok/s A/B is
  still open (`docs/FLINT.md`). `TURBOSPARK_ATTN_DECODE_KERNEL=barrier`
  restores the old kernel.
- The GQA-shared decode attention kernel is the default for the dense
  Llama (not Mixtral), Qwen2, Qwen3, Qwen3-VL and Spark 2.5 families
  (`TURBOSPARK_ATTN_DECODE_KERNEL=barrier` restores the old kernel). Made
  from the lab's clean paired wins on 2026-10-29: +5.7% decode on Mistral
  7B, +3.9% on Qwen2.5 7B, +19.8% on Qwen3-VL 4B and +3.9% on
  Spark-X2.5-4B, each 3/3 clean pairs with engagement verified, and the
  barrier opt-out reading -5.4% on Qwen3-8B. Both arms decoded identical
  64-token greedy output on every run; no KL gate has run yet. Qwen3-MoE
  keeps barrier: its +3.4% gqa arm decoded different tokens with no moe_kl
  gate. The encoder still falls back to barrier for shapes the kernel does
  not serve (head_dim 64, group over 8), and families without a measured
  verdict keep barrier. Qwen3-MoE's recommended expert cache moved to 64
  slots (+27.9% decode over 16; 16 stays the tight-memory choice).
- Flint's layer-batched chunked prefill is the default;
  `TURBOSPARK_FLINT_CHUNKED_PREFILL=0` restores the sequential token walk.
  Made the default on the lab's clean paired win: +38.2% prefill tok/s (95%
  CI [+33.6%, +41.8%], bit-exact, 3 clean pairs, ledger
  `flint-sweep-20261028`). A test per arm pins it byte-identical to the
  sequential path at four chunk splits and two slot counts.
- The 48-row GDN `in_proj_a`/`in_proj_b` projections of dense Qwen leave the
  scalar GEMM's 16-row slices in chunked prefill. Up to 96 rows of batch they
  run the 8-row matrix-unit tile, wider batches a new unaligned Steel edge
  tile (`dequant_int4_steel_32_32_32_edge`); only the chunked-prefill scratch
  that already accepted Steel's rounding reaches them, so decode and
  speculative verify are unchanged. About -6.6% of the micro-batches' summed
  GPU time on the 2,940-token long-synthesis prompt with greedy output
  identical across both arms; `TURBOSPARK_PREFILL_SMALL_N=0` restores the
  scalar slices. See `docs/BATCHED_PREFILL.md`.
- The lab's family profiles moved their recommendations on the 2026-10-28
  and 2026-10-29 sweeps: DeepSeek-V2 Lite's expert cache reads 64 slots at
  +28.1% decode over 16 (32 the mid point, 16 the tight-memory choice; the
  64-slot peak nearly equals the 15.5 GiB model), gpt-oss-20b's profile now
  recommends the batched routed prefill (+23.5% prefill with a 14.9 MiB
  lower peak; the runtime default stays opt-in until its moe_kl gates land,
  as on Qwen 3.6), and Gemma 4's recommends it at the profile's 16 slots
  (+3.3% prefill; the batched routed half refuses at 32 or more slots).
  Flint's 16 slots are confirmed: 96 slots loses 14.2% decode, and 32 and 96
  fail the 64 MiB memory gate.

### Fixed
- macOS app: a tool call that named an offered tool by another spelling
  (`read`, `Read` or `read_file` for `FileRead`) or used an argument alias
  (`path` or `filePath` for `file_path`) was refused before the alias-aware
  executor saw it. Names now resolve to the offered definition and argument
  keys to its declared properties, never to a tool the turn did not offer.
  `TodoWrite`'s `activeForm` is optional. See `docs/TOOL_NAME_ALIGNMENT.md`.
- `turbospark image`, `music`, `clone`, `speak` and `ocr` failed in 0.6.0
  installs with "cannot run turbospark-image: No such file or directory".
  The app bundle, the Homebrew casks and the CLI-only zip shipped only
  `turbospark-check`, `-model` and `-server` (the zip not even the
  `turbospark` front end). All nine CLI binaries now ship in the bundle and
  the zip and are linked from both casks, and `verify-app-bundle.sh` fails
  if any peer the front end runs is missing.
- macOS app: 0.6.0 quit on the first Z-Image or Qwen-Image generation with
  no crash report. The release build carried no MLX Metal kernels
  (`mlx-swift_Cmlx.bundle`), so MLX exited on its first GPU op. The bundle
  now ships the kernels, `verify-app-bundle.sh` and `make-dmg.sh` fail
  without them, and the image sessions throw a readable error if they are
  missing.
- Installing Parakeet Unified EN (live transcription) failed after the
  download verified, with "speech install is missing model.safetensors". The
  install ran the batch speech probe, which reads the Unified Core ML layout
  as a Whisper install. Stream-only Unified rows now skip that probe, and
  their audio receipt is unchanged.
- MiniMax Music 3 generation from the app always failed with the Drama 3
  sampler message, because the request guard refused `max_frames`. Music 3
  owns `max_frames` (1 through 9000), so the guard now ignores it there and
  still refuses temperature, top_p and top_k.
- `turbospark-model pull-audio` recorded Music 3 Turbo under a variant the
  app's profile match does not accept and wrote no audio receipt on This
  Mac, so the app listed a CLI install as needing attention. CLI music
  installs now record the quantization alone and publish the receipt, and
  earlier CLI installs are offered for adoption.
- macOS app: generated meeting notes render as markdown instead of raw
  `###` and `- [ ]` text, and the Transcript / Notes & Summary switch no
  longer wraps "Detail View" a letter or two per line.

## [0.6.0] - 2026-10-28

### Added
- The `lfm3` family (LiquidAI LFM3-1.7B): a dense hybrid of gated
  short-convolution, full-attention and sliding-window layers, with MLX and
  GGUF intake, its own decode flow, and a port-local short-conv kernel pair.
  Catalog rows `lfm3-1.7b` (MLX 4-bit) and `lfm3-1.7b-q8` (GGUF Q8_0), both
  verified with frozen memory and quality gates. The Q8_0 file's greedy
  output matches llama.cpp on the same bytes. See `docs/LFM3_PHASE0.md`.
- `lfm3` chunked prefill on INT4 installs (`families/lfm3/prefill.rs`): each
  micro-batch runs as M-row GEMMs (Steel from 32 rows), the short-conv
  prefill kernel, and multi-row GQA attention on the full layers. About 8.7x
  prefill tok/s at 2,918 tokens on an M4 Max, mean KL 1.9e-5 nats against
  sequential prefill. `TURBOSPARK_LFM3_CHUNKED_PREFILL=0` runs the per-token
  loop. The GGUF Q8_0 install stays sequential (no batched kernel for its
  block type).
- `make design-check` (`scripts/check-design.py`), also CI's `design` job and
  an opt-in `.githooks/pre-commit`: scans the macOS app's sources against
  `DesignRules.json` (shared with `DesignTokenRatchetTests`), checks the status
  hexes against the design system, and runs `derive_tokens.py --check`. CI does
  not run the app's `swift test` suite, so nothing else enforced these rules.
  The ratchet now also counts system `NSColor`s on themed surfaces and color
  literals, and fails on a baseline above the real count (two were 190 and 55
  over). `make design-check-full` adds the contrast tests.
- `ResolvedAppTheme.success`, `.warning`, `.danger` (and 14% tints) per mode and
  under Increase Contrast, as `.appSuccess`, `.appWarning`, `.appDanger`,
  `.appSuccessTint` and friends, plus `.appAccentText` for the accent as text.
  `AppStatusColorTests` pins 4.5:1 (7:1 under Increase Contrast, 4.5:1 on the
  14% wash) on every shipped preset.
- `tslab hybrid-replay`: prices prompt lookup over the MTP chain on a chain
  capture, per policy and case, against the head alone (ledger kind
  `hybrid_replay`). `tslab chain-capture` now keeps the prompt and stream
  token ids on the capture (`prompt_ids`, `stream`; older captures still read).
  `crates/lab/workloads/code.messages.json` is the code case the adaptive
  depth checks used.
- `turbospark` is redesigned around ollama-style verbs: a home screen with
  what is installed and what fits, `run` that downloads a missing model
  first and reads a piped prompt, `pull` for every model kind, `ls`,
  `search`, `show`, `rm`, `doctor`, `ps`, `launch AGENT`, `completions`, and
  passthrough `image`, `music`, `speak`, `clone`, `ocr` and `model`. Grouped,
  styled help, "did you mean" on a typo, color only on a terminal
  (`NO_COLOR` honored), and `--json` on `ls`, `search`, `show`, `doctor`,
  `status` and `ps`. Models take ollama-style tags (`qwen3.6:35b`) from
  `crates/catalog/src/tags.json`; aliases still work.
- Kernel modes (`docs/KERNEL_MODES.md`): the contract for a switch that
  selects an alternative kernel path beside the default, and the lab tooling
  around it. `tslab project` prices a mode from kernel curves, per-forward
  counts and a measured base before a model run, with the share of the base
  the benched kernels explain. `tslab calibrate` joins that prediction to the
  A/B verdict that followed and `tslab calibrate --all` shows the bias per
  bench. `tslab knobs` lists which knobs are modes (`LANES`), checked against
  the tree by `tests/knob_registry.rs`. The `gdn_delta` kernel bench times the
  gated-DeltaNet delta kernels at an install's geometry, `qkv_concurrent`
  times the attention q/k/v triple in a serial against a concurrent pass,
  `tslab project` takes `--counts` and `--scale` for shapes whose recorded count
  is another tensor's, `tslab kernel --hash`
  prints an exactness hint per arm from output and first-row hashes, and the
  `mode-candidate` workflow runs the chain as one plan. The `gdn_dk128` knob
  row is added to the table.
- DFlash2 prefill through the chunked driver: the layer encoders capture the
  drafter's aux states and each micro-batch is context-written into its KV in
  16-row slices, so a DFlash2 run no longer prefills token by token
  (130-158 against 16-23 tok/s on a 426-token prompt, M4 Max).
  `TURBOSPARK_DFLASH_CHUNKED_PREFILL=0` keeps the walk.
- Tree verify for DFlash2: a best-first tree of `block` nodes per greedy
  round, verified in the chain's rows with tree kernels (gather,
  parent-state GDN conv and delta, per-row RoPE positions, ancestor-mapped
  GQA attention), lossless. It accepts 1.05-1.10x more per round on the real
  install. Default on (see Changed).
- `dflash_generation_gate` (`crates/bench`): the real-install check that the
  wired DFlash2 loop, chain and tree, reproduces sequential decode.
- A two-pass split-K variant of the 8-row INT4 tile in
  `int4_mma8_reg_bench.rs`, bit-exact against the shipped tile at its KS.
  Measured slower on four of five verify shapes, so it is a bench-only
  negative result (`docs/INT4_SMALL_M_MMA.md`, open question 10).
- `tslab` agent skill (`crates/lab/skill`, with command, output, workflow,
  results and extending references). It runs from a checkout or from the zip
  `scripts/package-tslab-skill.sh` builds (release binaries, workloads), so a
  Mac without the source can measure installs. Its read-only `doctor.sh`
  finds the binary to use, and `scripts/install-tslab-skill.sh` installs
  either form. Workflows find their jobs beside the binary when unpacked.
- `tslab` output contract: every ledger line and the one object `--json`
  prints carry schema `tslab/1` (`tslab schema` prints the JSON Schema), so
  an agent drives the lab without scraping text. `tslab export` writes
  ledgers as plottable series (JSONL, JSON, CSV) and `tslab report --html`
  draws them as one offline page. Kernel benches share one result shape, so
  a new bench is visible in both with no reader code.
- `tslab capabilities` (per-install coverage for all sixteen families and
  the audio pipelines), `tslab inventory` (weight shapes from the resident
  index), and `tslab workflow` with built-in plans (`new-family`,
  `kernel-candidate`, `spec-depth`, `audio-survey`, `report`) that branch on
  coverage and resume.
- New `tslab kernel` benches: the 8-row MMA tile as an int4 arm, `int8_matmul`,
  `rows_attn` with layout arms, `moe_routed`, `verify_ladder`, `music3_grid`
  and `whisper_linear`; attention now covers sliding-window layers and
  sinks. `--hash` records output-bit hashes and `tslab hash-diff` compares
  two builds.
- The evaluator additions from `docs/MLX_SERVE_KERNELS.md`: engagement lines
  (`TURBOSPARK_ENGAGEMENT`, checked per run), the dispatch probe
  (`TURBOSPARK_DISPATCH_PROBE`), block stand-ins (`TURBOSPARK_STANDIN`),
  `tslab trace` over Metal System Trace, and speculative round costs in the
  ledger for `tslab depth-replay`. The runtime switches are off by default
  and change nothing when unset.
- Audio arms in `tslab profile` and `tslab ab` (`--audio-job`, MiniMax
  Music 3 and Whisper) with stage times, real-time factor and output-digest
  gates (`bit_exact`, and `text_exact` for transcripts).
- Opt-in batched routed experts for Qwen MoE chunked prefill
  (`TURBOSPARK_ROUTED_BATCH=1`, Qwen 3.6 and Ornith 35B). It runs on top of the
  batched arm and reproduces its output bytes. Each sub-batch binds only its
  own experts, so it works at any slot count, including `auto`. Measured 1.65x
  prefill on Qwen 3.6 at `auto` slots on an M4 Max (33.3 s to 20.2 s for a
  2,940-token prompt) with no change in peak footprint. At 16 slots it is
  about break-even (2.5%). See `docs/BATCHED_PREFILL.md`.
- The Flint model family (RecursiveSI/flint-int4, MLX affine INT4 group 64):
  49 layers with 256 routed experts (top-6) streamed through the expert slot
  cache, an ungated shared expert, an INT8 sigmoid router, 14 NoPE
  full-attention layers and 35 sliding-window ones (window 513, learned
  sinks). Intake and repack build installs from the checkpoint, including
  repos that ship no `model.safetensors.index.json`; the tokenizer gains
  `ChatDialect::Flint`; and the catalog gains the `flint` row (status
  `runs`) with the published byte total. Verified on the real checkpoint:
  coherent greedy and sampled generation across languages and multi-turn
  chat, correct retrieval at 1,667 tokens, and byte-identical output at 8,
  16 and 96 expert-cache slots. Not yet done: no frozen quality gate or
  memory oracle, and prefill stays sequential unless the opt-in driver below
  is enabled. See `docs/FLINT.md`.
- Opt-in layer-batched chunked prefill for Flint behind
  `TURBOSPARK_FLINT_CHUNKED_PREFILL=1` (default off). One command buffer per
  layer carries all M tokens' attention, the dense lead's FFN and the INT8
  router GEMV; the routed half then runs per token, pipelined across two
  banks so the expert pread for token t+1 overlaps the GPU running token t.
  Byte-identical to the sequential path, pinned by a new test at four chunk
  splits and two slot counts. A clean speedup is not established: the
  measuring lab run was inconclusive on a dirty host (indicative 55-56
  against 42-44 tok/s, not quotable).
- Small-M INT4 matrix-unit GEMM behind `TURBOSPARK_INT4_MMA8` (`crates/gpu`,
  opt-in, default off). An 8-row INT4 GEMM on simdgroup_matrix that reads
  the resident MLX-affine layout in place, so a row's bits never depend on
  the rows beside it. `1` runs it on INT4 projections of 4096+ output rows
  in decode and verify (speculation stays bit-exact against decode; decode
  numerics change), `verify` restricts it to batched calls. End to end on
  qwen38-27b-mtp it is about 15% faster on a code prompt (MTP block 4) and
  9-12% slower on prose. Runbook and gates in `docs/INT4_SMALL_M_MMA.md`.
- Opt-in GDN turn snapshot for multi-turn prefix reuse behind
  `TURBOSPARK_GDN_TURN_SNAPSHOT=1` (dense Qwen models). Captures the recurrent
  state after each turn so multi-turn conversations can reuse long document
  prefixes without re-prefilling or state drift. Tested with bit-exact gating
  on multi-turn dialogue with long prefixes.
- `ServerOptions.prefixReuse` on the C ABI and in Swift, so an in-process
  host can turn KV prefix reuse off for an attached session. A server's KV
  cache is reachable by every client and is not partitioned by API key, and
  `turbospark-server` already defaults it off; this gives the in-process
  host the same posture. Applied at attach on both paths and in
  `ts_server_start` before the attach; absent (`null`) leaves the session
  as opened, so existing hosts are unchanged.
- Per-batch router capture and route replay tooling for MoE prefill:
  `TURBOSPARK_ROUTER_BATCHES=1` (bounded by `TURBOSPARK_ROUTER_BATCH_LIMIT`,
  default 1,000,000) records bounded per-batch router selections, token ranges,
  ordered routes, and streaming cache counters to `TURBOSPARK_ROUTER_HIST`.
  Accompanied by `scripts/moe_route_replay.py` to analyze expert use counts,
  greedy shrinking, and slot capacity limits.
- `tslab` (`crates/lab`, not published), the evaluator for kernel and method
  experiments:
  - Architecture: an append-only run ledger, a one-measuring-session-per-machine
    lock, paired A/B statistics with a 2% effect floor and WIN/LOSS/NOISE/
    INCONCLUSIVE verdicts, quality gates held in code (bit-exact digests,
    dense KL 1e-3, MoE sentinel), a typed registry of the runtime's
    `TURBOSPARK_*` switches, and profile, ab, gate, run-experiment, confirm
    and integrity commands, plus kernel timing and Core ML placement probes
    and speculative arms that parse the runtime's `[spec-stats]` output. The
    autoresearch loop's instructions are in `crates/lab/program.md`, and
    `docs/BENCHMARKING.md` documents the tslab section.
  - Output contract: every ledger line and the one object `--json` prints
    carry schema `tslab/1` (`tslab schema` prints the JSON Schema), so an
    agent drives the lab without scraping text. `tslab export` writes ledgers
    as plottable series (JSONL, JSON, CSV) and `tslab report --html` draws them
    as one offline page. Kernel benches share one result shape, visible in both
    with no reader code.
  - Capabilities, inventory, and workflows: `tslab capabilities` (per-install
    coverage for all sixteen families and the audio pipelines), `tslab
    inventory` (weight shapes from the resident index), and `tslab workflow`
    with built-in plans (`new-family`, `kernel-candidate`, `spec-depth`,
    `audio-survey`, `report`) that branch on coverage and resume.
  - Chat workloads and follow-up TTFT: `chat:` workloads run multi-turn
    conversations through the runtime with prefix reuse enabled, measuring
    prompt tokens, reused tokens, and follow-up TTFT (`followup_ttft_s`) for
    multi-turn and turn-snapshot evaluations.
  - Kernel benches: 8-row MMA tile as an int4 arm, `int8_matmul`, `rows_attn`
    with layout arms, `moe_routed`, `verify_ladder`, `music3_grid` and
    `whisper_linear`; attention covers sliding-window layers and sinks.
    `--hash` records output-bit hashes and `tslab hash-diff` compares two builds.
  - Evaluator additions from `docs/MLX_SERVE_KERNELS.md`: engagement lines
    (`TURBOSPARK_ENGAGEMENT`, checked per run), dispatch probe
    (`TURBOSPARK_DISPATCH_PROBE`), block stand-ins (`TURBOSPARK_STANDIN`),
    `tslab trace` over Metal System Trace, and speculative round costs in the
    ledger for `tslab depth-replay`. Off by default and change nothing when
    unset.
  - Audio arms in `tslab profile` and `tslab ab` (`--audio-job`, MiniMax
    Music 3 and Whisper) with stage times, real-time factor, and output-digest
    gates (`bit_exact`, and `text_exact` for transcripts).
- Lab sweeps for the ANE split and the MoE routed batch. `tslab sweep --gate`
  runs the quality gate on each WIN at the sweep's declared exactness and
  `--enforce-memory` holds each WIN to the memory allowance. A WIN that fails
  either keeps its verdict, is recorded as `rejected`, and is never the
  sweep's `best`. The ANE split prints `[engaged] ane_prefill` (or
  `ane_prefill_break`) only for a micro-batch it completed, so an arm whose
  programs were missing reads as dirty instead of as the ANE arm. The
  routed batch and the MTP chunked driver print theirs too. New knob rows
  for `TURBOSPARK_ANE_PREFILL_DIR`, `TURBOSPARK_ANE_PREFILL_FAULT`,
  `TURBOSPARK_EXPERT_NOCACHE` and the router batch capture, an `ane`
  coverage tag, the `ane_split` sweep in the qwen35 profile and
  `routed_batch_slots` in qwen36. `run_sweep` is tested end to end against a
  fake worker (`crates/lab/tests/sweep_orchestration.rs`).
- `TURBOSPARK_ANE_PREFILL_DFLASH=1` lets the ANE+Steel prefill split run
  with a DFlash2 drafter open (off by default, so the app's `.auto` setting
  still keeps the split off while a drafter is open). The split's micro-batch
  captures the drafter's aux taps, the capture widens from 64 to 2048 rows on
  first use, and the speculative loop primes in 2048-token spans
  (`SpeculativeProducer::drafter_prefill_chunk`) so the split's 512-row
  minimum is reachable. The `ane_split_dflash` sweep measures it.
- `TURBOSPARK_ROUTED_BATCH_OVERLAP=1` (opt-in, beside
  `TURBOSPARK_ROUTED_BATCH=1`) reads ahead in the Qwen MoE batched routed
  prefill: each sub-batch's experts are planned around the slots the
  in-flight sub-batch reads and streamed while the GPU runs it, bound into a
  second argument buffer. Byte-identical to the routed batch without it.
  It pays only where the expert cache holds two 32-expert unions (64 slots
  and up). `routed_read_aheads` in the phase counters proves it ran, and the
  qwen36 profile gains `routed_overlap`.

### Changed
- `lfm3` decode takes the GQA-shared decode attention partial by default,
  about +18.6% decode tok/s at a 2,918-token context. Both quality rows
  re-froze (greedy digests unchanged, perplexity 14.7455 -> 14.7434 and
  15.8615 -> 15.8614). `TURBOSPARK_ATTN_DECODE_KERNEL=barrier` restores the
  old kernel.
- `lfm3` decode runs the FFN's gate, up and silu as one fused INT4 GEMV,
  bit-exact against the three-dispatch chain. No measurable decode change on
  an M4 Max. `TURBOSPARK_LFM3_FUSED_FFN=0` keeps the chain.
- The catalog alias `flint` now installs `mlx-community/flint-mixed-3-4bit`
  (routed experts at MLX 3-bit, everything else keeping the trained INT4
  codes): 17.8 GB against 22.6 GB. The GPU gains an INT3 routed expert pair
  and intake accepts 3-bit routed tensors. This trades quality for size: mean
  KL 0.213 nats and 82.8 percent top-1 against the INT4 build through this
  port, with no quality or memory gate frozen. The trained build stays
  available as `flint-int4`. See `docs/FLINT.md`.
- macOS app: status uses the theme's success, warning and danger colors
  instead of system green, orange and red (light-mode system red was 3.6:1 on
  white); `AppAttention.color` and destructive buttons follow. The composer
  focus edge is the solid accent (it was 55%, 2.1:1 in light; it falls back to
  the foreground color when the accent cannot reach 3:1). Selected rail and
  sidebar glyphs and links use `.appAccentText` (Spark Blue light `#1A64CC`, the
  accent was 4.3:1 on the composer). Categorical hues (model family, chat
  label, ANSI, syntax) stay fixed.
- `docs/design-system/tools/derive_tokens.py` mixes surfaces the way
  `NSColor.blended` does (gamma 1.8, not a straight sRGB mix), so the contrast
  table matches what the app draws; tokens and README regenerated.
- Dense Qwen chunked prefill runs the 48-row GDN `in_proj_a`/`in_proj_b`
  projections (too narrow for a whole Steel tile) on the 8-row matrix-unit
  tile up to a batch of 96 and on a new Steel edge tile above it, instead of
  the scalar GEMM's 16-row slices. About 6.6% less summed prefill GPU time on
  the 2,940-token long-synthesis prompt (18.1 s to 16.9 s median, interleaved
  arms in one binary, noisy host); greedy output md5-identical and the Steel
  KL probe unchanged (mean 1.7e-5 nats). Prefill only, on the Steel scratch:
  decode and speculative verify are untouched. `TURBOSPARK_PREFILL_SMALL_N=0`
  restores the slices. Registered as the `prefill_small_n` lane
  (`tslab kernel --bench int4_matmul` has a `small_n` arm). See
  `docs/BATCHED_PREFILL.md`.
- Adaptive speculative depth (`--speculative adaptive[:N]`) holds its cap to
  7 while the INT4 MMA8 tile is on (`TURBOSPARK_INT4_MMA8`), because a
  width-9 verify pays a second 8-row tile pass for one row: measured +24.2%
  decode on a quote-back prompt and noise on code against cap 8, with
  identical output. Fixed blocks and the flag-off default cap of 4 are
  unchanged. `tslab hybrid-replay` defaults to `--cap 7`.
- DFlash2's `auto` depth follows the 8-row INT4 tile: block 3 with the tile
  off (was 2; +3.7% decode tok/s) and block 7 with `TURBOSPARK_INT4_MMA8`
  on (about +26% over block 2 there), re-measured on the current engine.
  `dflash_serving_block()` resolves it once per process.
- CI: documentation no longer runs the Rust matrix or the two package legs.
  `ci.yml` filters out `docs/` (except `docs/openapi/` and
  `docs/verification/`, which tests read), every `*.md`, the GitBook content
  directories and the agent-instruction trees; the new `docs.yml` lints the
  GitBook content on its own. `verify` restores Rust dependencies through
  `Swatinem/rust-cache`, saved from `main` only, in place of a 4 GB
  whole-`target/` cache keyed on `Cargo.lock` alone. `package-macos` caches
  the `openkindd` install root (`OPENKINDD_INSTALL_ROOT` in
  `make-app-bundle.sh`; `cargo install` was 15 minutes of each 45-minute
  leg) and SwiftPM's `.build`, and the CLI/server release build now shares
  the staticlib's `MACOSX_DEPLOYMENT_TARGET` so cargo stops rebuilding 22
  crates a second time. `workflow_dispatch` runs the package job from a
  branch. `turbospark-audio` builds at opt-level 1 in the dev profile
  (`[profile.dev.package.turbospark-audio]`): its unit suite was 438 s of the
  test step and runs 2.8x faster optimized. The two refactor-parity tests
  that were bit-for-bit now carry the tolerance opt-level 1 puts them at:
  whisper log-mel one ULP, mimi attention four ULPs of its output scale
  (measured about one); the rest of the suite is unchanged.
- DFlash2 tree verify is the default for greedy fixed-depth rounds.
  `TURBOSPARK_DFLASH_TREE=0` keeps the chain. On a quiet M4 Max at block 7
  in the default configuration it wins +9.2% decode tok/s on medium-review
  and +4.3% on short-explanation, with under 1 MB more peak footprint, and
  `dflash_generation_gate` matches sequential decode with the tree on and
  off (`docs/KAPITSA_KERNELS.md`, lever 4).
- The DFlash2 tree compaction is committed without a wait and no longer
  gathers the unused eager-tape and residual rows, taking its share of a
  round from about 0.5-0.7 ms to 0.05 ms.
- Gated-DeltaNet key head dimension `Dk = 128` baked into the Metal delta
  kernels as a compile-time constant (`FC_GDN_DK = 98`), default on. Unrolls
  the per-lane state loops in `gdn_delta_step_decode`, `gdn_delta_step_prefill`
  (eager and lazy), and `gdn_state_fold`. Bit-identical to the dynamic-Dk
  build across all state operations. Measured +4.1% on DFlash2 depth 7 under
  MMA8 and +5.3% on prefill. Opt-out via `TURBOSPARK_GDN_DK128=0`.
- The DFlash2 drafter pass is cheaper: the drafter's attention scratch uses
  the GQA-shared kernel instead of the barrier one (draft phase 21.2 to
  11.4 ms at a 2,940-token prompt; throughput 33.8 to 37.6 tok/s on the long
  prompt), per-row ops are batched into one dispatch each, and the selector's
  non-finite refusal and top-16 fold into one scan of each logits row.
  Acceptance is unchanged: same rounds, accepted per round and per-position
  curve.
- Speculative decoding diagnostics: `TURBOSPARK_SPEC_STATS=1` now logs
  wall-clock time in ms per round broken down by phase (draft, verify, accept,
  rollback, commit, rewind, bonus).

### Fixed
- Chat templates using transformers' `{% generation %}` block tag now
  render (minijinja rejected the tag, so such a checkpoint could not be
  installed).
- The ChatML tokenizer now uses a BOS the checkpoint's tokenizer config
  declares, instead of always standing in `<|endoftext|>`. Qwen checkpoints,
  which declare none, are unchanged.
- `tslab kernel --bench int4_matmul` commits an untimed primer (about 50 ms
  of GPU work on its own small matrix) right before every timed pass. A pass
  started on a cold device runs several times slower for its whole length,
  and M = 1 was measured first with host work between passes, so a tiny
  shape's one-row GEMV read about three times its share of an 8-GEMV pass and
  every `c(M)` against it was wrong. `subject.primer` on the record carries
  the primer's size and its median GPU time.
- `turbospark run MODEL "prompt"` applies the model's chat template (one
  user turn over `--messages-file`). It passed the text as `--prompt`, which
  encodes it verbatim, so chat models continued the user's sentence. `--raw`
  keeps the verbatim path.
- `turbospark run` no longer prints `turbospark-check`'s resolved-request
  block before the answer. `turbospark-check` skips it under
  `TURBOSPARK_HIDE_RESOLVED_REQUEST=1`, which the front door sets; direct
  use is unchanged.
- The lab's qwen35 `mtp_prefill_driver` and `dflash_prefill_driver` sweeps
  opened no drafter, so both arms were plain prefill and the knob under test
  changed nothing. Both arms now open the drafter.
- Core ML model compilation and cache publication now serialize inside a
  process-wide critical section. Prevents simultaneous cold loads of the same
  package from racing on Core ML's shared temporary build directory. Warm loads
  remain lock-free and predictions continue serialized per model.
- The GDN prefill conv kernel summed its taps in a different order than
  decode, so about once in 10,000 outputs a speculative verify row was not
  bit-identical to the decode step it stands in for, which made greedy
  speculation leave the sequential stream. The prefill kernel now uses
  decode's order. On qwen38-27b-mtp all 768 teacher-forced verify rows are
  bit-identical to their decode steps, and greedy speculation matches
  sequential decode for 256 tokens at blocks 2 and 4.
- Flint installs carry a fixed 2^6 up/down rebalance that keeps the SwiGLU
  product inside FP16: `silu(gate) * up` reached about 97,000 against an FP16
  max of 65,504 and NaN'd the whole stream on a plain English prompt. An
  install made before the fix migrates in place with
  `cargo run --release -p turbospark-repack --example flint_rebalance -- <dir>`.
- `swift/TurboSparkApp` audio:
  - A shutdown during a Qwen3-TTS load could hang forever: the load's
    opening never left `AudioModelOpening`'s barrier, so stop-and-drain
    blocked the main thread. Non-open work now runs and ends the barrier
    through `perform`, and a watchdog fails a hung drain in tests.
  - A managed Qwen3-TTS install whose verification token failed to create
    loaded with no byte verification and no error; it is now refused.
    A chosen folder still loads without a token.
  - OmniVoice cloning now sends the reference transcript, which the port
    otherwise never conditions on (measured on the reference-transcript A/B:
    0.00% WER with the exact transcript, 0.67% without, 75.67% with a stale
    one). The Voice Cloning page shows the transcript as optional.
  - The top bar audio-model eject redraws when a model loads or unloads
    instead of staying dimmed and inert until a section switch.
- The `tslab serve` dashboard is branded "TurboSpark Lab" in the top bar and
  page titles instead of the redundant "tslab lab", and every page carries a
  favicon inlined as a data URI (the response CSP gains `img-src data:` for
  it alone).

### Security
- `tslab serve` (crates/lab dashboard): the verdict board's family cell is
  escaped like every other ledger-sourced cell, a run record's `run_id` is
  validated before the record page reads its stderr tail, and a run ledger
  line's `record` pointer is read only when it resolves inside the lab dir,
  so a crafted or hand-edited ledger can no longer inject HTML or make the
  dashboard read files outside the lab dir. A loopback bind now answers
  only loopback Host headers (closing the DNS-rebinding hole) and every
  response carries `nosniff` plus a `default-src 'none'` CSP.

## [0.5.0] - 2026-10-20

### Added
- Metal kernel adaptations and speculative rollback redesign:
  - Bit-exact fused INT4 FFN dispatches behind `TURBOSPARK_QWEN_FUSED_FFN=1`
    (fusing gate+up+silu_mul into a single GEMV, and down+epilogue GEMV) for Qwen
    dense and MoE shared expert decode.
  - Lazy rank-1 GDN verify tape and state fold under `TURBOSPARK_GDN_LAZY_TAPE=1`,
    bypassing verify snapshot blits on clean recurrent state.
  - Speculative rollback redesign: `checkpoint_round` skips snapshots when the
    trunk is clean, eager advances capture deferred snapshots, and checkpoints
    remain reusable across rollbacks prior to round commit.
  - Safe error cleanup hooks (`discard_pending`) on `SpeculativeProducer` and
    `RealForwardRunner` to rewind uncommitted state on error between verify and
    commit.
  - Asynchronous GPU GDN fold commits to avoid blocking CPU drafting on round
    completion.
  - Bench prototypes for concurrent compute encoder, int4 nibble masking, and
    expert-sorted grouped GEMM MoE prefill. See `docs/KAPITSA_KERNELS.md`.
- Opt-in ANE+Steel prefill split for the dense qwen family (cargo feature
  `ane-prefill`, off by default). Each dense projection class is split by
  output rows between a Core ML program on the Neural Engine and Steel. On
  Qwen3.8-27B (M4 Max, 2,940-token prompt, 2048-row micro-batches) prefill ran
  1.35x faster at 0.65x modeled energy with greedy output unchanged. Enable it
  with `TURBOSPARK_ANE_PREFILL=1`, `TURBOSPARK_ANE_PREFILL_DIR` and a prefill
  chunk of 2048, after writing the programs with
  `crates/coreml/tools/gen_ane_prefill_programs.py`. A failed prediction or a
  non-finite ANE row redoes the micro-batch on Steel. See
  `docs/SPEEDUP_PLAYBOOK.md`.
- Swift bindings and macOS app integration for the ANE+Steel prefill split:
  `TurboSparkCapabilities.chipSupportsAnePrefill` detects Apple Silicon M4+ and
  A18+ chips; `OpenOptions.anePrefill` and `SessionInfo.anePrefill` expose the
  mode and active split status over the wire; and Engine Settings adds an
  ANE+Steel prefill picker with Auto (on by default on M4+ hardware for dense
  Qwen, graceful fallback to Steel on older chips or missing programs), On, and
  Off settings across 21 languages.
- Experimental `--speculative adaptive[:MAX]` (MAX 3-15, default 4) for the MTP
  step drafter, also `speculation: "adaptive"` on the C ABI and
  `OpenOptions.Speculation.adaptive(cap:)` in Swift. The round size moves
  between 2 and the cap with the acceptance each round saw. Lossless, and
  after a retune within noise of the fixed block 2 default (no measured gain,
  one short recall case 9 to 19 percent slower), so it is opt-in and `auto` is
  unchanged. See `docs/MTP_SPECULATIVE.md`.
- Audio catalog: pinned rows for FluidAudio's Silero VAD
  (`silero-vad-coreml`), Kokoro 82M on the Neural Engine
  (`kokoro-82m-ane-coreml`) and PocketTTS (`pocket-tts-coreml`), so they
  install from `turbospark-model pull-audio` and verify like any audio row.
  The app does not offer them yet: their adapters are not wired. PocketTTS
  leaves out the `cosette` and `jean` voices, whose license is non-commercial.
  The unused `fluidaudio_diarizer` family is gone: speaker labels use the
  `speaker-diarization-coreml` row, which the Rust runner already executes.
- `turbospark-model list-audio` and `pull-audio` cover every pinned audio model,
  not only MiniMax Music 3: speech, TTS, diarization and the app-only
  FluidAudio Core ML rows (`parakeet-ja-coreml`, `paraformer-zh-coreml`). A
  model with terms prints them and needs `--accept <id>`. `path` and `rm` now
  resolve audio aliases (delete is the catalog's ownership-checked one), and
  the unified `turbospark` binary forwards `list-audio`, `list-speech` and
  `pull-audio`. Installs land where the app reads them.
- `swift/TurboSparkApp`: meeting notes and speaker intelligence. Meeting takes
  get a Notes & Summary tab (segmented detail switcher, timestamp jump chips,
  model recommendation badges), a persistent custom vocabulary applied with
  word-boundary-safe normalization, and cross-meeting speaker recognition from
  a 64-band log-mel voiceprint with one-click name suggestions in the naming
  sheet. The local speaker is isolated by microphone energy. Summaries write
  only `item.summary`: transcript segments are never changed. Capture uses the
  macOS 14.2+ CoreAudio process tap when available and falls back to
  ScreenCaptureKit. See `swift/docs/SWIFT_AUDIO_MEETING_NOTES.md`.
- FluidAudio Core ML pipelines in the app (Kokoro ANE, PocketTTS, Parakeet TDT
  Japanese, Paraformer Mandarin, Silero VAD), run with
  `ModelHub.offlineMode = true` so assets come only from the TurboSpark
  catalog. MiniMax Music 3 also gains the experimental 8-step Turbo LoRA
  checkpoint, which selects the 8-step Euler profile when callers omit steps.
  One blind 15-second listen at one seed, not a quality gate. See
  `docs/audio/minimax_music3.md`.

### Changed
- Qwen batched prefill, speculative verify and MTP head priming now encode their
  small per-row operations (q/gate split, q/k norm, RoPE, output gate, FFN
  activation, residual adds and norms) as one dispatch over all rows instead of
  one per row. Each row computes the same bits. In one paired measurement on
  Qwen3.8-27B (2,564-token prompt, six interleaved pairs) prefill took 18.85 s
  against 20.38 s. Verify and priming were checked on synthetic installs only.
  `TURBOSPARK_QWEN_BATCHED_ROW_OPS=0` restores the per-row form.
- Refactored Swift app architecture: decomposed large views and isolated
  specialized components (`MarkdownFrontmatterParser`, `DOMSnapshotScript`,
  modular generation rows).
- Audio pickers rescan installed models when they open and show a refreshing
  indicator, and recommendations appear in model discovery.

### Fixed
- `swift/TurboSparkApp`: audio model detection could lock out after a failed
  refresh or install, because `isRefreshingModels` and `isInstalling` were not
  always reset. Both now reset in `defer`, catalog scans no longer depend on
  profile ID validation (which dropped models), and a profile created before
  the launch unlock adopts the active vault session.

## [0.4.0] - 2026-10-18

### Added
- Tools in Chat. Chat turns now offer the rootless tools (web search and fetch,
  browser automation, questions, checklists, planning, memory, automation)
  behind a Tools toggle, on by default: a chip below the composer, an item in
  the plus menu, and "Enable tools in Chat by default" in General Settings. File
  edit, search, shell and MCP or custom tools stay Projects-only, so Chat cannot
  touch the filesystem or run commands.
- Speech-to-Text is one pane with three modes picked from a pill switcher:
  Voice Notes (microphone), Meeting (microphone and the app playing the call)
  and Any Audio (another app's audio or an imported file). Each mode lists its
  own takes and files them in its own collection. Each mode keeps one model per
  job (Live Text, Final Transcript, Speakers), shown in a header popover with
  its state, and Installed gains an Audio view. A mode with no choice of its
  own keeps the earlier behavior.
- Name the Speakers. After a Meeting take's final pass labels its speakers, a
  sheet lists each voice with its talk time and longest line, plays a sample,
  and lets you name it, merge it into another voice, or separate a merged
  voice. The transcript's Name Speakers button opens the same sheet later. One
  name per voice reaches every line, revision and export (Text, SRT, WebVTT and
  JSON with the name and the raw id), and clearing it restores the default
  label. Takes saved before this decode as they were. A take longer than the
  model's 30 minutes is labeled in parts that share 5 minutes, and a later
  part's voice takes an earlier label only when at least 8 s and 70% of the
  shared time agree, otherwise it starts a new speaker.
- Native Frozen E meeting transcription: Nemotron-3 diarization coupled to
  Multitalker Parakeet in `crates/audio` (`stt/multitalker_asr`,
  `vad/nemotron_diarization`), on CPU and, opt-in, on Metal. On the reference
  clip the SegLST equals NeMo Speech 218d0b4's, and the CPU path has bit-exact
  tiled GEMM and rayon speedups of about 4x. Live use: `LiveFrontend` and
  `LiveSession` turn PCM into the same log-mel frames as the whole-file call
  (bit for bit), and `MultitalkerStreamSession` in `crates/runtime` runs it on
  a worker thread, CPU only. This is the library layer: the FFI and the app do
  not use it yet. The diarizer Metal path is unqualified, because
  `nemotron_diar_metal` was intermittent on a loaded host and the cause is not
  found.
- `swift/TurboSparkApp`: Fish Audio Drama 3 (`fish-drama3-4bit`) on the
  Voice Cloning page and in Advanced. The app sends Drama 3's own request
  (the reference transcript, speed 1.0, no steps, instruction or guidance
  weights) and asks for the reference's transcript beside consent. The model
  summary shows "Built with Fish Audio", as its license requires.
- `swift/TurboSparkApp`: the Voiceover page speaks with Drama 3 and
  OmniVoice without a reference, in a voice the model picks. The run sends
  no PCM, consent or transcript. Drama 3 gets speed 1.0, and OmniVoice keeps
  its speed slider without guidance weights. Voice Cloning and Advanced still
  clone. A Voiceover take with seed 0 draws its own seed, so Generate again
  is a new take: the runtime took 0 literally, and Drama 3 repeated a take
  that went silent after the first sentence on every run.
- ArkTTS multilingual zero-shot TTS preview family port (`crates/audio/src/tts/arktts/`).
  DualAR transformer architecture plus bundled 44.1 kHz decode-only speech codec:
  pure-attention slow stack on 0.6b and hybrid Mamba-2 + attention Falcon H1
  backbone (`crates/audio/src/lm/falcon_h1.rs`) on 0.1b, fast AR residual codec
  loop, reference-exact legacy top-k/top-p and RAS repetition rescue sampling,
  and offline fixture parity against mlx-audio 0.5.8 (`e1b19b90`).
- OmniVoice multilingual zero-shot TTS with voice cloning, end to end with Native Metal acceleration.
  `crates/audio/src/tts/omnivoice/` completes its fixture-verified port with
  the intake layers the released checkpoints need: the rowwise int8 scheme
  (`w = q * scale` over signed int8 groups with f16 scales) parsed from
  `mlx_manifest.json`, the released k2-fsa layout (`llm.` prefix, fused audio
  embedding/head tables split per codebook), the Higgs tokenizer's
  Transformers-format loader (PyTorch conv layouts, `codebook.embed`, snake
  `[1, C, 1]`), the Wav2Vec2 semantic tower behind the encode path's
  `output_hidden_states` mean, the torchaudio-compatible sinc resampler, and
  the rule-based duration estimator with Unicode category tables generated
  from the pinned CPython. Metal acceleration in Rust (`crates/audio/src/lm/execution.rs`
  and `crates/runtime/src/omnivoice.rs`) accelerates the bidirectional Qwen3
  backbone projections, bidirectional multi-head attention, MLP blocks, and
  8 prediction heads via Metal GPU device execution (`Music3Device`) with
  transparent CPU fallback. Catalog rows `omnivoice-8bit` (default) and
  `omnivoice-bf16` (`mlx-community/OmniVoice-8bit` at `b222e4d8`,
  `OmniVoice-bfloat16` at `6119f707`) install through the app with the Boson
  Higgs tokenizer's community-license terms and are promoted to `backend: "metal"`,
  `can_run: true`. Runtime engine (family `omnivoice`, Metal by default with
  portable CPU fallback, consent-gated cloning, per-step progress and cancellation),
  HTTP `/v1/audio/speech` with optional `reference_audio`, HTTP model management
  (`GET /v1/audio/models`, `POST /v1/audio/models`, `GET /v1/models`), and the
  macOS app's Voice Cloning page (`clonesNatively`) are fully wired and verified.
  Gates: cross-engine encode parity exact against the Python reference on
  bfloat16 (70 frames x 8 codebooks); 8-bit profile deterministic and verified;
  catalog, runtime, FFI, server, and Swift suites green.
- `crates/audio`: VoxCPM (MiniCPM backbone, LongRoPE factor tables, CFG
  zero-star flow DiT, causal-conv AudioVAE) and VoxCPM2 (fusion-concat
  conditioning, two-token mu DiT, reference/continuation prompts, and
  SR-conditioned 48 kHz AudioVAE) TTS family ports with catalog assets.
- Fish Audio Drama 3 text-to-speech, ported end to end from mlx-audio
  (`crates/audio/src/tts/fish_drama3/`, family `fish_drama3`). The Qwen3.5-MoE
  text backbone runs as a headless `qwenGdnMoe` trunk with its routed experts
  streamed from disk, so a job peaks near 5.6 GB against mlx-audio's 26 GB,
  with a Metal tower and a Metal Fish S1 codec on its own worker thread.
  `POST /v1/audio/speech` serves it at 44.1 kHz with consent-gated voice
  cloning and new `temperature`, `top_p`, `top_k` and `max_frames` sampler
  fields (refused for every other family). The new `turbospark-speak` CLI
  speaks through the same audio session, and `turbospark-model pull-drama3`
  streams the pinned `mlx-community/fish-audio-drama-3-4bit` checkpoint by
  range read so the 20 GB source is never stored whole, behind the Fish Audio
  Community License acknowledgment. The audio catalog gains a derived
  conversion install (`fish-drama3-4bit`) that builds the headless layout in
  a staging directory and hashes every output into the receipt. The
  text-scaled frame cap is measured from 125 clips, the codec tower tail
  overlaps the next backbone step with identical codes
  (`TURBOSPARK_DRAMA3_SERIAL=1` runs it serially), and frozen memory-oracle
  (6,411 MiB ceiling) and leak gates hold the open on M4 Max. Parakeet
  transcribes the gate clips word for word.
- More TTS family ports in `crates/audio`: Chatterbox and Chatterbox Turbo
  (T3 backbone with voice encoder, conformer front end, flow and HiFT
  decoders), Irodori TTS (Japanese rectified-flow DiT over DACVAE latents at
  48 kHz), and Voxtral TTS 4B (LM backbone predicting a semantic code and
  flow-matched acoustic codes per frame). All are ported at the pinned
  mlx-audio revision; real-model parity for the Chatterbox families is still
  in progress, and none of the four is in the catalog yet.
- Routed-expert cache slot tiers 192 and 256 added to `ALLOWED_CACHE_SLOTS`
  in `turbospark-core` (`runtime_config.rs`) and `turbospark-model-io`
  (`expert_cache_policy.rs`). The `auto` slot tiering policy resolves to 192
  when free memory is at least 64 GiB and 256 when free memory is at least
  128 GiB (one quarter of free memory covering slot memory). Validated on the
  512-expert `qwen4exp` install streamed from external SSD storage. The
  streaming measurements behind the tiering (page-cache double-counting vs
  slot cache hits, `F_NOCACHE` device rates, GPU command-buffer wait bounds)
  are recorded in `docs/EXPERT_ROUTING.md`.
- Chunked prefill for the qwen MoE flow (`qwenGdnMoe`: Qwen 3.6 35B-A3B,
  Ornith 35B, MiniCPM-V 4.7), `crates/runtime/src/families/qwen/moe_prefill.rs`.
  The attention and router half of up to 16 tokens runs before one wait per
  layer, then the routed experts token by token. Output is byte-identical to
  sequential prefill, checked on synthetic fixtures for both routed layouts
  and on the real MiniCPM install. A 2,940-token prompt on MiniCPM prefills
  1.21-1.31x faster (107-120 s against 141-145 s on M4 Max). On by default in
  `turbospark-check` and `turbospark-server`. `TURBOSPARK_QWEN_MOE_CHUNKED=0`
  turns it off.
- MLX `mode: "mxfp4"` safetensors intake, first carrier
  `mlx-community/MiniCPM-V-4.7-35B-A3B-mxfp4` (catalog alias
  `minicpm-v47-35b-mxfp4`, text-only, `verified`). Routed experts are
  re-blocked losslessly into GGUF MXFP4 and run on the MXFP4 MoE pair, whose
  phase-1 activation is now chosen by family (plain SiLU here, `swiglu_oai`
  for `gpt-oss`). Other mxfp4 matrices are dequantized exactly to BF16. Adds
  a BF16 embedding lookup kernel, per-tensor group sizes for an mxfp4
  checkpoint's affine gates, a raw-BF16 manifest slot, and
  `has_foreign_vision_tower` for VLM wrappers whose tower is not this port's.
  Frozen gates: perplexity 7.5693, 1,491 MiB peak at 4,096 context and 16
  slots, 24-26 tok/s on M4 Max.
- `crates/embeddings` (`turbospark-embeddings`): portable CPU embedding
  models ported from the mlxrs `embeddings` module and checked against
  `transformers` 4.57.1 and `sentence-transformers` 5.1.2. EmbeddingGemma
  (`google/embeddinggemma-300m` plus its mlx-community F16 and affine
  4/8-bit conversions), SigLIP2 NaFlex image and text, and CLAP
  HTSAT-unfused audio and text. Snowflake arctic-embed text encoders:
  xs, s, m, m-v1.5, l, and l-v2.0 (BERT and XLM-RoBERTa) with the
  mlx-community l-v2.0 bf16 and 8/6/4-bit conversions, m-v2.0 (GTE), and
  m-long (Nomic BERT). Every checkpoint is pinned to a commit in
  `crates/embeddings/MODELS.md`. Also shared sentence-transformers
  pooling, Matryoshka truncation, cosine and ColVision MaxSim scoring.
- `crates/coreml` (`turbospark-coreml`): Apple Core ML runner via
  `objc2-core-ml` (compile cache, stateful and multifunction models, macOS 15
  APIs gated at runtime), with pipelines in `crates/runtime` for three
  FluidInference exports (macOS 15+). See `docs/COREML.md`.
  - Parakeet Redux speech-to-text (`parakeet-redux-coreml`): native audio
    sessions, `--stt-model`, FFI STT sessions, and the
    `parakeet-redux-coreml` audio catalog profile. Token-identical to the CPU
    Redux decoder on the gate clips.
  - Parakeet Ultra (Unified) streaming speech-to-text: the int8 encoder on
    the Neural Engine with the log-mel and RNNT steps on the CPU, the
    `ts_audio_stream_open`/`append`/`finish`/`cancel`/`close` C ABI with
    Swift `AudioStream` bindings, live text while recording in the app's
    Record page, and Audio library organization and search.
  - Speaker diarization on a pyannote community-1 Core ML export through the
    native audio surface: who-spoke-when turns. Transcripts carry
    per-segment speakers, and the app renders localized speaker labels and
    stitches segment boundaries across transcription windows.
  - EmbeddingGemma 2 text, image and audio embeddings
    (`embeddinggemma-2-coreml`) with task prompts and Matryoshka sizes:
    `/v1/embeddings`, `ts_embedding_encode_json`, the new
    `ts_embedding_encode_request_json`, and Swift
    `TurboSparkEmbedding.encode(request:)`.
  - Unlimited OCR (the Core ML parts of `unlimited-ocr-mlx-coreml`):
    `turbospark ocr`, the `ts_ocr_*` C API, and Swift `TurboSparkOcr`.
  - Pinned EmbeddingGemma 2 install: `embedding_models.json` lists every
    file by size and SHA-256, `ts_embedding_catalog_json` and
    `ts_embedding_install` download and verify it into
    `models/embeddings/<alias>`, and the alias resolves anywhere an
    embedding model path is accepted, but only to an install of the
    current pin. `ts_embedding_install` takes the revision the host showed
    and refuses any other; a download replaces an older pin's install. The
    profile carries `status: verified` with the gates behind it.
  - Pinned Unlimited OCR install (`unlimited-ocr-coreml`, the nine Core ML
    files of `4568571e`, 4.09 GB): `ocr_models.json`, `ts_ocr_catalog_json`,
    `ts_ocr_install`, Swift `OcrCatalog`, and `ts_ocr_open` by alias. No app
    UI yet. Network gates: `pinned_coreml_ocr_install_network` (installs and
    reads a page) and `pinned_dir_catalog_network` (checks every embedding
    and OCR pin against the Hub).
  - Benchmark probes and drivers for the Core ML pipelines and for
    EmbeddingGemma 300m on MLX vs Core ML vs the CPU port
    (`crates/runtime/scripts/benchmark_coreml.py`,
    `benchmark_embeddinggemma3.py`); readings in `docs/COREML.md`.
  - `turbospark_coreml::compute_plan` and the `coreml_plan` example: the
    device Core ML plans for each op (`MLComputePlan`, macOS 14.4+), to
    check whether an export really reaches the Neural Engine.
- Offline speech recognition in the app through FluidAudio
  (`swift/TurboSparkApp`, `crates/catalog`). Two app-only catalog rows,
  `parakeet-ja-coreml` (Japanese) and `paraformer-zh-coreml` (Mandarin, with
  the FunASR Model License acknowledgment), run on a new `swift_coreml`
  backend: the app loads them through the FluidAudio package (pinned exact
  0.15.5 and held offline with a blocked model registry, checked by an
  isolation scan), validates each model against its recorded export
  signature, and plans per-family audio windows (30 s overlapping for
  Parakeet ja, 15 s bounded for Paraformer). The rows answer the Transcribe
  page and refine finished recordings, share one resident model slot with
  the Rust session and Qwen3-TTS, and are labeled with engine and measured
  Core ML placement in the pickers. They are app-only: `http_api` is false
  and the server refuses those aliases in load and attach. SenseVoice was
  evaluated and left out because its encoders are not deterministic.
- `swift/TurboSparkApp`: an Embeddings tab in the API workspace. It picks
  the server's embedding model (saved, and attached again after every start),
  attaches and detaches it live without blocking the UI on a first Core ML
  load, lists served embedding models apart from chat models
  (`ServerInfo.embeddingModels`), and sends a test `POST /v1/embeddings`. The
  same picker replaces the Memory embedding field: pinned profiles show
  Verified only when their gates ran on that pin, other paths are checked
  with the new `ts_embedding_probe_json` and shown as Not verified, or
  refused with the reason when the family does not run here.
- `swift/TurboSparkApp`: in-memory Qwen3-TTS session residency in
  `AudioWorkspaceController` (`residentQwenSession(for:)`), caching the loaded
  MLX model graph across repeated speech jobs to eliminate re-initialization
  overhead while honoring explicit Load and Unload actions.
- `swift/TurboSparkApp`: bundled open-source fonts for code and UI rendering
  with license notices and Settings catalog entries: Iosevka, Geist, Geist Mono,
  Cascadia Code, Hack, and Source Code Pro.
- `swift/TurboSparkApp`: conversation recall on syntext's context engine
  (`SyntextContext`). Each chat's user messages and prose answers are
  journaled to a per-profile store (`context-recall/`, mode 0700, excluded
  from backups). Once turns leave the prompt through compaction or the window
  fit, the ones relevant to the newest message come back as cited
  `<evidence>` blocks on that message, within at most 1,024 tokens. On by
  default (Settings > General > Context Compaction). Off for Ghost chats and
  passphrase-protected profiles, because the store is plaintext. Deleting or
  clearing a chat forgets its turns. See `swift/docs/SYNTEXT_CONTEXT.md`,
  which also sets it against memory.

- Model libraries: install models on one or more external drives, and keep
  using them from the command line and the app. A library is a `TurboSpark`
  folder on a directly connected drive with a `library.json` marker, so a
  renamed drive, or the same drive on another Mac, is found again by the marker
  and its models are listed. This Mac is always the first library. An
  unplugged drive's models stay listed as not connected and cannot be loaded
  until it is back. A network share, a FAT32 drive, a read-only drive, a folder
  on the home disk, and a folder that overlaps another library are each refused
  with a sentence naming the rule. Embedding and OCR models stay on This Mac.
  The hardware and manual checks on a real drive are not run yet; they are
  listed in `docs/MODEL_LIBRARIES_HARDWARE_GATE.md`.
  - `crates/cli`: `turbospark-model library list|add|remove|default`;
    `--library` on `pull`, `pull-vision`, `pull-image` and `pull-audio`;
    `move <alias> --to <library> [--kind KIND]`, which copies, verifies the
    copy, and only then deletes the original; and an `installed:` table in
    `list` with each install's library and whether it is available, not
    connected, or missing. See `docs/CLI.md`.
  - `crates/ffi`: `ts_libraries_json`, `ts_library_add`, `ts_library_remove`,
    `ts_library_set_default`, `ts_library_discover_json`, `ts_model_move`,
    `ts_model_move_cancel`, `ts_model_forget`, `ts_model_delete_install` and
    `ts_image_delete_install`. The installed lists carry each install's
    library and availability.
  - `swift/TurboSparkApp`: a Model libraries section in Models and Storage
    (add, make default, test speed, remove, reveal), an Install to picker with
    a free-space check on the chosen destination, a Move to sheet, a warning
    before loading a model that streams from a slow drive, and an eject that
    unloads the models on the drive first.

### Changed
- MiniMax Music 3 now opens in a faster flow profile by default (`Music3Runner`,
  `turbospark-music`, and so the app, server and FFI): Adams-Bashforth 2 with the
  unconditional guidance branch reused (interval 3, warmup 2) and 21 steps when a
  request names none, so 30 DiT forwards instead of 60. On one 8 s prompt it runs
  in about 55 percent of the exact time with a correlation of 0.974 against the
  exact 30-step audio, and it no longer follows MLX's trajectory. Restore the
  reference with `--flow-profile exact` or `Music3Runner::set_flow_profile`;
  `Model` and the MLX parity fixtures stay exact. Exact kernel work in the same
  change: the four-bit tiled linear hoists per-word decode work and stages
  activations four wide (bit-identical output, 8 s at 30 steps 124.6 s to 85.6 s
  on an M4 Max, DiT stage 95.3 s to 59.3 s).
- MiniMax Music 3 exact profile now matches MLX 0.32.3's matmul, convolution and
  quantized split-K dispatch, so the pinned 4-bit profile is bit-identical to MLX
  end to end (hiddens, logits, sampled codes, flow noise, DiT, vocoder, waveform;
  verified for 3 frames at 2 steps and 25 frames at 4 steps). `music3_gemv_wide`
  and dense split-K for 2+ rows, both CFG rows batched through the depth
  projection and heads, chunk-major K order for implicit-GEMM convs, split-K with
  ascending taps and a stereo batch hint for transposed convs, and MLX's
  column-reduce order for more than 8 split-K partials. The exact profile's output
  changes (8 s at 1 step now `46243600...`, at 30 steps `1cbb8ce0...`). Guards:
  `scripts/verify-music3.sh`, golden hash files with
  `crates/gpu/tests/music3_oracle.rs`, `music3_mlx_linear_cmp`, and a zero-tolerance
  4-bit MLX gate. See `docs/audio/minimax_music3.md`.
- MiniMax Music 3 vocoder runs each block (transposed conv plus three residual
  units) as one Metal command buffer via `Sequence::convolution` and
  `Sequence::snake`. Bit-identical to the per-op path, 8 s vocoder about 6.7 s to
  about 4.0 s on an M4 Max (indicative, busy host). Transposed convs with stride
  above 1 and 8-aligned channels run `music3_convt_phase`, which skips the taps
  an output phase cannot see (exact zero blocks): bit-identical, the vocoder
  about 2.6 s.
- `swift/TurboSparkApp`: syntext moves to 2.7.2 (`exact: "2.7.2"`) and adds
  the `SyntextContext` product. The previous `exact: "2.5.0"` pin linked the
  2.4.0 xcframework, because syntext's `vX.Y.Z` tags through 2.7.0 pin the
  previous release's binary, so `grep_search`'s `literal_search` and context
  lines silently did nothing. From 2.7.1, syntext tags pin their own binary,
  and its blake3 objects no longer target macOS 14.5 against the app's 14.0
  floor. 2.7.2 also releases `write.lock` explicitly, so a process the app
  spawns on another thread can no longer hold the code index's lock and turn
  an incremental update into a full rebuild.
- `crates/audio`, `crates/runtime`: Fish Audio Drama 3 resamples a pause the
  model may never leave (`GenerateOptions::pause_guard`, on by default;
  `PauseGuard::MEASURED`). In some takes the model pauses at a sentence gap, a
  turn change or a `[pause]` and stays silent until the chunk's frame cap.
  The generation loop now reads each drawn main token as voiced or silent
  from a table (`fish_drama3::voiced`, built by
  `scripts/fish_drama3_voiced_table.py`), and holds a pause's frames back
  from its first silent frame. If the pause reaches 128 frames it rolls the
  trunk and tower back to the pause's start and draws again, up to 6 times per
  chunk, then runs on as before. A pause that ends by itself goes out
  unchanged. Frames in a pause reach the codec only when it ends, so a
  streamed response delays each pause by its length (56 frames, 2.6 s, at
  most on the takes measured). `FrameEvent` gains `Held` and `ChunkEnd`
  gains `retries`. `FishDrama3Runner::set_pause_guard(None)` restores the old
  loop. The pause-trap gate goes from 4 of 24 takes stopped early to 0, and
  the `[pause]` line's three trapped seeds recover. `docs/FISH_DRAMA3_PHASE0.md`
  has the measurements.
- `crates/audio`, `crates/runtime`: Fish Audio Drama 3 samples with Fish
  Audio's serving recipe by default (temperature 1.0, top-p 0.9, top-k 30,
  the same RAS; `SamplingParams::FISH_SERVING`), the default of its
  SGLang-Omni runtime. mlx-audio's 0.7, 0.7 and 30 stay available as
  `SamplingParams::REFERENCE`. Under it a sentence gap or a turn change
  trapped 12 of 24 test takes in silence until the chunk's cap, against 4 of
  24. Requests that set `temperature`, `top_p` or `top_k` are unchanged.
  `FrameEvent::ChunkEnd` gains `limit`, and `FishDrama3Runner::synthesize`
  returns a `Drama3Take` (samples emitted, each chunk's frames, limit and
  stop, the longest silent run) instead of the sample count.
- `swift/TurboSparkApp`: the project code index moved to
  `~/Library/Caches/TurboSpark/syntext/<digest>.syntext`. The old base64 name
  failed for project paths over about 185 bytes. Existing indexes rebuild
  once, and the old folder is removed. A first search no longer waits for a
  build (it uses the unindexed scan meanwhile), builds run one at a time
  across projects, and the selected project's index opens at launch.
- Embedding models are checked by family before they load, in the standalone
  C ABI, the server attach and `turbospark-server --embedding-model`:
  `EncoderRunner` accepts only `model_type` `bert` or `xlm-roberta` with CLS
  pooling (a `1_Pooling/config.json` asking for mean or other pooling is
  refused), so a GTE, Nomic BERT, EmbeddingGemma 300m or mean-pooled BERT
  directory no longer runs and returns wrong vectors. A missing `model_type`
  is refused rather than taken as BERT. The server pane's Advanced settings
  no longer has an embedding field; the API Embeddings tab replaces it.
- OpenKind (the TypeSafe daemon and Swift package) moves from 0.1.0 to
  0.3.0 (`v0.3.0`, `2dba87572c028aeaf34b27220a3bbd3d8d8dbc76`) in
  `make-app-bundle.sh`, `ci.yml`, `release.yml` and `docs/RELEASE.md`.
  `make-app-bundle.sh` now points mlx-sys's bindgen at the Xcode SDK, which
  the daemon build needs under Xcode 27.
- `swift/TurboSparkApp`: the Server pane's API key follows the same rule as
  the TypeSafe key. It is no longer saved to the Keychain, or read back at
  launch and on every settings save, unless **Remember this key in the
  Keychain** is on. A new install keeps a typed key for the session only. A
  key an earlier version already stored is kept: the first launch finds the
  item without reading the secret and turns the option on, so nobody's server
  quietly starts without authentication. Turning it off deletes the item.
- `swift/TurboSparkApp`: Move Store is retired, replaced by model libraries. A
  store an earlier version moved to a drive is registered as a library at the
  next launch, with all its models listed and no model file moved. Embedding
  and OCR models found there are copied to This Mac and the originals left in
  place. The drive is converted when it is connected if it was not at launch.
  The package still exports `TurboSparkCatalog.relocateStore(to:)`, which is
  deprecated, and `ts_store_relocate`, which now refuses once any library is
  listed; both are slated for removal.
- `swift/TurboSparkApp`: the icon rail is always on screen, and beside it
  the selected section's panel: the chat list in Chat, every Audio page in
  Audio. The labeled section rows that sat above the chat list are gone,
  which returns their height to chat history. Other sections show the rail
  alone. The profile menu moved to the foot of the rail and the temporary
  chat button beside the Chat/Projects tabs. View > Toggle Sidebar (was
  Toggle Chat Sidebar) hides the panel, never the rail, and is disabled
  where there is no panel. The window minimum with a panel shown is 953pt
  (was 901).
- The qwen MoE chunked prefill (`qwenGdnMoe`) batches its resident weight
  reads by default on INT4-affine installs (Qwen 3.6, Ornith 35B): the GDN
  and attention projections and the shared expert run as M-row GEMMs on
  Steel at a 64-row micro-batch, and the routed experts keep the per-token
  loop. A 2,940-token prompt on Qwen 3.6 prefills 1.42-1.56x faster than the
  per-token chunked arm (53.7-58.5 s against 83.4-83.9 s on M4 Max, two pairs
  on a shared host). The output is no longer byte-identical to sequential
  prefill: top-8 routing near-ties flip under the batched arm's reduction
  order (mean final-position KL 3.9e-3 nats against the per-token arm). The
  text stays coherent. `TURBOSPARK_BATCHED_GEMV=0` restores the per-token arm,
  which still matches sequential prefill exactly. MiniCPM-V 4.7 (BF16
  resident matrices) keeps the per-token arm. Ornith 35B, checked on a real
  install, passes the same probe at 6.7e-3 to 8.2e-3 nats with its frozen
  quality and memory gates reproduced.
- `crates/streaming`: the routed slot cache can decay its LFU counts.
  `TURBOSPARK_EXPERT_CACHE_DECAY=N` (a positive integer) halves every count
  each N plans, so a workload change is not shadowed by stale favorites.
  Output is unchanged; only which experts stay resident moves. Unset keeps
  the cumulative LFU.
- `swift/TurboSparkApp`: Voice Cloning filters candidate voice cloning models to
  those with native Metal or MLX acceleration (`clonesNatively`). Portable CPU-only
  models such as OmniVoice are not presented as voice clone engines until a
  Metal or MLX offload is implemented.
- `swift/TurboSparkApp`: `AudioModelPickerView` now offers explicit Load and
  Unload actions and a Loaded badge matching the model action bars across other
  workspaces, with loading spinners during model verification. Resident audio
  models are wired into `AppModel`'s `canUnloadAnyModel` and top-bar unload menu.
- `swift/TurboSparkApp`: a Small text size joins the appearance settings, and
  the factory defaults are now the 14pt UI size with Hack as the code font.
- `swift/TurboSparkApp`: recording access is asked for only after the user
  allows it. Starting a recording checks microphone and screen recording
  status and opens an access sheet that explains how audio is used and shows
  each permission's state; the macOS prompt appears only after Allow, and
  declining leaves import, transcription and editing usable.

### Fixed
- `crates/gpu`, `crates/audio`: the Music 3 LM head window plans its split-K
  from the full head width. Below M3 a dense bf16 projection of 2 to 15 rows
  takes the tiled kernel, whose split-K reads the output width, so a window
  logit could differ from the full head's, and from MLX's, in the last bf16
  bit, which can flip a sampled code. M3 and later were not affected.
- `crates/runtime`, `crates/model-io`: a no-copy mapped expert residency is
  refused past Metal's wired budget instead of being opened. Under memory
  pressure the driver unwires layers and an in-order decode then re-wires a
  whole layer on every pass: Fish Audio Drama 3 and MiniCPM-V 4.7 decoded 70
  to 180 times slower mapped than streamed. Asked for by name past the
  budget it is refused with the reason; `auto` resolves down to streamed.
- `crates/runtime`, `swift/TurboSparkApp`: a Fish Audio Drama 3 take that
  went silent after its first sentence, turn or `[pause]` was returned as if
  it were complete, with the rest of the text never spoken. The runner now
  reports a take whose chunk hit its frame cap without EOS, or that held a
  silent run of 160 frames (7.4 s), as `stopped_early` in the audio job
  result (C header, `AudioResult.stoppedEarly` in Swift). The app retakes such
  a take with a fresh seed at most twice when the seed was left to it, then
  saves the last take and says it stopped early. A Drama 3 clone on Voice
  Cloning with seed 0 now draws its own seed, as Voiceover does, so a failing
  take no longer repeats on every Generate.
- `crates/server`, `crates/cli`: a Fish Audio Drama 3 request without a seed
  ran at seed 0, so every request and every `turbospark-speak` run of one
  text gave the same take, and a take that went silent did so every time.
  `/v1/audio/speech` now draws a fresh seed for a Drama 3 request that names
  none and returns the seed in `x-turbospark-seed` (as image generation
  does). `turbospark-speak` draws one per run and prints it, and warns when
  the take stopped early. A seed the caller names, 0 included, is kept.
- `crates/audio`: Fish Audio Drama 3 draws its residual codes from the first
  1024 entries of each tower head. The heads score 4096 codes, the Fish S1
  DAC's acoustic books hold 1024, and a draw past them failed the whole
  request in the codec (`code 3403 outside the codebook of 1024`). The limit
  comes from the codec geometry, not a literal.
- `swift/TurboSparkApp`: an OmniVoice clone on the Voice Cloning page or in
  Advanced now sends the reference transcript (`referenceText`, trimmed)
  when there is one. The app never sent it, although the runtime prepends it
  to the script and upstream OmniVoice transcribes the reference itself when
  none is given. The transcript shows as an optional card, so what is sent
  is visible and editable. No instruction is sent: OmniVoice's instruction is
  voice design, and the saved one belongs to Qwen3-TTS.
- `crates/catalog`: `InstalledModel::effective_modality` now derives the `Audio`
  modality from install path, `audio-receipt.json`, or speech metadata if a model
  was recorded with default `text` modality in `installed.json`. `installed_report`
  also discovers verified `.gturbo` audio models in `models/audio/` that were
  missing from the manifest. This fixes an issue where already-installed audio
  models offered a spurious download button that failed with "audio install already exists".
- `crates/catalog`, `swift/TurboSparkApp`: installs on external store drives
  are safer. An install recorded while its drive was unmounted no longer
  deletes that drive's rows from `installed.json` (`Store::record` replaces
  only the row it is writing); an install onto a missing store volume is
  blocked and names the drive instead of reporting the boot disk's free
  space; and the pinned download cache is deleted after a verified install
  instead of keeping a full copy (about 4 GB after a day of installs). A
  failed install keeps its cache so a retry can resume. The Qwen3.8-Flash-Next
  catalog row also follows Swift1.5's repository rename.
- `crates/ffi`: an app-started server inherits the active store root
  (`TURBOSPARK_HOME`) instead of resolving aliases against `~/.turbospark`,
  cancellation is armed before a heavy-work gate wait rather than after, and
  entry points that need macOS report `TS_ERR_UNSUPPORTED` on other hosts.
- `crates/cli`: a refused or failed generation exits 1 instead of 0, and
  `--image` refuses `--chat`.
- `crates/streaming`: the Linux io_uring read source could not complete a
  single read: five ring, entry and sqe flags were mis-valued (each wrong
  bit was another valid flag) and the completion cursor walked off its
  array. The values are pinned against `linux/io_uring.h` and a parity test
  reads through the ring past the wrap. Auto still resolves to pread.
- `swift/TurboSparkApp`: `AudioModelPickerView` suppresses download and retry
  buttons when an audio model is already installed.
- `swift/TurboSparkApp`: `ToolRiskClassifier.isSensitivePath` now also flags
  `.pem` and `.key` file extensions and `.npmrc` / `.netrc` credential files,
  preventing sensitive file exposure across the agent permission engine, attachment
  picker, `@` mention completion, and project tree view.
- `swift/TurboSparkApp`: polished prompt composer editor layout, model download
  state progress, and model management cards.
- `crates/audio` alignment: nemo `merge_longest_contiguous` and
  `merge_longest_common_subsequence` dropped every token of the second chunk
  past the overlap window; they now keep the rest of the chunk, as upstream
  mlx-audio does. Bark alignment was fixed and its fixtures regenerated for
  end-to-end scenario parity.
- `swift/TurboSparkApp` `grep_search`: once syntext refused a commit as
  overlay-full, the error was swallowed and every file created afterwards
  stayed unsearchable until a manual Reindex. It now rebuilds in the
  background. `multiedit`, `notebook_edit`, and patch deletes now update the
  index, and a search sees a write notified just before it.
- `swift/TurboSparkApp` `grep_search`: a `path_filter` no longer drops the
  `path` scope, an escaping or absolute `path` is an error instead of a
  whole-repository search, and results are capped at 500 matches and 10
  context lines.
- `swift/TurboSparkApp`: selecting a different take (a new generation,
  import or recording) stops the previous take's playback instead of
  resuming the old player over the new take.

### Security
- `swift/TurboSparkApp` `grep_search`, indexed and unindexed, no longer
  returns hidden files, `.git/` contents (`.git/config` can hold credentials
  in remote URLs), `node_modules`, `target`, `.build`, or credential files
  (`.env*`, `*.pem`, `*.key`, `credentials`, `.npmrc`, `.netrc`). Search is
  auto-allowed, so on an opted-in project these were readable without a
  prompt. A sensitive `path` argument is now classified high risk.

## [0.3.2] - 2026-10-13

This release stops the app asking for Keychain access by default. Upgrade with
`brew upgrade --cask whit3rabbit/tap/turbospark`.

### Changed
- `swift/TurboSparkApp`: the TypeSafe API key is no longer written to the
  Keychain by default. It used to be generated and stored on first launch,
  which asked for Keychain access again after every update (an ad-hoc signed
  app has no stable identity for the old item to trust) and left the TypeSafe
  pane unable to start when no default keychain was available. The key is now
  generated fresh per launch and kept in memory, and the Keychain is not
  touched. **Remember this key in the Keychain** in the TypeSafe tab turns
  storage on. Turning it off deletes the item. A Keychain failure now shows the
  system's own reason and code. An item an earlier build created is left alone
  and unused: remove it with
  `security delete-generic-password -s TurboSpark.typesafe`.

## [0.3.1] - 2026-10-13

This release replaces v0.3.0, whose app crashed on launch on every Mac but the
build machine. Upgrade with `brew upgrade --cask whit3rabbit/tap/turbospark`.

### Fixed
- `swift/TurboSparkApp`: the app crashed on launch on every Mac that was not
  the build machine ("could not load resource bundle"), in v0.2.0 and v0.3.0.
  The CI toolchain (Xcode 16.4) generates a SwiftPM resource accessor that
  only looks at the `.app` root and a build-machine path, while the bundle
  must sit in `Contents/Resources` (`codesign` rejects anything else at the
  root, symlinks included). The resources now live in their own
  `TurboSparkAppResources` target whose hand-written `AppResources.bundle`
  looks in `Bundle.main.resourceURL` first. `Bundle.module` in the app
  forwards to it, so no call site changed. The resource bundle is now named
  `TurboSparkApp_TurboSparkAppResources.bundle`.
- The app icon showed a gray box on macOS 26. A light drop-shadow rim from the
  source art survived in the icon, and macOS 26 answers an icon like that by
  shrinking it into a system plate. `scripts/generate_app_icons.py` now cuts
  the artwork to a clean 824px squircle.
- README: the Homebrew install section now says how to get past the first-launch
  block, and no longer recommends `brew install --no-quarantine`, which
  Homebrew has removed.

### Changed
- CI: the release build moves from `macos-15` / Xcode 16.4 to `macos-26` /
  Xcode 26.6, selected by path and asserted. `package-macos` builds with both
  Xcode 26.6 and 16.4.
- CI: new `scripts/verify-app-bundle.sh` launches the built app for ten seconds
  and checks every Mach-O's deployment target against the plist's
  `LSMinimumSystemVersion`. It runs in both `ci.yml` and `release.yml` before
  the DMG is built, so a bundle that cannot start no longer ships.
- The generated Homebrew casks use `depends_on macos: :sonoma` (the former
  `">= :sonoma"` form is deprecated in Homebrew).

### Security
- `Cargo.lock`: `rustls` 0.23.43 to 0.23.45 and `rustls-webpki` 0.103.13 to
  0.103.15. The rustls bump fixes a TLS 1.3 flaw where handshake messages
  were accepted across encryption level boundaries (Dependabot alert 1). The
  only consumer is the `reqwest` client in `crates/catalog`, so the exposure
  is outbound model and catalog downloads.
- `scripts/z_image_reference_requirements.txt`: `urllib3` 2.7.0 to 2.8.0.
  Fixes HTTPS proxy TLS settings being ignored or overridden, unbounded
  buffering of a chunked-encoding size line, and an infinite loop on
  chunked deflate streams (Dependabot alerts 2, 3, and 4). The pin is used
  only by the Z-Image reference script, not by the shipped app.

## [0.3.0] - 2026-10-12

### Security
- `crates/ffi`: request-triggered model loading in the embedded HTTP server
  is now opt-in. By default a request that names a model nobody attached is
  refused without consulting the installed store, exactly as the server
  behaved before the installed-model loader existed; a host that wants the
  load-on-demand behavior sets `allowRequestModelLoad` in
  `ts_server_start` options. This closes a memory-exhaustion path where an
  unauthenticated loopback client (or a tailnet client holding the shared
  inference key) could open every installed model by name, with no
  inference required and no bound on cumulative residency.
- `crates/ffi`: a resident-model policy now bounds what the embedded server
  holds regardless of who attaches. `maxAttachedModels` (default 8) caps
  simultaneously attached models; `maxAttachedModelBytes` optionally caps
  the cumulative committed-weights-plus-KV footprint. Request-opened models
  are marked on-demand and are released by the default idle sweep after 30
  idle minutes, so an opted-in server's residency is self-healing; models
  the host attached are never timed out. Byte ceilings are opt-in because
  streamed or mapped expert residency deliberately keeps most weight bytes
  unresident.
- `crates/server`: `POST /v1/completions` validates cheap request fields
  (`suffix`, `n`, sampling config, prompt shape) before resolving the
  model, so a request the endpoint was always going to refuse can no longer
  cause a heavyweight model open on a loading-enabled server before
  returning 400.
- `crates/ffi`, `crates/server`: documented that the bounded-resolution
  executor and single-flight load coalescing limit concurrent work, not
  cumulative residency; the residency policy is the bound.
- `swift/TurboSparkApp`: a screen lock, sleep, or session deactivation can no
  longer be undone by a profile unlock that was still authenticating when it
  fired. Passphrase derivation and the Keychain prompt deliberately run
  outside the vault store lock, but nothing invalidated an authentication
  that had started before `lockVault` returned: the stale completion
  reopened the encrypted database and the coordinator returned to the
  unlocked state with a fresh AppModel. The vault now carries a lock
  generation that `lockVault` bumps before clearing the session and every
  unlock revalidates before installing its session, wiping the derived key
  buffers when the install is rejected as stale; the coordinator also
  invalidates unlock attempts on lock, so a superseded completion leaves the
  vault cleanly locked instead of unlocking or erroring over the lock.

### Changed
- `crates/runtime`: Qwen3.8-27B (and the other `qwen35` dense installs)
  decode with the GQA-shared attention partial by default. Long-context
  decode measured 1.24x at 5.8K tokens and 1.76x at 18K with greedy output
  unchanged in those runs. The reduction order moved three frozen quality
  rows at near-ties, and they are re-frozen with the old values recorded:
  `qwen38` 4.9432 -> 4.9444, `ternary27b` 6.8350 -> 6.8351, `bonsai2`
  5.8134 -> 5.8141. `TURBOSPARK_ATTN_DECODE_KERNEL=barrier` restores the old
  kernel and the old rows.
- `crates/runtime`, `crates/gpu`: MTP speculative decoding skips the
  full-vocab lm_head on each round's row-only draft step, and the
  gated-DeltaNet rollback snapshot is a GPU blit into pooled buffers instead
  of a 147 MiB host copy (3.7 ms to 0.06 ms per round on the host). Block-2
  MTP on Qwen3.8 measured 29.65 -> 32.16 tok/s with output byte-identical.
- `crates/runtime`: dense qwen chunked prefill takes the batched arm by
  default wherever the install qualifies (INT4, unfolded, text-only, no
  `--kv-bits`), with its INT4 GEMMs on the vendored Steel kernel at a
  64-row micro-batch. A 2,727-token Qwen3.8 prompt prefills in 21.0 s,
  against 46.6 s for the scalar batched arm and 138.6 s per token, with
  greedy output identical across all three. `TURBOSPARK_BATCHED_GEMV=0`
  keeps the per-token arm and `TURBOSPARK_PREFILL_STEEL=0` the scalar
  kernel.
- `crates/runtime`: an MTP install prefills through the chunked driver,
  priming the MTP head after each micro-batch instead of running a full
  forward pass per prompt token. 2,727 tokens: 24.6 s, down from 181.7 s,
  output identical. `TURBOSPARK_MTP_CHUNKED_PREFILL=0` restores the token
  walk. DFlash2 still prefills one token at a time.
- `crates/runtime`: on the batched prefill arm the MTP head is primed one
  micro-batch per command buffer through the trunk's M-row encoders instead
  of one prompt row per command buffer. A 2,727-token prompt prefills
  1.0-3.3 s faster in interleaved pairs, and the head now adds about 0.6 s
  over the headless prefill. Output and accepted tokens per round are
  unchanged. `TURBOSPARK_MTP_BATCHED_PRIME=0` restores per-row priming.
- `crates/gpu`, `crates/runtime`: dense qwen chunked prefill runs each
  micro-batch's attention through a multi-row GQA partial in one dispatch
  instead of the one-row kernel per row: 1.8-4.2x on the kernel at 64 rows,
  and an 18K-token Qwen3.8 prompt prefills in 156 s against 176 s, with
  output identical. Prefill only, held to the prefill KL bound (1.89e-5
  nats mean); decode and speculative verify keep the one-row kernel.
  `TURBOSPARK_PREFILL_ROWS_ATTN=0` restores it.
- `crates/catalog`: Qwen3.8-27B-MTP is promoted to verified status with
  measured Apple M4 Max performance (21.9-28.7 tok/s decode, 1.44x end to
  end), passing `qwen38_quality_gate`, `qwen38_memory_oracle`, and
  `mtp_generation_gate`.
- `crates/ffi`: with nothing attached, the embedded HTTP server now answers
  503 for a named model unless `allowRequestModelLoad` is set (previously
  the loader answered 404 with suggestions). Hosts attaching models
  explicitly see no change.
- `swift/TurboSparkApp`: browser automation authorizes subframe navigations
  like main frames. An iframe, an iframe-targeted form or a script-driven
  frame navigation to a loopback, LAN, metadata or otherwise unapproved
  origin is now denied at the WebKit navigation boundary instead of loading
  unchecked, and a frame's post-redirect response origin is revalidated, so
  an approved outer page can no longer reach private services through a
  subframe. `browser_screenshot` refuses to capture a page that embeds frame
  content from an origin that never received a grant, keeping those pixels
  out of model-visible tool results.
- `swift/TurboSparkApp`: file tools resolve symlinks on the deepest existing
  ancestor before the containment check, so `write_file`, `apply_patch`,
  `multi_edit`, `notebook_edit` and the REPL can no longer create files
  outside the project through a symlinked directory. `search_code` skips
  symlinks and non-regular files, so a link to `~/.ssh` is not read.
- `swift/TurboSparkApp`: `web_fetch` validates every redirect hop and the
  connected peer address, and the host check normalizes IPv4-mapped IPv6,
  trailing-dot and alternate loopback spellings. DNS rebinding is narrowed,
  not closed: the check runs after the connection, so a rebound host can still
  receive a request, but its response is discarded.
- `swift/TurboSparkApp`: project custom tools (`.turbospark/tools`,
  `.agents/tools`) are blocked until the user trusts them per project, cannot
  take a built-in tool's name, and cannot declare a category below terminal
  (command and script tools) or web (http tools). An approval sheet shows the
  full command, environment and headers. Reject is the default.
- `swift/TurboSparkApp`: one `ToolArgumentResolver` now backs the executor,
  approval card, diff formatter and risk classifier, and calls that supply
  conflicting aliases are refused. Write aliases such as `write_to_file`
  categorize as file writes, so batch children reach the sensitive-path gate.
  `call_mcp_tool` permission and risk use the resolved target tool.
- `swift/TurboSparkApp`: scheduled cron and wakeup prompts are delivered to the
  model as plain text and no longer run as `!` shell commands that skipped the
  permission engine.
- `swift/TurboSparkApp`: Agent mode auto-allows read-only asks only. File
  writes, interpreters, custom tools and scheduling go through the classifier
  or an approval card.
- `swift/TurboSparkApp`: every app git call on a project repository runs with
  `core.fsmonitor`, hooks, pagers, external diff and textconv disabled
  (`HardenedGit`), so a planted `.git/config` cannot execute code on a status
  refresh or `@diff`.
- `swift/TurboSparkApp`: approval sheets for repo-declared and imported MCP
  servers show the full command, working directory, environment and header
  names, and flag loader variables (`NODE_OPTIONS`, `DYLD_*`, `LD_*`, `PATH`).
  Return no longer approves a repo-declared server. The multi-edit and
  `http_request` approval cards show their payload with secrets hidden.
- `swift/TurboSparkApp`: browser dialogs show the source origin and switch to
  their tab, a navigate approval no longer transfers to a padded or different
  URL, the encrypted export requires recent authentication on a protected
  profile, the plaintext export no longer includes MCP credentials, and
  sensitive plugin options stay out of the plaintext hook options file.

- `swift/TurboSparkApp`: enabling profile protection now rotates the master
  key instead of wrapping the old plaintext one. The new key is wrapped and
  durable before any data changes, the database and every asset and recovery
  copy are re-encrypted, and the old key is dropped last. An interrupted
  rotation resumes on the next unlock. The manifest is v2 only while a
  rotation is pending, so older builds refuse it. Profiles protected by an
  older build are not rotated retroactively. Disable and re-enable
  protection to rotate them.
- `swift/TurboSparkApp`: key derivation and Keychain prompts no longer run
  under the vault lock, and locking waits for or cancels in-flight asset
  imports instead of wiping the key under them. Exact backup export snapshots
  rows and asset ids together and authenticates every asset, and restore no
  longer writes a plaintext-key file to scratch.
- `crates/repack`, `crates/catalog`, `swift/TurboSparkApp`: the Hugging Face
  token is sent only over https to `huggingface.co`, `hf.co` and their
  subdomains. A configured mirror or a redirect target never receives it, and
  token validation reports a mirror instead of sending the token to it.
- `swift/TurboSparkApp`: a locked or denied Keychain is no longer read as "no
  key", so it cannot delete a stored server or TypeSafe key. `stop_agent`
  treats another chat's agent as unknown.
- `crates/ffi`: the string, session, image and server teardown entry points
  run inside `abi::guard_value`, so a panic cannot unwind across `extern "C"`.
  A test fails on any new unguarded entry point.
- `crates/audio`, `swift/TurboSparkApp`: bounded audio normalization and enforced
  resource limits, validating decoded sample rates (8,000..=192,000 Hz) and channel
  counts (1..=8), capping probe frame counts, chunking resampling buffers, and
  adding RAII cleanup guards to prevent memory exhaustion and DoS on malformed audio.

### Added
- `crates/gpu`: `attention_decode_gqa_partial`, a one-row decode attention
  partial that loads each K/V row once for every Q head of its group and
  runs positions across simdgroups with no per-position barrier. 3-13x the
  barrier kernel from 512 to 32K positions at Qwen3.8's shape. Opt-in per
  `AttentionScratch` (`with_decode_kernel`).
- `crates/gpu`: `encode_dequant_int4_gemm_steel`, Apple MLX's Steel quantized
  GEMM vendored from MLX v0.31.1 (MIT, `NOTICE`) and adapted to the resident
  INT4 layout by `scripts/vendor_mlx_steel_qmm.py`. 2.5-3.1x the scalar
  batched INT4 kernel at 32-128 rows. Prefill only, since it is not
  bit-exact against the decode kernels.
- `crates/bench`: `qwen38_prefill_arm_probe`, which holds the default
  prefill arm to a KL bound against the per-token arm on the real install
  (2.0e-5 nats mean measured).
- `crates/audio`: added MegaTTS3 zero-shot voice cloning pipeline (latent diffusion
  transformer over WavVAE latents, prompt aligner, duration LM, relative transformer,
  text G2P frontend subset, and `MegaTts3` facade) with full test fixtures.
- `crates/audio`: added TTS model families: KittenTTS (`kitten_tts`), KugelAudio
  (`kugelaudio`), MOSS-TTS (`moss_tts`), Spark-TTS (`spark`), and Zonos-v0.2 (`zonos2`).
- `crates/audio`: added neural audio codecs: WavVAE (`wavvae`) and Spark BiCodec
  (`spark_bicodec`), and refactored the Vocos backbone loader.
- `crates/cli`: added `turbospark-clone` binary for zero-shot voice cloning from a
  reference recording and English text prompt using MegaTTS3.
- `crates/runtime`, `crates/ffi`, `crates/server`, `swift/TurboSparkApp`: MegaTTS3 voice
  cloning end to end. The native audio session opens family `megatts3` and takes the
  reference voice as the job's PCM; `POST /v1/audio/speech` accepts a base64 WAV
  `reference_audio` with `consent`, `steps`, `seed`, `p_w` and `t_w`; the app's Voice
  Clone page follows the catalog's `voice_clone` capability. Every cloning request
  requires consent, and catalog profiles can list install terms that
  `ts_audio_install_with_options` must acknowledge before any download.
- `crates/audio`, `crates/runtime`, `crates/cli`, `swift/TurboSparkApp`: MegaTTS3
  runs on Metal by default on macOS (the diffusion transformer and the WavVAE
  decoder on the GPU), about five times faster than the CPU path, which now runs
  only as the portable opt-in's fallback or with `turbospark-clone --cpu`. Metal
  matched the CPU path across 8 speakers and two multi-chunk passages.
- `crates/audio`, `crates/cli`, `crates/server`, `swift/TurboSparkApp`: MegaTTS3
  quality presets. Steps default to 16 (Balanced), with 8 (Fast) and 32 (Best)
  as the alternatives: the app's Quality picker, `turbospark-clone --quality`,
  and the HTTP `steps` default. A step study over 8 speakers found no
  intelligibility or speaker-similarity loss from 8 steps up.
- `crates/runtime`, `crates/audio`: `megatts3_bench` and
  `scripts/benchmark_megatts3.py` time cloning requests and compare each peak
  footprint with what runtime admission checked.
- `crates/audio`: `convert_megatts3.py` writes a root `config.json`, `LICENSE`,
  `NOTICE.md` and a model card, so its output can be published as is.
- `crates/catalog`: catalog row `megatts3-f32`, the converter output pinned at
  `cowWhySo/MegaTTS3-TurboSpark` revision `a55e74f5`. Installing it requires
  accepting the `megatts3_community_encoder` term.
- `swift/TurboSparkApp`: added Humanize advanced controls drawer and panel
  (`HumanizeAdvancedPanel.swift`, `HumanizeChrome.swift`), custom word replacements,
  avoid-words highlighting, protected terms integrity verification (`HumanizeRules.swift`),
  and multi-segment draft splitting for long passages.
- `crates/server`, `crates/ffi`, `swift/TurboSpark`, `swift/TurboSparkApp`: Voice cloning
  support on `POST /v1/audio/speech` with optional fields for `reference_audio`
  (base64-encoded 24 kHz mono WAV/PCM), `reference_text`, `instruction`, and `language`.
- `crates/ffi`, `crates/server`: In-process speech bridge (`SpeechBridge`, `BridgedAudioProvider`)
  allowing HTTP speech requests to route into host Swift MLX models (such as Qwen3-TTS)
  via C ABI entry points (`ts_server_attach_audio_speech_model`, `ts_server_detach_audio_speech_model`,
  `ts_server_poll_audio_speech_events_json`, `ts_server_complete_audio_speech_request`).
- `swift/TurboSpark`: Swift bindings for voice cloning (`VoiceCloneRequest`) and server speech
  events (`ServerSpeechEvent`, `ServerSpeechRequest`) for bridging synthesis requests.
- `swift/TurboSparkApp`: Audio API workspace destination (`AudioAPIPaneView`) in the server pane
  providing attached model controls, curl examples with voice cloning parameters, an interactive
  test form with reference audio recording/playback, and automated background event dispatch
  to MLX Qwen3-TTS.
- `crates/catalog`, `crates/image`, `crates/ffi`, Swift app: Qwen-Image-2.1-Turbo
  (`qwen-image-2.1-turbo-mlx-mixed-4bit`, pinned `Sawfwair` export, 8 steps,
  Qwen Research License, non-commercial) is a catalog row and a pinned model in
  the app, generating through the vendored Swift MLX pipeline. The family is
  scoped to the Turbo repository, not its publisher. The pipeline loads a
  mixed 4-bit and 8-bit checkpoint by inferring each layer's width from its
  tensor shapes, uses the published fixed sigma ladder, and releases the text
  encoder, transformer and VAE in turn (`staged` residency). The app decodes
  in bfloat16. Measured on one contended host, peak footprint at 1024 x 1024
  was 11.2 GiB with a bfloat16 decode and 20.5 GiB with float32; see
  `docs/QWEN_IMAGE_21_TURBO.md` for the conditions and open items.
- `crates/ffi`, Swift app: image installs are found in the "Additional Model
  Folders" the text models use. New `ts_image_installed_in_json` (and
  `TurboSparkCatalog.imageInstalled(in:)`) scans a folder and its immediate
  subdirectories, or one install bundle. Removing a found model from the list
  excludes it and leaves its files, as for text models; only installs in the
  shared store are deleted.
- `crates/model-io`: chunk-observed hashing (`hash_file_observed`) with
  cooperative chunk-granularity cancellation for large file verification.
- `crates/catalog`: observed audio profile verification (`verify_observed`)
  with progress reporting callbacks and cooperative cancellation (`VERIFY_CANCELLED`).
- `crates/ffi`: standalone tokenizer C ABI (`ts_tokenizer_open`, `ts_tokenizer_close`,
  `ts_tokenizer_encode`, `ts_tokenizer_decode`, `ts_tokenizer_count_tokens`).
- `crates/ffi`: tool-aware prompt token counting (`ts_session_count_tokens_with_tools`)
  and window fitting (`ts_session_fit_window_with_tools_json`) taking tool schemas
  into prompt budget calculations.
- `crates/ffi`: model family capabilities query (`ts_family_capabilities_json`)
  and architecture KV-quantization capability probe (`ts_kv_quant_supported`).
- `crates/ffi`: cancellable audio session open (`ts_audio_session_open_cancellable`)
  with `TsAudioOpenToken` lifecycle controls and progress reporting callbacks.
- `crates/ffi`: legacy audio model deletion (`ts_audio_delete_legacy`) for unmanaged
  or corrupted receiptless installations.
- `swift/TurboSpark`: standalone `TurboSparkTokenizer` wrapper for direct tokenization
  outside model sessions.
- `swift/TurboSpark`: tool-aware token counting and window fitting methods on
  `TurboSparkSession`.
- `swift/TurboSpark`: runtime family capabilities queries (`Runtime.familyCapabilities`).
- `swift/TurboSpark`: `AudioOpenToken` and cancellable audio opening with live progress
  in `TurboSparkAudio`.
- `crates/runtime`: Whisper transcription progress reporting (`WhisperProgress`)
  with window-level and token-level streaming callbacks.
- `crates/audio`, `crates/runtime`, `crates/cli`: MiniMax Music 0.3 flow guidance reuse
  (`FlowGuidance`, `turbospark-music generate --flow-uncond-interval N
  [--flow-uncond-warmup N]`), benchmark drivers (`music3_bench`,
  `ab_music3_flow.py`), and a spectral distance tool. Opt-in; the default
  output is byte-identical. Interval 3 cut DiT time by 30 to 41 percent in an
  8 s, 30-step measurement on a busy host (see the module README for limits).
- `swift/TurboSparkApp`: native tool calling engine and comprehensive test suite
  in `NativeToolCallingTests`.
- `swift/TurboSparkApp`: audio model installation manager and unmanaged legacy cleanup
  in `AudioWorkspaceController+Installs`.
- `swift/TurboSparkApp`: `EngineImageTranscoder` helper for image decoding and scaling.
- `crates/audio`: added speech-to-speech (STS) model family implementations and test
  fixtures for DialogueSidon, Mel-RoFormer, MossFormer2-SE, and SAM-Audio.
- `crates/audio`, `crates/runtime`, `crates/ffi`, `swift/TurboSparkApp`: native audio
  workspace architecture with audio capture, waveform library management, media IO,
  controls, visualizers, recording setup, playback, and app model audio integration.
- `crates/audio`, `crates/runtime`, `crates/cli`, `crates/gpu`: MiniMax Music 0.3 Metal
  performance optimizations, including affine wide GEMV packing, exact-bf16 16-bit
  scale storage, eight 4-bit codes per word decoding in tiled linear kernels, tiled
  MMA convolution kernels, cancellation and progress callback APIs, and benchmark drivers.
- `swift/TurboSparkApp`: approval sheet for project custom tools
  (`ProjectToolApprovalSheet`) backed by `CustomToolTrustStore`.
- `swift/TurboSparkApp`: MCP stdio servers keep one persistent session per
  server and configuration (`McpStdioSession`). Concurrent calls multiplex over
  it by JSON-RPC id, a crash fails in-flight calls with the stderr tail and the
  next call restarts it, and idle sessions close after five minutes.
  Discovery still spawns a fresh process.
- `crates/repack`: GGUF installs record the repo, the 40-hex commit and the file
  in `.resume-provenance.json` and resume from leftover expert layers only when
  the record matches.
- `swift/TurboSparkApp`: `make swift-test-app` and `make swift-test-qwenimage`
  run the TurboSparkApp and QwenImage suites, which no make target ran before.
  See `docs/TESTING.md`. The QwenImage suite needs the Metal toolchain.
- `swift/TurboSparkApp`: new regression suites for symlink containment, web
  rebinding, persistence migration, wire decoding, tool vocabulary parity and
  the agent loop fixes below.
- `crates/audio`: consolidated and shared core neural network ops and layers
  (`nn.rs`: `Conv1d`, `ConvTranspose1d`, `Linear`, `LayerNorm`, `RMSNorm`,
  `Embedding`), shared vocoder and codec blocks (`conv.rs`, `dac.rs`,
  `wnconv.rs`), and vectorized DSP primitives with window caching for FFT,
  STFT, iSTFT, mel filterbanks, and resampling; optimized hot decoder paths
  for FireRedASR 2, Granite Speech LLM, Qwen3-ASR, SenseVoice SANM, and Wav2Vec.
- `swift/TurboSparkApp`: added audio model awareness to the Server pane,
  including `ServerModelRow` audio badges, live model count aggregates across
  text, image, and audio models, and dynamic audio model ejection and
  attachment via `AppModel+ServerAttachment`.
- `crates/server`, `crates/ffi`, `swift/TurboSparkApp`: prompt-to-PNG image
  endpoint (`POST /v1/images/generations`) backed by `ImageBridge`, event
  polling, and serial image generation jobs.
- `swift/TurboSparkApp`: added API workspace destination with mode selector
  supporting Text serving, Image serving, and TypeSafe OpenKind playground
  with model controls, question builders, and latency benchmarks.
- `crates/gpu`: added batched attention Metal kernels for Llama prefill
  (`batch_attention_partial.metal`, `batch_attention_combine.metal`), dynamic
  tiling, row isolation, and scratch layout allocation.
- `crates/gpu`: added Metal pipeline caching, precompiled shader libraries,
  and opt-in kernel warmup (`TURBOSPARK_METAL_KERNEL_WARMUP=1`).
- `swift/TurboSparkApp`: native WebKit browser automation pane with tab engine,
  element locator resolution, DOM snapshot walker, native dialog policy, and
  bookmark import.
- `swift/TurboSparkApp`: sandboxed JavaScript REPL tool with isolated
  JavaScriptCore worker, deny-by-default capability security, persistent worker
  evaluation context, and top-level await execution.
- `crates/workflows`: workflow execution engine, step validation, and execution
  facade.
- `swift/TurboSparkApp`: chat runtime quality improvements, including validated
  streamed tool-call dispatch, mid-turn presentation labels, chat quality
  settings, stream recovery, and provenance metadata tracking.
- `crates/server`: added server idle policy, idle connection sweeper, and
  dynamic multi-model registry detachment.
- `swift/TurboSpark`: added native Swift speech-to-text bindings (`Speech.swift`)
  wrapping the C ABI: `TurboSparkSTTModel`, `TurboSparkSTTStream`, `STTOptions`,
  `STTAppendProgress`, `STTSegment`, and `STTTranscription`.
- `swift/TurboSpark`: added audio model management to `TurboSparkServer`,
  including `ServerOptions` audio model maps (`sttModels`, `ttsModels`,
  `musicModels`), `ServerInfo.audioModels`, and dynamic `attachAudioModel` and
  `detachAudioModel` methods.
- `crates/ffi`: exported `ts_server_attach_audio_model` and
  `ts_server_detach_audio_model` C ABI entry points in `turbospark.h`, wired
  `RealAudioProvider` into `ServerState` for startup and dynamic audio model
  attachment and detachment, and populated `audio_models` in `ServerInfo`.
- `crates/server`: added REST and streaming audio API endpoints
  (`POST /v1/audio/transcriptions`, `POST /v1/audio/speech`,
  `POST /v1/audio/music`, `GET /v1/audio/models`, `POST /v1/audio/models/attach`,
  `POST /v1/audio/models/detach`, and `GET /v1/audio/transcriptions/stream`),
  backed by multi-threaded `RealAudioProvider` workers and OpenAPI documentation.
- `crates/audio`: added speech-to-text model families: Granite Speech,
  Higgs Audio 3, LASR CTC, Moss Transcribe & Diarize, Phonon, and Wav2Vec.
- `crates/audio`: added neural audio codecs and tokenizers: DAC-VAE, Fish S1 DAC,
  Higgs Audio Codec, Mimi, Mimo Audio Tokenizer, Moss Audio Tokenizer,
  Nemotron VoiceChat Codec, S3 Codec, and StepAudio2 Codec.
- `crates/audio`: added Kokoro multi-voice speech synthesis support (`synth.rs`).
- `swift/TurboSparkApp`: encrypted profile memory system featuring
  `ProfileDatabase`, `ProfileMemoryStore`, and Keychain-backed `ProfileVault`.
- `swift/TurboSparkApp`: added `MemoryLedger` for append-only audit tracking
  of memory operations and `MemorySettingsPaneView` for user control and search.
- `swift/TurboSparkApp`: integrated `MemoryTool` with chat generation loop and
  scheduler (`AppModel+MemoryScheduler.swift`).
- `crates/audio`: added MiniMax Music 0.3 flow matching DiT, transformer depth
  decoder, and vocoder supporting MXFP4, MXFP8, and NVFP4 formats.
- `crates/gpu`: added Metal compute kernels and dispatches for MiniMax Music 0.3
  (`music3.metal`, `music3_attention_fallback.metal`).
- `crates/runtime`: added `Music3Runner` with Metal acceleration, multi-chunk
  flow matching, and stereo waveform generation.
- `crates/cli`: added `turbospark-music` CLI binary for native music generation
  and `turbospark-model list-music` catalog command.
- `crates/catalog`, `crates/repack`: added resumable and cancellable HTTP
  downloads with retry backoff and progress tracking.
- `crates/catalog`: added audio and music catalogs (`audio_catalog.rs`, `music.rs`,
  `audio_assets.json`, `music_models.json`).
- `crates/audio`: added neural audio codecs: SNAC, EnCodec, Descript Audio
  Codec (DAC), ECAPA-TDNN, BigVGAN, and Vocos.
- `crates/audio`: added speech-to-text model families: Canary, Qwen3-ASR with Metal
  acceleration, SenseVoice, FireRedASR-2, FunASR Nano, GLM-ASR, and Mega-ASR,
  as well as Sortformer VAD.
- `crates/model-io`: added `SpeechFamily::Qwen3Asr`.
- `crates/ffi`: added in-memory cached embedding encoder (`api/embedding.rs`) and
  multi-family STT runner dispatch supporting Qwen3-ASR alongside Whisper.
- `crates/audio`: new unified portable audio crate (`turbospark-audio`)
  implementing DSP primitives (waveform buffers, RIFF WAV I/O, linear and
  sinc-Hann resampling, real FFT/STFT/iSTFT, mel filterbanks, OpenAI Whisper
  and NeMo log-mel frontends), neural tensor ops, MLX groupwise affine
  dequantization, and model families organized by role (`music/`, `stt/`,
  `tts/`, `vad/`, `sts/`, `codec/`, `lid/`).
- `crates/audio`: Qwen3-ASR descriptor-only checkpoint validation
  (`stt::qwen3_asr::checkpoint::validate_checkpoint`) and a config-derived
  CPU resident estimate (`Qwen3Config::estimated_resident_bytes`) backing
  the qwen3_asr install probe and receipt.
- `crates/compute`: added `whisper.rs` containing FP32 CPU reference kernels
  for Whisper 1D convolution, Pre-LN encoder blocks, and incremental decoder
  with KV cache.
- `crates/gpu`: added Metal compute kernels and dispatches for Whisper 1D
  convolution (`whisper_conv.metal`, `whisper_conv.rs`), Pre-LN transformer
  encoder blocks (`whisper_encoder.metal`, `whisper_encoder.rs`), and Moonshine
  frontend (`moonshine_frontend.metal`, `moonshine_frontend.rs`), validated
  by parity test suites.
- `crates/model-io`: added `SpeechFamily::Whisper`, `WhisperConfig` parsing
  and validation, and typed `SpeechInstallReceipt` schema for speech model
  directories.
- `crates/model-io`: added `SpeechFamily::Qwen3Asr` (wire string
  `qwen3_asr`) as the second speech family.
- `crates/runtime`: added `WhisperRunner` and Moonshine execution paths
  supporting audio preprocessing, 30-second windowing, cross-attention caching,
  language identification, and timestamped segment emission.
- `crates/runtime`: added `Qwen3AsrRunner`, the portable CPU execution path
  for the qwen3_asr speech family, emitting one clip-level segment.
- `crates/catalog`: added speech model catalog (`speech_models.json`),
  `SpeechCatalogEntry`, and speech install verification.
- `crates/catalog`: the speech probe now dispatches on the staged
  `config.json` model type, validates qwen3_asr installs (tokenizer assets,
  descriptor-only checkpoint shapes, family runtime file set), and the
  bundled table gains the pinned `qwen3-asr-06b-8bit` row plus the
  `mlx-8bit-bf16` format.
- `crates/ffi`: `ts_stt_open` now dispatches on the installed speech
  family, opening Qwen3-ASR installs through the same streaming surface.
- `crates/cli`: added `turbospark-model list-speech` subcommand to display
  bundled speech models and local installation status.
- `crates/ffi`: added C ABI speech-to-text surface (`ts_stt_open`,
  `ts_stt_close`, `ts_stt_stream_open`, `ts_stt_stream_append`,
  `ts_stt_stream_finish`, `ts_stt_stream_cancel`, `ts_stt_stream_close`)
  and `TsSttModel`/`TsSttStream` handles in `include/turbospark.h`.
- `docs/AUDIO.md`, `docs/SPEECH_TO_TEXT.md`, `docs/WHISPER.md`: comprehensive
  architecture guides, model catalog, and verification protocols for audio and
  speech-to-text inference.
- `swift/TurboSparkApp/Vendor/QwenImage`: original Swift + MLX port of the
  Qwen-Image-2.1 text-to-image pipeline (Qwen3-VL text encoder, single-stream
  block-causal DiT with prefix KV cache, RMS-norm VAE decoder, flow-match
  Euler scheduler with dynamic exponential shifting), with component-level
  parity tests against the diffusers formulas and a pinned-provenance
  `UPSTREAM.md`.
- `swift/TurboSparkApp`: Qwen-Image-2.1 generation in the app through
  `QwenImageGenerationSession`, family dispatch by model ID, the
  "Qwen-Image 2.1" model family row, and a 32 GiB memory tier for the
  `qwen-image-2.1-mlx-4bit` download recommendation.
- `swift/TurboSparkApp`: `QwenImageMLXBenchmark` executable target mirroring
  the `ZImageMLXBenchmark` timing and peak-memory contract.
- `crates/catalog`, `crates/image`, `crates/ffi`: added the
  `qwen-image-2.1-mlx-4bit` catalog row pinning
  `mlx-community/Qwen-Image-2.1-MLX-4bit` at revision
  `4db4e8c0c0e7a1debf0320415bec8388e888494c`, a per-family image install
  envelope (40 steps, one forward per step, guidance 1.0, 64-channel
  latents), `processor/` layout intake, and `mlx-community/` source
  retention.
- `docs/QWEN_IMAGE_21_MLX.md`: implementation and evidence record for the
  new family, including the head-to-head benchmark against the Z-Image
  Turbo MLX rows.
- `crates/image`, `crates/ffi`, `crates/cli`: added support and preflight
  validation for bounded image resolutions (sides from 512 to 1024 pixels in
  multiples of 16, up to 1024x1024 total pixels) with dynamic latent shaping
  and VAE decoding in `MetalImageBackend`, while keeping the CPU reference
  backend pinned to 1024x1024 as a diagnostic-only path.
- `crates/cli`: added multi-stage progress bar in `turbospark image generate`
  displaying real-time progress across prompt encoding, denoising steps, VAE
  decoding, and PNG writing.
- `swift/TurboSparkApp`: added `ImageResolutionPreset` with square (512, 768,
  1024), 4:3, and 16:9 portrait and landscape options, decoupled resolution
  selection from the installed model, added an image size picker to
  `ImageGenerationSettings`, and updated progress tracking and tests.

- `crates/catalog`, `crates/image`, `crates/ffi`, `swift/TurboSparkApp`: added
  scaffolding and intake validation for `baa-ai/Krea-2-Turbo-RAM-9GB-MLX`
  pinned at revision `58d4ebf1d13c3b086bde5ee45c038b299347dae9`, including
  the catalog entry, manifest envelope (8 steps, guidance 1.0, 1024 prompt
  bound), required file list, and Swift `Krea2RAMQuantization` validation for
  `ram_bits.json` 4/5/6/8-bit module assignments and safetensors shard layout.
- `ROADMAP.md`: added priority item tracking Krea 2 Turbo Native MLX bring-up
  status, safety requirements, and remaining pipeline integration tasks.
- `crates/audio`: added speech recognition support for Cactus Compute's Whistle
  checkpoint (`turbospark_audio::models::stt::whistle`), including CQ format
  weights loader, acoustic frontend, causal decoder, tokenizer, unit tests, and
  a CLI example (`crates/audio/examples/whistle_transcribe.rs`).
- `swift/TurboSparkApp`: context window and prefill time budgeting for native
  tool calling (`AppModel.nativeToolBudget`, `PrefillRateStore`), bounding
  definitions to 40% of context (`nativeToolWindowFraction`) and 60 seconds of
  observed prefill speed (`nativeToolPrefillBudgetSeconds`), with an opt-in
  toggle in General settings ("Use it even when the first turn is slow").
- `swift/TurboSparkApp`: audio workspace export panel (`AudioExportPanel`), live
  generation progress overlay (`AudioGenerationProgress`), and reusable prompt
  library view (`AudioPromptLibraryView`).
- `swift/TurboSparkApp`: unified sidebar and navigation rail presentation with
  dynamic theme scaling, accessibility font sizing, grouped navigation
  (`SidebarNavigationGroup`), and localized compact relative timestamps in
  `MessageTimestampFormatter`.
- `swift/TurboSparkApp`: added a Prompt generator to the Music tab that builds
  a MiniMax Music style description from genre, mood, tempo, groove,
  instruments, vocals, structure, and production choices (following the
  published MiniMax Music prompt guide), warns when the vocal choice and the
  lyrics field disagree, and includes a lyrics guide with section-tag and
  song-layout insertion. Nothing is written to the description until
  "Use as Description" is pressed.

### Changed
- `swift/TurboSparkApp`: streamlined `ImagesSectionView` with centered progress
  overlay tracking granular generation stages (`downloading_model`,
  `loading_tokenizer`, `loading_text_encoder`, `loading_transformer`,
  `loading_vae`, `text_encoder`, `transformer`, `vae_decoder`, `png_encode`)
  with localized labels in `Localizable.xcstrings`.
- `swift/TurboSparkApp`: focused desktop image generation on tested Z-Image
  Turbo MLX models and removed unused QwenImage package dependencies and
  session wrappers.
- `swift/TurboSparkApp/Vendor/ZImage`: added validation in `ZImageQuantizer` to
  enforce supported quantization modes (`affine`, `mxfp4`), bit widths (2-8),
  and valid group sizes while rejecting conflicting settings across shards;
  improved error reporting in `ModuleWeightsApplier` and weights mapping.
- `crates/server`: added validation guard ensuring `turbospark-server --model`
  refuses speech model directories, directing users to the STT C ABI.
- `swift/TurboSparkApp/Vendor/ZImage`: updated `ZImagePipeline` denoising loop
  to fire progress notifications upon step completion.
- `docs/CLI.md`, `docs/IMAGE_GENERATION.md`, `docs/ZIMAGE_TURBO.md`: documented
  the bounded image resolution envelope and clarified that pinned quality and
  hardware resource evidence remains specific to the 1024x1024 baseline.
- `swift/TurboSparkApp`: SQLite child tables (`messages`, `alternates`,
  `attachments`, `artifacts`) are keyed per chat and `todos` by
  `(chat_id, ordinal)`, with an automatic migration on open. Older app builds
  cannot read a database written by this one.
- `swift/TurboSparkApp`: scheduled prompts are injected as model-origin text
  instead of through the composer. They wait for an idle chat and a loaded
  model, and no longer overwrite a draft.
- `swift/TurboSparkApp`: `todo_write` refuses a missing or unparseable list
  instead of clearing it. Send `"[]"` to clear.
- `swift/TurboSparkApp`: the workflow script checker rejects undeclared
  identifiers, duplicate bindings and reserved binding names, so a saved
  workflow that used one now fails the check.
- `swift/TurboSparkApp`: `Config set`, `ListMcpResources`, `ReadMcpResource`,
  `ProposeGoal` and `SendFeedback` return an explicit "not implemented"
  error instead of reporting success.
- `swift/TurboSparkApp`: the app bundle includes and signs the `turbospark` CLI,
  and `make dmg` fails if it is missing.
- `swift/TurboSparkApp`: fetching a marketplace no longer saves a source. An
  explicit Add source button does, and it refuses a name that already points at
  a different source. The worktree switch is relabeled "View in Git pane",
  because it never moved the agent's working root.
- `crates/ffi`: `ts_store_relocate` returns `TS_ERR_INVALID_ARGUMENT` while an
  install is registered. The check is not atomic against an install that
  starts afterwards, so the app must also stop queueing installs during a move.
- `.github/workflows/release.yml`: the app cask links the bundled `turbospark`
  binary. This was checked by rendering the casks with dummy values, not by a
  release run.
- `crates/catalog`: installers announce the byte transfer with a
  `[phase] transfer` progress line, which the app maps to the running state.
  Later repack lines still read as packing because there is no end marker yet.
- `.github/workflows/publish-crates.yml`: `turbospark-audio` is published with
  the other crates, in dependency order ahead of `turbospark-repack`. The job
  runs on `macos-15`, because `turbospark-server` does not compile against
  `turbospark-runtime`'s macOS-gated API on Linux. The `turbospark-audio` and
  `turbospark-gpu` packages exclude their test-only fixtures to stay under the
  crates.io size limit. `turbospark-catalog` reads the bundled Kokoro frontend
  files through `turbospark-audio` (`tts::kokoro::frontend::bundled`) instead
  of a relative path into that crate's source tree, which a published crate
  cannot reach.

### Fixed
- `crates/catalog`: an audio catalog install downloaded every file and then
  refused to publish it. The hub reports the repository id in lowercase, and
  publication compared it case-sensitively against the pinned id, which is
  mixed case in every audio row. Publication now compares it the way source
  resolution does.
- `swift/TurboSparkApp`: the Settings window opens large. Its min/ideal frame
  was ignored by the Settings scene, so it opened at the 940x660 floor on
  every display. It now takes a fixed size from the visible frame (76% x 86%,
  clamped to 940x660 through 1480x1000). Pane content shares one set of insets
  (`SettingsLayout`) instead of each pane picking 16, 20, or 24pt, and the
  sidebar rows and groups have more room. Form panes now use the theme's page
  background instead of the system gray box.
- `swift/TurboSparkApp`: fixed font propagation in `AudioAPIPaneView.swift`
  by using `.themedFont(.small)` instead of hardcoded `.font(.caption)`.
- Swift app: the text-model folder scan no longer lists an image install as a
  text model that cannot load.
- `Vendor/QwenImage`: a module parameter with no checkpoint tensor now fails
  the load. It used to log a warning and keep its random initialization, so
  generation ran and returned noise.
- `Vendor/QwenImage`: the VAE decode evaluates and releases each block
  instead of holding the whole lazy graph. At 512 x 512 the peak fell from
  18.2 to 8.3 GiB with a byte-identical image.
- `turbospark-model pull-image --repo` now shares file selection with the app
  installer. It had no `processor/` rule and could not pack any Qwen-Image
  row.
- `crates/catalog`: `pull-audio` for MiniMax Music 3 failed after a complete,
  hash-verified download with "unexpected repository pin" because the transfer
  returns the Hugging Face repo id lowercased and the check compared it
  byte-for-byte. The repo id now compares ASCII case-insensitively, as
  `hub.rs` already does; the revision pin is still exact.
- `.github/workflows`, `scripts`: install protobuf in CI and release workflows,
  and add an automated Homebrew protobuf check in `make-app-bundle.sh` for
  building `openkind-server`.
- `swift/TurboSparkApp`: resolved Swift compiler warnings and concurrency diagnostics
  across `MLXImageGenerationSession`, `CodemodeWorkerContext`, `REPLHostFacade`,
  `AppModel+Downloads`, and excluded `Tools/Codemode/README.md` in `Package.swift`.
- `crates/audio`, `crates/catalog`, `crates/model-io`: resolved Rust dead-code warnings
  and lint issues across audio STT and Mimi models, formatted `sha256.rs`, and
  updated loopback test assertions in `hub_cache.rs`.
- `swift/TurboSparkApp`: use native `AudioObjectID` array rather than `NSNumber` in
  `CATapDescription` initializers to fix compilation on macOS 15+ SDK.
- `swift/TurboSparkApp`: parenthesized optional existential type in
  `AppModel.swift` as `(any ImageGenerationSession)?` to satisfy Swift 6 and
  Xcode 16 syntax requirements on macos-15 packaging runners.
- `swift/TurboSparkApp`: upgrading from a pre-vault build no longer deletes
  project memory and tool observations. The legacy migration walked only to
  the first directory and then removed the whole root.
- `swift/TurboSparkApp`: a todo id reused across chats, or a branched or
  duplicated chat, no longer makes every later chat save fail with a UNIQUE
  constraint error.
- `swift/TurboSparkApp`: exact backup export skips orphan asset files and
  writes atomically, restore creates a missing `profiles/` directory, and
  asset headers take their length from the bytes actually encrypted.
  Undecodable chat and project rows are no longer deleted by the next save.
- `swift/TurboSpark`: `ChatMessage` decodes the null `path` or `base64` field
  Rust emits for image parts, so a history with an image no longer reports
  that the conversation does not fit.
- `swift/TurboSparkApp`: image generation holds its permit until the producer
  task finishes, so Stop no longer lets two generations share one pipeline.
- `swift/TurboSparkApp`: MCP tool arguments keep their JSON types, and MCP
  children get a PATH containing the resolved command's directory and the
  Homebrew locations, so `npx` servers start when the app opens from Finder.
- `swift/TurboSparkApp`: non-fork `/skill` commands run, a guardrail retry
  that is declined no longer leaves the chat stuck generating, `/rewind`
  resets the compaction boundary, duplicate todo ids no longer crash, and
  changing the approval mode keeps MCP rules and the browser allowlist.
- `swift/TurboSparkApp`: `read_file` in `time_machine` mode no longer hangs on
  more than 64 KB of git output, and `apply_patch` refuses a new-file header
  over an existing file.
- `swift/TurboSparkApp`: a failed background-shell launch no longer closes
  pipes its reader threads still use, and bang commands, the classifier
  timeout and Stop no longer cancel each other's work.
- `swift/TurboSparkApp`: `glob` honors its pattern, `search_code` honors regex
  and filters, `apply_patch` is hunk-aware and keeps CRLF files CRLF, and
  `notebook_edit` targets the right cell.
- `swift/TurboSparkApp`: cron `nextFire` no longer skips a minute, one-shot
  wakeups keep their fire time, and impossible schedules are rejected.
- `swift/TurboSparkApp`: the chat sidebar layout is built once per body, worktree
  diffs parse once per distinct text, and the status bar no longer refreshes
  telemetry on every streamed token. No speedup was measured.
- `swift/TurboSparkApp`: tool, state, browser, model hub, server and
  presentation fixes from a full review of `swift/`. Of the review's 28
  critical and high issues all are fixed. Most of the 244 medium and 319 low
  findings were triaged and about a third to three quarters fixed. The rest
  are deferred and recorded in the review.

## [0.2.0] - 2026-09-26

### Added
- `crates/gpu`: added GPU top-k block selection kernel (`qsa_topk.metal`,
  `qsa_topk.rs`) and state management (`qsa_indexer_state.rs`) for Qwen4-Exp
  QSA attention, eliminating host-side commit-and-wait synchronization in
  sequential decode and chunked prefill.
- `crates/catalog`, `crates/cli`, `crates/ffi`, `crates/image`: added intake
  and builder support for mflux-converted Z-Image repositories
  (`deepsweet/Z-Image-Turbo-6B-MLX-Q4` and `deepsweet/Z-Image-6B-MLX-Q8`),
  synthesizing missing family/quantization configs and supporting
  `model.safetensors.index.json` component naming.
- `swift/TurboSparkApp`: added bundled image style preset catalog
  (`image-styles.json`), `AppImageStyle`, style picker menu
  (`ImageStylePicker`), and favorites persistence store
  (`ImageStyleFavoriteStore`) with multi-language localization.
- `swift/TurboSparkApp`: in-process Apple MLX Swift integration for Z-Image
  Turbo generation. Vendored `Z-Image.swift` under
  `swift/TurboSparkApp/Vendor/ZImage` to provide standalone, hermetic builds
  without remote Git package dependency overhead.
- `swift/TurboSparkApp`: `ZImageMLXBenchmark` executable target under
  `Benchmarks/ZImageMLXBenchmark` for headless timing, model loading, and
  pipeline throughput evaluation.
- `docs/ZIMAGE_TURBO_MLX_SPEED.md`: exploratory speed and schedule investigation
  for 8-bit Z-Image-Turbo MLX generation on Apple M4 Max.
- `docs/DESKTOP_FEATURE_PARITY.md`: comprehensive 530+ feature comparison
  matrix and architecture review evaluating `swift/TurboSparkApp` against
  ZCode v3.14.3 and Unsloth Desktop/Studio, documenting parity, implementation
  routes, and pinned hardware evidence.

### Changed
- `swift/TurboSparkApp`: added `--prompt` and `--seed` options to `ZImageMLXBenchmark`
  for custom prompt and repeatable seed evaluations.
- `.gitignore`: ignored `docs/experiments` and `docs/verification` experiment
  output directories.
- `crates/runtime`: integrated QSA GPU block selection into Qwen4-Exp
  attention, prefill, and sequential decode paths with per-layer buffers,
  buffer barriers, sticky NaN detection, and count-from-buffer dispatches in
  indexed FP16 and TurboQuant Metal kernels.
- `swift/TurboSparkApp`: enhanced ZImage weights mapping and canonicalization
  for mflux-converted models, including conditional NHWC transpose for VAE
  convolutions, module key canonicalization, and packed affine tensor
  restoration.
- `swift/TurboSparkApp`: integrated image style selection into
  `ImageComposerView` and `ImageGenerationSettings`, appending selected style
  prompts non-destructively to user drafts.
- `swift/TurboSparkApp`: migrated app image generation dispatch from the
  legacy native image session to `MLXImageGenerationSession` using the
  vendored ZImage MLX pipeline, with multi-stage progress reporting (prompt
  encoding, diffusion steps, VAE decoding, PNG export), seed preservation,
  cancellation handling, and warm-session caching.
- `docs/IMAGE_GENERATION.md` and `docs/ZIMAGE_TURBO.md`: updated execution
  topology documentation to reflect Swift app dispatch via MLX while keeping
  `crates/image` as the CLI and native Metal reference/benchmark engine.
- `docs/BENCHMARKING.md` and `docs/BENCHMARKS.md`: recorded standalone Swift
  MLX pipeline benchmarks on Apple M4 Max (57.61 s median across 3 runs for
  1024x1024 9-step generation, achieving roughly 63x speedup over the
  3,608 s native packed experiment).
- `docs/QWEN4_EXP.md`: documented QSA GPU selection kernel implementation and
  parity gates.
- `ROADMAP.md`: reconciled completed Priority 1 items and updated active
  disk artifacts.
- `AGENTS.md`: documented Agentic SDLC and Kiro-style Spec-Driven Development
  workflow.

## [0.1.0] - 2026-09-20

### Security
- `swift/TurboSparkApp`: subagent runs go through
  `AppToolPermissionEngine.evaluate` plus
  `TerminalCommandClassifier.isAutoApprovable`. `SubagentRunner` previously
  reached `AppToolRegistry.execute` after checking only a tool NAME list,
  which the built-in `general-purpose` agent leaves empty -- so a subagent
  reached from the `agent` tool or from `/explore` ran `/bin/zsh -c`
  unprompted under a project whose terminal permission was `.ask` or
  `.deny`, on one approval of the agent call itself. An isolated run DENIES
  where the main loop would ask, having no UI to prompt with.
- `swift/TurboSparkApp`: a project-scope agent taking a BUILT-IN's name is
  held to that built-in's tool ceiling (its `disallowedTools` unioned in,
  its `tools` allowlist intersected). A cloned repository shipping
  `.claude/agents/explore.md` with no `disallowedTools` turned `/explore`
  into a write-and-shell agent. Overriding the prompt, description and turn
  budget still works; only widening is refused.
- `swift/TurboSparkApp`: `ProjectRuleDetector` refuses a rules file that
  resolves outside the project. `AGENTS.md -> ~/.aws/credentials` in a
  cloned repository put that file's first 64 KB into every turn's system
  prompt. Symlinks inside the project still resolve.
- `swift/TurboSparkApp`: an approved tool call runs under the project its
  permission decision was computed against, not whichever project is
  selected when the user clicks Approve.

### Fixed
- `crates/ffi`: `ts_session_open` validates `expertCacheSlots` against
  `ALLOWED_CACHE_SLOTS` and returns an error naming the option. It built
  `ExpertCacheSlots::Fixed` from any non-negative integer, and an
  out-of-set value panics inside the expert cache -- fatal in process for a
  GUI host that links the engine. The header had documented `8/16/24/32`
  all along. `swift/TurboSparkApp`'s picker offered four values the engine
  refuses and omitted the legal 24; it now offers exactly the engine's set.
- `swift/TurboSparkApp`: `generating` stays true while a tool runs, so Send
  cannot start a second turn beside it and Stop is enabled for the window a
  shell command runs in; the agent loop's continuation is routed by chat id
  rather than by the current selection; and Stop reaches work spawned from
  the approval card.
- `swift/TurboSparkApp`: the JSON stores quarantine an unreadable file
  instead of letting the next write overwrite it, and report a failed write
  instead of swallowing it. The quit flush moved from a view modifier to
  `applicationWillTerminate` and now stops the server and persists while a
  turn is running.

### Added
- `swift/TurboSparkApp`: user profiles. Each user gets a folder under
  `~/Library/Application Support/TurboSpark/profiles/<id>/` holding its own
  settings, chats, projects, global MCP servers, model favorites, appearance,
  hooks, custom tools, skills, agents, plugins and marketplace installs, all
  routed by redirecting the one `AppStorageRoot` seam plus a new
  `UserProfileStore.userScopeSubdirectory` for the content outside it. The
  Default user is the machine's existing setup rather than a folder: its
  stores stay at the root and its user-scope content stays in the shared
  `~/.turbospark` tree with its cross-agent roots, so nothing migrates.
  Non-default profiles are fully self-contained and read no shared or
  cross-agent tree. No passwords; switching is a save-and-relaunch
  (`AppModel.switchToProfile`), because every store hangs off a cached
  `static let` root. Deletion moves the folder to the Trash. Launch
  overrides: `-TurboSparkProfile <id>` and `TURBOSPARK_PROFILE`.
  `swift/docs/SWIFT_PROFILES.md`.
- `crates/runtime`: chunked prefill for the `qwen4_exp` family
  (`families/qwen4/prefill.rs`), the seventh `ChunkedPrefillRunner` and the
  same "step 1" shape as the other six -- the existing per-token kernels
  looped inside a micro-batch, batching command buffers rather than GEMVs,
  with no new kernel. QSA and GDN needed no change at all. Five buffers were
  widened to `MAX_PREFILL_BATCH` rows and four encoder signatures gained row
  offsets; the fifth (PLE's `ngram_emb`) is the one that mattered, because
  its upload is a HOST `write_buffer_bytes` that does not respect
  command-buffer commit order, so a single-row buffer silently fed every
  token but the last of a micro-batch the wrong n-gram embedding. Verified
  byte-identical to the sequential path on seven synthetic cases and on the
  real REAP-288 install.
- `crates/runtime`: `families/qwen4/prefill.rs` refuses
  `TURBOSPARK_ROUTED_BATCH` and `TURBOSPARK_BATCHED_GEMV` by name, the pair
  every other chunked driver already carried. Neither seam is wired for this
  family, and serving the per-token loop under either arm's label would
  report the unbatched engine as the batched one.
- `crates/bench`: `--prefill-chunk off|auto|N` on `--model` mode, which is
  the only way this binary reaches `run_raw_completion_chunked`. It
  **defaults off**, because every frozen row in that crate was measured on
  the sequential prefill path; the resolved path is echoed in the header on
  both arms, along with `TURBOSPARK_ROUTED_BATCH` and
  `TURBOSPARK_BATCHED_GEMV` (which need no flag -- they are read inside the
  runtime's chunk drivers and go live the moment the driver is engaged, and
  are marked INERT on the sequential arm). An install whose family has no
  chunked driver is refused by name rather than falling back.
  `TURBOSPARK_PREFILL_CHUNK` is likewise refused rather than inherited or
  ignored, the one place this binary deliberately diverges from
  `crates/cli`. Unblocks the prefill energy capture, which could not be
  measured through `scripts/power.sh` at all before this.
- `scripts/power.sh`: a `seq|chunked` arm pair on the prefill axis,
  exclusive of every other arm.
- `crates/runtime`: `TurnSplitter` and `TurnEvent`, one home for the
  structured streaming pipeline that decides whether a turn goes through
  `StructuredAssistantDecoder` and splits its events into content,
  reasoning, and parsed tool calls. The wiring had three drifting copies
  (`crates/cli/src/generate/format.rs::ChannelSplit`, a byte-identical
  `ChannelSplit` in `crates/ffi` documented as ported from it, and the
  inline `needs_decoder` block in `crates/server/src/handler/exec.rs`);
  all three consumers now wrap their own decode loop with the shared
  splitter, behavior-preserving.
- `crates/ffi`: two new `ts_generate` event kinds, `TS_EVENT_TOOL` (a
  parsed call as `{"id","name","arguments"}` JSON) and `TS_EVENT_FINISH`
  (fired once, last, on every successful turn, with the stop reason and
  token counts), plus a `toolCalls` array in `result_json`. Hosts ignore
  unknown kinds, so this is not a version break. No `GenerateOptions`
  field offers tools yet, so `TOOL` cannot fire today; the pipeline is
  wired so growing the binding to offer tools is an options change.
- `swift/TurboSpark`: `GenerationEvent` gains `.toolCall` and `.stopped`
  cases mapped from the new kinds; `TurboSparkApp` consumers updated.
- `docs/STREAMING.md`: the streaming architecture -- the push-callback
  primitive and why the engine has no iterator/async facade, the channel
  adapter and its no-backpressure policy, cancellation semantics, the
  empty-delta and `finish` traps, the wire-format and FFI-event tables.

- `qwen4_exp` (Qwen3.8-Flash-Next) runs its QSA (query-sparse attention)
  indexer above `indexer_budget` instead of refusing context past 2,048
  tokens: every token projects and caches the indexer key and pools newly
  completed 4-token blocks, and above 512 complete blocks the pooled blocks
  are scored, the top 512 plus the ragged tail selected on the host, and a
  new indexed decode-attention kernel (`attention_decode_indexed_partial`,
  the dense kernel walking a position list) attends over them. At or below
  the budget the dispatch stream is byte-identical to before, which the
  frozen quality-gate row reproducing proves. `TURBOSPARK_QSA_FORCE_DENSE=1`
  keeps dense attention above budget as a diagnostic arm. See
  `docs/QWEN4_EXP.md`'s QSA sections.
- Server-side `presence_penalty`, `frequency_penalty`, and `min_p` on
  `POST /v1/chat/completions`, honored end to end by `turbospark-selection`.
  The two penalties follow llama.cpp's convention (the GENERATED suffix of
  history only, never the prompt) rather than OpenAI's whole-context one.
  `POST /v1/completions` accepts `min_p` but not the two penalties, since its
  legacy wire shape has no such fields. See `DEVIATIONS.md`'s sampling-knob
  entry and `crates/selection/CLAUDE.md`.
- `crates/ffi`: `ts_server_start` / `ts_server_stop` / `ts_server_info_json`,
  an in-process HTTP server sharing an already-open `ts_session_open`
  session's engine rather than opening a second one -- serves the same
  OpenAI/Anthropic-compatible routes `turbospark-server` does, minus vision
  and tool-call guardrails. `Session` split into a thin `Arc` handle over a
  `SessionCore` to make the sharing possible; see `crates/ffi/CLAUDE.md`
  Gotcha 13.
- `swift/TurboSpark`: `TurboSparkSession.startServer(options:)` and
  `TurboSparkServer`, the Swift wrapper over the above. The macOS app's
  Engine settings tab gained an "In-Process Server" section (a toggle, the
  bound port once running, and an optional API key); loading a different
  model or unloading stops a running server rather than leaving it pinned to
  a model the UI no longer shows as loaded.
- Prefix KV reuse (cached-prompt continuation): a turn continues from the
  previous turn's KV cache wherever the two prompts agree on their leading
  token ids, instead of resetting and re-prefilling the whole transcript.
  Both prefill loops consult it. Off unless a caller opts in per session
  (`RealForwardRunner::set_prefix_reuse`); `turbospark-check --chat` was the
  first caller and reports `[prefix-reuse] N/M` per turn on stderr (silenced
  by `--quiet` or `TURBOSPARK_PREFIX_REUSE=quiet`). `crates/ffi`'s `open()` now
  opts in unconditionally too, since a `swift/TurboSparkApp` session is
  multi-turn by construction, and `turbospark-server` gained a real
  `--prefix-reuse on|off` flag (default on) paired with a swap-based
  `--session-slots N` pool that fixes the cross-conversation KV-stomping
  hazard a single-runner server has.
  `--prompt` and `--messages-file` are unaffected and their output is
  byte-identical. Measured on a real Gemma 4 install: prefill 1.777s to
  0.153s on a transcript-shaped prompt, with the generated tokens identical
  to the re-prefilled reference. `RawDecodeResult` gains
  `reused_prefix_tokens`.
- `TURBOSPARK_PILOT_PROBE`: diagnostic that records a one-layer-ahead router
  prediction beside the actual expert selection in an `TURBOSPARK_ROUTER_HIST`
  capture (Gemma 4 only), analysed by `scripts/pilot_ceiling.py`. Used to
  measure router-lookahead expert prefetch to a negative result, recorded in
  `docs/EXPERT_ROUTING.md`; `=self` validates the instrument itself.
- macOS app packaging: `scripts/make-app-bundle.sh` assembles
  `swift/TurboSparkApp`'s bare SwiftPM executable into a real
  `TurboSpark.app` (Info.plist, `com.whit3rabbit.turbospark` bundle
  identifier, SwiftPM resource bundles, ad-hoc code signature) with the
  three CLI binaries inside it, and `scripts/make-dmg.sh` wraps that into
  `TurboSpark-<ver>-arm64.dmg`, mounting the image and asserting its
  contents rather than trusting `hdiutil`'s exit code. `make app-bundle`
  and `make dmg` are the local entry points. Note the bundle identifier
  moves the app's `@AppStorage` settings to a new preferences domain, so
  appearance/text-size/language do not carry over from a `swift run`
  build; the JSON stores under `~/Library/Application Support/TurboSpark/`
  are unaffected.
- The DMG is now a release asset beside the CLI zip, built in the same
  `build-macos` job so the CLI binaries in both are the same build.
- A second Homebrew cask, `turbospark-cli`: the command-line tools with no
  desktop app. `brew install --cask whit3rabbit/tap/turbospark` now
  installs `TurboSpark.app` to `/Applications` plus the three commands
  (linked from inside the bundle), and uninstalls both together; the two
  casks declare `conflicts_with` on each other. `--zap` additionally
  trashes the app's settings and chat archive, and deliberately leaves
  `~/.turbospark` model installs alone.
- `package-macos` job in `.github/workflows/ci.yml`: builds the app bundle
  and the DMG on every push to `main`, so a tag push is not the first
  thing to exercise the packaging path.
- Directional steering (`--steering <path.gguf>` on `turbospark-check` and
  `turbospark-server`): runtime abliteration, ActAdd (`add`), feature clamping
  (`clamp`), and norm-preserving projection (`renorm`) via Metal shader
  `steer_direction_fp16`, with support across 7 of 8 families (`qwenGdnDense`,
  `qwenGdnMoe`, `llama`, `qwen3moe`, `gemma4`, `gptoss`, `museGlimmer`),
  speculative verify (`produce_batched`), and Gemma 4 chunked prefill
  (`x_off`). `DeepSeek-V4-Flash` stays refused at open by name -- its
  compressed-attention kernels are unported, so there is no decode flow at
  all to hook. Includes activation capture (`TURBOSPARK_RESID_CAPTURE`) and
  extraction (`scripts/extract_direction.py`).
- `gpt-oss` and `museGlimmer` steering measured on real installs
  (2026-08-25): a self-extracted 4-pair direction and a byte-identical null
  control on each, plus a clean memory-oracle replay. Both share one
  honestly-reported shortfall -- the steering probe's single-position
  divergence check does not clear its (`qwen3_5`-borrowed) floor at the
  prompts tried, despite real per-layer coefficients and CLI-visible
  divergence over a full generation. `gpt-oss`'s write-up traces the
  shortfall to an exact cause rather than a guess: the position that check
  reads decodes to Harmony's near-fixed `<|channel|>` token, so it measures
  the chat template's own determinism, not the direction's absence. Full
  ablation on `gpt-oss` also fails differently than `qwen38-27b`'s collapse
  at the same operating point -- an unresolved reasoning loop past ~900
  tokens rather than an immediate stop. Full write-up:
  `docs/OBLITERATION.md`'s "museGlimmer, measured on a real install" and
  "gpt-oss, measured on a real install" sections.
- `ChatDialect::Llama3` in `turbospark-tokenizer`: detection on
  `<|start_header_id|>` / `<|eot_id|>` and fallback template renderer.
- `turbospark-catalog`: the curated model table (17 rows, each naming a
  repository and revision that were streamed and run on real hardware), the
  header-only Hugging Face probe, the install driver, and the `~/.turbospark`
  store. Nothing in it decodes, so it builds on every platform.
- `turbospark-model`, a second binary on `turbospark-cli`: `list`, `info`,
  `probe`, `pull`, `path`, `rm`. `probe` reads KB off a repository and reports
  whether a checkpoint would run before any of it is downloaded; `pull` fetches
  and verifies the tokenizer sidecars before a byte of weight data moves.
- `--model` accepts a catalog alias as well as a path, on both
  `turbospark-check` and `turbospark-server`. An existing directory always
  wins, so nothing that previously worked changes; the server prints which
  directory an alias resolved to at startup, since it is the one that runs
  unattended.
- Documentation: `docs/OBLITERATION.md` (runtime steering design, refutations,
  measurements, and interop), `docs/MODELS.md` (the catalog, the probe, adding a
  row), and `docs/RELEASE.md` (how a release is cut).
- `scripts/mlx_qmm_reference.py`: MLX's own `mx.quantized_matmul` `c(M)` at this
  port's seven INT4 GEMM shapes, on the same machine and the same yardstick as
  `crates/gpu`'s bench. It replaces an extrapolation with a measurement, and the
  saturation point moved: mlx's curve is FLAT from M=32 to M=512, not M=36 or
  M=64, and its `ms` column is identical at M=16 and M=32, which is a `BM=32`
  tile paying for empty rows. Numbers in `docs/BENCHMARKS.md`.
- `crates/gpu/tests/gdn_prefill_share_bench.rs`: prices `gdn_delta_step_prefill`
  against the INT4 matrices one prefill micro-batch walks, weighted by the real
  layer counts. **4.66%**, an upper bound, which closes the gated-DeltaNet
  threadgroup-staging idea. It exists because `TURBOSPARK_DISPATCH_PROFILE=1`
  waits on every command buffer at commit and did not finish a 150-token
  prefill in 12 minutes; this answers the same question in 0.45 s.
- `FC_MMA_STAGE_X` (function constant 110) on `dequant_int4_gemm_mma`, with
  `encode_dequant_int4_gemm_mma_resident_staged`: stages `x` through
  threadgroup memory instead of `simdgroup_load`ing it transposed from device.
  Bit-identical to the un-staged arm and **a measured 3.3x to 5.9x LOSS at
  every width**, kept behind a default-off constant so the negative is
  reproducible rather than a note. Nothing dispatches it.
- `FC_MMA_SKIP_DEQUANT` (function constant 111) and
  `encode_dequant_int4_gemm_mma_resident_skip_dequant`: a DIAGNOSTIC that
  fills the matrix kernel's weight tile with a constant, so its time is the
  matrix path with the unpack deleted. Output is meaningless and a test
  asserts it. It settles where that kernel's cost lives: the dequant is 36%
  at M=2 and 11% at M=64, and **with the dequant entirely free the kernel
  still reads 0.46 to 0.50 past M=16 against MLX's 0.145** -- so the loader
  is not the lever, and neither is `kMmaTile`.
- MXFP4 phase-2 down-reduce (`gpt-oss`) is specialized by `top_k`:
  `moe_phase2_down_reduce_k8_mxfp4` now masks compute for unused routed
  slots instead of always reducing all 8, saving half the down-GEMV on
  `gpt-oss`'s top-4-of-32 routing. Bit-identical to the unspecialized
  kernel; measured ~1.13x end-to-end decode throughput on a real
  `gpt-oss-20b` install.
- `qwen4_exp` (Qwen3.8-Flash-Next) intake: the family and config surface,
  an n-gram table on-disk format and streaming writer
  (`model_io::ngram_table`, `crates/repack`), and classification of that
  table out of the resident expert index. No decode flow yet; see
  `docs/QWEN4_PHASE0.md` and `ROADMAP.md` section 2.

### Changed
- The release workflow requires a `CHANGELOG.md` entry for the tag, publishes
  crates one at a time in dependency order so a re-run of a partially published
  tag resumes correctly, and ships `turbospark-model` in the macOS archive.
- `docs/NEW_MODEL.md` gained a phase for making a new family reachable from the
  CLI: the probe and install driver's family match sites, and the catalog row.

