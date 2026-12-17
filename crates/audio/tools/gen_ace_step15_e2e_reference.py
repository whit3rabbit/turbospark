#!/usr/bin/env python3
"""End-to-end text2music reference for the ACE-Step 1.5 Rust pipeline.

Reproduces upstream's one-request text2music path at the pinned commit on
the real checkpoint, CPU float32, from the same public pieces the Rust
port gates one by one:

1. prompts: upstream's own helpers (SFT_GEN_PROMPT, _build_metadata_dict,
   _format_lyrics), tokenized by the checkpoint tokenizer as upstream calls
   it (truncation at 256 / 2048, one request so no padding);
2. text: Qwen3-Embedding `last_hidden_state` for the caption, its
   `embed_tokens` for the lyrics;
3. conditioning: reference timbre `silence[:750]`, source latents
   `silence[:frames]`, all-ones chunk mask, frames
   `max(128, int(duration * 48000) // 1920)`;
4. sampling: the checkpoint's `generate_audio` (turbo, shift 3, ODE), its
   noise drawn by `prepare_noise(seed)` and saved for replay;
5. decode: diffusers AutoencoderOobleck untiled (bit-identical to the
   512 / 64 tiled decode), then divide by the peak when it exceeds 1.

    ../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_e2e_reference.py \
        ../ACE-Step-1.5 <checkpoint root> <out dir> [--dcw]

Without `--dcw` the sampler is the checkpoint's own modeling file (no
DCW). With `--dcw` it is upstream's acestep/models/turbo file, which
upstream's loader copies over the checkpoint's at load, run with its
default DCW (double, 0.05 / 0.02, haar; needs pytorch-wavelets 1.3.0).
No LM planner either way. Writes outside the repository.

`--dit <dir>` replaces the turbo DiT; the folder's config picks the
sampler (see DIT_DIR): guided for SFT and base (2B or XL), turbo for XL
turbo (with or without `--dcw`). XL references are text2music only.

`--vae <dir>` (with any mode) loads the VAE from that folder instead of
the checkpoint's `vae/`, for both encoding and decoding: the ScragVAE
decoder gate (the Rust side takes the same folder).

With `--cover <pcm16 48 kHz stereo wav>` it instead writes the restyle
("cover") reference, always through upstream's turbo file with DCW (what
upstream runs): the first 10 s (plus 1000 samples) of the wav through
upstream's `_normalize_audio_to_stereo_48k` and `tiled_encode` (posterior
noise saved for replay), upstream's `_prepare_text_conditioning_inputs`
for the cover prompt and the resized non-cover prompt, and
`generate_audio` with `is_covers=1`, once per entry of `COVER_CASES`
(each in its own subdirectory):

    ../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_e2e_reference.py \
        ../ACE-Step-1.5 <checkpoint root> <out dir> --cover <wav>

With `--repaint <pcm16 48 kHz stereo wav>` it writes the repaint
references, upstream's turbo file with DCW: the first 12 s (plus 1000
samples) of the wav, and per entry of `REPAINT_CASES` (start s, end s,
balanced strength) upstream's own `prepare_padding_info` (an end past the
source extends it), `tiled_encode` of the padded source (posterior noise
saved), `_build_chunk_masks_and_src_latents`, `_resolve_repaint_config`,
`generate_audio` with the repaint mask and clean source latents, the decode
and peak normalization, and `apply_repaint_waveform_splice`:

    ../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_e2e_reference.py \
        ../ACE-Step-1.5 <checkpoint root> <out dir> --repaint <wav>

With `--codes <planner case dir>` it writes the planner end-to-end
reference: a case from `gen_ace_step15_planner_reference.py` (its
`prompt.json` request and `codes.npy`) through what upstream does once the
LM has written codes for a text2music request: the codes are parsed and
decoded (`quantizer.get_output_from_indices`, the detokenizer), padded with
the silence latent's first frames or cut to the latent length
(`_prepare_precomputed_lm_hints`), and the DiT runs the cover task
(`TASK_INSTRUCTIONS["cover"]`, `is_covers=1`, `audio_cover_strength` 1.0)
through upstream's turbo file with DCW:

    ../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_e2e_reference.py \
        ../ACE-Step-1.5 <checkpoint root> <out dir> --codes <planner case dir>

`--dit <dir>` (with any mode) samples with that SFT or base DiT folder
through upstream's acestep/models/sft file (APG guidance, no DCW, as
upstream defaults non-turbo models), with `--steps N` (default 50),
`--guidance S` (default 7) and `--interval START END` (default 0 1).
A repaint then runs `DIT_REPAINT_CASES`. `--shift S` overrides the
request's shift 3 in any mode.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REQUEST = dict(
    caption="orchestral strings, solo cello, slow and warm, classical",
    lyrics="[Instrumental]",
    language="en",
    bpm=72,
    key_scale="D minor",
    time_signature="4",
    duration=10.0,
    seed=1234,
    shift=3.0,
)


COVER_REQUEST = dict(
    caption="heavy metal band, distorted electric guitars, pounding drums",
    lyrics="[Instrumental]",
    language="en",
    bpm=None,
    key_scale="",
    time_signature="",
    seed=4321,
    shift=3.0,
)
# name -> (audio_cover_strength, cover_noise_strength)
COVER_CASES = {"s50_n00": (0.5, 0.0), "s50_n20": (0.5, 0.2)}
COVER_SAMPLES = 10 * 48000 + 1000

REPAINT_REQUEST = dict(
    caption="funk band, wah guitar solo, punchy horn section",
    lyrics="[Instrumental]",
    language="en",
    bpm=None,
    key_scale="",
    time_signature="",
    seed=777,
    shift=3.0,
)
# name -> (repainting_start, repainting_end, repaint_strength). The second
# ends past the source (extend) and its strength puts round(25 * 0.7) on a
# tie; the third has no crossfade and no injection.
REPAINT_CASES = {"r_s50": (4.0, 7.5, 0.5), "x_s30": (10.0, 15.0, 0.3), "r_s100": (2.0, 6.0, 1.0)}
# With --dit: strength 0 injects on every step, which the non-turbo
# sampler does on its last step too.
DIT_REPAINT_CASES = {"r_s50": (4.0, 7.5, 0.5), "r_s00": (3.0, 6.5, 0.0)}
REPAINT_SAMPLES = 12 * 48000 + 1000


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def upstream_turbo(upstream: Path):
    """Upstream's own turbo modeling module (with DCW), import-wired."""
    dcw = load("gen_dcw", HERE / "gen_ace_step15_dcw_fixtures.py")
    dcw.load_dcw(upstream)
    common = upstream / "acestep" / "models" / "common"
    cfg = load("acestep.models.common.configuration_acestep_v15", common / "configuration_acestep_v15.py")
    sys.modules["configuration_acestep_v15"] = cfg
    stub = __import__("types").ModuleType("vector_quantize_pytorch")
    from vector_quantize_pytorch import ResidualFSQ  # noqa: F401  (real package, locked version)
    del stub
    return load("upstream_turbo_modeling", upstream / "acestep" / "models" / "turbo" / "modeling_acestep_v15_turbo.py")


# A VAE folder that replaces the checkpoint's `vae/` for encoding and
# decoding (`--vae`, e.g. ScragVAE), as ACE-Music swaps the VAE path.
VAE_DIR: Path | None = None


def vae_dir(root: Path) -> Path:
    return VAE_DIR if VAE_DIR is not None else root / "vae"


# A DiT folder that replaces the checkpoint's turbo DiT (`--dit`) and its
# sampling settings. Its config decides the sampler, as the Rust session
# does: a non-turbo DiT (SFT or base) runs upstream's acestep/models/sft
# modeling file (the base file's generate_audio is the same), or
# acestep/models/xl_base for XL, guided, DCW off as upstream's non-turbo
# default. An XL turbo DiT runs as turbo does: the checkpoint's own file
# without --dcw, upstream's acestep/models/xl_turbo file with it. Every
# DiT's parameters are rounded to bf16 first, as the port loads them (a
# no-op on the bf16 2B files; XL ships f32).
DIT_DIR: Path | None = None
GUIDED = dict(infer_steps=50, diffusion_guidance_scale=7.0, cfg_interval_start=0.0, cfg_interval_end=1.0)
SHIFT: float | None = None
TURBO_DCW = dict(dcw_enabled=True, dcw_mode="double", dcw_scaler=0.05, dcw_high_scaler=0.02, dcw_wavelet="haar")


def upstream_sft(upstream: Path, xl: bool = False):
    """Upstream's SFT (or XL base) modeling module (APG guidance), import-wired."""
    upstream_turbo(upstream)
    common = upstream / "acestep" / "models" / "common"
    sys.modules["apg_guidance"] = load("acestep.models.common.apg_guidance", common / "apg_guidance.py")
    if xl:
        return load("upstream_xl_base_modeling", upstream / "acestep" / "models" / "xl_base" / "modeling_acestep_v15_xl_base.py")
    return load("upstream_sft_modeling", upstream / "acestep" / "models" / "sft" / "modeling_acestep_v15_base.py")


def upstream_xl_turbo(upstream: Path):
    """Upstream's XL turbo modeling module (with DCW), import-wired."""
    upstream_turbo(upstream)
    return load("upstream_xl_turbo_modeling", upstream / "acestep" / "models" / "xl_turbo" / "modeling_acestep_v15_xl_turbo.py")


def dit_config() -> dict:
    return json.loads((DIT_DIR / "config.json").read_text()) if DIT_DIR is not None else {}


def guided() -> bool:
    """Whether the `--dit` folder samples with guidance (not turbo)."""
    return DIT_DIR is not None and not dit_config().get("is_turbo", False)


def xl() -> bool:
    return dit_config().get("encoder_hidden_size") is not None


def sampler(upstream: Path, root: Path, use_dcw: bool = True):
    """(modeling module, DiT folder, generate_audio kwargs) for this run."""
    if guided():
        return upstream_sft(upstream, xl()), DIT_DIR, dict(GUIDED, dcw_enabled=False, use_progress_bar=False)
    if DIT_DIR is not None:
        if not xl():
            sys.exit(f"{DIT_DIR} is a 2B turbo DiT: run without --dit")
        return upstream_xl_turbo(upstream), DIT_DIR, (TURBO_DCW if use_dcw else {})
    return upstream_turbo(upstream), root / "acestep-v15-turbo", (TURBO_DCW if use_dcw else {})


def shift_of(request: dict) -> float:
    return SHIFT if SHIFT is not None else request["shift"]


def sampling_meta() -> dict:
    if DIT_DIR is None:
        return {}
    return dict(dit=str(DIT_DIR), guided=GUIDED) if guided() else dict(dit=str(DIT_DIR))


def main(upstream: Path, root: Path, out: Path, use_dcw: bool) -> None:
    prompts = load("gen_prompt", HERE / "gen_ace_step15_prompt_fixtures.py")
    prompts.stub_modules(upstream)
    constants = sys.modules["acestep.constants"]
    handler = upstream / "acestep" / "core" / "generation" / "handler"
    meta = load("ace_metadata_utils", handler / "metadata_utils.py")
    prompt = load("ace_prompt_utils", handler / "prompt_utils.py")

    class H(meta.MetadataMixin, prompt.PromptMixin):
        pass

    h = H()
    r = REQUEST
    metas = h._parse_metas([h._build_metadata_dict(r["bpm"], r["key_scale"], r["time_signature"], r["duration"])])[0]
    text_prompt = constants.SFT_GEN_PROMPT.format(
        h._format_instruction(constants.TASK_INSTRUCTIONS["text2music"]), r["caption"], metas
    )
    lyric_prompt = h._format_lyrics(r["lyrics"], r["language"])

    from transformers import AutoModel, AutoTokenizer

    text_dir = root / "Qwen3-Embedding-0.6B"
    tok = AutoTokenizer.from_pretrained(str(text_dir))
    enc_model = AutoModel.from_pretrained(str(text_dir), torch_dtype=torch.float32).eval()
    cap = tok(text_prompt, padding="longest", truncation=True, max_length=256, return_tensors="pt")
    lyr = tok(lyric_prompt, padding="longest", truncation=True, max_length=2048, return_tensors="pt")
    with torch.inference_mode():
        text_hidden = enc_model(input_ids=cap.input_ids).last_hidden_state
        lyric_hidden = enc_model.embed_tokens(lyr.input_ids)
    del enc_model

    dit_mod = load("gen_dit", HERE / "gen_ace_step15_dit_fixtures.py")
    mod, dit_dir, extra = sampler(upstream, root, use_dcw)
    if not guided() and not use_dcw:
        # The checkpoint's own modeling file (no DCW), the one auto_map names.
        _, mod = dit_mod.import_reference(dit_dir)
    model = mod.AceStepConditionGenerationModel.from_pretrained(str(dit_dir), torch_dtype=torch.float32).eval()
    dit_mod.check_reference(model)
    dit_mod.round_to_bf16(model)
    silence = torch.load(dit_dir / "silence_latent.pt", map_location="cpu", weights_only=True).transpose(1, 2).float()
    frames = max(128, int(r["duration"] * 48000) // 1920)
    src = silence[:, :frames, :]
    chunk = torch.ones(1, frames, src.shape[-1])
    with torch.inference_mode():
        noise = model.prepare_noise(torch.cat([src, chunk], dim=-1), r["seed"])
        result = model.generate_audio(
            text_hidden_states=text_hidden,
            text_attention_mask=cap.attention_mask.bool(),
            lyric_hidden_states=lyric_hidden,
            lyric_attention_mask=lyr.attention_mask.bool(),
            refer_audio_acoustic_hidden_states_packed=silence[:, :750, :],
            refer_audio_order_mask=torch.zeros(1, dtype=torch.long),
            src_latents=src,
            chunk_masks=chunk,
            is_covers=torch.zeros(1, dtype=torch.long),
            silence_latent=silence,
            seed=r["seed"],
            shift=shift_of(r),
            infer_method="ode",
            audio_cover_strength=1.0,
            precomputed_lm_hints_25Hz=src,
            **extra,
        )
    latents = result["target_latents"]
    del model

    from diffusers import AutoencoderOobleck

    vae = AutoencoderOobleck.from_pretrained(str(vae_dir(root)), torch_dtype=torch.float32).eval()
    with torch.inference_mode():
        wav = vae.decode(latents.transpose(1, 2).contiguous()).sample
    peak = wav.abs().amax(dim=[1, 2], keepdim=True)
    if torch.any(peak > 1.0):
        wav = wav / peak.clamp(min=1.0)

    out.mkdir(parents=True, exist_ok=True)
    arrays = {
        "caption_ids": cap.input_ids[0].numpy().astype(np.int32),
        "lyric_ids": lyr.input_ids[0].numpy().astype(np.int32),
        "noise": noise[0].numpy().astype(np.float32),
        "latents": latents[0].numpy().astype(np.float32),
        "audio": wav[0].numpy().astype(np.float32),
    }
    for k, v in arrays.items():
        np.save(out / f"{k}.npy", np.ascontiguousarray(v))
    (out / "request.json").write_text(
        json.dumps(
            dict(
                r,
                frames=frames,
                caption_prompt=text_prompt,
                lyric_prompt=lyric_prompt,
                peak=float(peak.max()),
                dcw=use_dcw and not guided(),
                shift=shift_of(r),
                **sampling_meta(),
                files={f"{k}.npy": hashlib.sha256((out / f"{k}.npy").read_bytes()).hexdigest() for k in arrays},
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"frames {frames}, audio {tuple(arrays['audio'].shape)}, peak {float(peak.max()):.3f} -> {out}")


def write_case(out: Path, arrays: dict, meta: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for k, v in arrays.items():
        np.save(out / f"{k}.npy", np.ascontiguousarray(v))
    files = {f"{k}.npy": hashlib.sha256((out / f"{k}.npy").read_bytes()).hexdigest() for k in arrays}
    (out / "request.json").write_text(json.dumps(dict(meta, files=files), indent=2) + "\n")


def cover(upstream: Path, root: Path, out: Path, wav_path: Path) -> None:
    prompts = load("gen_prompt", HERE / "gen_ace_step15_prompt_fixtures.py")
    prompts.stub_modules(upstream)
    tiled = load("gen_cover", HERE / "gen_ace_step15_cover_fixtures.py")
    encoder_cls = tiled.encoder_mixins(upstream)
    # encoder_mixins stubs the package root; the prompt helpers need the
    # real constants again.
    prompts.stub_modules(upstream)
    constants = sys.modules["acestep.constants"]
    handler = upstream / "acestep" / "core" / "generation" / "handler"
    sys.modules["soundfile"] = __import__("types").ModuleType("soundfile")
    io_audio = load("ace_io_audio", handler / "io_audio.py")
    # diffusers probes for soundfile by spec, which the stub does not have.
    del sys.modules["soundfile"]
    meta = load("ace_metadata_utils", handler / "metadata_utils.py")
    prompt = load("ace_prompt_utils", handler / "prompt_utils.py")
    conditioning = load("ace_conditioning_text", handler / "conditioning_text.py")
    r = COVER_REQUEST

    from diffusers import AutoencoderOobleck
    from transformers import AutoModel, AutoTokenizer

    pcm = tiled.read_pcm16(wav_path, COVER_SAMPLES)
    prepared = io_audio.IoAudioMixin()._normalize_audio_to_stereo_48k(torch.from_numpy(pcm.T.copy()), 48000)
    seconds = prepared.shape[-1] / 48000.0

    vae = AutoencoderOobleck.from_pretrained(str(vae_dir(root)), torch_dtype=torch.float32).eval()
    posterior, windows = tiled.tiled_posterior(encoder_cls, vae, prepared, 30 * 48000, 2 * 48000, 139)
    src = posterior["sample"].transpose(0, 1)[None].contiguous()
    frames = src.shape[1]
    assert frames >= 128
    del vae

    text_dir = root / "Qwen3-Embedding-0.6B"

    class Handler(conditioning.ConditioningTextMixin, meta.MetadataMixin, prompt.PromptMixin):
        pass

    h = Handler()
    h.text_tokenizer = AutoTokenizer.from_pretrained(str(text_dir))
    assert h.text_tokenizer.pad_token == "<|endoftext|>", h.text_tokenizer.pad_token
    metas = h._parse_metas([h._build_metadata_dict(r["bpm"], r["key_scale"], r["time_signature"], seconds)])
    prepared_text = h._prepare_text_conditioning_inputs(
        1,
        [constants.TASK_INSTRUCTIONS["cover"]],
        [r["caption"]],
        [r["lyrics"]],
        metas,
        [r["language"]],
        0.5,
    )
    text_inputs, cap_ids, cap_mask, lyr_ids, lyr_mask, plain_ids, plain_mask = prepared_text
    enc_model = AutoModel.from_pretrained(str(text_dir), torch_dtype=torch.float32).eval()
    with torch.inference_mode():
        text_hidden = enc_model(input_ids=cap_ids).last_hidden_state
        plain_hidden = enc_model(input_ids=plain_ids).last_hidden_state
        lyric_hidden = enc_model.embed_tokens(lyr_ids)
    del enc_model

    dit_mod = load("gen_dit", HERE / "gen_ace_step15_dit_fixtures.py")
    mod, dit_dir, extra = sampler(upstream, root)
    model = mod.AceStepConditionGenerationModel.from_pretrained(str(dit_dir), torch_dtype=torch.float32).eval()
    dit_mod.check_reference(model)
    silence = torch.load(dit_dir / "silence_latent.pt", map_location="cpu", weights_only=True).transpose(1, 2).float()
    chunk = torch.ones(1, frames, src.shape[-1])
    with torch.inference_mode():
        noise = model.prepare_noise(torch.cat([src, chunk], dim=-1), r["seed"])
        quantized, _, _ = model.tokenize(src, silence, torch.ones(1, frames))
        hints = model.detokenize(quantized)[:, :frames, :]

    results = {}
    for name, (strength, noise_strength) in COVER_CASES.items():
        with torch.inference_mode():
            result = model.generate_audio(
                text_hidden_states=text_hidden,
                text_attention_mask=cap_mask.bool(),
                lyric_hidden_states=lyric_hidden,
                lyric_attention_mask=lyr_mask.bool(),
                refer_audio_acoustic_hidden_states_packed=silence[:, :750, :],
                refer_audio_order_mask=torch.zeros(1, dtype=torch.long),
                src_latents=src,
                chunk_masks=chunk,
                is_covers=torch.ones(1, dtype=torch.long),
                silence_latent=silence,
                seed=r["seed"],
                shift=shift_of(r),
                infer_method="ode",
                audio_cover_strength=strength,
                non_cover_text_hidden_states=plain_hidden,
                non_cover_text_attention_mask=plain_mask,
                cover_noise_strength=noise_strength,
                **extra,
            )
        results[name] = result["target_latents"]
        print(f"{name}: sampled", flush=True)
    del model

    vae = AutoencoderOobleck.from_pretrained(str(vae_dir(root)), torch_dtype=torch.float32).eval()
    for name, latents in results.items():
        strength, noise_strength = COVER_CASES[name]
        with torch.inference_mode():
            wav = vae.decode(latents.transpose(1, 2).contiguous()).sample
        peak = wav.abs().amax(dim=[1, 2], keepdim=True)
        if torch.any(peak > 1.0):
            wav = wav / peak.clamp(min=1.0)
        write_case(
            out / name,
            {
                # Interleaved [samples, 2], as a host sends it.
                "source": pcm.astype(np.float32),
                "vae_noise": posterior["noise"].numpy().astype(np.float32),
                "source_latents": src[0].numpy().astype(np.float32),
                "cover_hints": hints[0].numpy().astype(np.float32),
                "caption_ids": cap_ids[0].numpy().astype(np.int32),
                "plain_ids": plain_ids[0].numpy().astype(np.int32),
                "noise": noise[0].numpy().astype(np.float32),
                "latents": latents[0].numpy().astype(np.float32),
                "audio": wav[0].numpy().astype(np.float32),
            },
            dict(
                r,
                cover_strength=strength,
                cover_noise_strength=noise_strength,
                frames=frames,
                encode_windows=windows,
                caption_prompt=text_inputs[0],
                peak=float(peak.max()),
                dcw=DIT_DIR is None,
                shift=shift_of(r),
                **sampling_meta(),
            ),
        )
        print(f"{name}: frames {frames}, peak {float(peak.max()):.3f} -> {out / name}")


def planned(upstream: Path, root: Path, out: Path, case: Path) -> None:
    prompts = load("gen_prompt", HERE / "gen_ace_step15_prompt_fixtures.py")
    prompts.stub_modules(upstream)
    constants = sys.modules["acestep.constants"]
    handler = upstream / "acestep" / "core" / "generation" / "handler"
    meta = load("ace_metadata_utils", handler / "metadata_utils.py")
    prompt = load("ace_prompt_utils", handler / "prompt_utils.py")
    conditioning = load("ace_conditioning_text", handler / "conditioning_text.py")
    codes_mod = load("ace_audio_codes", handler / "audio_codes.py")
    plan = json.loads((case / "prompt.json").read_text())
    codes = np.load(case / "codes.npy").astype(np.int64)
    r = dict(
        caption=plan["caption"],
        lyrics=plan["lyrics"],
        language="en",
        bpm=plan["bpm"],
        key_scale=plan["keyscale"] or "",
        time_signature=plan["timesignature"] or "",
        duration=plan["duration"],
        seed=2468,
        shift=3.0,
    )

    from transformers import AutoModel, AutoTokenizer

    text_dir = root / "Qwen3-Embedding-0.6B"

    class Handler(conditioning.ConditioningTextMixin, meta.MetadataMixin, prompt.PromptMixin):
        pass

    h = Handler()
    h.text_tokenizer = AutoTokenizer.from_pretrained(str(text_dir))
    metas = h._parse_metas([h._build_metadata_dict(r["bpm"], r["key_scale"], r["time_signature"], r["duration"])])
    prepared_text = h._prepare_text_conditioning_inputs(
        1,
        [constants.TASK_INSTRUCTIONS["cover"]],
        [r["caption"]],
        [r["lyrics"]],
        metas,
        [r["language"]],
        1.0,
    )
    text_inputs, cap_ids, cap_mask, lyr_ids, lyr_mask, _, _ = prepared_text
    enc_model = AutoModel.from_pretrained(str(text_dir), torch_dtype=torch.float32).eval()
    with torch.inference_mode():
        text_hidden = enc_model(input_ids=cap_ids).last_hidden_state
        lyric_hidden = enc_model.embed_tokens(lyr_ids)
    del enc_model

    dit_mod = load("gen_dit", HERE / "gen_ace_step15_dit_fixtures.py")
    mod, dit_dir, extra = sampler(upstream, root)
    model = mod.AceStepConditionGenerationModel.from_pretrained(str(dit_dir), torch_dtype=torch.float32).eval()
    dit_mod.check_reference(model)
    silence = torch.load(dit_dir / "silence_latent.pt", map_location="cpu", weights_only=True).transpose(1, 2).float()
    frames = max(128, int(r["duration"] * 48000) // 1920)

    # Upstream's own code-string parse and decode, on a handler that
    # holds only what those two methods read.
    decoder = codes_mod.AudioCodesMixin()
    decoder.model = model
    decoder.device = "cpu"
    decoder.dtype = torch.float32
    decoder._load_model_context = lambda _name: __import__("contextlib").nullcontext()
    code_string = "".join(f"<|audio_code_{int(c)}|>" for c in codes)
    assert decoder._parse_audio_code_string(code_string) == codes.tolist()
    with torch.inference_mode():
        indices = torch.tensor(codes.tolist(), dtype=torch.long)[None, :, None]
        quantized = model.tokenizer.quantizer.get_output_from_indices(indices)
        decoded = decoder._decode_audio_codes_to_latents(code_string)
        assert torch.equal(decoded, model.detokenizer(quantized))
        # `_prepare_precomputed_lm_hints`: pad with the silence latent's
        # first frames, or cut.
        hints = decoded
        if hints.shape[1] < frames:
            hints = torch.cat([hints, silence[:, : frames - hints.shape[1], :]], dim=1)
        elif hints.shape[1] > frames:
            hints = hints[:, :frames, :]
    src = silence[:, :frames, :]
    chunk = torch.ones(1, frames, src.shape[-1])
    with torch.inference_mode():
        noise = model.prepare_noise(torch.cat([src, chunk], dim=-1), r["seed"])
        result = model.generate_audio(
            text_hidden_states=text_hidden,
            text_attention_mask=cap_mask.bool(),
            lyric_hidden_states=lyric_hidden,
            lyric_attention_mask=lyr_mask.bool(),
            refer_audio_acoustic_hidden_states_packed=silence[:, :750, :],
            refer_audio_order_mask=torch.zeros(1, dtype=torch.long),
            src_latents=src,
            chunk_masks=chunk,
            is_covers=torch.ones(1, dtype=torch.long),
            silence_latent=silence,
            seed=r["seed"],
            shift=shift_of(r),
            infer_method="ode",
            audio_cover_strength=1.0,
            precomputed_lm_hints_25Hz=hints,
            **extra,
        )
    latents = result["target_latents"]
    del model

    from diffusers import AutoencoderOobleck

    vae = AutoencoderOobleck.from_pretrained(str(vae_dir(root)), torch_dtype=torch.float32).eval()
    with torch.inference_mode():
        wav = vae.decode(latents.transpose(1, 2).contiguous()).sample
    peak = wav.abs().amax(dim=[1, 2], keepdim=True)
    if torch.any(peak > 1.0):
        wav = wav / peak.clamp(min=1.0)
    write_case(
        out,
        {
            "codes": codes.astype(np.int32),
            "quantized": quantized[0].numpy().astype(np.float32),
            "hints": hints[0].numpy().astype(np.float32),
            "caption_ids": cap_ids[0].numpy().astype(np.int32),
            "lyric_ids": lyr_ids[0].numpy().astype(np.int32),
            "noise": noise[0].numpy().astype(np.float32),
            "latents": latents[0].numpy().astype(np.float32),
            "audio": wav[0].numpy().astype(np.float32),
        },
        dict(
            r,
            frames=frames,
            hint_frames=int(decoded.shape[1]),
            caption_prompt=text_inputs[0],
            peak=float(peak.max()),
            dcw=DIT_DIR is None,
            shift=shift_of(r),
            planner_case=str(case),
            **sampling_meta(),
        ),
    )
    print(f"codes {len(codes)}, frames {frames} (hints {int(decoded.shape[1])}), peak {float(peak.max()):.3f} -> {out}")


def repaint_cases() -> dict:
    return DIT_REPAINT_CASES if DIT_DIR is not None else REPAINT_CASES


def resolve_repaint_config(upstream: Path):
    """Upstream's `_resolve_repaint_config`, compiled out of
    `generate_music.py` alone (the module's imports need the whole app)."""
    import ast

    path = upstream / "acestep" / "core" / "generation" / "handler" / "generate_music.py"
    tree = ast.parse(path.read_text())
    (fn,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_resolve_repaint_config"]
    scope: dict = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), scope)
    return scope["_resolve_repaint_config"]


def repaint(upstream: Path, root: Path, out: Path, wav_path: Path) -> None:
    prompts = load("gen_prompt", HERE / "gen_ace_step15_prompt_fixtures.py")
    prompts.stub_modules(upstream)
    tiled = load("gen_cover", HERE / "gen_ace_step15_cover_fixtures.py")
    encoder_cls = tiled.encoder_mixins(upstream)
    prompts.stub_modules(upstream)
    constants = sys.modules["acestep.constants"]
    handler = upstream / "acestep" / "core" / "generation" / "handler"
    sys.modules["soundfile"] = __import__("types").ModuleType("soundfile")
    io_audio = load("ace_io_audio", handler / "io_audio.py")
    del sys.modules["soundfile"]
    meta = load("ace_metadata_utils", handler / "metadata_utils.py")
    prompt = load("ace_prompt_utils", handler / "prompt_utils.py")
    conditioning = load("ace_conditioning_text", handler / "conditioning_text.py")
    padding = load("ace_padding_utils", handler / "padding_utils.py")
    masks = load("ace_conditioning_masks", handler / "conditioning_masks.py")
    splice = load("ace_repaint_waveform_splice", handler / "repaint_waveform_splice.py")
    resolve = resolve_repaint_config(upstream)
    r = REPAINT_REQUEST

    from diffusers import AutoencoderOobleck
    from transformers import AutoModel, AutoTokenizer

    pcm = tiled.read_pcm16(wav_path, REPAINT_SAMPLES)
    prepared = io_audio.IoAudioMixin()._normalize_audio_to_stereo_48k(torch.from_numpy(pcm.T.copy()), 48000)
    # The metadata states the source's own length, before any padding.
    seconds = prepared.shape[-1] / 48000.0

    class Handler(conditioning.ConditioningTextMixin, meta.MetadataMixin, prompt.PromptMixin):
        pass

    class Prep(padding.PaddingMixin, masks.ConditioningMaskMixin):
        device = "cpu"
        sample_rate = 48000

    text_dir = root / "Qwen3-Embedding-0.6B"
    h = Handler()
    h.text_tokenizer = AutoTokenizer.from_pretrained(str(text_dir))
    metas = h._parse_metas([h._build_metadata_dict(r["bpm"], r["key_scale"], r["time_signature"], seconds)])
    instruction = constants.TASK_INSTRUCTIONS["repaint"]
    text_inputs, cap_ids, cap_mask, lyr_ids, lyr_mask, _, _ = h._prepare_text_conditioning_inputs(
        1, [instruction], [r["caption"]], [r["lyrics"]], metas, [r["language"]], 1.0
    )
    enc_model = AutoModel.from_pretrained(str(text_dir), torch_dtype=torch.float32).eval()
    with torch.inference_mode():
        text_hidden = enc_model(input_ids=cap_ids).last_hidden_state
        lyric_hidden = enc_model.embed_tokens(lyr_ids)
    del enc_model

    dit_dir = DIT_DIR if DIT_DIR is not None else root / "acestep-v15-turbo"
    silence = torch.load(dit_dir / "silence_latent.pt", map_location="cpu", weights_only=True).transpose(1, 2).float()
    prep = Prep()
    cases = {}
    vae = AutoencoderOobleck.from_pretrained(str(vae_dir(root)), torch_dtype=torch.float32).eval()
    for name, (start, end, strength) in repaint_cases().items():
        starts, ends, target_wavs = prep.prepare_padding_info(1, prepared, None, start, end, True, False, False, True)
        posterior, windows = tiled.tiled_posterior(encoder_cls, vae, target_wavs[0], 30 * 48000, 2 * 48000, 139)
        target = posterior["sample"].transpose(0, 1)[None].contiguous()
        frames = target.shape[1]
        assert frames >= 128
        chunk_masks, spans, is_covers, src_latents, repaint_mask = prep._build_chunk_masks_and_src_latents(
            1, frames, [instruction], [None], target_wavs, target, starts, ends, silence[0, :frames, :], None, "repaint"
        )
        cases[name] = dict(
            starts=starts,
            ends=ends,
            target_wavs=target_wavs,
            posterior=posterior,
            windows=windows,
            target=target,
            frames=frames,
            chunk=chunk_masks.unsqueeze(-1).repeat(1, 1, target.shape[-1]),
            is_covers=is_covers,
            src_latents=src_latents,
            repaint_mask=repaint_mask,
            span=spans[0],
            config=resolve("balanced", strength),
        )
    del vae

    dit_mod = load("gen_dit", HERE / "gen_ace_step15_dit_fixtures.py")
    mod, dit_dir, extra = sampler(upstream, root)
    model = mod.AceStepConditionGenerationModel.from_pretrained(str(dit_dir), torch_dtype=torch.float32).eval()
    dit_mod.check_reference(model)
    for name, c in cases.items():
        ratio, cf_frames, _ = c["config"]
        with torch.inference_mode():
            c["noise"] = model.prepare_noise(torch.cat([c["src_latents"], c["chunk"].float()], dim=-1), r["seed"])
            result = model.generate_audio(
                text_hidden_states=text_hidden,
                text_attention_mask=cap_mask.bool(),
                lyric_hidden_states=lyric_hidden,
                lyric_attention_mask=lyr_mask.bool(),
                refer_audio_acoustic_hidden_states_packed=silence[:, :750, :],
                refer_audio_order_mask=torch.zeros(1, dtype=torch.long),
                src_latents=c["src_latents"],
                chunk_masks=c["chunk"],
                is_covers=c["is_covers"],
                silence_latent=silence,
                seed=r["seed"],
                shift=shift_of(r),
                infer_method="ode",
                audio_cover_strength=1.0,
                repaint_mask=c["repaint_mask"],
                clean_src_latents=c["target"],
                repaint_crossfade_frames=cf_frames,
                repaint_injection_ratio=ratio,
                **extra,
            )
        c["latents"] = result["target_latents"]
        print(f"{name}: sampled", flush=True)
    del model

    vae = AutoencoderOobleck.from_pretrained(str(vae_dir(root)), torch_dtype=torch.float32).eval()
    for name, c in cases.items():
        start, end, strength = repaint_cases()[name]
        ratio, cf_frames, wav_cf = c["config"]
        with torch.inference_mode():
            wav = vae.decode(c["latents"].transpose(1, 2).contiguous()).sample
        peak = wav.abs().amax(dim=[1, 2], keepdim=True)
        if torch.any(peak > 1.0):
            wav = wav / peak.clamp(min=1.0)
        spliced = splice.apply_repaint_waveform_splice(wav, c["target_wavs"], c["starts"], c["ends"], 48000, wav_cf)
        write_case(
            out / name,
            {
                # Interleaved [samples, 2], as a host sends it.
                "source": pcm.astype(np.float32),
                "vae_noise": c["posterior"]["noise"].numpy().astype(np.float32),
                "source_latents": c["target"][0].numpy().astype(np.float32),
                "context_latents": c["src_latents"][0].numpy().astype(np.float32),
                "caption_ids": cap_ids[0].numpy().astype(np.int32),
                "noise": c["noise"][0].numpy().astype(np.float32),
                "latents": c["latents"][0].numpy().astype(np.float32),
                "decoded": wav[0].numpy().astype(np.float32),
                "audio": spliced[0].numpy().astype(np.float32),
            },
            dict(
                r,
                repaint_start=start,
                repaint_end=end,
                repaint_strength=strength,
                injection_ratio=ratio,
                crossfade_frames=cf_frames,
                wav_crossfade_seconds=wav_cf,
                region=list(c["span"][1:]),
                padded_samples=int(c["target_wavs"].shape[-1]),
                frames=c["frames"],
                encode_windows=c["windows"],
                caption_prompt=text_inputs[0],
                peak=float(peak.max()),
                dcw=DIT_DIR is None,
                shift=shift_of(r),
                **sampling_meta(),
            ),
        )
        print(f"{name}: frames {c['frames']}, region {c['span'][1:]}, peak {float(peak.max()):.3f} -> {out / name}")


if __name__ == "__main__":
    args = sys.argv[1:]
    wav = None
    mode = "cover"
    for flag in ("--cover", "--repaint", "--codes"):
        if flag in args:
            at = args.index(flag)
            wav = Path(args[at + 1])
            mode = flag[2:]
            del args[at : at + 2]
    if "--vae" in args:
        at = args.index("--vae")
        VAE_DIR = Path(args[at + 1])
        del args[at : at + 2]
    for flag, n in (("--dit", 1), ("--steps", 1), ("--guidance", 1), ("--interval", 2), ("--shift", 1)):
        if flag not in args:
            continue
        at = args.index(flag)
        vals = args[at + 1 : at + 1 + n]
        del args[at : at + 1 + n]
        if flag == "--dit":
            DIT_DIR = Path(vals[0])
        elif flag == "--steps":
            GUIDED["infer_steps"] = int(vals[0])
        elif flag == "--guidance":
            GUIDED["diffusion_guidance_scale"] = float(vals[0])
        elif flag == "--interval":
            GUIDED["cfg_interval_start"], GUIDED["cfg_interval_end"] = float(vals[0]), float(vals[1])
        else:
            SHIFT = float(vals[0])
    use_dcw = "--dcw" in args
    args = [a for a in args if a != "--dcw"]
    if len(args) != 3:
        sys.exit(
            "usage: gen_ace_step15_e2e_reference.py <ACE-Step-1.5> <checkpoint root> <out dir> "
            "[--dcw | --cover <wav> | --repaint <wav> | --codes <planner case>] [--vae <dir>] "
            "[--dit <dir> [--steps N] [--guidance S] [--interval START END]] [--shift S]"
        )
    if wav is not None:
        if xl():
            # These modes take a --dit as guided and load it unrounded.
            sys.exit("XL DiT references are text2music only")
        run = {"repaint": repaint, "codes": planned}.get(mode, cover)
        run(Path(args[0]).resolve(), Path(args[1]), Path(args[2]), wav)
    else:
        main(Path(args[0]).resolve(), Path(args[1]), Path(args[2]), use_dcw)
