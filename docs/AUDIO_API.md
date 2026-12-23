# Audio API (CLI server)

`turbospark serve` can serve speech-to-text, text-to-speech, and music
generation next to chat. The Swift app's embedded server (`ts_server_start`)
serves the same audio routes for models attached with
`ts_server_attach_audio_model` or `ServerOptions.sttModels`/`ttsModels`/
`musicModels` (macOS only); the standalone server takes them as flags. Machine-readable contracts are
available at [openapi/turbospark.openapi.yaml](openapi/turbospark.openapi.yaml)
(full server) and [openapi/audio.openapi.yaml](openapi/audio.openapi.yaml)
(audio routes), and tests keep them in step with the router.

## Start it

```sh
turbospark serve \
  --stt-model whisper-base-en \
  --tts-model ~/models/kokoro-82m \
  --music-model minimax-music3-4bit \
  --api-key "$KEY"
```

Each flag takes an install directory or an installed alias, and may repeat.
With none of `--model`, `--embedding-model`, or `--model-dir`, the server is
audio-only. Audio routes exist only when at least one audio flag is given.
Otherwise they answer 404. Models can also be attached and detached while
running (see Models).

There is no TLS. Set `--api-key`, and note that `--bind tailnet` requires one.

## Speech to text

```sh
curl http://127.0.0.1:8080/v1/audio/transcriptions \
  -H "authorization: Bearer $KEY" \
  -F file=@clip.wav -F model=whisper-base-en -F response_format=verbose_json
```

- Input is WAV only: PCM at 8, 16, 24, or 32 bits, or float32, at any rate
  and channel count. It is downmixed and resampled to 16 kHz mono. The limit
  is 128 MiB and 30 minutes. Anything else is 415.
- Uploads being read or waiting to be decoded share 512 MiB. One that does not
  fit is 429 with `retry-after`, before its body is read. An upload with no
  `content-length` counts as the full 128 MiB. One that sends nothing for 60 s
  is 408.
- `response_format`: `json` (default), `verbose_json`, `text`, `srt`, `vtt`.
- A raw `audio/wav` body works too: `POST ...?model=ID` with `--data-binary`.
- Options the runners cannot honour are refused with 400: a non-empty
  `prompt`, a non-zero `temperature`, word timestamps, unknown fields.
- `language` is a tag such as `en`, or `auto`. Whisper returns segments per
  30 s window. Qwen3-ASR returns one clip-level segment and echoes the
  requested language.
- `stream=true` returns NDJSON: `start`, one `segment` line per segment, then
  `complete` (or one `error`). The runners decode a whole clip at a time, so
  segment lines arrive together when decoding ends. `start` is sent at once
  so a proxy sees bytes during a long decode.
- `async=true` returns 202 and a job (see Jobs).

### Realtime (WebSocket)

`GET /v1/audio/transcriptions/realtime?model=ID` upgrades to a WebSocket.
Send binary frames of 16 kHz mono PCM (`s16le`, or `f32le` with
`&encoding=f32le`), then `{"type":"commit"}`. The reply is
`{"type":"complete","segment_id":0,"text":"...","segments":[...]}`.

This is utterance-level. The client decides where an utterance ends, there is
no server-side endpointing, and there is no partial text. `{"type":"reset"}`
or closing the socket discards uncommitted audio, and closing it also cancels
the transcription it is waiting for. Audio sent during a
transcription is kept for the next commit. Limits: 300 s buffered per socket, 1 MiB per
frame, 60 s idle, 8 sockets.

Authentication is the ordinary header on the upgrade request, so browsers
cannot connect. A key in the query string is deliberately not accepted.

```sh
websocat -H="Authorization: Bearer $KEY" \
  "ws://127.0.0.1:8080/v1/audio/transcriptions/realtime?model=whisper-base-en"
```

## Text to speech

```sh
curl http://127.0.0.1:8080/v1/audio/speech \
  -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"model":"kokoro-82m","input":"Hello there.","response_format":"wav"}' \
  -o hello.wav
```

Kokoro (US English, voice `af_heart` only), MegaTTS3 (English voice cloning),
OmniVoice (multilingual voice cloning and plain speech), Fish Audio Drama 3
(multi-speaker speech and voice cloning at 44.1 kHz, see
[`FISH_DRAMA3.md`](FISH_DRAMA3.md)), or attached bridged speech models such as
Qwen3-TTS. `input` (alias `text`) is at most 4096
characters, `speed` 0.5 to 2.0. Voice cloning fields:
- `reference_audio`: base64-encoded WAV of the voice to clone (a `data:` URL
  prefix is accepted). MegaTTS3 requires 1 to 30 seconds and uses at most 28.
  OmniVoice accepts 1 to 30 seconds of 24 kHz mono and encodes the whole clip.
  A model that cannot clone (Kokoro) refuses it.
- `consent`: MegaTTS3 always requires `true`; OmniVoice and Qwen3-TTS
  require it whenever `reference_audio` is present (without a reference
  OmniVoice speaks with the model's auto voice and Qwen3-TTS with its built-in
  or designed voice). Qwen3-TTS clones without `reference_text` too, from the
  speaker embedding alone. It is the caller's statement that they have the right to use
  the reference voice.
- `steps` (1 to 100): MegaTTS3 defaults to 16 (the app's Fast, Balanced and
  Best are 8, 16 and 32); OmniVoice defaults to 32 diffusion steps. `seed`
  defaults to 0 for MegaTTS3 and OmniVoice. Without one, Drama 3 draws a fresh
  seed per request, so asking again is a new take, and every Drama 3 response
  names its seed in `x-turbospark-seed`. `p_w` (intelligibility, 0.1 to 5, default 1.4) and `t_w`
  (similarity, 0.1 to 10, default 3.0) are MegaTTS3 options; OmniVoice
  refuses both. `speed` scales MegaTTS3's durations and divides OmniVoice's
  estimated length.
- Drama 3 speaks without a reference and clones with one (1 to 30 seconds, any
  sample rate). A reference needs `consent: true` and `reference_text`, the
  exact words spoken in it. `temperature` (default 1.0), `top_p` (0.9),
  `top_k` (30) and `max_frames` (1 to 1024, a bound on one chunk) are Drama 3
  only and every other model refuses them. The defaults are Fish Audio's
  serving recipe, not mlx-audio's 0.7 and 0.7, which traps far more takes in
  silence after a sentence or a turn (`docs/FISH_DRAMA3_PHASE0.md`). `steps`, `speed` other than 1.0,
  `instruction`, `p_w` and `t_w` are refused by name.
- `reference_text` and `instruction`: Qwen3-TTS only; MegaTTS3 aligns the
  reference itself and refuses both. OmniVoice reads `reference_text` (the
  transcript prepended to the script) and `instruction`, which is voice
  design, not a delivery cue. Upstream k2-fsa/OmniVoice defines `instruct` as
  comma-separated speaker attributes, one per category: gender, age, pitch,
  the `whisper` style, an English accent or a Chinese dialect (for example
  `female, young adult, high pitch, british accent`), and uses it without
  reference audio. Voice design is trained on Chinese and English only. The
  engine trims the text, puts it in the style prefix as given, and refuses
  more than 512 bytes. It does not check the attributes against upstream's
  list. Upstream documents `instruct` only for speech without a reference, so
  a request that sends both `reference_audio` and `instruction` is outside
  what it describes. The app's Voice Cloning page sends no instruction.

OmniVoice runs on Metal by default on macOS (with an opt-in portable CPU
fallback), reporting progress one diffusion step at a time. The app makes
OmniVoice available directly on the Voice Cloning page. MegaTTS3 also runs on
Metal by default with portable CPU fallback. With `stream=true` audio arrives
one text chunk at a time. A client that disconnects cancels the job at the next
diffusion step. With `--tts-model ~/models/megatts3` the model id is
`megatts3`:


```sh
curl http://127.0.0.1:8080/v1/audio/speech \
  -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d "{\"model\":\"megatts3\",\"input\":\"Hello there.\",\"consent\":true,
       \"reference_audio\":\"$(base64 -i me.wav)\"}" \
  -o cloned.wav
```

Output is 24 kHz mono (44.1 kHz for Drama 3, reported in the
`x-audio-sample-rate` header): `wav` (default) or `pcm` (16-bit little-endian).
OpenAI's default is mp3. This server cannot encode it and refuses by name.
`stream=true` needs `pcm` and sends one chunk per synthesized segment. A failure
after the first chunk ends the body early. Synthesis does not wait for the
client: up to 128 MiB of unread audio is held for it. A client that reads
nothing for 180 s is cut off the same way as a failure.

## Music generation

```sh
curl http://127.0.0.1:8080/v1/audio/generate \
  -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"model":"minimax-music3-4bit","prompt":"slow lofi piano","audio_length":20,"async":true}'
```

MiniMax Music 3 needs macOS and Metal. A full-size request takes minutes or
longer, so use `async`. `lyrics` defaults to `[instrumental]`. `audio_length`
is above 0 and at most 360 s (default 60), `num_inference_steps` is 1 to 30,
and `seed`, `max_frames` and `context_size` are also accepted. `response_format`
is `wav` only. Fields the model has no
control for (`audio_start`, `guidance_scale`, ...) are refused.

Output is 44.1 kHz stereo 16-bit WAV. The repository records only short smoke
runs of this model, so treat output quality as unqualified.

ACE-Step 1.5 Turbo (`ace-step15-turbo`, 48 kHz stereo) is a second music
family, but the request fields above (`audio_length` up to 360 s, steps up to
30, 44.1 kHz output) describe MiniMax Music 3. ACE-Step is run through
`turbospark-music generate`, native audio sessions and the app's Music page.
Serving it on this route is not confirmed here, so use one of those.

The ACE-Step settings `bpm`, `key_scale`, `time_signature`, `shift`, `dcw`,
`cover_strength` and `cover_noise_strength`, and the result flags
`caption_truncated` and `lyrics_truncated`, belong to the in-process audio
session (C ABI and Swift). They are not HTTP fields. Restyle, where the source
song is the session job's PCM, has no HTTP route.

## Jobs

`async=true` on a transcription or generation returns 202 with `job_id`.
`GET /v1/audio/jobs/ID` reports `running`, `succeeded`, `failed`, or
`cancelled` (`running` includes queued). `GET .../result` returns what the
synchronous call would have: 409 while running, 410 if cancelled. `DELETE`
cancels or deletes.

Jobs live in memory. At most 8 are unfinished, results are kept for 1 hour or
256 MiB, and everything is lost on restart. Cancelling drops work still
waiting for a model. A job a model already started runs to the end and its
result is discarded.

## Models and metrics

- `GET /v1/audio/models` lists attached audio models. They also appear in
  `GET /v1/models` with `capabilities` of `speech_to_text`,
  `text_to_speech` or `music_generation`.
- `POST /v1/audio/models {"model_id":"ALIAS"}` attaches an installed
  catalog alias. Paths are refused because the route is reachable over HTTP.
  It refuses with 400 once 8 models are attached or loading (startup
  `--*-model` flags are not capped). Unload one first. `DELETE /v1/audio/models/ID` unloads (409 while jobs run).
- `GET /v1/metrics` is Prometheus text. After the text-generation series it
  holds the audio ones:
  request counts and time by endpoint and status, in-flight, 429s, models,
  jobs by status.
- `GET /health` reports `ready` when any model, audio included, is attached.

## Limits worth knowing

- One worker thread per loaded model, with a short queue (STT and TTS 4,
  music 2). A full queue is 429 with `retry-after`. Requests to one model run
  one at a time.
- Audio work is not gated against chat generation on the same GPU. Running
  both at once shares the device unsynchronized, and no measurement of that
  exists here.
- No mp3, flac, ogg, or opus decoding or encoding. No diarization, word
  timestamps, or confidences. No translation: `/v1/audio/translations` is
  501.
- Served-HTTP behavior of real models is smoke-tested, not benchmarked. See
  [AUDIO.md](AUDIO.md) and `crates/audio/MODELS.md` for what each model has
  actually been verified to do.
