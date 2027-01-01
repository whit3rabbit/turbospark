# API workspace

The API destination opens on Text. The selector moves through Text, Image,
Audio, Embeddings, and TypeSafe with clicks, left and right keys, or horizontal
swipes on the selector. Text, Image, Audio, and Embeddings use the same
TurboSpark listener and API key.
TypeSafe starts a separate OpenKind daemon on `127.0.0.1` with its own
Keychain key.

## Image request

Attach one installed MLX image model in the Image tab (the app attaches only the Z-Image, Qwen-Image 2.1 Turbo, and Anima Turbo models it can generate with; see `AppModel.supportsMLXImageModel`), then
send `POST /v1/images/generations` to the TurboSpark address:

```sh
curl http://127.0.0.1:54321/v1/images/generations \
  -H 'content-type: application/json' \
  -H 'authorization: Bearer <TurboSpark-key>' \
  -d '{"model":"<attached-image-alias>","prompt":"a fox","size":"1024x1024","n":1}'
```

Replace the sample port with the one shown in the API pane, and use its
attached image alias and API key.

The endpoint returns `data[].b64_json` PNGs. `n` is 1 through 4 and runs
serially. `size` is `WIDTHxHEIGHT`, with each side 512 through 1024 in
multiples of 16 and total area at most 1024 by 1024. The Qwen-Image model
needs each side to be a multiple of 32 and rejects other sizes. Optional `seed` is a
TurboSpark extension; the resolved first seed is in `x-turbospark-seed`.
Optional `loras` draws with up to 8 LoRAs that were added in the app for the
attached model, for example `"loras":[{"name":"my-style","strength":0.6}]`.
The name is the one the app shows. Strength is -4 to 4 and defaults to 1. A path
or a bad value is a 400. An unknown name, or one added for another
model, is a 500 with the reason. See [IMAGE_LORAS.md](IMAGE_LORAS.md). This is a TurboSpark extension.
Streaming, edits, URL output, and other OpenAI Images options are outside
this prompt-to-PNG subset and rejected. Image output is omitted from text
traffic previews.

The Image tab's test sends this HTTP request. Its PNG remains in memory
until **Save to gallery** is selected. The Image tab shares one resident image
session with the Images screen; image jobs run one at a time.

## Audio

Speech-to-text, text-to-speech, and music generation are supported on the
in-process server via attached audio models (`ServerOptions`,
`attachAudioModel`), bridged Swift MLX speech models (`attachAudioSpeechModel`),
and standalone `turbospark-server` (`--stt-model`, `--tts-model`, `--music-model`).
See [Audio API](AUDIO_API.md).

The Audio tab in the API workspace allows attaching an installed TTS or voice cloning
model (such as Kokoro or Qwen3-TTS), testing `POST /v1/audio/speech` requests with
optional voice cloning reference audio (`reference_audio`, `reference_text`, `instruction`),
and playing back synthesized speech directly in the app.

## Embeddings

The Embeddings tab chooses the server's embedding model and attaches it for
`POST /v1/embeddings` (also `/api/embeddings` and `/api/embed`). The choice is
saved and attached again after every server start; a model that fails to load
shows an error and leaves the server running. Advanced settings no longer has
an embedding field.

The picker lists the pinned catalog profiles (`crates/catalog/src/embedding_models.json`)
with their tested status, and accepts any other model directory or alias. A
directory is served under its own name, never its full path:

- **Verified**: a pinned profile whose named real-model gates ran on that exact
  revision. Today that is EmbeddingGemma 2 on Core ML (macOS 15+).
- **Not verified**: a family the runtime implements (the Core ML EmbeddingGemma
  2 export, or a BERT or XLM-RoBERTa encoder with CLS pooling) at a path no
  gate covers.
- **Runtime unavailable**: any other family (GTE, Nomic BERT, a mean-pooled
  BERT, a speech model), refused with the reason before anything loads. The
  server applies the same check on attach.

```sh
curl http://127.0.0.1:54321/v1/embeddings \
  -H 'content-type: application/json' \
  -H 'authorization: Bearer <TurboSpark-key>' \
  -d '{"model":"embeddinggemma-2-coreml","input":"a fox"}'
```

The first request after attaching a Core ML model can compile it, which takes
tens of seconds; later loads come from the compile cache inside the install.

## TypeSafe service

The TypeSafe tab starts bundled `openkindd` with loopback HTTP and gRPC off.
It uses the OpenKind Swift binding for a typed `/v1/systemone` request,
health, model listing, and local load/unload controls. Only models marked
manageable by the daemon show those controls. The native playground offers
form and raw JSON request editing, six examples, Noul/Choice/Score question
builders, typed answers with probability bars, and the full JSON response.
The form validates IDs, criteria, and state before constructing a
`SystemRequest`; raw JSON is decoded to the same type before sending. The
response includes latency, token usage, errors, and request ID.

The Benchmark view sends one warmup followed by 1 to 200 sequential requests
per selected loaded model. Its mean, p50, p95, minimum, and maximum are
client wall-clock times, including local HTTP and Swift client overhead.
Stopping finishes the current request and skips remaining requests. These
figures are exploratory, not model or release benchmarks. This service has
its own URL and key. The key is generated per launch and held in memory. It is
written to the Keychain (service `TurboSpark.typesafe`) only after the user turns on
**Remember this key in the Keychain**, so a fresh install never prompts for
Keychain access. See [Swift API workspace](../swift/docs/SWIFT_API_WORKSPACE.md)
for the UI and binding seams.

Development builds use the sibling OpenKind Swift package. Set
`OPENKINDD_BINARY` to a local `openkindd` executable for the TypeSafe pane.
Release bundles require `OPENKIND_RELEASE_REVISION` so the Swift binding and
daemon are built from one published commit. See [RELEASE.md](RELEASE.md).

This endpoint does not implement ComfyUI workflows or AUTOMATIC1111 routes.
Existing image quality results do not establish served HTTP quality or
packaged app readiness.
