# Image LoRAs

A LoRA is a small add-on file that changes the style of the images. Anima Turbo,
Z-Image Turbo and Qwen-Image 2.1 Turbo can use them, up to 8 at once, each with
its own strength. A LoRA fits only the model it was made for.

## Use one

- **App:** on the Images page, the LoRA menu beside Style. Manage LoRAs adds a
  `.safetensors` file and files it under the right model by the layers it
  changes, whichever model is selected. It also takes the LoRA's trigger words
  and source link. Each LoRA in use has a strength slider (0 to 1.5). Trigger
  words go into the prompt only when clicked. Each model remembers its own
  choice.
- **Command line:** `turbospark image --lora PATH[:STRENGTH]`, repeatable. It
  draws through the helper in the macOS app, which must be installed.
- **Image API:** `"loras": [{"name": "my-style", "strength": 0.6}]`, by the name
  shown in the app, for the attached model. A path is refused. See
  [API_WORKSPACE.md](API_WORKSPACE.md).
- **Swift bindings:** `TurboSparkMLXImageSession`.

The app copies files to `~/.turbospark/loras/<model>/`. The PNG's Description
field names the LoRAs and strengths used, and an image without LoRAs holds no
text. Each LoRA has its own license, and the image model's applies too. A LoRA
can make images more adult, whatever the prompt says.

## Limits

- Many LoRAs do little until their trigger words are in the prompt. Look on the
  LoRA's own page.
- Most Qwen-Image LoRAs are trained on the base model. They load on Turbo, but
  the result can differ from the pictures on their page.
- A speed LoRA (2 or 4 steps) saves no time, because each model's step count is
  fixed here.
- A Z-Image install made with `turbospark pull` keeps only the packed weights of
  the native runtime, and LoRAs need the original ones. Install Z-Image in the
  app to use them. Without a LoRA, `turbospark image` draws Z-Image natively as
  before.
- LoKr, LoHa, DoRA, weight patches, and LoRAs that change a text encoder are
  refused with the reason.
- So is a file with any tensor that has no matching layer. Nothing is skipped
  silently. Some files hold every layer twice, joined and split (Anime-Z does).
  mflux uses half of that file and prints a warning. Here it is refused, because
  nothing in it says which copy is meant.

## How it works

One engine, `swift/TurboSparkApp/Vendor/ImageLoRA`, serves all three models.
Each model package supplies a table of its layers and their names
(`AnimaLoRATable`, `ZImageLoRATable`, `QwenImageLoRATable`). Both common key
styles work: kohya (`lora_unet_...`) and PEFT (`diffusion_model....lora_A`).

The LoRA runs beside the quantized layer and is never merged into it. Merging
and rounding back to 8 bits lost 17 to 21 percent of the effect on Anima. Adding, removing or changing one needs no model reload,
and removing it gives the plain image again, bit for bit.

A file may store several layers as one: Z-Image's `attention.qkv`, and
Qwen-Image's `img_mlp.gate_up`. Those are split by output rows.

Files are treated as untrusted. Only `.safetensors` is read, by a parser with
size and shape limits that checks the whole header before any tensor.

The Z-Image package has LoRA code from upstream. It is not used: it skips layers
that do not fit, ignores negative strengths, and can download files.

## Evidence

Against mflux 0.25.0 on an M4 Max, strength 0.8. The layer column compares what
every layer adds. The image column compares the whole transformer's output in
32-bit, as a share of the LoRA's own effect.

| File | Model | Layers | Layer error | Output error |
| --- | --- | --- | --- | --- |
| `pixel_art_style_z_image_turbo`, rank 32 | Z-Image Turbo 4-bit | 240 | 0 | 1.2% |
| Z-Image realism (`pytorch_lora_weights`), rank 16 | Z-Image Turbo 4-bit | 240 | 0 | 1.5% |
| `zzz_style_v1.6_3000`, joined `gate_up` | Qwen-Image 2.1 | 224 | 0 | not run |
| `Natural-Exposure-LoRA-4000` | Qwen-Image 2.1 | 224 | 0 | not run |

The two Z-Image programs already differ by 0.3% with no LoRA, and a LoRA changes
the output by 24 to 27%, so that difference accounts for the output error. In
bfloat16, as the app runs, rounding in the base model raises it to 16 to 19%.
mflux cannot load the mixed 4-bit Qwen-Image build, so its output was not
compared. Anima's results are in [ANIMA.md](ANIMA.md).

Time and memory, 1024 x 1024, one LoRA, one fresh process per row through the
packaged app's helper, model load included. One run each, so treat a few seconds
as noise.

| Run | Total | Peak |
| --- | --- | --- |
| Z-Image Turbo | 56.4 s | 13.9 GB |
| Z-Image Turbo, with a LoRA | 56.3 s | 14.1 GB |
| Qwen-Image 2.1 Turbo | 77.2 s | 12.1 GB |
| Qwen-Image 2.1 Turbo, with a LoRA | 81.5 s | 12.3 GB |

## Checks

- `make swift-test-imagelora`: joined layers, overlaps, sibling layers, and
  telling which model a file is for. Hostile files and layer math are in
  `make swift-test-anima`.
- `make swift-test-zimage` and `make swift-test-qwenimage`: each table against
  the real module tree.
- Parity: run `scripts/image-lora-reference.py` for a folder of LoRAs, then set
  `IMAGE_LORA_TEST_FILES` to it, and `IMAGE_LORA_TEST_ZIMAGE` to the
  `z-image-turbo-mlx-q4` source folder, for the two commands above.
- `ServedImageMetalTests.testLoRAByNameThroughHTTP` with
  `TURBOSPARK_TEST_SERVED_LORA` and a scratch `TURBOSPARK_HOME` that holds the
  model: a plain image, a LoRA by name, an unknown name, and the plain image
  again, byte for byte.
