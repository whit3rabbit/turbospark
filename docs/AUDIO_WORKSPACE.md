# Audio workspace

Open Audio with Command-7. Recordings, imported files, transcripts, presets,
and generated takes belong to the active encrypted profile. The library keeps
original audio and separate derived takes. Failed saves retain a pending take
in memory and offer Retry; do not close the profile while that warning remains.

## Record and transcribe

Speech-to-Text has three modes, chosen with the pills at the top of the page.
Voice Notes records the microphone, Meeting records the microphone and the app
playing the call, and Any Audio captures another app's audio or transcribes an
imported file. Each mode lists only its own takes and files them into its own
collection (Voice notes, Meetings, App audio), whatever the Record page's type
is set to.

Voice Notes and Meeting put the record controls beside the empty state before
the first take. The record bar moves to the bottom once capture starts or the
mode has saved takes. Any Audio puts Start recording next to the source
picker and shows the record bar at the bottom during setup and capture.
The record bar shows a separate level for every active source. Only one
capture runs at a time. The recording mode's pill shows a live dot, and the
top bar's recording badge returns to the page or mode that started the
capture. Use the Record page for Sound takes and hand-picked sources.

Scrub a saved take's waveform to seek, or use the Playback position slider.
The slider also works when a waveform preview is unavailable. A generated take
saves its waveform overview with its audio, so a long take draws without
decoding; older and imported audio decode as before, up to 300 s and 64 MiB
of samples. A transcript
timestamp seeks to its segment, which is highlighted while the playhead is
within it. The take's Export menu offers the audio file and any available
transcript formats. Use Play beside a take to audition it from a list.

Each mode keeps one model per job: Live Text (Live Captions in Any Audio),
Final Transcript, and Speakers. The header's model button lists them, each with
its state, Load Model or Unload, Download, and a Change list of the catalog
profiles that can do that job. The choice is saved per mode and job
(`speech_to_text:<mode>:<job>`) and applies to the next take. A mode with no
choice of its own keeps the earlier behavior: the shared Speech-to-Text choice
for the final pass, Parakeet Unified for live text, and the first installed
diarization model for speakers.

Deleting a model moves every mode that used it to the best installed model left
for that job.

Speaker labels are optional per mode, with a Label speakers switch on the
Speakers slot. Meeting starts with it on, Voice Notes and Any Audio with it off.
A take follows the mode of its preset, from either page, and an imported file
follows Any Audio. With the switch off, the final pass skips labeling. Sound
takes and takes with hand-picked sources keep the first installed diarization
model.

When a Meeting take's final pass labels its speakers, Name the Speakers lists
each voice with its talk time, its longest line, a few seconds of it to play,
and a name field. Names and merges are saved on the take by the voice's
diarization id (`speakerNames`, `speakerMerges`), never in the segments, which
keep that id in `speakerID`. A rename therefore reaches every line, every
transcript revision, and the Text, SRT, WebVTT, and JSON exports, and clearing a
name or separating a merge restores the default label. JSON exports put the name
in `speaker` and keep the raw id.

Speaker intelligence assists naming with one-click suggestion chips:
- **Local speaker ('You')**: Compares RMS energy across microphone and system
  audio channels during active speech turns to detect when you are speaking.
- **Cross-meeting recognition**: Extracts 64-band log-mel voiceprint vectors via
  Accelerate vDSP on clean speech turns and matches them against saved profiles
  in `speaker_profiles.json` using cosine similarity (a suggestion chip appears
  from 0.55, and 0.72 or more counts as high confidence), displaying suggested
  names with match confidence percentages.
- **Merges**: Offers Merge Into choices, and naming a voice updates the profile
  store so the voice is recognized in future meetings.

The transcript's Name Speakers... button opens the same sheet later, and each
line's speaker menu moves only that line to another voice.

Custom vocabulary and jargon terms (`AudioCustomVocabulary`) can be configured
via the Vocabulary... button in the header and transcript editor. Terms and their
phonetic or spelling aliases are persisted in `custom_vocabulary.json` and applied
automatically to live speech and final transcripts using word-boundary safe regex
replacement (`\b`), preventing substring corruption within larger words.

Installed > Audio lists the same models with the Text and Image lifecycle:
installed, local folders, installs found on disk without a receipt, installs
that need attention, installs the catalog no longer lists, and the pinned
profiles this Mac can download. Its Used By card shows and changes which mode
uses a model for which job. Memory figures are the catalog's estimate
(`resident_memory_bytes`), not a measurement.

Choose a microphone, app audio, or both. Check devices and permissions before
starting. Voice Notes, Meeting and Any Audio put Start recording in the middle
of the record bar, with a labeled Model button beside it. On macOS 14.2+,
system audio is allowed under System Settings > Privacy & Security > Screen &
System Audio Recording > System Audio Recording Only. The app cannot read that
grant, so Any Audio and the access sheet show the steps with a picture, macOS
asks when the first recording starts, and a take that has heard no system audio
for 8 seconds says so. On macOS 14.2+, system and meeting audio use native CoreAudio process
taps (`CATapDescription`) with `NSAudioCaptureUsageDescription`, avoiding Screen
Recording permission prompts and the purple menu-bar indicator. On earlier
versions (macOS 14.0-14.1), it automatically falls back to ScreenCaptureKit.
Microphone audio uses AVAudioEngine. TurboSpark playback is excluded and screen
frames are not saved. Pause removes that interval from the saved timeline.
Markers remain available for keyboard and VoiceOver navigation. Recording status
remains in the top bar when switching to another workspace.

Capture writes bounded encrypted WAV chunks independently of inference. A slow
model increases the visible draft backlog instead of stopping recording. A
storage failure stops capture and preserves committed chunks. Reopening an
interrupted project retains those chunks for playback, export, and transcription.

Live text streams when the Parakeet Unified EN model is installed and the take
is English (the transcription language, or the first system language when it is
Automatic): words appear about a second behind speech
(`ts_audio_stream_*`, no heavy-work permit, so chat and image work keep running).
The stream hears the same mix of microphone and app audio as the saved take, and
its text is saved into one draft revision that each save replaces. Otherwise, or
if the stream stops, live text is a draft assembled from bounded windows every
15 seconds. A voice reference recording has no live text. Final refinement reads
the saved recording with the selected batch model; a fresh install prefers
Parakeet Ultra, then Fluid Speech Pro (Core ML), then Redux, then Fluid Speech
Pro (CPU), then Whisper Base, and a saved choice always wins. Fluid Speech Pro
ranks below Ultra until this repo measures its WER. With its CPU row as the
final model, the Final Transcript slot shows "Remove fillers and repeats"
(`cleanTranscripts`, off by default), which sends `transcript_style: clean`;
no other model receives the field.
With none of them installed on macOS 26 or newer, the final pass uses Apple
Speech (built-in), `SpeechAnalyzer` with `SpeechTranscriber`
(`Audio/AppleSpeech/`). It needs no TurboSpark download: macOS fetches and
stores the language model itself, on the first run the user starts. It runs on
this Mac, asks for no privacy grant beyond the recording grants, and gives word
times from `audioTimeRange`. It is final-pass only (no live text, so drafts
still need a catalog model), and its accuracy has not been measured against
this repo's WER gates, so the picker marks it experimental. Older macOS gets no
row: `SFSpeechRecognizer` is not a fallback, because it needs a separate
speech-recognition grant and can send audio to Apple's servers. User transcript edits remain preferred when a newer model
revision arrives. Whisper window timing and Qwen whole-clip timing are approximate
extents, not forced alignment. Subtitles exclude segments with no usable timing.
Speaker and word metadata appear only when a model supplies them.

### Notes and Summary

In the audio library inspector, takes offer a segmented view switcher:
`[ Transcript | Notes & Summary ]`. The Notes & Summary tab provides:
- **Dedicated model picker**: Select any installed chat model, with
  `AudioMeetingNotesAdvisor` highlighting lightweight, high-speed models
  suitable for Apple Silicon (recommending `Qwen 3.5 1.5B` and `Qwen 1.5B`
  variants with 32k context).
- **Structured notes**: Generates executive Markdown notes containing Key
  Decisions, Action Items, and Discussion Summaries attributed to identified
  speakers.
- **Interactive jump chips**: Embedded timestamp chips (e.g. `[02:15]`) allow
  jumping directly to that point in the audio player to verify decisions.
- **Ground-truth immutability**: Meeting summaries strictly update `item.summary`
  and never overwrite, edit, or invalidate original transcript text. Summaries
  remain tied to the specific transcript revision used.

## Organize and search

The Record page's type (Voice note, Meeting or call, Sound) sets the sources and
live text and files new takes into its collection. The collection is named in
the current language the first time and kept after that. Changing a source by
hand makes the take a custom one, left unfiled. The library filters by All,
Favorites, Recordings, Imported and Needs transcript, by collection and by tag,
and groups by Today, This week and Earlier. Tags are free-form, up to 20 per
take, matched ignoring case. A record that cannot be read is copied aside under
`quarantine:` and skipped, and the original stays so its audio is kept.

Search matches exact words in transcripts, titles, collections and tags through
an FTS5 index in the encrypted profile database, with a substring fallback for
text the index cannot segment (CJK). With EmbeddingGemma 2 installed it also
matches by meaning (transcript chunks, 768-d) and by sound (10 s audio windows,
256-d), fused by reciprocal rank. Each hit can play from its time. The index is
derived from the library and rebuilt from it; a background pass embeds new and
changed takes while nothing is recording.

Sound matches are experimental. On the recall gate's 25 real clips in 16
classes
(`crates/runtime/tests/coreml_sound_recall.rs`), the right clip ranks first
for half of the text queries and in the top three for 75%. Every
query-to-clip cosine falls between 0.59 and 0.77, related or not, so the 0.15
floor drops nothing and no floor would separate them: any take with audio can
show up as a sound match. The meaning floor is untuned.

## Create and compare

Text-to-Speech, Voice Cloning, and Voice Design have separate model choices and
voice settings. [Qwen3-TTS](QWEN3_TTS.md) and [Breeze TTS 2](BREEZE_TTS.md) use
the native Swift MLX provider.
Clone from an imported or saved 1 to 30 second reference region with its exact
transcript, or explicitly choose voice embedding only. A model with the
`voice_clone` capability ([MegaTTS3](../crates/audio/src/tts/megatts3/README.md))
clones through the native session instead: it needs no transcript, asks you to
confirm you have the right to use the voice (retrimming the reference withdraws
the confirmation), and exposes steps, intelligibility, similarity and seed under
Cloning settings. Voice Design accepts a
voice description. Generated speech can become a reusable cloning reference.
Reference playback and trim controls are separate from generated-take playback.

Text-to-Speech works before any download. With no runnable model chosen, the
page resolves to the macOS system voice (`AudioSpeechEngine.systemVoice`,
`AudioWorkspaceSystemVoice.swift`): Read aloud speaks the script, or one
section, through `AppSpeechSynthesizer`, the engine chat read-aloud uses, in
the system's default voice for its language. It plays live and saves no take,
and the voice, language and speed controls stay hidden because they belong to
a model. The model menu lists that choice as System voice, and a "Download a
model for better voices" button opens Discover without blocking the page.
An installed runnable model is chosen automatically and takes over. Voice
Cloning and Voice Design have no system fallback: they keep their model gate,
and cloning keeps its consent rules.

Every model these pages offer, and each ACE-Step variant, has a short
description and the month its makers released it (`AudioModelDescription`).
The download choices show it for each model, and once one is installed it is
shown for the selected model. The month is the original model's, not that of
the conversion the app downloads. A model added to `curatedMusicAliases` or
`curatedCloneAliases` needs a description: `AudioModelDescriptionTests` fails
without one.

### The Voice Cloning page

The page has two columns, and falls back to one for a narrow window or Extra
Large text. Voice setup sits in the leading column:

- **Reference voice.** Drop an audio file on the card, import one, record your
  voice in place, or choose saved audio from the library sheet. The sheet also
  lists references that past takes used, and keeps them after their source is
  deleted. A recording made here uses the microphone only, stops at 30
  seconds, and becomes the reference; it does not change the Record page's
  sources. Without microphone access it opens the same access sheet as the
  Record page instead of a macOS prompt. The chosen clip shows a waveform of the trimmed region, where that
  region sits in the source, a Start slider, and a Duration field.
- **Engine cards.** MegaTTS3 shows Consent and Quality (Fast, Balanced, Best,
  or a custom step count). Qwen3-TTS shows the reference transcript and its
  sampling settings.
- **Audio model.** The picker, status indicators, and install controls. When a
  model is installed, the card offers explicit Load Model and Unload actions, a
  Loaded indicator when resident in memory, and suppresses redundant download
  controls. It moves to the top until a model is chosen, because the model
  decides which engine cards follow.

The main column holds the work:

- **Steps.** A strip shows Voice, Consent or Transcript, Script, and Generate,
  each with a glyph and a state word. Choosing a step scrolls to its section.
- **Script.** A composer with a character count against the 6,000 character
  limit. The reason Generate speech is disabled appears next to the button.
- **Progress.** While a run is active, a card lists its stages (loading the
  model, preparing the reference, generating, saving), with a progress bar,
  the elapsed time, and Cancel.
- **Takes.** Every take in clone mode, newest first. Each row plays in place
  and shows the reference and quality that made it. Reuse reference restores
  that reference region and its transcript. Consent is never carried over:
  confirm it again for the restored region.

Voiceover accepts a script split into sections. Generate section creates a new
take; it does not replace an earlier section.

Music pairs a prompt composer with model setup and saved takes. You can draft
a description, use the prompt library, or play saved music before installing
a model. Choose a short duration preset or enter the exact seconds. Lyrics
and detailed generation settings open on demand. Select a take to see its
waveform, or use the Play button on its row. Compare at this position switches
to a different music take at the current playback time. Each generated take
keeps its model, description, lyrics, seed, and generation settings.

The page offers three models, ACE-Step 1.5 Turbo (`ace-step15-turbo`), ACE
Music V1 Flash (`ace-music-v1-flash-4bit`, by [ACE Music](https://acemusic.ai))
and MiniMax Music 3 Turbo (`minimax-music3-turbo-4bit-8step`):

- A **Music model** menu in the listening column lists all of them, downloaded
  or not. Under it, a line credits ACE Music with a link. The Flash license
  requires that line on this page, so it must not move behind a disclosure.
- **Load Model** (or **Unload**) stays in view for an installed model. The
  other model controls are under **Manage model**.
- The page selects the saved pick, else an installed model (ACE-Step first),
  else ACE-Step. Only a pick in the menu, or restoring saved settings (a
  preset or a take), saves a choice.
- Each model remembers its last duration. Run again keeps a take's model. For
  a take made with another MiniMax checkpoint it opens Advanced.
- All have an Instrumental switch that keeps the lyrics draft, and buttons
  that add the model's section tags. The prompt generator uses the selected
  model's tags, layouts, and tips.
- A **Styles** menu beside the description has ten styles (Synthwave, Lo-fi
  hip hop, Solo piano waltz, Acoustic folk ballad, Pop anthem, Indie rock,
  Cinematic orchestra, Jazz trio, Deep house, Heavy metal) and four complete
  examples (Night drive, Porch light, Better days, Paper boats). A style sets
  the description and the Instrumental switch and keeps the lyrics draft. An
  example also replaces the lyrics, and asks first if you wrote some. ACE-Step
  and Flash get BPM, key and time signature as settings; MiniMax gets only the BPM,
  appended to the description.

**Download and generate** replaces Generate while the chosen settings need
something this Mac lacks: the model, or an ACE-Step add-on (model variant,
ScragVAE, planner). The button names the total size. One press checks the
destination's free space for the total, shows the terms of every part that has
some, queues the missing parts, and generates when all of them are installed.

- It runs the settings as they were at the press. Edits made during the
  download go to the next take.
- A failed, cancelled or interrupted download, a part that is not usable once
  downloaded, another model, or another Audio page drops the waiting song with
  a notice. Downloads already queued continue. Quitting drops it too.
- It never generates with another model, variant, decoder or plan instead.
- Settings that would be refused anyway (no description, too long for this
  Mac's memory, a missing LoRA folder) keep the button off, so a download does
  not end in a refusal.

MiniMax keeps its frame, context, seed, and step settings. ACE-Step differs:

- Duration is 10 to 600 seconds, limited by memory (presets 30, 60, 120). The
  app mirrors the runtime's admission rule: computed, not measured, that is
  roughly 4 minutes on a 36 GB Mac, and a 16 GB Mac does not fit it. Long
  takes are unqualified.
- Lyrics take a vocal language (English unless changed, or Auto).
- A **Musical settings** disclosure holds BPM (30 to 300), musical key, and
  time signature. Auto leaves each out. The prompt generator moves its BPM into
  this setting instead of the description.
- Generation settings hold the seed, timestep shift (1, 2, or 3; default 3),
  and DCW (on by default). The step count is fixed at 8. Seed 0 draws a new
  seed for each take, and Run again reuses the drawn one.
- Take details show the seed a take ran with and its musical settings. Each
  take's menu has **Use these settings** (back into the editor without
  running) and, when the take is 6 to 300 s, **Restyle this take**,
  **Repaint a section**, **Extend this take** and, while the take plays,
  **Regenerate from here**. The repaint actions set up Repaint mode and do not
  run. The Takes
  list can show favorites first, and a Duplicate with changes copy stays
  listed as a draft.
- **Make a variation** (Subtle or Strong) runs a take again with its own seed
  plus a new variation seed mixed in at strength 0.1 or 0.5 (upstream's
  retake). The new take saves both, and Run again repeats it. Restoring a
  variation take into the editor drops the variation, because the editor has
  no control for it.
- If the model cut the caption or lyrics to its token limit, the page says so
  after saving the take.

ACE Music V1 Flash shares ACE-Step's duration range, vocal language, musical
settings and seed rule, and has no other setting: its 16-step schedule is
fixed. It has no restyle, repaint, variation, LoRA, planner or add-on, so those
controls are hidden, and values a recipe carries for them are not sent.

- The description and lyrics together take up to 4,074 characters. The page
  says so instead of cutting them.
- Its terms are shown before the download, with a link to the full license.
  The download is converted on this Mac, so it asks for about twice its size in
  free space while it runs.
- The app mirrors the runtime's admission rule: computed, not tested, a 16 GB
  Mac fits a full 600 s song and an 8 GB Mac fits none. Songs longer than 90 s
  are unqualified.

With ACE-Step selected, a **Create** / **Restyle** / **Repaint** switch sits
above the description. Restyle renders an existing song again in the described
style:

- The source is dropped on its card, imported (it also lands in the library),
  or picked from the library (finished items with audio, favorites first, then
  newest, at most 20 listed). It is 6 to 300 s, is read at 48 kHz stereo, and
  sets the take's length, so the duration controls are hidden.
- **Keep structure** (default 50%) is `cover_strength`. **Start from the
  original** (default 0%) is `cover_noise_strength`.
- The lyrics editor opens. Typed words keep the song sung. Empty lyrics, or
  the Instrumental switch, give an instrumental version.
- The recipe holds its own references to the source audio, so presets, takes
  and Run again keep working after the source item is deleted.
- The mode stays saved while another model is picked; only ACE-Step acts on
  it.
- Memory admission mirrors the runtime: 9.5 GiB plus 8 MiB per source second
  on top of the open model. By that arithmetic (computed, not measured) a
  24 GB Mac is refused and a 32 GB Mac takes 300 s. The app unloads the model
  after a restyle, because what stays resident would count against the next
  run.

Restyle follows melody, rhythm and arrangement. It is not voice conversion,
and nothing promises that the singer's voice survives. It has had no listening
test. Reference-audio timbre, flow edit, and upstream's 5 Hz LM "Simple mode"
are not offered, and a restyle runs one take at a time.

Repaint uses the same source picker and regenerates one section of the song:

- **Section (seconds)** sets the start and end. A new source starts at its
  second half. The start may be the song's end and the end may pass it, which
  extends the song (to at most 600 s); the take is as long as the longer of
  the two.
- **Blend into the song** (default 50%) is `1 - repaint_strength`: higher
  keeps more of the source around the section's edges.
- Outside the section the take is the source itself: upstream's waveform
  splice puts the source audio back with a short crossfade.
- Memory admission sizes an extend by its end. A repaint, like a restyle,
  runs one take at a time and has had no listening test.

**Decoder** (ACE-Step, in Generation settings) picks the VAE that decodes the
song and encodes a restyle or repaint source: **Official** (the checkpoint's)
or **ScragVAE**, a community fine-tune that changes how songs sound, not what
the model writes. ScragVAE is a separate 674.8 MB download offered right there
once chosen, and the run waits for it rather than falling back to the official
decoder. The choice is kept on the take, so Run again decodes the same way. The
model menus never list it as a model.

**Model variant** (ACE-Step, in Generation settings) picks the DiT that
samples the song: **Turbo** (the checkpoint's, 8 steps), or the **SFT**,
**Base**, **XL Turbo** or **XL SFT** add-on (4.79 GB each for SFT and Base,
19.95 GB each for the XL pair, offered for download right there once chosen;
the run waits for it rather than falling back to Turbo). XL Turbo samples as
Turbo does (8 steps, no guidance) on the larger DiT. SFT, Base and XL SFT use
guidance and run the model twice per step, so a take takes much longer. The
XL variants load about 5.2 GB more than the others, which lowers the longest
take, restyle source and extended song this Mac admits. The guided ones
add **Steps** (1 to 200, starting at 50 for SFT and XL SFT and 32 for Base,
upstream's presets), **Guidance** (1 to 15, default 7) and **Guidance start** and
**Guidance end** (0 to 1, the part of the run guidance applies to), and the
timestep shift goes up to 5. DCW defaults off for them, as upstream. Switching
back to Turbo or XL Turbo drops the guided settings and any shift above 3.
The choice and its settings are kept on the take and shown in its details, and
the model menus never list the add-on DiTs as models.

**Plan with LM** (ACE-Step, in Generation settings, hidden in Restyle and
Repaint) has the 5 Hz language model plan the song first, from the caption,
lyrics, length and musical settings; the model then renders that plan. The
planner is a separate 1.35 GB download offered right there once chosen, and
the run waits for it rather than running without a plan. Planning runs on
the CPU before the steps, shown as "Planning the song" with its own bar, and
adds time and memory. Turning it on or off reopens the model. The choice is
kept on the take ("Planned with LM" in its details), and the model menus
never list the planner as a model.

**LoRA** (ACE-Step, in Generation settings, every mode) runs a LoRA the user
picks with Choose LoRA..., a folder holding `adapter_config.json` and
`adapter_model.safetensors`, beside the model. A folder without both files
is not taken. LoRA strength (0 to 100%, default 100%) scales it per take
without reopening the model; choosing another folder or Remove reopens it.
The folder and strength are kept on the take and shown in its details. A
folder that is gone when a take runs stops the run with "The LoRA folder is
missing" rather than running without it. The runtime refuses any adapter
that is not plain LoRA or was trained for the other kind of DiT.

**Takes per run** (1 to 4, beside Generate) queues that many takes, one after
another, with "Take 2 of 4" while they run. Seed 0 gives each take its own
seed (ACE-Step draws one per run; MiniMax, which reads 0 as a fixed seed, gets
a drawn one per take). A fixed seed counts up, so a batch can be repeated.
Cancel or any failed take ends the batch. Restyle is not batched, because each
restyle run reloads the model.

Presets and Duplicate with changes make experiments repeatable.

WAV export preserves the selected output rate. The video preset resamples to
48 kHz, and M4A is available for sharing. **Match loudness (-16 LUFS)** in the
save dialog (off by default) measures the rendered file's BS.1770-4
integrated loudness and applies one gain toward -16 LUFS, lowered so the
sample peak stays at -1 dBFS, so a very peaky mix can land below -16. There is
no limiter and no true-peak oversampling. Only the exported copy changes. Text, SRT, WebVTT, and structured JSON
exports use the selected saved transcript. Individual tracks or sections can be
exported separately. TurboSpark does not edit or mux video.

## Runtime boundaries

See [the capability audit](AUDIO_WORKSPACE_CAPABILITIES.md) for every discovered
family, callable entry point, readiness reason, and missing adapter. Empty
modules and internal codecs are not presented as runnable jobs.

- Whisper uses its native Metal path. Failure to initialize Metal is explicit.
- MiniMax Music has a native Metal runner and cancellation checkpoints. Its
  native BF16 parity remains unresolved. Earlier controlled f32 parity evidence
  is separate and was not rerun for this workspace. A callable runner does not
  establish task quality or sustained memory and performance bounds.
- ACE-Step 1.5 Turbo (`ace-step15-turbo`, 48 kHz stereo, text2music and
  restyle) has a native Metal session, used by the Music page, and
  `turbospark-music generate`. Its quality and long-take memory bounds are
  unqualified.
- ACE Music V1 Flash (`ace-music-v1-flash-4bit`, 48 kHz stereo, text2music) has
  a native Metal session, used by the Music page, and `turbospark-music
  generate`. It renders slower than real time. Its quality is unqualified.
- Kokoro's Metal runtime is absent. Its portable synthesis is available only as
  an explicit Advanced experiment.
- OmniVoice provides native Metal acceleration for synthesis and consent-gated
  voice cloning at 24 kHz, with transparent portable CPU fallback. It is
  available on the Voice Cloning page (`clonesNatively`) and callable through
  the server audio API. The page sends the reference transcript when there is
  one and never requires it. Its weights are CC BY-NC (non-commercial) and its
  installs ship the Boson community-licensed Higgs tokenizer. The app shows the
  terms of both before download.
- Qwen3-ASR supports local checkpoints in Advanced. Packed Metal is an explicit
  experimental option; its audio encoder still runs on the CPU.
- Qwen3-TTS runs Base, CustomVoice, and VoiceDesign MLX checkpoints in Swift.
  The Rust session does not execute this family, and the standalone
  `turbospark serve` cannot serve it. The app's embedded server hands
  `/v1/audio/speech` requests for it to the Swift provider.
- Breeze TTS 2 runs in Swift MLX on Voice Cloning (clone and direction, with
  the exact reference transcript and consent), Voice Design, and
  Text-to-Speech (speakers S0 to S9). Its license is non-commercial. The Rust
  session and HTTP Audio API do not execute it.
- Speaker diarization runs the pinned Core ML pyannote community-1 export
  (`speaker-diarization-coreml`, macOS 15+) from the Advanced page. Once it is
  installed, the Record page's final pass labels each segment of a take with a
  speaker ("Speaker 1", "Speaker 2", ...). A take longer than the model's
  30 minutes is labeled in parts of at most 30 minutes that share 5 minutes
  and start on whole seconds (`AudioSpeakerParts`). A later part's voice takes
  an earlier label only when at least 8 seconds, and 70% of its time in the
  shared span, agree with one earlier voice. Any other voice starts a new
  speaker, so a voice that is silent in the shared span can appear twice (merge
  it in Name the Speakers), but voices are never joined on weaker evidence.
  The sheet says how many parts were used. See [Core ML models](COREML.md).
- Speech enhancement runs from the Clean Up page's "Enhance speech" with one
  of three pinned profiles: `voice-isolator-v1` (inworld Voice Isolator,
  offline, Metal projections, attention and scan), `voice-isolator-v1-realtime`
  (its causal sibling), or `mossformer2-se-48k-fp16` (MossFormer2 SE,
  portable CPU). The take is read at 48 kHz mono, at most 600 seconds, and
  the cleaned voice is saved as a new take; the source take is never changed.
  The same engines run from the command line as `turbospark enhance`. In the
  app, `voice-isolator-v1` renders on the vendored MLX port
  (`swift/TurboSparkApp/Vendor/VoiceIsolatorMLX`, float16) instead of the
  Rust Metal path, which is per-call and far slower; an MLX load failure
  falls back to the Rust session. The CLI, FFI and realtime profile stay on
  Rust. Quality is not yet gated beyond reference parity
  (family READMEs under `crates/audio/src/sts/`).
- "Clean reference" on the Voice Cloning reference card runs the same
  enhancement over only the trimmed reference region (best installed of
  `voice-isolator-v1`, `voice-isolator-v1-realtime`,
  `mossformer2-se-48k-fp16`; hidden when none is installed). The cleaned
  region is saved as a new take that becomes the reference; the source take
  is not changed. Consent is cleared, because consent covers one exact
  region and the cleaned take is a new reference (`swift/AGENTS.md`).
- Live voice isolation (`ts_audio_enhance_stream_*`) streams the realtime
  profile at 48 kHz with 63 ms algorithmic latency, on a stateful Core ML
  step when installed, else Metal. Every push reports whether it ran late;
  the per-call Metal path is not real time on its own (RTF about 3 on an M4
  Max), so a host falls back to raw audio while pushes run late
  (`crates/audio/src/sts/voice_isolator/README.md`). In the app this is the
  opt-in "Reduce background noise" for live text (off by default,
  microphone only); the saved recording stays the original audio
  ([meeting notes architecture](../swift/docs/SWIFT_AUDIO_MEETING_NOTES.md)).
  The app streams the realtime profile on the vendored MLX port instead of
  the Rust Metal fallback (float16, a median 28 ms per 85 ms capture packet,
  RTF about 0.33 in the app's pipeline on an M4 Max), first even when the
  Core ML step is installed (the step measured RTF about 0.92 there). Only an
  MLX load failure opens the Rust stream, on its Core ML step when installed,
  else Metal. Every push still reports whether it ran late.
- Vocal separation runs the pinned Mel-Band RoFormer vocals profile
  (`mel-roformer-vocals-v1`, portable CPU) from the Clean Up page's
  "Separate stems". The take is read at 44.1 kHz stereo (a mono take is
  upmixed), at most 326 seconds, and the vocals are saved as a new take; the
  source take is never changed. The page does not save the instrumental;
  `turbospark enhance --task separate --background` writes it (input minus
  vocals). Expect about two to four times the take's length on the CPU.
  Quality is not yet gated beyond reference parity
  (`crates/audio/src/sts/mel_roformer/README.md`).
- Alignment, speech detection, codecs, the other enhancement
  families (DeepFilterNet), the CPU diarization families (Sortformer,
  Nemotron), and other transcription families stay unavailable until their
  native adapters and model gates exist. Their source implementations alone
  do not enable controls.

Downloads use the existing shared queue. Native text/audio and Swift MLX image
execution share one heavyweight permit. An active operation retains the permit
until cancellation has actually drained. The workspace keeps one audio model
resident and unloads it after five idle minutes, or immediately via the explicit
Unload button or the window toolbar's eject menu.
Qwen3-TTS releases its model at the end of each speech job.

Loading another model, such as a meeting's speaker model after its transcriber,
replaces the resident one. Live text opens its own stream for each take beside
that one model. Holding several batch models loaded at once would need the
controller to keep a session per model, which it does not.

## Storage and qualification

SQLCipher stores versioned project records and normalized asset references.
Capture chunks are encrypted directly from bounded buffers without plaintext
input staging. Chat cleanup includes audio references. Recent unreferenced
assets retain the existing one-minute write grace; audio deletion schedules
cleanup after that grace, with another collection on next library launch.
Exact encrypted backups include the database and assets. Open profile exports
include portable audio records and asset paths, excluding local model bookmarks.

Synthetic DSP and timeline tests, real checkpoint execution, task quality,
performance, actual device capture, and release packaging are separate gates.
The acceptance checks and unfinished qualification remain in the
`audio-workspace` specification. Compilation and fixture tests do not establish
two-hour device reliability, VoiceOver usability, or model quality.

### Built-app smoke evidence

A signed debug bundle using an isolated encrypted profile exercised Command-7,
audio import, playback, native Whisper transcription, transcript and speaker
edits, quit/reopen, and WAV, M4A, and SRT export. The edited revision survived
reopening alongside its original. The 48 kHz WAV and AAC M4A exports retained
the imported clip's 5.132-second duration. A short Kokoro portable experiment
also generated and saved a 24 kHz take through the native bindings.

These runs used local `distil-large-v3` and `kokoro-82m` folders, not newly
verified catalog receipts. They establish those workflow paths, not corpus
quality or performance. Actual microphone capture remained pending at the
macOS permission dialog, which the UI automation tool could not access.
Combined-source capture, real two-hour capture, VoiceOver interaction, and
large-text checks remain manual qualification gates. Recording setup and playback
race fixes passed focused regressions and independent review afterward. The
rebuilt bundle's final UI recheck was blocked because the Mac had been locked.

The final focused app run passed 72 tests, including 38 audio tests. The binding
suite passed 109 tests with 18 gated skips. The app suite's aggregate run still
had Codemode timeout and fan-controller fixture failures; its outdated navigation
count was repaired and passed a focused rerun. Rust workspace build and clippy
passed before a concurrent Dialogue Sidon addition introduced compilation errors.
The final `make swift-app-build` therefore failed in that module, while a direct
Swift build and the debug bundle used the last successfully staged native archive.
Rust workspace tests also exposed five concurrent SAM Audio fixture failures,
and workspace formatting reported changes in that module. Portable Linux audio
compilation remains unverified because the available cross-compiler setup did
not complete. These aggregate failures do not establish a release-ready build.
