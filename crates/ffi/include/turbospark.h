/*
 * turbospark.h -- C ABI over the inference engine, for a native GUI host.
 *
 * Hand-written rather than generated. The surface is small enough to read in
 * one sitting, and the SwiftPM target that compiles against it is a stronger
 * check that the two sides agree than a generator would be: a generator only
 * ever restates the Rust side to itself.
 *
 * THE CONTRACT, in four rules.
 *
 * 1. ERRORS. Every fallible call returns TS_OK (0) or a non-zero code.
 *    On a non-zero return, ts_last_error() on the SAME THREAD holds a
 *    message. Read it before making another call on that thread.
 *
 * 2. OWNERSHIP. A `const char *` argument is borrowed for the duration of
 *    the call and never retained. A `char **` out-parameter receives an
 *    allocation the caller must return through ts_string_free(). There is no
 *    third case, and nothing here hands back a pointer into its own state.
 *
 * 3. JSON. Options and results travel as JSON strings, so adding a knob is
 *    never an ABI break. Keys are camelCase, so a Swift Codable needs no
 *    CodingKeys. The per-token streaming path carries no JSON: it is a
 *    pointer and a length.
 *
 * 4. THREADING. A session is single-threaded: one generation at a time, and
 *    ts_generate() blocks for the whole turn, so call it from a background
 *    thread. The ONE exception is ts_session_cancel(), which is safe from
 *    any thread and never blocks -- that is what makes a Stop button work.
 *    The token callback runs while ts_generate() holds the session's engine
 *    lock, so a callback that calls back into the same session (anything
 *    but ts_session_cancel()) deadlocks; hand the work to another thread.
 *    ts_install()'s byte callback is ALSO called concurrently from worker
 *    threads; see below.
 *
 * PLATFORM. The engine is macOS-only. Everywhere else ts_session_open()
 * fails with TS_ERR_UNSUPPORTED and a sentence, while the catalog, probe and
 * install calls work normally -- the artifact is the same whether or not
 * this machine can run it.
 */

#ifndef TURBOSPARK_H
#define TURBOSPARK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/*
 * The ABI revision this header describes. The library reports its own through
 * ts_abi_version(); a host compares the two once at startup. The archive and
 * this header are staged by separate copies of the same script and are both
 * gitignored, so a stale one of either is easy to produce and otherwise only
 * shows up as a wrong JSON key at runtime.
 *
 * Bumped whenever a wire shape, an option key, or a function's meaning
 * changes in a way a host built against the previous header could
 * misinterpret. A purely additive export does not need one (a host that does
 * not know about it cannot be misled by it).
 */
#define TS_ABI_VERSION 2

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ */
/* Speech-to-text (Whisper, Qwen3-ASR, Parakeet TDT on Core ML).       */
/*                                                                     */
/* A resident STT model is opened from a speech install directory:     */
/* Whisper or Qwen3-ASR (config.json, weights, tokenizer), or a        */
/* Parakeet Core ML export (macOS 15+), recognized by its layout.      */
/* Parakeet Unified is refused here; live text uses                    */
/* ts_audio_stream_*. Parakeet reports no language. Streams accept     */
/* bounded PCM chunks: at most two seconds of base64 f32               */
/* little-endian 16 kHz mono per append. The stream buffers prior      */
/* audio internally; callers never resend. On the CPU reference path   */
/* the decode runs at finish, returning the full deterministic         */
/* segment list: {"segments":[{"index":0,"startSeconds":0.0,           */
/* "endSeconds":29.0,"text":"..."}],"languageDetected":"en"}.          */
/* Serialize calls on each handle. A handle may move between threads   */
/* between calls. Off macOS, these calls return TS_ERR_UNSUPPORTED.    */
/* ------------------------------------------------------------------ */

typedef struct TsSttModel TsSttModel;
typedef struct TsSttStream TsSttStream;

/*
 * Opens a speech install directory as a resident STT model.
 * Writes the handle to *out. Free with ts_stt_close after every stream
 * opened against it is closed.
 */
int32_t ts_stt_open(const char *model_dir, TsSttModel **out);

/*
 * Closes a resident STT model. Returns TS_ERR_INVALID_ARGUMENT (without
 * dropping) if any stream is still open against it.
 */
int32_t ts_stt_close(TsSttModel *model);

/*
 * Opens a PCM stream against a resident model. options_json may be NULL
 * or {} for auto-detected language, or carry {"language":"en"} to pin one.
 */
int32_t ts_stt_stream_open(TsSttModel *model, const char *options_json,
                           TsSttStream **out);

/*
 * Appends one bounded PCM chunk: at most two seconds of base64 f32
 * little-endian 16 kHz mono. Writes a status JSON ({"bufferedSamples":
 * N,"bufferedSeconds":S}, free with ts_string_free). Oversize or
 * non-finite chunks are refused before any decode work.
 */
int32_t ts_stt_stream_append(TsSttStream *stream, const char *pcm_base64,
                             char **out_json);

/*
 * Finishes the stream: transcribes everything buffered and writes the
 * segment JSON above (free with ts_string_free).
 */
int32_t ts_stt_stream_finish(TsSttStream *stream, char **out_json);

/*
 * Cancels the stream: the buffered audio is discarded. Idempotent.
 */
int32_t ts_stt_stream_cancel(TsSttStream *stream);

/*
 * Closes a stream. Null is a no-op.
 */
int32_t ts_stt_stream_close(TsSttStream *stream);

/* ---- status codes ---- */

#define TS_OK 0
/* A null pointer, a non-UTF-8 string, or a value outside its allowed set. */
#define TS_ERR_INVALID_ARGUMENT 1
/* The install could not be opened: missing directory, unreadable manifest,
 * unsupported architecture, or a context window that does not fit memory. */
#define TS_ERR_OPEN 2
/* Generation or installation failed. The session remains usable. A
 * cancelled install or audio job is TS_ERR_CANCELLED instead. */
#define TS_ERR_GENERATE 3
/* A JSON argument did not parse, or a result could not be built. */
#define TS_ERR_JSON 4
/* The engine is not available on this platform. */
#define TS_ERR_UNSUPPORTED 5
/* A panic was caught at the boundary. The process is intact and the
 * operation did not happen. This is a bug in the library, not in the call. */
#define TS_ERR_PANIC 6
/* The caller's own cancel request ended the operation: an install whose cancel
 * flag fired, an audio job that was cancelled. Not a failure, so a host should
 * not present it as one. A text turn that is cancelled does NOT use this: it
 * returns TS_OK with stopReason "cancelled" and the partial text. */
#define TS_ERR_CANCELLED 7
/* The resource needed is in use by another operation (the native audio device
 * or session is running a job, or an install is running and a library change
 * is refused). Retrying once that job finishes can succeed, unlike
 * TS_ERR_OPEN. */
#define TS_ERR_BUSY 8

/* ---- streaming event kinds ---- */

/* Prefill progress. `a` is prompt tokens done, `b` the total. `text` empty. */
#define TS_EVENT_PREFILL 0
/* Visible reply text. Accumulate THIS as the assistant turn. */
#define TS_EVENT_CONTENT 1
/* The model's reasoning, already separated from the reply. Do NOT feed it
 * back as conversation history: Harmony's own convention drops prior-turn
 * analysis, and Qwen's template drops prior-turn <think> blocks, so sending
 * it back gives the model something it was never trained to read. */
#define TS_EVENT_REASONING 2
/* One parsed tool call, as a JSON object `{"id","name","arguments"}` in
 * `text` and the call's zero-based index within the turn in `a`. Fires only
 * for a function the caller offered by name in ts_generate's `tools` option.
 * `arguments` is an OBJECT (not a string of JSON text), and `id` is
 * "toolu_<n>" in emission order. */
#define TS_EVENT_TOOL 3
/* Terminal event, fired ONCE per successful ts_generate just before it
 * returns, after every other event of the turn. `text` is the stop reason
 * spelled exactly as result_json's `stopReason` field spells it
 * ("endOfTurn", "toolCalls", "eos", "stopString", "maxTokens",
 * "cancelled"); `a` is the generated token count and `b` the prompt token
 * count. NOT fired when the run fails: a non-zero return plus
 * ts_last_error remains the only error signal.
 *
 * A HOST MUST TREAT ANY KIND IT DOES NOT KNOW AS A NO-OP. New kinds are
 * appended by newer libraries and that is not a version break. */
#define TS_EVENT_FINISH 4

/* ---- install progress kinds ---- */

/* A human-readable stage line, on the calling thread. */
#define TS_INSTALL_STAGE 0
/* Byte progress. `done` of `total`. CALLED CONCURRENTLY, see ts_install. */
#define TS_INSTALL_BYTES 1

/* ---- handle ---- */

typedef struct TsSession TsSession;
typedef struct TsServer TsServer;
typedef struct TsImageSession TsImageSession;

/*
 * One streamed generation event.
 *
 * `text` is UTF-8 of length `len`. It is NOT NUL-terminated and is valid
 * ONLY for the duration of this call: copy it before returning.
 */
typedef void (*TsEventCallback)(void *userdata, int32_t kind,
                                const char *text, size_t len,
                                uint32_t a, uint32_t b);

/* Image progress callback kinds. For TS_IMAGE_EVENT_STAGE, `text` is one of
 * text_encoder, transformer, vae_decoder or png_encode, and `a`/`b` are the
 * completed and total stage units. TS_IMAGE_EVENT_FINISH is terminal. */
typedef void (*TsImageEventCallback)(void *userdata, int32_t kind,
                                     const char *text, size_t len,
                                     uint32_t a, uint32_t b);

#define TS_IMAGE_EVENT_STAGE 0
#define TS_IMAGE_EVENT_FINISH 1

/*
 * One install-progress event. `text`/`len` as above; `done` and `total` are
 * bytes for TS_INSTALL_BYTES and zero otherwise.
 */
typedef void (*TsInstallCallback)(void *userdata, int32_t kind,
                                  const char *text, size_t len,
                                  uint64_t done, uint64_t total);

/* Recommendation header-probe progress. Called on the recommending thread;
 * `done` is monotonic and `total` excludes standalone vision towers. */
typedef void (*TsRecommendCallback)(void *userdata,
                                    uint32_t done, uint32_t total);

/* ---- errors and strings ---- */

/*
 * Copies this thread's last error into `buf` as a NUL-terminated string.
 *
 * Returns the message's own length in bytes, excluding the NUL -- which is
 * NOT necessarily the number of bytes written, so a caller given a value
 * >= cap can allocate that much and call again. Pass buf = NULL to ask for
 * the length alone.
 */
size_t ts_last_error(char *buf, size_t cap);

/* Frees a string returned through a `char **`. NULL is a no-op. */
void ts_string_free(char *s);

/* ---- session lifecycle ---- */

/*
 * Opens a model and writes a handle to `*out`.
 *
 * `model_dir` is a path to a .gturbo directory OR an installed alias; an
 * existing directory always wins, so a bare name cannot silently run a
 * different model than the one named.
 *
 * `options_json` may be NULL or "{}". Recognised keys, all optional:
 *   maxContext        number | "auto" | null   (default auto)
 *   expertCacheSlots  number | "auto" | null   (default auto). A number must be
 *                       one of 8, 16, 24, 32, 48, 64, 96, 128 (the set is
 *                       foundation::runtime_config::ALLOWED_CACHE_SLOTS);
 *                       "auto" climbs through 8/16/24/32 only.
 *   expertResidency   "auto" | "streamed" | "mapped" | "resident" | null
 *                       (default auto). "auto" maps the routed experts only
 *                       when the minimum streamed cache cannot fit the
 *                       measured headroom, and picks "resident" (every expert
 *                       copied into GPU memory, routed on the GPU) on a family
 *                       with a resident flow when the resident weights, the
 *                       expert table and a 9 GiB reserve fit Metal's
 *                       recommended working set. The
 *                       mode the session ACTUALLY opened with is reported as
 *                       sessionInfo.expertResidency. A misspelling is refused
 *                       before the install is opened.
 *   expertSlotsWiring "auto" | "on" | "off" | null (default auto). Whether
 *                       the streamed expert slot cache is wired (mlock).
 *                       "auto" wires it, at twice the auto slot budget, on
 *                       qwen4_exp only, after checking the OS wire limit, and
 *                       opens an unwired cache at the usual budget when the
 *                       limit or the lock refuses. "on" wires any streamed
 *                       family and fails the open on a refused lock. The
 *                       environment variable TURBOSPARK_EXPERT_SLOTS_WIRED
 *                       (1, 0) overrides this. The outcome is reported as
 *                       sessionInfo.expertSlotsWiring.
 *   int4Strips        "auto" | "on" | "off" | null (default OFF). Whether a
 *                       dense Qwen install with a DFlash2 drafter open holds
 *                       its INT4 weights rearranged for that drafter. It makes
 *                       DFlash2 decode faster and turns the weights from a file
 *                       mapping into process memory of the same size, with a
 *                       longer open. "auto" does it when memory measured at
 *                       open leaves room and no rate cap keeps DFlash2 from
 *                       running. DFlash2 runs at temperature 0 only and the
 *                       temperature is not known at open, so a host whose turns
 *                       are sampled should send "off". The environment variable
 *                       TURBOSPARK_INT4_STRIPS (1, 0, auto) overrides this. The
 *                       outcome is reported as sessionInfo.int4Strips.
 *   moePrefillBank     boolean | null. Enables the experimental temporary expert
 *                       bank for eligible streamed Flash Next text sessions.
 *                       Null preserves TURBOSPARK_QWEN4_PREFILL.
 *   powerProfile      "performance" | "balanced" | "efficiency" | null
 *                       null ASKS THE OS, so Low Power Mode selects
 *                       efficiency. Name one explicitly when measuring.
 *   maxTokensPerSec   number | null
 *   speculation       "off" | "auto" | number | "<number>" | "adaptive" |
 *                       "adaptive:<N>" | null
 *                       (default auto). Resolved at OPEN, because that is
 *                       where the drafter's state is allocated. A NAMED
 *                       block that cannot be served fails this call; "auto"
 *                       that cannot be served opens and reports why in
 *                       sessionInfo.speculation.
 *                       "adaptive" is EXPERIMENTAL and step-drafter (MTP)
 *                       only: the round size moves between 2 and a cap N
 *                       (3..15, default 4) with the acceptance each round
 *                       saw. It is a named request like a number, so it
 *                       fails this call when it cannot be served, and
 *                       "auto" never picks it. The head is allocated at N.
 *   speculativeDrafter "auto" | "mtp" | "dflash" | "dflash2" | null
 *                       (default auto). "auto" ENABLES an MTP head and only
 *                       REPORTS a DFlash2 one, which is measured rather
 *                       than stylistic: DFlash2 reads 1.43-1.50x on code
 *                       and math and 0.96x throughput at +17.4% J/token on
 *                       PROSE, so it is opt-in. "dflash" is the family's
 *                       block drafter (on Inkling 2, DSpark when installed);
 *                       "dflash2" names DFlash2.
 *   loadGuard         "off" | "relaxed" | "balanced" | "strict" | number | null
 *                       How much of the machine may be committed. A NUMBER is
 *                       an absolute ceiling in BYTES on what the engine
 *                       ALLOCATES (slot cache + KV), not on the install's
 *                       size -- a large install streaming from disk is what
 *                       this engine is for. null means "relaxed", which is
 *                       what this ABI did before the key existed and what
 *                       every published footprint row was measured under.
 *   minAutoContext    number | null (default 0, meaning no floor)
 *                       Refuse to open when maxContext is automatic and
 *                       resolves below this many tokens. Says NOTHING about
 *                       an explicit maxContext: a caller naming a number has
 *                       decided how to spend their own machine.
 *   steering          string | null (path to .gguf control vector)
 *   steeringMode      "ablate" | "add" | "clamp" | "renorm" | null
 *   steeringScale     number | null (default 1.0)
 *   steeringLayers    "START:END" | null (0-based inclusive layer range)
 *   steeringTarget    number | null (for clamp mode, default 0.0)
 *   steeringGate      number | null (activation threshold >= 0, default 0.0)
 *   visionSidecar     string | null (path to a standalone vision-tower
 *                       sidecar install to attach to a text-only trunk, or
 *                       "auto" to resolve one from the installed store by
 *                       the trunk's own family and hidden size; with no
 *                       pairing tower the session stays text-only, and an
 *                       ambiguity refuses the open). null means use the
 *                       trunk's own tower, if it has one.
 *   kvBits            "off" | "2" | "3" | "3.5" | "4" | "6" | null
 *                       (default off, which is what every release before this
 *                       key existed produced byte for byte). TurboQuant
 *                       KV-cache quantization. "3.5" splits into K3/V4. An
 *                       unsupported family or head_dim REFUSES this call by
 *                       name rather than silently opening at FP16.
 *   prefixReuse       bool | null (default true). Continue each turn from the
 *                       previous turn's KV wherever the new render shares a
 *                       prefix with the old one. false prefills every turn in
 *                       full; use it for a session attached to the in-process
 *                       server (turbospark-server defaults reuse off because
 *                       one engine's cache is shared by every client), or to
 *                       measure a cold prefill. Reported back as
 *                       sessionInfo.prefixReuse.
 *   anePrefill        "auto" | "split" | "off" | "break" | null (default
 *                       auto). The ANE+Steel prefill split for dense Qwen;
 *                       auto enables it on Apple Silicon M4 or newer and
 *                       degrades to Steel otherwise. A misspelling is refused.
 *                       The resolved outcome is reported as
 *                       sessionInfo.anePrefill.
 *   anePrefillDir     string | null. Directory to load compiled ANE prefill
 *                       programs from.
 *
 * Opening is expensive: it maps gigabytes and compiles Metal pipelines.
 * Open once and keep the handle.
 */
int32_t ts_session_open(const char *model_dir, const char *options_json,
                        TsSession **out);

/*
 * Closes a session. NULL is a no-op.
 *
 * Must NOT be called while a generation is in flight on another thread.
 */
void ts_session_close(TsSession *s);

/*
 * Asks the in-flight generation to stop. Safe from any thread; never blocks.
 *
 * The flag is cleared when ts_generate() or ts_humanize() is entered, before
 * the call queues behind any other heavyweight job. A Stop pressed between
 * turns therefore does not cancel the next one, while a Stop pressed during
 * that queue wait does. A cancelled run is NOT an
 * error: ts_generate returns TS_OK with stopReason "cancelled" and whatever
 * text had been produced, and the KV cache describes itself honestly, so the
 * conversation can continue from the partial turn.
 */
void ts_session_cancel(const TsSession *s);

/*
 * Frees the vision tower's open resources on this session (vision memory
 * sidecar): the streamer slots or mapped-residency buffer, the position
 * table, and -- when a sidecar is attached -- its own separate resident
 * weights and mapping. A session that will never see another image can give
 * all of that back without closing the whole session.
 *
 * Takes the SAME engine lock a generation turn holds for its whole
 * duration, so it must not be called concurrently with ts_generate() on the
 * same session (both already serialize through that lock; this simply
 * queues behind an in-flight turn rather than racing it).
 *
 * Does NOT forget an attached visionSidecar directory and does NOT change
 * ts_session_info_json()'s "vision" block, which is resolved once at open
 * from the install's own declaration -- releasing frees OPEN RESOURCES,
 * never the declared CAPABILITY or the sidecar ATTACHMENT. The next image
 * sent through ts_generate() reopens the tower exactly as the first one
 * did, from the attached sidecar if there is one or from this install if
 * not.
 *
 * Returns TS_OK if resources were freed (or there were none to free --
 * releasing a session whose tower is already closed, or whose install
 * declares no vision tower at all, is a harmless no-op). Returns
 * TS_ERR_UNSUPPORTED on a session that has no tower to release in the first
 * place: a scripted test session, or any session on a non-macOS build.
 */
int32_t ts_session_release_vision(const TsSession *s);

/* ---- tokenizer without a session ---- */

/*
 * A tokenizer opened on its own. ts_session_open maps gigabytes and compiles
 * pipelines; this reads only the tokenizer files, so a context meter or a
 * prompt-budget preview can count tokens before any model is loaded.
 *
 * Text-level calls only. Rendering a conversation (ts_session_render_prompt)
 * and fitting a window (ts_session_fit_window_json) need the family and
 * dialect the engine resolves at open, and stay on the session.
 */
typedef struct TsTokenizer TsTokenizer;

/* Opens the tokenizer of a .gturbo directory or installed alias (an existing
 * directory wins over an alias, as in ts_session_open). */
int32_t ts_tokenizer_open(const char *model_dir, TsTokenizer **out);
/* Closes a tokenizer. NULL is a no-op. */
void ts_tokenizer_close(TsTokenizer *tokenizer);
/* The token count of a raw string. */
int32_t ts_tokenizer_count_text_tokens(const TsTokenizer *tokenizer,
                                       const char *text, bool add_special,
                                       uint32_t *out_count);
/* A raw string as a JSON array of token ids. Free with ts_string_free. */
int32_t ts_tokenizer_tokenize_json(const TsTokenizer *tokenizer,
                                   const char *text, bool add_special,
                                   char **out);
/* A JSON array of token ids back to text. Free with ts_string_free. */
int32_t ts_tokenizer_detokenize_json(const TsTokenizer *tokenizer,
                                     const char *tokens_json,
                                     bool skip_special, char **out);

/* ---- native image generation ---- */

/* Opens a verified image install. This is a separate handle from TsSession:
 * image generation has its own backend and output lifetime. */
int32_t ts_image_session_open(const char *model_dir, TsImageSession **out);

/* Closes an image session. Do not call while ts_image_generate is running. */
void ts_image_session_close(TsImageSession *s);

/* Requests cancellation without blocking behind image work.
 *
 * UNLIKE ts_session_cancel, a cancel that arrives BEFORE ts_image_generate
 * starts is lost: each generate installs a fresh cancellation token, so only
 * a cancel issued while one is running stops it. A host that wants "cancel
 * the next one" has to track that itself. */
void ts_image_session_cancel(const TsImageSession *s);

/* Generates one PNG. options_json is `{ "prompt", "seed", "width",
 * "height", "steps" }`; width and height default to 1024 and accept sides
 * from 512 through 1024 in multiples of 16, with at most 1024x1024 pixels.
 * Steps default to 9. On success metadata_json is an owned JSON string released by
 * ts_string_free. A completed result has status "completed" and a PNG; a
 * canceled result has status "cancelled" and a zero-length PNG. */
int32_t ts_image_generate(const TsImageSession *s, const char *options_json,
                          TsImageEventCallback cb, void *userdata,
                          uint8_t **out_png, size_t *out_png_len,
                          char **out_metadata_json);

/* Frees the byte buffer returned by ts_image_generate. bytes and len must be
 * exactly the out_png and out_png_len pair from one call, passed once: the
 * length rebuilds the allocation and cannot be validated here. NULL is a no-op. */
void ts_image_buffer_free(uint8_t *bytes, size_t len);

/* ---- introspection ---- */

/*
 * Everything resolved at open, as JSON:
 *
 *   { "modelPath", "family", "maxContext", "trainedContext",
 *     "pastTrainedContext", "expertCacheSlots", "vocabSize", "dialect",
 *     "reasoningSupport", "reasoningLevels",
 *     "steering": { "active", "supported", "reason", "mode", "scale",
 *                   "summary" },
 *     "toolCalling": { "native", "reason" },
 *     "speculation": { "block", "adaptive", "drafter", "reason" },
 *     "vision": { "active", "imageTokenId", "reason", "source",
 *                 "sidecarPath" },
 *     "kvBits", "prefixReuse", "prefixRewind",
 *     "specialTokens": { "bosId", "eosId", "padId", "endOfTurnId",
 *                       "stopTokenIds", "thinkStartId", "thinkEndId" } }
 *
 * maxContext and expertCacheSlots are the RESOLVED values, never what was
 * asked for: under "auto" the request carries no number, and the KV cache
 * has already been allocated at the resolved one. Neither a throughput nor a
 * footprint figure is readable without the slot count beside it.
 *
 * reasoningSupport is "level" | "toggleOnly" | "none" and says what KIND of
 * control is meaningful: disable the picker on "none", and on "toggleOnly"
 * present it as an on/off switch, since asking for a level there turns
 * thinking on and sets no level.
 *
 * reasoningLevels is WHAT TO PUT IN THAT CONTROL, ascending. Build the menu
 * from it and from nothing else. The set belongs to the checkpoint and cannot
 * be derived from the family: Qwen 3.8 answers ["off","low","medium","xhigh"]
 * and RAISES on "high", while Muse Glimmer 1.5 answers
 * ["low","medium","high","xhigh"]. "off" is absent when the template cannot
 * stop thinking: it still renders there, at the template's default level.
 * Offering any other absent level fails the turn with the template's own error
 * message. Levels that
 * render the same prompt are already collapsed, so a "toggleOnly" checkpoint
 * answers exactly two entries and a "none" one answers ["off"]; that second
 * entry is "low" by POSITION and is not a label to print.
 *
 * prefixRewind is true when a prompt that shares only the start of the
 * previous one still reuses that part. When false, an unrelated request on
 * this session makes the next turn of a conversation prefill from zero.
 *
 * steering.active is true when a control vector is loaded on this session.
 * steering.summary holds a human-readable one-line description of the edit.
 *
 * steering.supported IS A DIFFERENT QUESTION FROM steering.active, and it is
 * the one to gate a control on. active says a vector is running; supported
 * says one COULD be. ts_session_open() REFUSES a control vector on a family
 * whose decode flow does not dispatch the edit, so a host that offers the
 * knob against such an install offers one whose only outcome is a failed
 * load. steering.reason carries the refusal's own wording when supported is
 * false, and is null when it is true. An unsteered session on a family that
 * steers answers { active: false, supported: true, reason: null }.
 *
 * toolCalling.native says whether THIS CHECKPOINT'S OWN MARKUP carries tool
 * calls the engine parses, i.e. whether a call can arrive already framed.
 *
 * IT IS NOT "TOOLS DO NOT WORK", AND HIDING A TOOL CONTROL ON IT IS THE WRONG
 * READING. A model on a dialect with no tool markup can still be prompted
 * into emitting a call as ordinary prose, and recovering exactly that is what
 * a guardrail rescue is for -- so native:false marks the case a rescue helps
 * MOST, not a case to refuse. Report it; do not gate on it. toolCalling.reason
 * names the dialect, and for one checkpoint family names markup that exists
 * and has no parser (calls are reported as reasoning there rather than handed
 * over).
 *
 * speculation.block is the resolved block size, or null when this session
 * does not draft ahead; that null IS the "is it on" test, and drafter
 * ("mtp" | "dflash" | "dflash2") is non-null exactly when block is. speculation.reason
 * says why it is off when a caller might have expected otherwise, and is
 * null both when they asked for "off" and when it is on. speculation.adaptive
 * is true when block is the CAP of adaptive depth rather than a fixed round
 * size, and is always false while block is null.
 *
 * vision.active MEANS "AN IMAGE WOULD BE SERVED", NOT "A TOWER EXISTS", and
 * a host must gate its attach control on it rather than on the family name.
 * An install can carry a tower and still refuse every image -- the pixel
 * budget is read from the checkpoint's own preprocessor_config.json and has
 * no default worth falling back to, so an install streamed without that
 * sidecar reports active false with the reason in vision.reason. reason is
 * non-null exactly in that case, which is the only one a caller can act on.
 *
 * vision.source is "install" when this session's tower (if any) comes from
 * the trunk's own directory, or "sidecar" when visionSidecar attached a
 * standalone tower instead (vision memory sidecar). It is null exactly when
 * no tower is present at all, i.e. the same case that leaves imageTokenId
 * null; when a tower IS present it is set on both the active and the
 * refused branches, so a host can say WHICH tower failed to serve an image.
 * vision.sidecarPath is the attached directory, present only when source is
 * "sidecar". vision.maxPixels is the RESOLVED pixel ceiling an image is
 * preprocessed against: the checkpoint's own declared maximum, or a smaller
 * value this session's loadGuard tier and committed memory could afford. It
 * is null exactly when vision.active is false.
 *
 * expertResidency is the residency mode the session opened with ("streamed",
 * "mapped" or "resident"), and expertCacheSlots the RESOLVED slot count: read both
 * before quoting any throughput or footprint, because one install differs by
 * 44.2 against 51.2 tok/s across slot counts.
 *
 * expertSlotsWiring is {requested, active, wiredBytes, reason}: the request
 * the open used, whether the slot cache is wired, the bytes wired, and why it
 * is not (null when it is). An auto request that fell back says why here.
 *
 * int4Strips is {requested, active, reason}: the request the open used,
 * whether the INT4 weights are rearranged, and why not (null when they are).
 *
 * moePrefillBankSupported and moePrefillBankEnabled describe the session's
 * configuration. Each prompt still needs to pass memory admission.
 *
 * A NON-NULL BLOCK IS A STATEMENT ABOUT THE SESSION, NOT THE NEXT TURN.
 * The mtp drafter speculates at any temperature (a sampled round is exact
 * rejection sampling). A block drafter ("dflash", "dflash2") speculates only
 * at temperature 0, so on one a sampled turn decodes sequentially whatever
 * this says -- silently, and by design: this binding's own sampling default
 * is 0.2, so a per-turn warning would fire on the normal case. A turn under
 * active rate control (maxTokensPerSec, or a power profile that paces or
 * steps) decodes sequentially on either drafter.
 *
 * kvBits is the RESOLVED "off" | "2" | "3" | "4" | "6" | "3.5 (K3/V4)", and unlike
 * speculation there is no auto-detect to report here: a named width either
 * opens this session or ts_session_open() fails, so what a caller asked for
 * and what this session runs at are always the same value.
 *
 * anePrefill is the RESOLVED ANE+Steel prefill split:
 *   { "active": bool, "mode": "split" | "off" | "break", "supported": bool,
 *     "reason": null | "...", "programsDir": null | "..." }
 * "reason" says why `supported` is false or the split is inactive.
 */
int32_t ts_session_info_json(const TsSession *s, char **out);

/*
 * The decode phase breakdown, as JSON. See wire::PhaseReport.
 *
 * Cumulative over every forward pass the session has served, PREFILL
 * INCLUDED, so a per-call number is an average over the whole context range
 * rather than a number at the current context. The buckets also cover the
 * inside of the forward pass only: the sampler and the detokenizer run after
 * it returns and appear in none of them.
 */
int32_t ts_session_phases_json(const TsSession *s, char **out);

/*
 * This process's peak physical footprint in bytes, or 0 where unavailable.
 *
 * The same mach counter every published memory figure for this engine is
 * measured with. What it counts differs by install shape: on a streamed MoE
 * model the mapped weights ARE counted, on a dense one they are not, so read
 * it beside the context window rather than comparing across families.
 */
uint64_t ts_peak_footprint_bytes(void);

/*
 * The ABI revision of the LIBRARY, to compare against TS_ABI_VERSION above.
 * Equal means the staged header and archive came from the same build of this
 * contract. Cannot fail.
 */
uint32_t ts_abi_version(void);

/*
 * Build information for a diagnostics pane or a bug report, as JSON:
 *
 *   { "abiVersion": 2, "version": "0.2.0", "debugAssertions": false }
 *
 * `version` is the turbospark-ffi crate version. `debugAssertions` is true in
 * an unoptimized build, whose timings must not be quoted as performance.
 */
int32_t ts_build_info_json(char **out);

/*
 * Hardware and power telemetry for this machine, as JSON:
 *   { "physicalMemoryBytes", "recommendedWorkingSetBytes", "chip",
 *     "lowPowerMode", "thermalLevel", "memoryPressure" }
 *
 * "memoryPressure" is "normal" | "warn" | "critical", the kernel's own
 * verdict. POLLED HERE UNCONDITIONALLY, unlike the decode loop's own probe,
 * which follows the power profile: a session running the default
 * "performance" profile watches nothing, so the "peakMemoryPressure" on a
 * generation result is the ABSENCE of a reading rather than a report that
 * memory was fine. A status panel should read this call.
 */
int32_t ts_system_info_json(char **out);

/* ---- generative UI cards (OpenUI Lang) ----
 *
 * Model-free and session-free. The component library (Card, Stack, Text,
 * Slider, Stepper, Toggle, Picker, Table, Bars, Bar, Button) is compiled in,
 * so the prompt and the validator cannot drift apart. Nothing here fetches,
 * calls a tool or runs an action: actions come back as data.
 */

/*
 * The system prompt section that teaches a model the card components.
 * Tool calls (Query, Mutation, @Run) are off in it.
 */
int32_t ts_genui_system_prompt(char **out);

/*
 * Parses, validates and evaluates an OpenUI Lang program (a fence body, or a
 * whole reply: fences are extracted) and writes the card JSON:
 *
 *   { "root": {"type": "Card", "props": {...}} | null,
 *     "errors": [LangError...], "unresolved": [...], "orphans": [...],
 *     "incomplete": bool, "state": { "$name": value, ... } }
 *
 * `is_final` is false while the text is still streaming: errors that depend on
 * the end of the text are held back. `state_json` is null, empty, or a JSON
 * object (at most 64 KiB) of `$name` values the person set; only names the
 * program declares or reads are applied. Error `message` and `hint` fields
 * are written for the model, never shown to the person.
 * TS_ERR_INVALID_ARGUMENT for a null `text` or a bad `state_json`.
 */
int32_t ts_genui_render(const char *text, bool is_final,
                        const char *state_json, char **out);

/*
 * The `ui` cards: 24 components named and ordered as in OpenUI's Intelligent
 * UI library (Col, Row, Box, Grid, Card, Divider, Spacer, Title, Text,
 * Caption, Badge, List, Markdown, Quote, Code, Button, Input, Select,
 * SegmentedControl, Slider, Checkbox, RadioGroup, Table, Chart), with math,
 * format, date and list functions. The two functions above keep the older
 * library for `openui-lang` fences in saved chats.
 *
 * `env_json` is null, empty, or the person's clock and time zone for the date
 * functions: { "nowMs": n, "offsets": [[fromMs, minutesEastOfUTC], ...] },
 * offsets oldest first. Without it those functions give null and an error.
 */
int32_t ts_genui_cards_system_prompt(char **out);

/*
 * As `ts_genui_render`, with the `ui` library. The JSON also has
 * "diagnostics": [{ "code", "severity", "statementId"?, "text", "message",
 * "hint"? }], what the parser dropped or cut without an error.
 */
int32_t ts_genui_cards_render(const char *text, bool is_final,
                              const char *state_json, const char *env_json,
                              char **out);

/*
 * The user message that asks a model to fix its finished card, or "" when
 * nothing is wrong. Written for the model, never shown to the person.
 */
int32_t ts_genui_cards_repair_prompt(const char *text, const char *env_json,
                                     char **out);

/*
 * The card after the model's answer to that message (the changed statements
 * or the whole program, fences allowed), or "" when the answer is no better:
 * a repair is used only if it draws and has strictly fewer problems.
 */
int32_t ts_genui_cards_apply_repair(const char *text, const char *reply,
                                    const char *env_json, char **out);

/* ---- generation ---- */

/*
 * Evaluates the exact prompt token count of `messages_json` using the
 * session's chat template and tokenizer, without running generation.
 *
 * `reasoning` is "off"|"low"|"medium"|"high"|"xhigh" (or NULL for "off").
 * Writes token count to `*out_count`.
 */
int32_t ts_session_count_tokens(const TsSession *s, const char *messages_json,
                                const char *reasoning, uint32_t *out_count);

/*
 * ts_session_count_tokens with the functions a turn will OFFER counted in.
 * `tools_json` is the array ts_generate's `tools` option takes
 * ([{"name","description","parameters"}]); NULL, "" or "[]" is no tools, and
 * the same validation applies (an empty or repeated name, or `parameters` that
 * is not an object, is refused). The definitions are rendered into the prompt
 * by the checkpoint's own template and can run to thousands of tokens, which a
 * count that ignored them would miss. A checkpoint with no chat template
 * refuses a non-empty list by name, as ts_generate does.
 */
int32_t ts_session_count_tokens_with_tools(const TsSession *s,
                                           const char *messages_json,
                                           const char *reasoning,
                                           const char *tools_json,
                                           uint32_t *out_count);

/*
 * Formats a conversation transcript into raw prompt text using the session's
 * chat template and reasoning effort setting.
 *
 * `messages_json` is [{"role":"user","content":"..."}].
 * `reasoning` is "off"|"low"|"medium"|"high"|"xhigh" (or NULL for "off").
 * Writes formatted prompt string to `*out_prompt`.
 */
int32_t ts_session_render_prompt(const TsSession *s, const char *messages_json,
                                 const char *reasoning, char **out_prompt);

/*
 * Tokenizes raw text into a JSON array of integer token IDs using the session tokenizer.
 * `add_special` indicates whether special tokens (such as BOS) should be added.
 * Writes JSON array of integers to `*out`.
 */
int32_t ts_session_tokenize_json(const TsSession *s, const char *text,
                                 bool add_special, char **out);

/*
 * Detokenizes a JSON array of integer token IDs into text using the session tokenizer.
 * `skip_special` indicates whether special tokens (BOS/EOS/turn markers) are stripped.
 * Writes decoded text string to `*out`.
 */
int32_t ts_session_detokenize_json(const TsSession *s, const char *tokens_json,
                                   bool skip_special, char **out);

/*
 * Evaluates the token count of a raw text string using the session's tokenizer.
 * `add_special` indicates whether special tokens (such as BOS) should be added.
 * Writes token count to `*out_count`.
 */
int32_t ts_session_count_text_tokens(const TsSession *s, const char *text,
                                     bool add_special, uint32_t *out_count);

/*
 * Fits a conversation transcript into a context token budget by pruning older
 * turns (preserving optional leading system/developer instruction and newest turn),
 * using the checkpoint's chat template and tokenizer.
 *
 * `messages_json` is [{"role":"user","content":"..."}].
 * `reasoning` is "off"|"low"|"medium"|"high"|"xhigh" (or NULL for "off").
 * `max_tokens` is the context budget limit (0 means session's resolved max_context).
 *
 * Writes JSON result to `*out`:
 *   { "retained": [...], "measuredTokens": 120, "removedTurnCount": 1, "hasRoomForGeneration": true }
 *
 * measuredTokens IS A FLOOR ON A CONVERSATION CARRYING IMAGES, NOT A COUNT.
 * This renders the template and encodes it, and the template emits ONE
 * marker per image whatever the picture's size; the expansion to that page's
 * merged-token count happens later, inside ts_generate's splice, and needs
 * the preprocessed grid. So an image turn is undercounted by roughly a
 * page's worth of positions, and a conversation this call says fits can
 * still be refused by ts_generate with a context-overflow error naming both
 * numbers. Loud rather than silent, but worth knowing before trusting the
 * fit. ts_session_count_tokens has the same property for the same reason.
 *
 * When the turns left after trimming cannot be rendered (a template that needs
 * a user turn, for example), hasRoomForGeneration is false and measuredTokens
 * is the count of the last conversation that did render. A conversation no
 * trimming can render fails with TS_ERR_GENERATE and the template's reason.
 */
int32_t ts_session_fit_window_json(const TsSession *s, const char *messages_json,
                                   const char *reasoning, uint32_t max_tokens,
                                   char **out);

/*
 * ts_session_fit_window_json measuring every candidate prompt WITH the offered
 * functions rendered in (see ts_session_count_tokens_with_tools), so the turns
 * kept are the turns that fit beside the tool definitions. `tools_json` as
 * there; NULL or "[]" behaves exactly like ts_session_fit_window_json.
 */
int32_t ts_session_fit_window_with_tools_json(const TsSession *s,
                                              const char *messages_json,
                                              const char *reasoning,
                                              const char *tools_json,
                                              uint32_t max_tokens, char **out);

/*
 * Generates one assistant turn. Blocks for the whole turn.
 *
 * `messages_json` is [{"role":"user","content":"..."}], rendered through the
 * checkpoint's own chat template. Roles: system, developer, user, assistant,
 * tool.
 *
 * IMAGES. "content" also accepts an ORDERED array of parts, which is how a
 * caller sends a picture:
 *
 *   { "role": "user", "content": [
 *       { "type": "image", "path": "/abs/page.png" },
 *       { "type": "text",  "text": "Transcribe this." } ] }
 *
 * An image part carries EXACTLY ONE of "path" (a file this process can read)
 * or "base64" (a bare payload, or a full "data:<media>;base64,<data>" URL).
 * Both or neither is an error rather than a precedence rule. A bare string
 * "content" behaves exactly as it always has, byte for byte.
 *
 * ORDER IS LOAD-BEARING: the template renders one marker per image and the
 * nth image is injected at the nth marker, so a caller that reorders the
 * parts pairs each picture with the wrong span -- fluently, with no error.
 * PREPEND rather than append to match the reference processor, which builds
 * [image, text]; appending moves every position past the image.
 *
 * Refused BY NAME when sessionInfo.vision.active is false. Check that field
 * before offering the caller a way to attach one: an install can carry a
 * tower and still refuse every image (see the field's own note).
 *
 * `options_json` may be NULL or "{}". Recognised keys, with the defaults the
 * CLI uses:
 *   maxNewTokens 512, temperature 0.2, topK 64, topP 0.95,
 *   repetitionPenalty 1.0, minP 0.0, presencePenalty 0.0,
 *   frequencyPenalty 0.0, seed null, stop [], stopTokens [], reasoning "off"
 *
 * `tools` is an array of functions the model may call this turn:
 *   [{"name": "get_weather", "description": "...", "parameters": {JSON Schema}}]
 * Absent or empty renders and decodes exactly as before. Offering tools
 * renders through the checkpoint's own chat_template.jinja (the only renderer
 * that can express them), so a checkpoint that ships none refuses the turn by
 * name, and the definitions COUNT TOWARD THE PROMPT, which can be thousands of
 * tokens for a full tool set. ts_session_count_tokens and
 * ts_session_fit_window_json do not see them; use the _with_tools variants,
 * which take the same array, to budget for them.
 * Calls are parsed only in the checkpoint's NATIVE markup
 * (sessionInfo.toolCalling.native) and only for a function offered here; a
 * call to anything else is plain text. An empty or repeated name, or a
 * `parameters` that is not a JSON object, is refused before any decoding.
 *
 * To answer a call, append the assistant turn and the tool's result and
 * generate again. An assistant message carries "toolCalls": [{"id","name",
 * "arguments"}] (arguments an object, or a string of JSON text) and a tool
 * message carries "role": "tool", "toolCallId" (the call's id) and "name".
 * Keep the ids the engine returned: the Gemma template resolves a tool
 * turn's function name by matching them and renders "unknown" otherwise.
 *
 * `minP` is a truncation threshold in [0, 1); 0 disables it. `presencePenalty`
 * and `frequencyPenalty` are OpenAI-style and must lie in [-2, 2]. A value
 * outside its range is refused by name before any decoding starts.
 *
 * `reasoning` is "off"|"low"|"medium"|"high"|"xhigh". THE ACCEPTED SET IS
 * THE CHECKPOINT'S: a level its template rejects comes back as an error
 * naming the level (Qwen 3.8 rejects "high"; its top setting is "xhigh").
 *
 * `cb` may be NULL, in which case nothing streams and the whole turn arrives
 * in `*result_json`:
 *
 *   { "promptTokens", "newTokens", "reusedPrefixTokens", "prefillSeconds",
 *     "decodeSeconds", "stopReason", "toolCalls", "tokensPerSecond",
 *     "content", "reasoning", "peakMemoryPressure" }
 *
 * stopReason is endOfTurn | toolCalls | eos | stopString | maxTokens |
 * cancelled. tokensPerSecond is null when no decoding happened, so a caller
 * cannot plot a rate that was never measured.
 *
 * reusedPrefixTokens counts how many promptTokens continued from the previous
 * turn's KV instead of being re-prefilled; 0 on a first turn or a diverged
 * render, never an error.
 *
 * toolCalls is an array of {"id","name","arguments"} rows, in emission order,
 * and is empty unless `tools` was offered and the model called one. A turn
 * that produced a parsed call reports stopReason "toolCalls" whichever token
 * closed it (ChatML and DeepSeek end such a turn in "endOfTurn"), so a host's
 * tool loop can key on that one value. "cancelled" is the exception: a Stop
 * press is never reported as a request to run a tool.
 *
 * peakMemoryPressure is "normal" | "warn" | "critical", the worst seen while
 * this turn decoded -- and "normal" when nothing was watching, which is the
 * default (the in-loop probe follows the power profile). Read
 * ts_system_info_json for the machine's current state.
 */
int32_t ts_generate(const TsSession *s, const char *messages_json,
                    const char *options_json, TsEventCallback cb,
                    void *userdata, char **result_json);

/*
 * Rewrites a draft with the humanizer model (alias "humanizer-12b") so it
 * reads like a person wrote it. Blocks for the whole rewrite; call it from a
 * background thread, exactly as ts_generate().
 *
 * The model is a RAW-COMPLETION rewriter, not a chat model, so this is NOT
 * ts_generate with a prompt: the byte-exact instruction wrapper, the model's
 * own sampling recipe (temperature 1.0, top_p 0.95, top_k off) and an
 * EOS-only stop are applied inside the library and cannot be set from here.
 * Open the session with maxContext 8192, the model's window.
 *
 * `draft` is the plain text to rewrite (required, non-blank). `options_json`
 * may be NULL or "{}" and accepts ONLY:
 *   maxNewTokens  integer. The output budget. Absent takes about 2.5x the
 *                   draft's tokens, floored at 256 and capped at 2048; either
 *                   way it is clamped to what the 8,192 window leaves after
 *                   the wrapped prompt.
 *   seed          integer. Fixes the sampler's stream. Absent samples fresh,
 *                   so a repeat call is a new rewrite.
 * Any other key (temperature, topK, stop, ...) fails the call with TS_ERR_JSON
 * naming it, rather than being ignored into the recipe.
 *
 * `cb` streams like ts_generate's: TS_EVENT_PREFILL, then TS_EVENT_CONTENT
 * carrying the rewrite, then TS_EVENT_FINISH. `*result_json` is
 * ts_generate's result object with one more field, `audit`:
 *
 *   "audit": { "droppedNumbers": [...], "inventedNumbers": [...],
 *              "languageDrift": bool, "reuseRatio": number,
 *              "reuseFlagged": bool, "warnings": [...] }
 *
 * The rewrite is `content`. The audit points a proofreader at the likely
 * fact slips (digit runs the rewrite dropped or invented, a switch of
 * script, verbatim reuse of the draft); every field is a WARNING, never a
 * correction. `warnings` is the same findings pre-rendered in English, empty
 * when the rewrite is clean.
 *
 * ts_session_cancel() ends the call with TS_OK and stopReason "cancelled".
 * It does not check which model the session holds: on a chat model this
 * produces fluent nonsense, not an error.
 */
int32_t ts_humanize(const TsSession *s, const char *draft,
                    const char *options_json, TsEventCallback cb,
                    void *userdata, char **result_json);

/*
 * Converts one image to SVG with Unlimited-SVG (alias "unlimited-svg", opened
 * with the "unlimited-svg-vision-tower" sidecar, whose installed processor
 * config must run the 2048 px view). Blocks for the whole conversion; call it
 * from a background thread, exactly as ts_generate().
 *
 * The model takes a fixed raw prompt ("<image> SVG:", no chat template),
 * built inside the library. A session whose tower is missing or runs another
 * view size fails the call by name.
 *
 * `image_json` is one image part: {"type":"image","path":"..."} or
 * {"type":"image","base64":"..."} (a data: URL is accepted). Transparency is
 * dropped by the decoder, so flatten onto white first. `options_json` may be
 * NULL or "{}" and accepts ONLY:
 *   maxNewTokens  integer, at most 30000 (the default), clamped to the room
 *                   the 1,059-token prompt leaves in the session's context.
 *   temperature   number, default 0 (greedy). 0 to 0.3 for diagrams and
 *                   icons, 0.5 to 0.8 for photos.
 *   seed          integer.
 * Any other key fails the call with TS_ERR_JSON naming it.
 *
 * `cb` streams like ts_generate's. `*result_json` is ts_generate's result
 * object with two more fields:
 *
 *   "svg": "<svg ...>...</svg>" or null   the first complete svg element
 *   "unsafeReasons": [...]                why svg must not be rendered
 *
 * The output is untrusted markup. Never render or save `svg` as an image when
 * `unsafeReasons` is non-empty (script, foreignObject, event handlers,
 * external or javascript: references, DTDs, character references); show the
 * raw text instead.
 *
 * ts_session_cancel() ends the call with TS_OK and stopReason "cancelled".
 */
int32_t ts_vectorize(const TsSession *s, const char *image_json,
                     const char *options_json, TsEventCallback cb,
                     void *userdata, char **result_json);

/* ---- in-process HTTP server ---- */

/*
 * Starts an in-process HTTP server sharing ALREADY-OPEN models, and writes a
 * handle to `*out`. Serves the same routes turbospark-server does:
 * GET /health, POST /v1/chat/completions, POST /v1/completions,
 * POST /v1/responses, POST /v1/messages, POST /v1/messages/count_tokens,
 * GET /v1/models, GET /v1/models/{id}, and the Ollama-compatible
 * GET /api/tags, GET /api/version, POST /api/show, POST /api/chat,
 * POST /api/generate.
 *
 * `s` MAY BE NULL, meaning start with nothing attached. The server binds and
 * answers GET /health (reporting "state": "empty"); every generation route
 * returns 503 until ts_server_attach_session() adds a model. That is the
 * state a GUI starts a server in before its user has chosen what to load,
 * and passing a non-NULL `s` is exactly equivalent to starting NULL and
 * attaching immediately.
 *
 * `options_json` may be NULL or "{}". Recognised keys:
 *   host    loopback or Tailscale IPv4 string | null (default 127.0.0.1).
 *             Tailscale binding requires a nonempty apiKey.
 *   captureText bool (default false). Bounded raw HTTP body previews in
 *             info.traffic, memory only; excludes headers and API keys.
 *   port    number (default 0, meaning let the OS choose; read the port
 *             ACTUALLY bound back from ts_server_info_json)
 *   apiKey  string | null (default null, meaning NO AUTH AT ALL)
 *   guardrails
 *           "on" | "off" | null (default null, meaning the engine default,
 *             which is on). Any other string is an error rather than a
 *             silent fallback. PROCESS-LEVEL, matching
 *             `turbospark-server --guardrails`: a per-request field would let
 *             any client opt its own traffic out of the repair this
 *             deployment chose. Applies to every model attached to this
 *             server, including ones attached later.
 *   prefixReuse
 *           bool | null. Whether a request continues from the previous
 *             request's KV cache wherever the prompts agree, instead of
 *             re-prefilling the transcript (turbospark-server
 *             --prefix-reuse). null leaves each attached session's own
 *             open-time decision alone, and a bare session resolves to ON.
 *
 *             PROCESS-LEVEL, for the same reason guardrails is: a
 *             per-request field would let any client opt its own traffic out
 *             of the isolation this deployment chose. Once a server is
 *             attached, one engine's KV cache is reachable by every client
 *             of that server and is not partitioned by API key, so reuse
 *             can make a match against ANOTHER client's prompt observable
 *             through response timing. Pass false for a server with more
 *             than one client; true is for a single trusted client, which
 *             is the multi-turn shape the optimization is for. Applies to
 *             every model attached to this server, including ones attached
 *             later through ts_server_attach_session and ones a request
 *             opened (allowRequestModelLoad).
 *   embeddingModel
 *           string | null. An embedding model (.safetensors directory or
 *             alias) to attach at startup, enabling /v1/embeddings.
 *   hfEndpoint
 *           string | null. A Hugging Face mirror endpoint (for example
 *             https://hf-mirror.com) used by installs from this process.
 *   defaultSystem
 *           string | null. System prompt for requests that carry no system
 *             or developer message of their own (`turbospark-server --system`).
 *   defaultReasoning
 *           "off" | "low" | "medium" | "high" | "xhigh" | null. Reasoning
 *             effort when a request omits reasoning_effort.
 *   sttModels, ttsModels, musicModels
 *           [string]. Audio models (install directory or catalog alias) to
 *             attach at startup, as ts_server_attach_audio_model would. An
 *             entry that fails to attach fails the start.
 *   idleUnloadSeconds
 *           number | null. Detach a model after it has served no request for
 *             this many seconds, releasing its weights. null or 0 keeps every
 *             host-attached model resident (the default); a model an HTTP
 *             request opened (allowRequestModelLoad) is still released after
 *             30 idle minutes. See ts_server_set_idle_unload.
 *
 * UNAUTHENTICATED DOES NOT MEAN PRIVATE TO THIS PROCESS. This comment used to
 * say the socket was "reachable only by the process embedding it", which is
 * not a property a TCP socket can have: a loopback bind keeps it off the
 * network and reachable by EVERY process on the machine, so any local program
 * that can read or guess the port can drive the model. apiKey is the only
 * access control there is.
 *
 * THE SERVER OUTLIVES EVERY SESSION ATTACHED TO IT. It holds its own
 * reference to each underlying engine, so calling ts_session_close(s) after
 * this call frees only the caller's own handle -- the model stays resident
 * and the server keeps serving it until ts_server_detach_model() removes
 * that one, or ts_server_stop() releases them all. Do one of those if a
 * model should actually be freed.
 *
 * This server serves images on both endpoints when the serving session's
 * install carries a usable tower (see sessionInfo.vision.active), encoding
 * and generating under one lock exactly as the standalone binary does. A
 * request it cannot serve is refused by name rather than silently dropped.
 *
 * Blocks until the socket is bound (or binding fails), not until the first
 * request is served.
 */
int32_t ts_server_start(const TsSession *s, const char *options_json,
                        TsServer **out);

/*
 * Adds an open session's model to a RUNNING server, and writes the id
 * clients address it by to `*out` (the install directory's own name, the
 * same string ts_server_info_json reports in "models"). Free it with
 * ts_string_free.
 *
 * Takes effect immediately: no rebind, and no interruption to a request
 * already in flight on another model.
 *
 * REFUSES A DUPLICATE PUBLIC ID rather than renaming it. Every generative
 * session also advertises `claude-turbospark-<canonical-id>` through
 * GET /v1/models so Claude Code gateway discovery can select it. A canonical
 * id may not collide with another session's alias, and aliases may not
 * collide either. `ts_server_info_json` still reports canonical ids only,
 * which keeps the host's attach/detach bookkeeping stable.
 *
 * WHICH MODEL SERVES A REQUEST: an exact canonical id or discovery-alias
 * match wins. Failing that, if exactly ONE model is attached it serves the
 * request whatever name was
 * asked for -- which is what keeps a client sending its own default name
 * (Claude Code sends "claude-sonnet-4-6") working. With two or more
 * attached and no match, the request is a 404 naming what IS available.
 */
int32_t ts_server_attach_session(const TsServer *server, const TsSession *s,
                                 char **out);

/*
 * Adds an embedding model to a running server, enabling /v1/embeddings,
 * /api/embeddings, and /api/embed. model_path may be an install directory
 * containing config.json, model.safetensors, and tokenizer.json, or a model alias.
 *
 * Writes the assigned model id to *out (free with ts_string_free).
 */
int32_t ts_server_attach_embedding_model(const TsServer *server,
                                         const char *model_path,
                                         char **out);

/*
 * Removes a model from a running server by id, releasing the server's
 * reference to its engine.
 *
 * TS_OK when one was attached under `model_id`, TS_ERR_INVALID_ARGUMENT when
 * none was -- reported rather than silently succeeding, because at that
 * point the caller's own model list and the server's have gone out of step.
 * TS_ERR_BUSY when a request is still using the model: it stays attached and in
 * memory, so keep it listed and detach it again once the request has ended.
 */
int32_t ts_server_detach_model(const TsServer *server, const char *model_id);

/*
 * Sets how long an attached model may sit unused before the server detaches
 * it and releases its weights. `seconds` of 0 turns the sweep off for
 * host-attached models, which is the default; a model an HTTP request opened
 * (allowRequestModelLoad) is still released after 30 idle minutes. Takes
 * effect on the next 30 s sweep and applies to models
 * attached later too; a model with a request in flight is never detached.
 * The same value can be given up front as ts_server_start's
 * "idleUnloadSeconds" option. A detach by this sweep surfaces as a
 * modelDetached event, exactly like an explicit one.
 */
int32_t ts_server_set_idle_unload(const TsServer *server, uint64_t seconds);

/*
 * Signals the server to stop, blocks until its background thread has
 * actually exited, and frees the handle. NULL is a no-op.
 *
 * This is also what releases every attached model.
 */
void ts_server_stop(TsServer *server);

/*
 * { "port", "host", "modelId", "models", "authEnabled", "uptimeSeconds" }
 * as JSON.
 *
 * "port" is the port ACTUALLY bound, never the one requested: port 0 in
 * ts_server_start's options asks the OS to choose one, so this is the only
 * place that number is knowable.
 *
 * "host" is the IP ACTUALLY bound, from the same call, and is what a caller
 * should build a URL out of. It reads "127.0.0.1" today because that is what
 * this library binds; restating that literal instead of reading this field is
 * correct only for as long as that stays true, and cannot report the day it
 * does not.
 *
 * "models" is every attached CANONICAL id, in attachment order. GET
 * /v1/models reports each canonical id followed by its Claude discovery
 * alias, but those aliases are intentionally absent here so a host can
 * continue to detach by the id it attached. "modelId" is the FIRST of them
 * ("" when none), kept for a reader written when a server could serve only
 * one; on a two-model server it is half the truth, so show "models".
 *
 * "embeddingModels" is the subset of "models" that serves /v1/embeddings
 * (they stay in "models", since hosts detach by those ids).
 *
 * "imageModels" and "audioModels" are the attached image and audio model ids,
 * in the same canonical form as "models". "authEnabled" is whether an apiKey
 * is required. "traffic" carries the transport counters (and, when the server
 * was started with captureText, bounded body previews).
 *
 * "uptimeSeconds" is from a monotonic clock and is unaffected by the wall
 * clock moving under a long-running host.
 */
int32_t ts_server_info_json(const TsServer *server, char **out);

/*
 * Takes up to `max` buffered request events and writes
 * { "events": [...], "dropped": N } to `*out`. Free it with ts_string_free.
 *
 * DRAINING, NOT PEEKING: an event is returned exactly once. Poll this on a
 * timer and append what comes back to your own log.
 *
 * Each event is an object tagged by "kind":
 *   requestStarted  { id, atMs, method, path }
 *   requestRouted   { id, requested, served, stream }
 *   generated       { id, model, promptTokens, newTokens, prefillSeconds,
 *                     decodeSeconds, stopReason, reusedPrefixTokens,
 *                     sessionSlotEvicted }
 *   requestFinished { id, status, durationMs, error? }
 *   modelAttached   { atMs, model }
 *   modelDetached   { atMs, model }
 *
 * "reusedPrefixTokens" is how many leading prompt tokens the turn continued
 * from the previous request's KV instead of prefilling; 0 when prefix reuse
 * did not apply. "sessionSlotEvicted" is whether serving the turn evicted a
 * different conversation's still-usable state from the session pool. "error"
 * on requestFinished is present only for a request that failed, and carries
 * the engine's message.
 *
 * "id" ties the events of one request together. "requested" and "served"
 * differ whenever the single-model fallback fired, which is the common case
 * rather than an edge one.
 *
 * THERE IS NO TIME-TO-FIRST-TOKEN FIELD, and its absence is the honest
 * answer: nothing inside a generation can measure one, because a caller
 * means "request in, first token out" and that includes the wait behind the
 * one-generation-at-a-time lock. Subtract "prefillSeconds" +
 * "decodeSeconds" from requestFinished's "durationMs" to get that wait.
 *
 * A request the tool-call guardrails re-asked emits TWO "generated" events,
 * which is the useful reading rather than a duplicate: the retry is real
 * work the machine did.
 *
 * `max` bounds ONE call rather than the buffer -- anything over it stays
 * queued for the next poll, so a burst arrives late rather than being lost.
 * `max == 0` means no bound, which is what a host draining before shutdown
 * wants.
 *
 * "dropped" counts events discarded since the PREVIOUS poll, oldest first,
 * and is nonzero only for a host that stopped draining long enough to
 * overrun ~2,000 events. Show it: a silently lossy log is indistinguishable
 * from an idle server.
 */
int32_t ts_server_poll_events_json(const TsServer *server, uint32_t max,
                                   char **out);

/* One Swift-owned image model can be attached to the same authenticated
 * listener as text. Image events are drained by the host worker, which sends
 * a PNG or an error back by request id. A disconnect emits a cancel event. */
int32_t ts_server_attach_image_model(const TsServer *server, const char *model_id);
int32_t ts_server_detach_image_model(const TsServer *server);
int32_t ts_server_poll_image_events_json(const TsServer *server, uint32_t max,
                                          char **out);
int32_t ts_server_complete_image_request(const TsServer *server, uint64_t request_id,
                                         const uint8_t *png, size_t png_len,
                                         const char *error_message);

/* One Swift-owned audio speech / voice cloning model can be attached to the same
 * listener. Speech events are drained by the host worker, which sends PCM samples
 * or an error back by request id. A disconnect emits a cancel event. */
int32_t ts_server_attach_audio_speech_model(const TsServer *server, const char *model_id);
int32_t ts_server_detach_audio_speech_model(const TsServer *server);
int32_t ts_server_poll_audio_speech_events_json(const TsServer *server, uint32_t max,
                                                char **out);
int32_t ts_server_complete_audio_speech_request(const TsServer *server, uint64_t request_id,
                                                const float *pcm, size_t sample_count,
                                                uint32_t sample_rate, const char *error_message);

/* Registers an audio model (STT, TTS, or music) on the running server.
 * model_path can be an install directory or installed catalog alias.
 * task can be "stt", "tts", "music", or NULL/empty for automatic detection.
 * Writes the attached model id to *out. Free with ts_string_free. */
int32_t ts_server_attach_audio_model(const TsServer *server, const char *model_path,
                                     const char *task, char **out);

/* Detaches an audio model from the running server by id. */
int32_t ts_server_detach_audio_model(const TsServer *server, const char *model_id);

/* ---- model management (available on every platform) ---- */

/* Returns the active model store root. The caller owns the result. */
int32_t ts_store_root_get(char **out);

/* Sets the process-local model store root. NULL or an empty string restores
 * TURBOSPARK_HOME/HOME resolution. */
int32_t ts_store_root_set(const char *root);

/* The curated catalog as a JSON array, each row carrying "installed". */
int32_t ts_catalog_json(char **out);

/* What text models are installed, as a JSON array sorted by alias, from This
 * Mac and from every model library (see "model libraries" below). A model whose
 * library is not connected, or whose folder is gone, stays listed and says so:
 * filter it out where only a model that can be opened now makes sense. Each row
 * keeps every key it had before libraries, and gains, in snake_case:
 *   "library": the library's id, "internal" for This Mac, null for a model
 *     installed to a folder of the user's choosing ("custom");
 *   "library_name": its name (This Mac's is the English literal: localize it
 *     from "location_kind"; "unknown library" and "custom location" likewise);
 *   "install_id": "<library>:text/<alias>", the identity a move or a forget
 *     takes;
 *   "availability": "available", "not_connected" (its library's drive is not
 *     connected) or "missing" (connected, but the folder is gone, or its
 *     library is no longer listed);
 *   "location_kind": "internal", "library", "custom" or "unknown" (a library
 *     that is no longer listed). Never tell these from "library_name", which a
 *     drive can set to any text;
 *   "connect_name": the library, or for a custom folder the volume, to connect
 *     when "availability" is "not_connected", else null.
 * "path" is where the install is now for a model in a connected library, and
 * the last path recorded otherwise. Names come from a drive anyone could have
 * written, so truncate and escape them for display. Listing never fails for a
 * drive that is away. */
int32_t ts_installed_json(char **out);

/* What valid image-generation installs are present, from This Mac and from
 * every model library that is connected, as a JSON array sorted by alias.
 * Image installs are not recorded, so a library that is not connected simply
 * has none to list, without a warning or an error. Each row keeps every key it
 * had before libraries (the shape ts_image_installed_in_json also writes), and
 * gains, in camelCase:
 *   "library": the library's id, "internal" for This Mac;
 *   "libraryName": its name (raw, as for ts_installed_json);
 *   "installId": "<library>:image/<alias>".
 * A link on a drive is never followed: an install, its manifest or its image
 * folder that is a link is not listed. */
int32_t ts_image_installed_json(char **out);

/* Valid image-generation installs under a folder outside ~/.turbospark: the
 * folder and its immediate subdirectories, or one install bundle passed
 * directly. Read-only. Fails if `root` is not a directory. */
int32_t ts_image_installed_in_json(const char *root, char **out);

/* Deletes one valid image-generation install of This Mac by path or
 * unambiguous alias. It looks at This Mac only: an image in a model library
 * is "not installed" here, and is deleted by ts_image_delete_install. Refused
 * as busy while an install or a model move runs. */
int32_t ts_image_delete(const char *identifier);

/* The curated pinned image-generation sources, including Z-Image MLX rows. */
int32_t ts_image_catalog_json(char **out);

/*
 * Downloads and packs one curated image-generation source under the shared
 * image store. The callback uses TS_INSTALL_STAGE and TS_INSTALL_BYTES.
 * Like ts_install, this blocks until the complete install succeeds or fails.
 */
int32_t ts_image_install(const char *alias, TsInstallCallback cb, void *userdata,
                         char **result_json);

/*
 * ts_image_install into the library options_json names, {"library": "<id>"}
 * (see "model libraries" below; NULL means This Mac). The library's staging
 * folder holds the download and the build, and the install is published into
 * its "image" folder only when complete. Refusals: not_connected,
 * library_read_only, unknown_library and library_disconnected, as a code first
 * in ts_last_error(). The result keeps every key it had, and gains, in
 * camelCase like ts_image_installed_json rows:
 *   "library": the library's id, "internal" for This Mac;
 *   "libraryName": its name (raw);
 *   "installId": "<library>:image/<alias>".
 */
int32_t ts_image_install_with_options(const char *alias, const char *options_json,
                                      TsInstallCallback cb, void *userdata,
                                      char **result_json);

/*
 * Deletes an installed model of This Mac by alias: its directory, and its row
 * in ~/.turbospark. Returns TS_OK on success or TS_ERR_INVALID_ARGUMENT if not
 * installed ("unknown_install"). An alias says nothing of where an install is,
 * so an alias held by an install in a model library is refused with
 * "use_install_id" and nothing is deleted: delete it with
 * ts_model_delete_install. Refused as busy while an install or a model move
 * runs. A This Mac install is deleted only at its own folder (see below).
 */
int32_t ts_model_delete(const char *alias);

/* ---- model libraries (available on every platform) ----
 *
 * A library is a folder on a directly connected drive that holds model files.
 * "This Mac" is the implicit library at <store root>/models, id "internal",
 * and cannot be removed. The registry of libraries stays in the store root,
 * so unplugging a drive never takes it along.
 *
 * ERRORS. A refusal puts a stable lowercase code first in ts_last_error(),
 * "<code>: <human sentence>". Match the text before the first ':' and
 * localize it; the sentence is for logs, escaped and capped at 300
 * characters. Every refusal returns TS_ERR_INVALID_ARGUMENT, except busy.
 *   Location rules (add, import):  same_disk_as_home, network,
 *     small_file_limit, read_only, not_a_directory, nested, inside_home,
 *     unknown_volume (the drive cannot be identified).
 *   Libraries:  unknown_library, internal_library, not_connected, marker (a
 *     library marker that cannot be read or written), io.
 *   Installs (ts_model_forget):  not_connected, library_disconnected,
 *     library_read_only, home_only, io.
 *   Deletes (ts_model_delete_install, ts_image_delete_install, and the
 *     alias calls):  not_connected, library_read_only, unknown_install (the id
 *     names no recorded install, or no image folder), unknown_library (the
 *     id's library is not listed), io, busy, and for ts_model_delete alone
 *     use_install_id (the alias is held by an install in a library).
 *   Installs into a library (the _with_options calls below):  not_connected,
 *     library_read_only, library_disconnected, unknown_library, and
 *     alias_elsewhere (the alias and modality are already installed in This
 *     Mac or another library, so the install is moved instead; the
 *     sentence names where). home_only is reserved: no install entry point
 *     returns it today, because embedding and OCR installs take no
 *     destination.
 *     Every other failure of an install keeps its message with no code, as it
 *     had before libraries: TS_ERR_CANCELLED after ts_install_cancel, and for
 *     the rest TS_ERR_GENERATE (TS_ERR_INVALID_ARGUMENT for audio).
 *   Moves (ts_model_move):  not_connected (also a drive lost during the move),
 *     library_read_only, home_only, same_library, unknown_install,
 *     unknown_library, destination_taken, insufficient_space, verify_failed,
 *     free_space_unknown, io, and two with their own status: cancelled, with
 *     TS_ERR_CANCELLED, and busy. A refused, failed or cancelled move leaves
 *     the original where it was, listed and loadable, and no partial copy.
 *   Any change while an install or a move runs:  busy, with TS_ERR_BUSY.
 *     Nothing was changed. The check is made once, before the work, so it is
 *     not atomic against an install that begins afterwards: the host also stops
 *     queueing installs while it changes libraries. Listing and discovery are
 *     never refused.
 * A call that fails writes nothing to its out-parameter. A null out-parameter
 * is refused before anything changes.
 *
 * INSTALL DESTINATIONS. ts_install, ts_install_repo and ts_image_install
 * install into This Mac. Their _with_options variants (and
 * ts_audio_install_with_options) take an options_json of
 *   {"library": "<id>"}
 * where the id is the "id" that ts_libraries_json lists for the library, not
 * its name. An absent key, null, "internal", and a NULL or empty options_json
 * all mean This Mac. An unknown key, or a value that is not a string, is
 * refused with TS_ERR_INVALID_ARGUMENT before any work, so a misspelt key
 * cannot install into This Mac by accident. The destination is settled before
 * the first request, and a refusal makes none: a library that is not
 * connected (not_connected), one a newer TurboSpark wrote (library_read_only),
 * an id the list does not have (unknown_library), or an alias another library
 * already holds (alias_elsewhere). A drive lost while the install runs stops
 * it with library_disconnected, and nothing partial is listed. Embedding and
 * OCR models install into This Mac only and take no destination. An install
 * into a library clears its install folder first when the folder, left by an
 * earlier install or by anyone who can write the drive, holds anything but
 * plain files and folders (a link above all), so a link is unlinked and never
 * written through. An install with a
 * destination is registered like any other: ts_install_cancel stops it, a text
 * install can be paused, and it makes a library change busy. While a model
 * move runs, every install entry point (including the embedding and audio
 * ones) is refused as busy, before any request.
 *
 * A library's name comes from its marker, which sits on a drive anyone could
 * have written, so truncate and escape it for display. Aliases and install
 * ids are the same.
 */

/* Every library, This Mac first, after locating each one: a JSON array of
 *   {"id", "name", "root": string|null, "available", "duplicate",
 *    "modelCount", "isDefault", "lastSeen": "YYYY-MM-DD"|null, "isInternal"}
 * "root" is null while the library is not connected. "name" of This Mac is the
 * English literal, so show a localized label when "isInternal". "duplicate"
 * is true for one listing only: another connected folder carries the same
 * library marker, and the first is used. Exactly one library has "isDefault".
 * Bookkeeping trouble (the dates could not be recorded, a library list was set
 * aside) never fails the call: it is written to stderr as a warning. */
int32_t ts_libraries_json(char **out);

/* Adds the folder at `path` as a library (or the TurboSpark folder it holds),
 * adopting the library already there with its models. A new library gets a
 * "TurboSpark" folder and a marker written by this call. NULL or an empty
 * `name` derives one: the marker's, else the drive's. Adding a library that
 * is already listed returns it unchanged. Writes
 *   {"library": <the object ts_libraries_json lists>, "skipped": [alias, ...]}
 * where "skipped" lists marker rows not recorded because the alias and kind
 * already belong to another library. Refusals: the location rules above, plus
 * marker, io and busy. */
int32_t ts_library_add(const char *path, const char *name, char **out);

/* Stops listing the library `id` and its models. Never touches a file: the
 * folder and its marker stay, and adding the drive again lists its models
 * again. Refusals: unknown_library, internal_library, io, busy. */
int32_t ts_library_remove(const char *id);

/* Makes `id`, or "internal" for This Mac, the only library new downloads go
 * to. Refusals: unknown_library, io, busy. */
int32_t ts_library_set_default(const char *id);

/* The library marker in the standard TurboSpark folder at the top of the volume
 * at `volume_root`, as
 *   {"id", "name", "createdOn": "YYYY-MM-DD", "modelCount", "readOnly"}
 * or the JSON text null when there is none, the marker cannot be read, or the
 * path does not exist. Reads one file and never walks the drive. "readOnly"
 * marks a library a newer TurboSpark wrote, which this build can list but not
 * change. */
int32_t ts_library_discover_json(const char *volume_root, char **out);

/* Stops listing the install `install_id` (the "installId" of an installed
 * row, "<library>:<modality>/<alias>") and drops it from its library's
 * marker. Deletes no file. An id that is not listed is not an error.
 * Refusals: not_connected, library_read_only, library_disconnected,
 * home_only, io, busy. */
int32_t ts_model_forget(const char *install_id);

/* Deletes the text install `install_id` (the "installId" of an installed row,
 * "<library>:text/<alias>"): its folder, its row in the registry, and its
 * entry in its library's marker. A vision tower is a text install under its
 * own suffix and deletes only its own folder. The install is looked for where
 * its library is NOW, never at the "path" its row recorded, which names the
 * mount point of the time and can answer for a different drive mounted there:
 *   - a library that is not connected is refused (not_connected), and so is
 *     one a newer TurboSpark wrote (library_read_only) and a library root
 *     that leads off its drive (io). Nothing is touched, the row stays;
 *   - every folder from the library root to the install is examined without
 *     following links, and the folder is renamed into the library's own
 *     ".staging" folder before the row is dropped, so a row that cannot be
 *     dropped puts the folder back (io). Only then is it removed;
 *   - a folder that is gone from a connected library, or is reached through a
 *     link, is not followed or deleted: the row is only forgotten, and the
 *     call succeeds. "availability" of the row says "missing" for both;
 *   - a row may name only its alias's own install folder (io otherwise).
 * A This Mac row ("internal:text/<alias>", or a custom folder) is deleted at
 * its recorded path as before, but only when that is the alias's own folder in
 * the models folder, or a custom folder holding nothing TurboSpark manages
 * (not the home, the models folder, another install or a library), else io.
 * A custom folder on a volume that is not mounted is not_connected. Audio
 * installs have their own ts_audio_delete. The install must not be loaded:
 * this library cannot see sessions, the app unloads it first.
 * Refused as busy (TS_ERR_BUSY, "busy: ...") while an install or a model move
 * runs. Codes are listed under "model libraries" above. */
int32_t ts_model_delete_install(const char *install_id);

/* Deletes the image install `install_id` ("<library>:image/<alias>", the
 * "installId" of an image row): its folder in the library's "image" folder and
 * the MLX source folder kept beside it (".<alias>.<revision>.image-source").
 * Image installs are not recorded, so there is no row to drop. Placed and
 * removed as ts_model_delete_install does; a folder that is not there, or is
 * reached through a link, is unknown_install. An id of This Mac
 * ("internal:image/<alias>") is ts_image_delete of the alias. */
int32_t ts_image_delete_install(const char *install_id);

/* Moves the install `install_id` (the "installId" of an installed row,
 * "<library>:<modality>/<alias>"; an image install is
 * "<library>:image/<alias>") to the library `library_id`, the "id" that
 * ts_libraries_json lists, or "internal" for This Mac. It copies the install,
 * checks the copy, lists it under the destination (registry and both library
 * markers), and only then deletes the original. Embedding and OCR models stay
 * on This Mac (home_only). A text, vision, audio, or image model that is
 * loaded must be unloaded by the app first: this library cannot see sessions.
 *
 * `free_bytes` is the destination's free space as the app measured it. Below
 * the model's size the move is refused before anything is copied
 * (insufficient_space; the sentence has both figures). A NEGATIVE value means
 * the app could not measure it, and the move is refused as free_space_unknown,
 * as the command line refuses when df cannot be read.
 *
 * `cb` may be NULL. It receives TS_INSTALL_BYTES (`done` of `total` bytes, the
 * first call 0 of `total`) ON THE CALLING THREAD, between files and chunks; no
 * TS_INSTALL_STAGE lines are sent. The call blocks until the move ends.
 *
 * On success writes
 *   {"outcome": "moved" | "source_marker_stale" | "source_cleanup_failed",
 *    "installId": the install's id in its new library,
 *    "staleMarker": library name       (source_marker_stale; also
 *                                       source_cleanup_failed, or null),
 *    "path": folder left over          (source_cleanup_failed only)}
 * Every outcome means the install is in the destination and listed there.
 * source_marker_stale: the original library's marker still lists it, which is
 * harmless. source_cleanup_failed: the original folder at "path" could not be
 * deleted and is left over; tell the user to delete it by hand.
 *
 * A move is registered with the running installs. It is refused as busy
 * (TS_ERR_BUSY, "busy: ...") while an install or another move runs, and while
 * it runs every library change and install is refused as busy. The check is
 * made once, so it is not atomic against an install that begins afterwards.
 * ts_model_move_cancel stops it: the call then fails with TS_ERR_CANCELLED and
 * "cancelled: ...", the original untouched and the partial copy removed.
 *
 * Codes are listed under "model libraries" above. The unknown_install,
 * unknown_library and busy refusals come from the registry, not from the
 * wording of a sentence. Names, aliases and ids in the sentences are escaped
 * and capped; the JSON above is raw. A failed call writes nothing to
 * `result_json`. */
int32_t ts_model_move(const char *install_id, const char *library_id,
                      int64_t free_bytes, TsInstallCallback cb, void *userdata,
                      char **result_json);

/* Asks the model move in flight to stop at its next file or chunk boundary.
 * Returns 1 when a move was running and has been signalled, 0 when none was,
 * which is not an error and does nothing. A cancel that comes after the copy
 * was published cannot undo the move, and the move ends "moved". It does not
 * touch install walks: ts_install_cancel stops those. */
int32_t ts_model_move_cancel(void);

/* Registers the "models" folder of a store Move Store moved to `root` as a
 * library, keeping every model where it is, and copies its embedding and OCR
 * models and its models.json into the home. Safe to call again: it returns the
 * same library and tries failed copies again. Writes
 *   {"library": <as ts_libraries_json>, "skipped": [alias],
 *    "custom": [alias], "needsAdoption": [alias], "copiedToHome": [name],
 *    "copyFailures": [{"key", "reason"}], "restoredCatalogOverride": bool}
 * "skipped": rows not recorded because their alias already belongs to another
 * place. "custom": rows outside the models folder, kept as custom locations.
 * "needsAdoption": music installs with no receipt, which the app asks the user
 * to move to This Mac and adopt there. "copyFailures": home copies that
 * failed, with a capped reason; the import is NOT complete while it is
 * non-empty, so keep the conversion pending and call again. Refusals: not_connected
 * (the root or its models folder is not there), nested, marker, io, busy. */
int32_t ts_store_import_moved_root(const char *root, char **out);

/*
 * Ranks curated models by hardware fit on this machine for `context_window`
 * tokens (e.g. 4096 or 8192, 0 means default 4096). Returns JSON array of
 * recommendations.
 *
 * `options_json` may be NULL, "" or "{}", all meaning every default:
 *
 *   loadGuard         same spellings as ts_session_open's, and it MUST be the
 *                     same value the host will OPEN with. This ranking and the
 *                     loader's refusal share one memory budget by construction,
 *                     which is what makes a recommendation trustworthy; ranking
 *                     under "relaxed" while sessions open under "strict"
 *                     promises a fit the loader then refuses, where the user
 *                     cannot see the two disagree.
 *   expertCacheSlots  same spellings as ts_session_open's ("auto" or a count),
 *                     and it MUST likewise be the value the host will OPEN
 *                     with. A footprint is slots x layers x expert stride, so
 *                     a ranking at one slot count and an open at another are
 *                     two configurations rather than one approximation.
 *   probe             boolean (default false). Read curated checkpoint
 *                     headers before ranking when offline evidence cannot
 *                     establish a runnable row.
 *
 * Each row carries "countedSource": "measured" | "estimated" | "unknown".
 * NEVER render an "unknown" row's countedBytes as a figure -- a row whose
 * header nobody has read reports zeros, and zero bytes reads as "fits easily".
 */
int32_t ts_recommend_json(uint32_t context_window, const char *options_json,
                          char **out);

/* The same recommendation call with real completed-header progress. The
 * callback fires only when `probe` is true, beginning at 0/total and ending
 * at total/total. It runs on this call's thread and may be NULL. */
int32_t ts_recommend_progress_json(uint32_t context_window,
                                   const char *options_json,
                                   TsRecommendCallback cb, void *userdata,
                                   char **out);

/*
 * Probes a Hugging Face repository by HEADER ALONE: kilobytes and seconds,
 * no download. `repo` is "owner/name" or "owner/name@revision". `file` and
 * `sidecar_repo` may be NULL.
 *
 * The result carries "runnable" and, when false, "refusedBecause". Read
 * "slotCacheBytes" before "downloadBytes": what decides whether a model runs
 * here is slots x layers x expert stride, not the model's size.
 *
 * `options_json` may be NULL, "" or "{}". Keys: contextWindow (0 or absent
 * means 4096), loadGuard and expertCacheSlots, all with ts_recommend_json's
 * spellings and its rule that they must match what the host will OPEN with.
 *
 * "fit" is this machine's answer for that context and slot count, or NULL
 * when the header yielded no shape -- never a zeroed object, because an
 * absent measurement is not a measurement of zero. Its "mappedBytes" is the
 * PUBLISHED CHECKPOINT and not the .gturbo this port would write, which is
 * why it is labelled "mappedSource": "download". The two differ; the figure
 * is close for a GGUF (expert blobs are written verbatim, only the small
 * resident core is transcoded) and looser for MLX. "countedBytes" is
 * unaffected: it is built from the arch and the expert stride.
 */
int32_t ts_probe_json(const char *repo, const char *file,
                      const char *sidecar_repo, const char *options_json,
                      char **out);

/*
 * What a longer context window would cost an INSTALLED model, read off its
 * own manifest.
 *
 *   { "path", "trainedContext",
 *     "rungs": [ { "context", "kvBytes", "counted", "verdict", "runs",
 *                  "pastTrained", "isTrainedMax", "isLargestFitting" } ] }
 *
 * `options_json` takes loadGuard and expertCacheSlots, same spellings and the
 * same must-match-your-open rule as ts_recommend_json. contextWindow is
 * ignored: this call prices a LADDER of windows rather than one.
 *
 * DO NOT EXTRAPOLATE FROM ONE RUNG. KV is not linear in the window: a
 * sliding-window layer is a ring capped at sliding_window + 128 and stops
 * growing past it, while a fully-attentive layer grows forever. Measured
 * 4,096 -> 131,072 on the shipped baselines, Mistral 7B grows 32x (512 MiB to
 * 16,384) and Gemma 4 grows 9x (305 to 2,785). A caller multiplying its own
 * 4,096 figure is 3.5x high on Gemma, in the direction that refuses a window
 * that runs. Linear-attention layers contribute no KV at all.
 *
 * "rungs" is EMPTY when the install's shape could not be read. That is not a
 * model with no memory cost; it is a question nothing answered.
 */
int32_t ts_context_ladder_json(const char *model_path, const char *options_json,
                               char **out);

/*
 * Every .gguf a Hugging Face repository publishes, best quality first. One
 * API call, no header reads, no download -- cheap enough to fill a
 * quantization picker as a sheet opens.
 *
 *   { "repo", "revision", "shardedSkipped",
 *     "variants": [ { "file", "bytes", "quantLabel", "ladderRank",
 *                     "executable" } ] }
 *
 * IT CARRIES NO FIT, deliberately: a fit needs an ArchConfig, which needs a
 * header read PER FILE. Use this for the menu and ts_probe_json() for the
 * file the user picks.
 *
 * A file naming a type with no kernels here is LISTED with executable false
 * rather than hidden, because a picker showing three of a repository's eight
 * files reads as the repository having three. "bytes" and "quantLabel" are
 * null when unknown, never 0 and never "": a 0-byte row reads as a tiny file.
 * "shardedSkipped" counts multi-part files, which this port cannot walk; a
 * nonzero value is why a picker may be short or empty.
 */
int32_t ts_repo_variants_json(const char *repo, char **out);

/*
 * Searches Hugging Face for TEXT models. One list request, no repository is
 * probed: a row carries advisory metadata and NEVER claims a model runs.
 * Call ts_hub_check_json() on the row the user selects.
 *
 *   { "status": "ok" | "offline" | "rateLimited" | "needsAuth" | "error",
 *     "message", "retryAfterSecs", "fetchedAt", "fromCache", "rejected",
 *     "results": [ { "repoId", "revision", "downloads", "likes",
 *                    "hasGguf", "hasMlx", "gated", "baseModel",
 *                    "architecture", "archHint", "archNeeds",
 *                    "bundledAliases" } ] }
 *
 * A failed request is a STATUS with an empty "results", not an error code,
 * so a host can say "offline" and "slow down" differently. Error codes are
 * for a malformed call.
 *
 * "archHint" is one of recognized, planned, unrecognized, unknown. It says
 * whether this port KNOWS the architecture name and nothing about the
 * checkpoint: quantization, a missing tokenizer and the dense/MoE split of
 * one GGUF architecture are decided only by the check. Render "recognized"
 * as "architecture recognized", never as "compatible". "unknown" for a
 * safetensors row is NOT a negative: the registry's table holds supported
 * rows only. "archNeeds" is the registry's next step for a "planned" row.
 *
 * "bundledAliases" lists curated catalog aliases for the same repository,
 * so a host can send the user to the verified install.
 *
 * `query` is required, at least two characters. `options_json` may be NULL,
 * "" or "{}". Keys: limit (default 20, at most 50), sort ("downloads"
 * default, "trending", "likes"), format ("any" default, "gguf", "mlx"),
 * refresh (true skips the 15-minute cache). Results are cached on disk by
 * query, so a repeat search inside the window makes no request.
 */
int32_t ts_hub_search_json(const char *query, const char *options_json,
                           char **out);

/*
 * The compatibility verdict for ONE repository, as a state to render:
 *
 *   { "repo", "revision",
 *     "state": "runnable" | "refused" | "needsAuth" | "unavailable",
 *     "reason", "kind": "gguf" | "mlx" | null, "file", "architecture",
 *     "family", "downloadBytes", "trainedContext", "chatTemplate",
 *     "warnings", "sidecarsMissing", "sidecarRepo",
 *     "variants": [ same rows as ts_repo_variants_json ], "shardedSkipped",
 *     "fit" }
 *
 * BRANCH ON "state". "refused" carries the probe's own reason. "needsAuth"
 * (the Hub said 401 or 403) and "unavailable" (offline, 404, rate limited)
 * are NOT verdicts on the checkpoint: do not show them as incompatible.
 * Unlike ts_probe_json() this never fails for a repository with several GGUF
 * files or none, it reports them.
 *
 * For GGUF the header is read from one representative file (the best
 * quality one with kernels), so the verdict is the model's; per-file
 * "executable" stays on "variants". "sidecarRepo" is set only when the GGUF
 * repository had no tokenizer.json and options.sidecarHint supplied one that
 * has it: an install of this result must pass the same repository.
 *
 * Seconds, not milliseconds: the file list, one header or config.json, and
 * for safetensors a HEAD per shard. Call it for the repository the user
 * picked, not for every search row.
 *
 * `options_json` may be NULL, "" or "{}". Keys: contextWindow, loadGuard and
 * expertCacheSlots (ts_probe_json's spellings, for the "fit"),
 * sidecarHint ("owner/name", a search row's baseModel), and file (the .gguf
 * whose header to read instead of the best quantization). The fit is PER
 * FILE: a smaller quantization can fit where the best one does not, so a
 * quantization picker calls this again with the user's choice. A file the
 * repository does not list is a "refused" state, not an error code.
 */
int32_t ts_hub_check_json(const char *repo, const char *options_json,
                          char **out);

/*
 * What a .gguf control vector declares, read from the file alone: no model,
 * no session, no network. A vector is around 1.3 MB, so this is milliseconds.
 *
 *   { "hidden", "coveredLayers", "minLayer", "maxLayer", "spannedLayers",
 *     "declaredMode", "declaredArch" }
 *
 * Call it BEFORE offering a vector against an install, so a host can say
 * "this file is 4096 wide and your model is 5120" instead of letting
 * ts_session_open() fail minutes into a load. It reads the same parser
 * ts_session_open() reads, so the two cannot disagree about what a file
 * means.
 *
 * A SHAPE MATCH IS NOT A SEMANTIC MATCH, and this reports the shape only. The
 * engine refuses a width or layer-count mismatch and refuses NOTHING else: a
 * vector extracted for a different checkpoint of the same hidden size opens,
 * steers, and changes behaviour in a direction nobody asked for, silently. A
 * host rendering these fields owes its user that sentence. declaredArch is
 * advisory -- nothing validates against it, which is why it is worth showing.
 *
 * minLayer is normally 1 rather than 0. Block 0 is not expressible in a file
 * this engine writes and llama.cpp never applies a direction there, so a
 * "31 of 32" reading is that convention working, not a gap.
 */
int32_t ts_control_vector_info_json(const char *path, char **out);

/*
 * Whether kvBits would be accepted for an install with these architecture
 * facts, by the same rule ts_session_open applies. `layer_mask` is the
 * manifest's arch.fullAttentionLayerMask (one byte per layer: 1 full
 * attention, 0 sliding window) and `num_layers` its arch.numLayers;
 * `full_head_dim` is arch.fullHeadDim. Returns 1 or 0 and never fails: an
 * unreadable fact is a "no", which is the safe direction. Lets a host decide
 * whether to offer a KV-quantization control without keeping a second copy
 * of the rule.
 */
int32_t ts_kv_quant_supported(int64_t full_head_dim, const uint8_t *layer_mask,
                              size_t layer_mask_len, size_t num_layers);

/*
 * What a model family can do, as JSON, from the spelling installed.json and
 * manifest.json carry (ModelFamily::as_str, e.g. "gemma4", "gptOss"):
 *   { "family": "gemma4", "known": true, "steeringSupported": true,
 *     "anePrefillSupported": false, "mappedResidencySupported": true,
 *     "mappedResidencyMeasured": true, "residentResidencySupported": false }
 * residentResidencySupported: the family can open with expertResidency
 * "resident" (inkling2_loop, qwen36), false off macOS. Auto picks it on
 * qwen36 only with headroom measured at open and no DFlash2 drafter.
 * mappedResidencyMeasured: a real-install memory and speed measurement exists
 * for mapped residency on this family, not only a correctness check.
 * A family this build does not recognise is "known": false with every
 * capability false, not an error. steeringSupported and
 * mappedResidencySupported are false off macOS, where no decode flow exists.
 */
int32_t ts_family_capabilities_json(const char *family, char **out);

/*
 * Whether ts_session_open on the install at `path` with default options
 * (speculation "auto", drafter "auto") would speculate, without opening it:
 * reads the manifest and resident index only, no weights. Writes to *out
 * (free with ts_string_free):
 *   { "available": true, "drafter": "mtp", "reason": null }
 *   { "available": false, "drafter": null, "reason": "..." }
 * reason is the engine's own blocker, the text sessionInfo.speculation.reason
 * would carry. An unreadable manifest is TS_ERR_INVALID_ARGUMENT. Always
 * available: false off macOS.
 */
int32_t ts_install_speculation_json(const char *path, char **out);

/*
 * Returns 1 if the host chip is an Apple Silicon M4 or newer capable of ANE prefill,
 * 0 otherwise.
 */
int32_t ts_chip_supports_ane_prefill(void);

/*
 * What ts_session_open would do with an expertResidency request ("auto",
 * "streamed", "mapped" or "resident") on the install at `path`, without
 * opening it:
 *   { "applicable": true, "requested": "mapped",
 *     "resolved": "mapped" | "streamed" | "resident" | null,
 *     "refusal": null | "...",
 *     "residentSupported": bool,
 *     "residentBytes": null | number, "workingSetBytes": null | number }
 * residentSupported: this install can open with "resident" at all (its family
 * has a resident flow and its expert blobs have resident kernels; an expert
 * format without them streams). residentBytes is what "resident" would place in
 * GPU memory (the resident weights plus the whole expert table) and
 * workingSetBytes Metal's recommended working set, both set only when
 * residentSupported, so a host can say why "auto" did or did not pick it.
 * applicable is false on an install with no routed experts (send "auto").
 * resolved is null and refusal names why when the open would refuse the
 * request: a family with no mapped arm, or an expert table past Metal's
 * working set, or a "resident" request on a family without the flow or past
 * the working set. A typo in `requested` is TS_ERR_INVALID_ARGUMENT. Always
 * applicable: false off macOS.
 */
int32_t ts_expert_residency_for_install_json(const char *path, const char *requested,
                                             char **out);

/*
 * What installing `alias` will cost, as {"downloadBytes","installBytes"}.
 * Call before ts_install to show a determinate bar and a space warning.
 */
int32_t ts_install_bytes_json(const char *alias, char **out);

/*
 * Installs the catalog row `alias`. Blocks for the whole walk, which is
 * minutes to tens of minutes.
 *
 * Failed or cancelled immutable-revision downloads retain SHA-256 checked
 * ranges for a later ts_install call. Conversion may restart. Floating
 * revisions never reuse cached ranges.
 *
 * An alias that is already installed at the destination is refused, never
 * reinstalled over: TS_ERR_GENERATE, with no code first, "<folder> already
 * holds an install. Remove it first." in ts_last_error(). (An Inkling 2 row,
 * which is downloaded whole, refuses any existing folder as "already
 * exists".) No request is made and nothing is changed. Delete the install
 * first (ts_model_delete, ts_model_delete_install). An interrupted install is
 * not an install, and the same call resumes it.
 *
 * `cb` receives TS_INSTALL_STAGE lines on the calling thread and
 * TS_INSTALL_BYTES updates FROM WORKER THREADS, CONCURRENTLY and possibly
 * out of order -- ranged downloads are split across connections. A callback
 * that touches shared state must synchronise it.
 */
int32_t ts_install(const char *alias, TsInstallCallback cb, void *userdata,
                   char **result_json);

/*
 * ts_install into the library options_json names, {"library": "<id>"} (see
 * "model libraries" above; NULL means This Mac). The destination is settled
 * before the first request, so a refused one costs none: not_connected,
 * library_read_only and unknown_library come as a code first in
 * ts_last_error() (TS_ERR_INVALID_ARGUMENT), and a drive lost while the walk
 * runs as library_disconnected, with nothing recorded.
 *
 * The result is the recorded row, as ts_installed_json lists it, and it
 * gains, in snake_case like the row beside them:
 *   "library": the library's id, "internal" for This Mac;
 *   "library_name": its name (raw);
 *   "install_id": "<library>:text/<alias>".
 * ts_install answers with these keys too.
 */
int32_t ts_install_with_options(const char *alias, const char *options_json,
                                TsInstallCallback cb, void *userdata,
                                char **result_json);

/*
 * Probes and installs an arbitrary Hugging Face repository `repo` under
 * local `alias`. `file` and `sidecar_repo` may be NULL.
 *
 * Blocks for the whole walk. Pause/resume works only while the walk is alive.
 */
int32_t ts_install_repo(const char *repo, const char *alias, const char *file,
                        const char *sidecar_repo, TsInstallCallback cb,
                        void *userdata, char **result_json);

/*
 * ts_install_repo into the library options_json names, as
 * ts_install_with_options. The destination is settled before the probe, the
 * walk's first request. The result has the same library keys.
 */
int32_t ts_install_repo_with_options(const char *repo, const char *alias,
                                     const char *file, const char *sidecar_repo,
                                     const char *options_json, TsInstallCallback cb,
                                     void *userdata, char **result_json);

/*
 * Installs Inkling 2 Mini from files on disk as `alias`: a LookAtMyQuant
 * packed release directory, or an Inkling 2 GGUF (general.architecture
 * "inkling2_loop" or "inkling2"). `tokenizer_from` (nullable) is a directory
 * holding tokenizer.json and the chat files, required for a GGUF, which
 * carries none (an HF install, or a download of thinkingmachines/Inkling-2-Mini).
 * `options_json` picks the library as for ts_install_repo_with_options.
 * Progress arrives as TS_INSTALL_STAGE lines. The install is written to a
 * staging folder, read back (tokenizer, manifest, resident index, expert
 * layout), then moved into place and recorded; any failure leaves nothing.
 * The result is the recorded row, with the library keys.
 */
int32_t ts_install_local_with_options(const char *path, const char *alias,
                                      const char *tokenizer_from,
                                      const char *options_json, TsInstallCallback cb,
                                      void *userdata, char **result_json);

/*
 * Whether `path` is a local source ts_install_local_with_options takes, as
 * JSON: { "kind": "lamq" | "gguf" | null, "family": "inkling2_loop" | null,
 *         "needsTokenizer": bool }. Reads only a manifest.json or a GGUF
 * header. Any other file or folder is kind null; an unreadable path fails.
 */
int32_t ts_local_install_kind_json(const char *path, char **out);

/*
 * Signals every in-flight install walk to stop. Returns 1 when at least one
 * walk was running and has been signalled, 0 when nothing was running.
 *
 * The walk notices at its next step boundary or ranged chunk read (seconds,
 * not tensor boundaries) and fails with the "install cancelled" error.
 * Verified ranges for immutable revisions remain available to a later
 * ts_install call. Safe to call from any thread while an install is blocking
 * another one.
 */
int32_t ts_install_cancel(void);

/*
 * Pause/resume active text-model installs while this process stays alive. These calls
 * return 1 if a non-cancelled walk received the signal, otherwise 0.
 * In-flight requests finish before pausing; no new requests start until
 * resumed. Pausing preserves buffers and written output. Cancellation wakes
 * paused workers and remains final. Quitting, failure, and cancellation
 * require a new install call, not ts_install_resume; that call can reuse
 * verified immutable-revision ranges. Safe from any thread.
 */
int32_t ts_install_pause(void);
int32_t ts_install_resume(void);

/*
 * How many install walks have finished (success, failure, or cancel) since
 * process start. Read it twice around ts_install_cancel to confirm a
 * cancelled walk actually exited rather than being wedged in a blocking
 * read.
 */
uint32_t ts_installs_finished(void);

/*
 * Reads the currently resolved Hugging Face token. If a token is found,
 * writes a newly-allocated string to *out (free with ts_string_free).
 * If no token is set, sets *out to NULL and returns TS_OK.
 */
int32_t ts_hf_token_get(char **out);

/*
 * Reads the currently resolved Hugging Face token and its source origin.
 * Writes JSON to *out (free with ts_string_free):
 *   {"token":"...","source":"..."}
 * If no token is set, sets *out to NULL and returns TS_OK.
 */
int32_t ts_hf_token_info_json(char **out);

/*
 * Saves a Hugging Face token to the local store (~/.turbospark/hf_token).
 */
int32_t ts_hf_token_set(const char *token);

/*
 * Clears the Hugging Face token from the local store.
 */
int32_t ts_hf_token_clear(void);

/*
 * Validates a Hugging Face token against the whoami-v2 API.
 * Writes a JSON result to *out (free with ts_string_free):
 *   {"status":"valid","name":"...","fullname":"...","email":"..."}
 *   {"status":"invalid","message":"..."}
 *   {"status":"rate_limited","retry_after_seconds":...}
 *   {"status":"unavailable","message":"..."}
 */
int32_t ts_hf_token_validate_json(const char *token, char **out);

/*
 * Reads the current Hugging Face mirror base URL into *out (free with ts_string_free).
 * Returns the default "https://huggingface.co" if unset.
 */
int32_t ts_hf_endpoint_get(char **out);

/*
 * Sets or clears the Hugging Face mirror base URL ($HF_ENDPOINT).
 * Pass NULL or an empty string to remove the override and reset to default.
 */
int32_t ts_hf_endpoint_set(const char *endpoint);

/*
 * Computes vector embeddings for a JSON array of strings using a local encoder
 * model (.safetensors directory, Core ML EmbeddingGemma 2 export, or alias).
 *
 * texts_json is a JSON array of strings: ["text1", "text2"]
 * Writes a JSON array of float arrays to *out (free with ts_string_free):
 * [[0.1, ...], [0.2, ...]]
 */
int32_t ts_embedding_encode_json(const char *model_path,
                                 const char *texts_json,
                                 char **out);

/*
 * Computes embeddings for one JSON request; every field is optional:
 *   {"texts": ["..."], "task": "search_query", "dimensions": 256,
 *    "image_paths": ["/a.png"], "image_budget": 280,
 *    "audio_paths": ["/a.wav"]}
 * Writes to *out (free with ts_string_free):
 *   {"texts": [[...]], "images": [[...]],
 *    "audio": [[{"start_seconds": 0, "duration_seconds": 10,
 *                "embedding": [...]}]]}
 * One audio entry per file, one item per 10 s window. task, images and
 * audio need a model with those prompts and towers (EmbeddingGemma 2 on
 * Core ML, macOS 15+); others return an error.
 */
int32_t ts_embedding_encode_request_json(const char *model_path,
                                         const char *request_json,
                                         char **out);

/*
 * Pinned embedding profiles (crates/catalog/src/embedding_models.json).
 * Writes a JSON array to *out (free with ts_string_free); each row has
 * alias, display_name, family, backend, repository, revision, license,
 * modalities, dimensions, matryoshka_dims, status ("verified", "runs" or
 * "caveat"), gates (the test targets behind "verified"), download_bytes,
 * installed_path (null until an install verifies against the CURRENT pin),
 * install_state ("current", "stale" = older pin or damaged and replaced by a
 * download, "foreign" = refused by a download, or "absent"),
 * install_problem (why not, in words), can_run and unavailable_reason. An installed alias works anywhere an embedding model
 * path is accepted.
 */
int32_t ts_embedding_catalog_json(char **out);

/*
 * The verdict for one embedding model argument (a pinned alias or a
 * directory), without loading it. Writes to *out:
 *   {"input", "resolved_path", "runnable", "family", "backend",
 *    "verified", "profile_alias", "refused_because"}
 * Runnable families: the Core ML EmbeddingGemma 2 export, and BERT or
 * XLM-RoBERTa encoders (config.json model_type) with CLS pooling. Others are
 * refused with a reason. "verified" is true only for the verified install of
 * a catalog profile whose status is "verified". Every embedding open and
 * server attach applies the same check.
 */
int32_t ts_embedding_probe_json(const char *model_path, char **out);

/*
 * Downloads, verifies (size and SHA-256 per file) and installs one pinned
 * embedding profile into models/embeddings/<alias> of the default store.
 * `revision` must be the catalog's current pin for `alias` (the one the host
 * showed), else TS_ERR_INVALID_ARGUMENT before any work. Refuses an install
 * that already verifies and a folder TurboSpark did not write; replaces an
 * older pin of the same alias. Progress arrives as TS_INSTALL_BYTES;
 * ts_install_cancel stops it with TS_ERR_CANCELLED. Writes
 * {"alias", "path"} to *out.
 */
int32_t ts_embedding_install(const char *alias, const char *revision,
                             TsInstallCallback callback, void *userdata,
                             char **out);

/*
 * Document OCR on Core ML (Unlimited OCR, macOS 15+).
 *
 * A session holds the model and a list of pending pages. Add pages, then
 * read them as one document; every read clears the pending list. One page
 * uses the single-page prompt, several the multi-page prompt (the bundle's
 * limit is 8 pages). Off macOS 15 every call returns TS_ERR_UNSUPPORTED.
 */
typedef struct TsOcrSession TsOcrSession;

/*
 * Pinned OCR profiles (crates/catalog/src/ocr_models.json). Writes a JSON
 * array to *out: alias, display_name, family, backend, repository,
 * revision, license, download_bytes, installed_path (null until an install
 * verifies against the current pin), can_run and unavailable_reason.
 */
int32_t ts_ocr_catalog_json(char **out);

/*
 * Downloads, verifies and installs one pinned OCR profile into
 * models/ocr/<alias> of the default store, under the same revision,
 * refusal and replacement rules as ts_embedding_install. Writes
 * {"alias", "path"} to *out.
 */
int32_t ts_ocr_install(const char *alias, const char *revision,
                       TsInstallCallback callback, void *userdata, char **out);

/* Opens a directory holding UnlimitedOcrPageEncoder.mlpackage,
 * UnlimitedOcrDecoder.mlpackage, embeddings.f16, tokenizer.json and
 * config.json, or a pinned OCR alias (resolved only to an install of its
 * current pin). The first open compiles the decoder for this machine. */
/* An Unlimited-OCR-2 install, or its text alias, opens the same way and runs on
 * Metal, with no compile step. */
int32_t ts_ocr_open(const char *model_path, TsOcrSession **out);

/* Closes a session. Not while a read is in flight. NULL is a no-op. */
void ts_ocr_close(TsOcrSession *s);

/* Asks an in-flight read to stop. Safe from any thread; never blocks. The
 * read returns TS_ERR_CANCELLED. A Stop between reads is cleared by the
 * next read. */
void ts_ocr_cancel(const TsOcrSession *s);

/* Adds one page of interleaved RGB8 pixels; row_bytes >= width * 3. */
int32_t ts_ocr_add_page_rgb(const TsOcrSession *s, const uint8_t *rgb,
                            size_t width, size_t height, size_t row_bytes);

/* Adds one page from a PNG or JPEG file. */
int32_t ts_ocr_add_page_file(const TsOcrSession *s, const char *path);

/* Reads the pending pages. options_json may be NULL or
 * {"max_new_tokens": N}. Writes to *out (free with ts_string_free):
 *   {"text": "plain text, pages separated by a blank line",
 *    "raw_text": "model output with <PAGE> and <|det|> layout markup",
 *    "pages": 2, "prompt_tokens": 551, "output_tokens": 208,
 *    "stopped_at_eos": true} */
int32_t ts_ocr_read_json(const TsOcrSession *s, const char *options_json,
                         char **out);

/*
 * Computes the cosine similarity between two float vectors of length `len`.
 * Both vectors are L2-normalized first, so arbitrary nonzero inputs give a
 * true cosine in [-1, 1]; a zero vector yields 0.0.
 * Returns 0.0 if either pointer is null or len is 0, and also when an
 * internal panic is caught at the boundary (read ts_last_error to see why;
 * there is no status code here to carry TS_ERR_PANIC through, so the
 * sentinel is the only signal a caller gets).
 */
float ts_cosine_similarity(const float *a, const float *b, size_t len);

/*
 * Resolves a model alias (e.g. "gemma4") or relative path to its canonical
 * on-disk install path.
 *
 * Writes the path to *out (free with ts_string_free). Returns TS_ERR_OPEN if
 * the model is not found or directory does not exist.
 */
int32_t ts_model_resolve_path(const char *model_or_alias, char **out);

/*
 * Inspects whether a background turbospark server daemon is running.
 * Writes a JSON object to *out (free with ts_string_free):
 *   {"running":true,"pid":1234,"port":8080,"endpoint":"http://127.0.0.1:8080/v1","logPath":"..."}
 *   or {"running":false}
 */
int32_t ts_daemon_status_json(char **out);

/*
 * Stops the background turbospark server daemon if running.
 */
int32_t ts_daemon_stop(void);

/*
 * Starts the background turbospark server daemon with optional arguments.
 * args_json is a JSON array of string arguments, e.g. ["--port", "8080", "--model", "gemma4"].
 * Pass NULL or "[]" for defaults. A server that exits at once (a taken port, a
 * rejected argument) fails with TS_ERR_OPEN and the end of its log in
 * ts_last_error(). One that exits later reads as not running.
 */
int32_t ts_daemon_start(const char *args_json);

/*
 * Stops and restarts the background turbospark server daemon with optional arguments.
 * Fails with TS_ERR_OPEN, starting nothing, when the running one cannot be
 * stopped.
 */
int32_t ts_daemon_restart(const char *args_json);

/* Native Audio: opaque worker-owned models, independent cancellable jobs.
 * All strings returned through char** use ts_string_free. No call may race
 * close. Session close refuses while jobs exist. Job run blocks until the
 * native worker stops; cancellation does not release residency early.
 * Progress/PCM callback memory is borrowed for that callback only.
 */
/* External MLX hosts only: never hold this around a Rust generation call,
 * which acquires the same non-reentrant permit. Success with NULL means busy.
 * Release once, after all asynchronous device work has completed. */
typedef struct TsHeavyWorkPermit TsHeavyWorkPermit;
int ts_heavy_work_try_acquire(TsHeavyWorkPermit **out);
int ts_heavy_work_release(TsHeavyWorkPermit *permit);
typedef struct TsAudioSession TsAudioSession;
typedef struct TsAudioJob TsAudioJob;
/*
 * ---- native audio (speech-to-text, text-to-speech, music) ----
 *
 * WIRE SHAPES ARE snake_case here, unlike the camelCase used everywhere above:
 * these structs are the runtime's own serde types (`runtime::native_audio`,
 * `catalog::audio_catalog`) passed through unchanged. A Swift decoder uses
 * convertFromSnakeCase for this block only.
 *
 * LIFECYCLE. ts_audio_session_open() loads a model for ONE task; a session
 * runs one job at a time. A job is: ts_audio_job_open(request_json), zero or
 * more ts_audio_job_append() of input PCM, then exactly one ts_audio_job_run()
 * (a second run is refused), then ts_audio_job_close(). Transcription input
 * is 16 kHz mono f32. For a voice-cloning text_to_speech model (family
 * "megatts3" or "fish_drama3") the appended PCM is the mono reference voice
 * at the request's reference_sample_rate, 1 to 30 seconds. Drama 3 also
 * speaks without a reference, so appending nothing is valid there. For
 * "enhancement" the appended PCM is mono at the request's input_sample_rate
 * (8,000 to 192,000 Hz), which the runtime resamples to the model's 48 kHz.
 * For "separation" it is input_channels (1 or 2) interleaved at the request's
 * input_sample_rate, resampled to the model's 44.1 kHz stereo.
 * For "music" on family "ace_step15" it is optional: PCM present means
 * restyle that song (see ACE-STEP 1.5 below), interleaved at
 * input_channels and input_sample_rate. Every other music model refuses it.
 * One append
 * carries at most 32,000
 * samples and the whole job at most 30 minutes. Appends after run has started
 * are refused.
 *
 * Tasks the runtime can open are "speech_to_text", "text_to_speech",
 * "music", "diarization", "enhancement" and "separation". Any other task name (the catalog describes more families than the
 * runtime has session entry points for) is refused at open as an unknown
 * variant. Request keys: task, language, text, voice, speed, caption, lyrics,
 * duration_seconds, steps, seed, instruction, reference_text, p_w, t_w,
 * temperature, top_p, top_k, max_frames, reference_sample_rate,
 * input_sample_rate, input_channels, consent, bpm, key_scale,
 * time_signature, shift, dcw, cover_strength, cover_noise_strength,
 * guidance_scale, guidance_interval_start, guidance_interval_end,
 * variation_seed, variation_strength, repaint_start_seconds,
 * repaint_end_seconds, repaint_strength, plan_with_lm, lora_strength; an
 * unrecognised key is refused. Voice
 * cloning requires consent: true (the caller has the right to use the
 * reference voice), reference_sample_rate, and English text; p_w (0.1 to 5)
 * and t_w (0.1 to 10) weigh intelligibility and similarity. Send steps (1 to
 * 100) explicitly: an omitted steps means the request type's 30, not the
 * model's default of 16 (8, 16 and 32 are the app's Fast, Balanced and Best).
 *
 * SPEECH ENHANCEMENT (task "enhancement", families "voice_isolator" on Metal
 * and "mossformer2_se" on the CPU, mono 48 kHz out). input_sample_rate is
 * required. The run returns the
 * cleaned voice as kind 2 PCM, as long as the input resampled to 48 kHz and
 * at most 661 seconds of it; the removed part is input minus voice at 48 kHz.
 * Progress is kind 1 {"stage":"enhance","completed":n,"total":m}, one step
 * per model pass, and cancel is honoured between passes.
 *
 * VOCAL SEPARATION (task "separation", family "mel_roformer", portable CPU,
 * interleaved stereo 44.1 kHz out). input_sample_rate and input_channels
 * are required; mono input is duplicated to both channels. The run returns
 * the vocal stem as kind 2 PCM, as many frames as the input resampled to
 * 44.1 kHz and at most 360 seconds of them (the 30-minute append limit caps
 * stereo 44.1 kHz input near 326 seconds). The instrumental is input minus
 * vocals at 44.1 kHz stereo. Progress is kind 1
 * {"stage":"separate","completed":n,"total":m}, one step per 8 s chunk (50%
 * overlap), and cancel is honoured between chunks.
 *
 * FISH AUDIO DRAMA 3 (family "fish_drama3", Metal only, mono 44.1 kHz). Text
 * is at most 32,768 bytes and may carry inline cues such as [whispers] and
 * speaker tags <|speaker:0|> to <|speaker:15|>. A reference makes the request
 * a clone: it then requires consent: true, reference_sample_rate and
 * reference_text, the exact words spoken in the reference. Without a
 * reference the model picks its own voice, and reference_text is refused.
 * speed must be 1.0, and instruction, p_w and t_w are refused.
 * steps is ignored. The sampler fields default to the reference recipe
 * (temperature 0.7, top_p 0.7, top_k 30): temperature is finite and not
 * negative, top_p is above 0 through 1, top_k is at least 1, and max_frames
 * (1 through 1024, a frame is 46.4 ms) bounds one chunk and can only shorten
 * it. Every other family refuses these four keys. A fixed seed repeats a run.
 *
 * ACE-STEP 1.5 (task "music", family "ace_step15", stereo 48 kHz out).
 * Without PCM it generates from text: duration_seconds is required, above 0
 * through 600. For both kinds of job steps is unset or 8 (turbo; see SFT AND BASE), and context_size
 * and max_frames are refused. Optional, and refused by every other family: bpm (30 through 300; unset puts N/A in the prompt), key_scale
 * (non-blank, at most 32 bytes, no control characters), time_signature ("2",
 * "3", "4" or "6"), shift (exactly 1, 2 or 3; unset 3) and dcw (bool, the
 * sampler correction; unset true). variation_seed (u64) and
 * variation_strength (0 through 1) come as a pair: the run's noise becomes
 * cos(s*pi/2) * seed noise + sin(s*pi/2) * variation_seed noise (upstream
 * retake_variance), so a small strength gives a close variation of the
 * seed's take and 0 repeats it. The result's caption_truncated and
 * lyrics_truncated say the text was cut to the model's token limit. A long
 * duration can still be refused by memory admission when the job runs.
 *
 * ACE-STEP 1.5 SFT AND BASE (a session opened with the dit option). The
 * turbo rules above for steps, shift and dcw become: steps 1 through 200
 * (unset 32), shift 1 through 5 (unset 3), dcw unset false. guidance_scale
 * (1 through 15, unset 7; 1 runs no guidance) sets classifier-free guidance
 * (APG), applied only at schedule timesteps from guidance_interval_start
 * through guidance_interval_end (each 0 through 1, start not after end,
 * unset 0 and 1; 1 is the noisy end). A guided step runs the DiT twice. A
 * turbo session refuses the three guidance keys and every other family
 * refuses them.
 *
 * ACE-STEP 1.5 PLANNER (a session opened with the planner option).
 * plan_with_lm (bool, unset false) first writes 5 audio codes a second with
 * the 5 Hz LM from the caption, lyrics, duration and the bpm, key_scale and
 * time_signature set (upstream's LM settings: CFG 2 against "NO USER
 * INPUT", temperature 0.85, top-p 0.9, drawn from the request's seed), and
 * the DiT then follows the codes on every step. The planner takes key_scale
 * only as a note A to G with an optional # or b, a space, then major or
 * minor. It runs on the CPU. A session without the planner, a restyle or
 * repaint, and every other family refuse it.
 *
 * ACE-STEP 1.5 LORA (a session opened with the lora option).
 * lora_strength (0 through 1, unset 1) scales the session's DiT LoRA, as
 * upstream's LoRA scale does: 0 renders with the DiT alone. Each request
 * sets it, so one never inherits another's. A session without a LoRA and
 * every other family refuse it.
 *
 * ACE-STEP 1.5 RESTYLE (upstream "cover" / Remix). With PCM appended, the
 * new caption and lyrics render a take that keeps the source song's melody,
 * rhythm, structure and length. input_sample_rate (8,000 to 192,000 Hz) and
 * input_channels (1 to 8, interleaved) are required; mono is duplicated, the
 * first two channels are kept, the rate is resampled to 48 kHz and samples
 * are clamped to [-1, 1]. The source is 5.12 through 300 s (the append cap
 * also bounds high rates and many channels). duration_seconds is not read:
 * the output has the source's length in whole 40 ms latent frames, so it
 * can be up to 80 ms shorter.
 * cover_strength (0 through 1, unset 0.5) is the share of the steps that
 * follow the source; cover_noise_strength (0 through 1, unset 0) starts
 * nearer the source's sound and runs fewer steps. Both are refused without
 * PCM and by every other family.
 *
 * ACE-STEP 1.5 REPAINT (upstream "repaint", balanced mode). With PCM
 * appended as for a restyle, repaint_start_seconds and repaint_end_seconds
 * (set together) regenerate that region of the source from the caption and
 * lyrics and keep the rest: outside the region the output is the source
 * waveform itself, with a short crossfade at the edges. The start is 0 or
 * more and at most the source's length; the end is after the start and at
 * most 600 s. An end past the source extends the song: the source is padded
 * with silence to the end and the output is that long. repaint_strength (0
 * through 1, unset 0.5) sets how much of the source the region's edges keep,
 * 0 the most. cover_strength and cover_noise_strength are refused with a
 * repaint, and all three keys without PCM and by every other family. The
 * prompt's duration is the source's own length.
 *
 * ACE-Step progress stages, in order: "running"; with plan_with_lm "plan"
 * {"completed":i,"total":n}, once per code (i from 1 through n); for a
 * restyle or repaint "source"
 * {"completed":i,"total":n}, one step per 30 s encode window; "text";
 * "condition"; "dit_step" {"completed":i,"total":n}, n being 8 or fewer
 * with a cover_noise_strength; "decode". Cancel is honoured between them.
 *
 * ACE MUSIC V1 FLASH (task "music", family "ace_flash", stereo 48 kHz out).
 * By ACE Music, https://acemusic.ai. The request takes caption, lyrics,
 * seed, and the optional duration_seconds (to 600; unset, the model picks),
 * bpm, key_scale, time_signature and language. Every other setting is
 * refused, and so is PCM. Progress stages, in order: "running"; "plan"
 * {"completed":i,"total":n}, i music tokens of at most n, 0 while the model
 * plans; "text"; "dit_step" {"completed":i,"total":n} over the whole song;
 * "decode". Cancel is honoured between them.
 *
 * DERIVED INSTALLS. A catalog profile with a "derived" object (Drama 3)
 * does not copy its files: the install downloads five small pinned files and
 * converts the upstream shards on this Mac. It needs derived.working_bytes
 * free (about 25 GiB), takes tens of minutes, and refuses before any
 * network work when the space is short. Progress arrives as one bar over
 * upstream bytes and then over the hash of the converted files, with the
 * stage in the callback's path. Cancelling stops it at the next chunk and
 * leaves nothing behind. The receipt records each converted file's size and
 * sha256, and ts_audio_session_open verifies them like any pinned file.
 * ACE Music V1 Flash has a "derived" object too, but downloads like any
 * profile and then converts one folder, in seconds; download_bytes counts
 * the files it converts and drops.
 *
 * CALLBACK. TsAudioCallback is invoked synchronously on the thread calling
 * ts_audio_job_run, and `kind` says what the other arguments hold:
 *   1  progress. `json` (UTF-8, NOT NUL-terminated, `json_len` bytes) is
 *      {"stage": string, "completed": number, "total": number | null}. A
 *      null total means the stage cannot say how much remains.
 *   2  PCM. `pcm` points at `count` output samples (at most 32,000 per call,
 *      interleaved in the result's pcm_format). BORROWED: copy before the
 *      callback returns.
 * The full audio is also reported at the end; the callback is how a host
 * starts playback early.
 *
 * ts_audio_job_run's result is {"transcript": {...} | null, "pcm_format":
 * {"sample_rate", "channels"} | null, "sample_count": number, "seed": number
 * | null, "stopped_early": bool, "caption_truncated": bool,
 * "lyrics_truncated": bool}. stopped_early is true when a Drama 3 take
 * likely stopped speaking before its text ended (a chunk hit its frame cap
 * without EOS, or the audio held a silence no completed take has); a host can
 * retake with another seed. It is false for every other model. The two
 * truncated flags are true only for an ACE-Step 1.5 song whose caption or
 * lyrics were cut. A cancelled or
 * failed run returns non-zero with the reason in ts_last_error.
 *
 * CANCELLATION. ts_audio_job_cancel and ts_audio_session_cancel never block
 * and are safe from any thread, including during run. ts_audio_job_status_json
 * reports {"state": "created" | "running" | "succeeded" | "cancelled" |
 * "failed", "cancellation_requested": bool}.
 *
 * OPEN COST. ts_audio_session_open of a managed model hashes its files to
 * verify them before loading, with no progress and no cancel. Call it off the
 * main thread. A Drama 3 install is about 24 GB, so this takes longest there.
 */
typedef void (*TsAudioCallback)(void *userdata, int kind, const char *json,
                               size_t json_len, const float *pcm, size_t count);
int ts_audio_catalog_json(char **out);
int ts_audio_capabilities_json(char **out);
/* The installed audio models, in buckets: installed, needs_adoption,
 * incompatible, other_audio, and not_connected. A model in a model library is
 * reported at the folder it has now ("path" under wherever the library is
 * connected; rows keep "library"). One whose library's drive is not connected
 * is in not_connected as {"record", "identity", "library_name"} and is never an
 * error. ts_installed_json's rule for names applies to "library_name". */
int ts_audio_installed_json(char **out);
/* The folder of an installed model, after the quick receipt and size check. A
 * model in a library that is not connected fails with TS_ERR_INVALID_ARGUMENT
 * and "not_connected: <sentence naming the library>"; any other failure is an
 * escaped sentence of at most 300 characters. */
int ts_audio_resolve(const char *identity_json, char **out);
/* Like ts_audio_delete_legacy and ts_audio_adopt below, this writes the
 * registry, so it is refused with TS_ERR_BUSY and "busy: ..." while an install
 * or a model move runs. */
int ts_audio_delete(const char *identity_json);
/* Removes an owned install with NO receipt (listed under needsAdoption by
 * ts_audio_installed_json), including one whose payload is damaged. A
 * receipt-backed install is refused: use ts_audio_delete. */
int ts_audio_delete_legacy(const char *identity_json);
int ts_audio_adopt(const char *identity_json, char **out);
int ts_audio_install(const char *identity_json, TsInstallCallback cb, void *userdata, char **out);
/* ts_audio_install for a profile with "acknowledgments" in the catalog, and
 * into a model library: options_json is {"acknowledged": [id, ...],
 * "library": "<id>"}, both optional (NULL or "" means neither). Every
 * acknowledgment of the profile needs its id in "acknowledged", and a missing
 * one is refused before any download. ts_audio_install passes none, so it
 * refuses such a profile. "library" is the "id" ts_libraries_json lists
 * ("internal", null or absent is This Mac); see "model libraries" above for
 * the refusals, which come before the first request. The result is the
 * recorded row, and it gains "library", "library_name" and "install_id", as
 * ts_installed_json rows have them. */
int ts_audio_install_with_options(const char *identity_json, const char *options_json,
                                  TsInstallCallback cb, void *userdata, char **out);
/* options: task, allow_portable (false), allow_experimental_metal (false),
   optional expected_family. A mismatch refuses the loaded model. MegaTTS3
   opens on Metal; allow_portable lets it fall back to the CPU reference path
   only when Metal cannot open. Drama 3 opens on Metal only.
   Optional vae: a VAE folder (config.json, diffusion_pytorch_model.safetensors)
   that replaces an ACE-Step 1.5 checkpoint's own for encoding sources and
   decoding songs, such as the "ace-step15-scragvae" install. A managed folder
   is verified like the model and must be an "ace_step15_vae" install; every
   other model refuses the option.
   Optional dit: a DiT folder (config.json, model.safetensors or the shards
   model.safetensors.index.json lists, silence_latent.pt) that replaces an
   ACE-Step 1.5 checkpoint's turbo DiT, such as the "ace-step15-sft",
   "ace-step15-base", "ace-step15-xl-turbo" or "ace-step15-xl-sft" install.
   Its config decides the sampler: SFT and base take steps and guidance,
   turbo and XL turbo run the fixed 8 steps. A managed folder is verified
   like the model and must be an "ace_step15_dit" install; every other
   model refuses the option.
   Optional planner: a 5 Hz LM planner folder (config.json, model.safetensors,
   tokenizer.json), such as the "ace-step15-lm-06b" install, that an
   ACE-Step 1.5 session loads for plan_with_lm requests. A managed folder is
   verified like the model and must be an "ace_step15_lm" install; every
   other model refuses the option.
   Optional lora: a PEFT LoRA folder for an ACE-Step 1.5 DiT
   (adapter_config.json, adapter_model.safetensors), as upstream's trainer
   writes it. It runs beside the DiT's projections, unmerged, as PEFT runs
   it. Only plain LoRA loads: DoRA, rank or alpha patterns, trained biases
   or extra modules, LoKr, a key that is not a DiT projection, a shape or
   rank that disagrees, a value that is not finite, and an adapter named
   for a turbo DiT on SFT or base (or the other way round) are refused. It
   is never a managed install; every other model refuses the option. */
int ts_audio_session_open(const char *path, const char *options_json, TsAudioSession **out);
/* A cancel request for one ts_audio_session_open_cancellable call. Create it
 * before the open, press Stop from any thread with _cancel (never blocks, a
 * no-op on NULL), and free it with _free once the open has returned. */
typedef struct TsAudioOpenToken TsAudioOpenToken;
int ts_audio_open_token_new(TsAudioOpenToken **out);
int ts_audio_open_token_cancel(const TsAudioOpenToken *token);
int ts_audio_open_token_free(TsAudioOpenToken *token);
/* Verify a managed install for a host-owned audio provider. `token` and
 * `callback` may be NULL. Progress uses the borrowed kind 1 JSON byte span
 * described below, valid only for the callback's duration. On success *out
 * owns a resolved path string (free with ts_string_free); on any failure it
 * is NULL. Cancellation returns TS_ERR_CANCELLED. No model is constructed. */
int ts_audio_verify(const char *identity_json, const TsAudioOpenToken *token,
                    TsAudioCallback callback, void *userdata, char **out);
/* ts_audio_session_open that can be stopped and can report progress. `token`
 * and `cb` may be NULL. A managed model's files are SHA-256 verified before
 * the engine loads; `cb` receives kind 1 JSON
 * {"stage":"verifying","completed":bytes,"total":bytes} (throttled to about
 * every 16 MiB). A stop is honoured within one 1 MiB hash chunk during that
 * verification and once more just before the load; the engine load itself is
 * not interruptible. A stopped open returns TS_ERR_CANCELLED with *out NULL.
 * The integrity check is the same as ts_audio_session_open's: a stop never
 * reports success, and a mismatch is still refused. */
int ts_audio_session_open_cancellable(const char *path, const char *options_json,
                                      const TsAudioOpenToken *token,
                                      TsAudioCallback cb, void *userdata,
                                      TsAudioSession **out);
int ts_audio_session_close(TsAudioSession *session);
int ts_audio_session_cancel(const TsAudioSession *session);
int ts_audio_job_open(const TsAudioSession *session, const char *request_json, TsAudioJob **out);
int ts_audio_job_append(const TsAudioJob *job, const float *pcm, size_t count);
int ts_audio_job_run(const TsAudioJob *job, TsAudioCallback cb, void *userdata, char **out);
int ts_audio_job_cancel(const TsAudioJob *job);
int ts_audio_job_status_json(const TsAudioJob *job, char **out);
int ts_audio_job_close(TsAudioJob *job);

/* LIVE TRANSCRIPTION STREAMS over a streaming speech install (Parakeet
 * Unified EN on Core ML, family "parakeet_unified"). Unlike an audio
 * session, a stream never uses Metal and takes no heavy-work permit, so chat
 * and image work keep running while it transcribes. Batch opens of the same
 * install are refused.
 *
 * ts_audio_stream_open verifies a managed install exactly as
 * ts_audio_session_open_cancellable does (`token` and `cb` may be NULL;
 * options_json may be NULL or {"expected_family":"parakeet_unified"}). The
 * first load compiles the encoder for the Neural Engine, which can take
 * minutes and is not interruptible; later loads come from the cache.
 *
 * append (1..32000 samples of 16 kHz mono f32) and finish run synchronously
 * on the calling thread and return JSON in *out (free with ts_string_free):
 * {"appended_text","closed_words":[{"text","start_seconds","end_seconds"}],
 *  "open_word","received_seconds","committed_through_seconds","is_final"}.
 * Joining appended_text across calls gives the transcript; committed text is
 * never revised. Text trails the audio by the encoder's chunk plus
 * look-ahead (about 1.1 s) plus compute. A call made while another runs on
 * the same stream fails with TS_ERR_BUSY. finish commits the tail and
 * restarts the stream at time zero for a new segment.
 *
 * cancel works from any thread and is terminal: the stream refuses further
 * calls (TS_ERR_CANCELLED for the interrupted one). close is refused while a
 * call is running; do not start a call concurrently with close. */
typedef struct TsAudioStream TsAudioStream;
int ts_audio_stream_open(const char *path, const char *options_json,
                         const TsAudioOpenToken *token, TsAudioCallback cb,
                         void *userdata, TsAudioStream **out);
int ts_audio_stream_append(const TsAudioStream *stream, const float *pcm, size_t count,
                           char **out);
int ts_audio_stream_finish(const TsAudioStream *stream, char **out);
int ts_audio_stream_cancel(const TsAudioStream *stream);
int ts_audio_stream_close(TsAudioStream *stream);

/* LIVE VOICE ISOLATION STREAMS over the inworld realtime install
 * (denoiser_realtime.safetensors, optionally with the stateful Core ML step
 * VoiceIsolatorStep.mlmodelc beside it). 48 kHz mono f32 in; the isolated
 * voice out as kind 2 PCM through cb as it becomes final (about 63 ms
 * behind the input, plus compute). Like a transcription stream it takes no
 * heavy-work permit.
 *
 * open verifies a managed install as ts_audio_session_open_cancellable does
 * (token and cb may be NULL); options_json may be NULL or
 * {"backend":"auto"|"coreml"|"metal"|"cpu"}; auto takes Core ML when the
 * step is installed on macOS 15+, else Metal. info returns {"backend":...}.
 * push takes 1..32000 samples and returns {"released","processing_ms",
 * "late"} in *out (free with ts_string_free); late means the push took
 * longer than its audio, and a host feeding the voice onward should use the
 * raw input while pushes run late. flush delivers the remaining voice and
 * ends the stream. A call while another runs on the same stream fails with
 * TS_ERR_BUSY; close is refused while a call runs. */
typedef struct TsAudioEnhanceStream TsAudioEnhanceStream;
int ts_audio_enhance_stream_open(const char *path, const char *options_json,
                                 const TsAudioOpenToken *token, TsAudioCallback cb,
                                 void *userdata, TsAudioEnhanceStream **out);
int ts_audio_enhance_stream_info(const TsAudioEnhanceStream *stream, char **out);
int ts_audio_enhance_stream_push(const TsAudioEnhanceStream *stream, const float *pcm,
                                 size_t count, TsAudioCallback cb, void *userdata,
                                 char **out);
int ts_audio_enhance_stream_flush(const TsAudioEnhanceStream *stream, TsAudioCallback cb,
                                  void *userdata);
int ts_audio_enhance_stream_close(TsAudioEnhanceStream *stream);

/* ---- GGUF quantizer ---- */

/*
 * Quantizes a float GGUF (F32/F16/BF16) to a new GGUF under a recipe. macOS
 * only: elsewhere it fails with TS_ERR_UNSUPPORTED.
 *
 * `options_json` is {"source","destination","recipe"|"recipeFromGguf",
 * "imatrix"?,"threads"?,"iq1TieOrder"?,"provenance"?,"hf"?}. Exactly one of
 * `recipe` (a recipe object, or a bare type name such as "q4_k") and
 * `recipeFromGguf` (follow another GGUF's per-tensor types) is required.
 * `iq1TieOrder` is "stable" (default) or "apple". `provenance` (default true)
 * writes <destination>.provenance.json. `hf` is {"source","reference",
 * "imatrix"} of "owner/repo:file" strings recorded in that file. A split
 * (sharded) source is refused: merge it with llama-gguf-split first. An
 * existing destination is refused.
 *
 * Progress arrives through `cb` as TS_INSTALL_STAGE (the tensor being
 * written) and TS_INSTALL_BYTES (output bytes done and total), on the calling
 * thread. The call blocks; run it off the main thread. One run at a time:
 * a second is refused with TS_ERR_BUSY.
 *
 * On success writes the report JSON to *result_json (free with
 * ts_string_free): {"tensors","bytesIn","bytesOut","byType","keptQuantized",
 * "imatrixUsed","imatrixMissing","notInExecutableList","provenancePath",
 * "provenanceError"}. provenanceError is null, or why the provenance file could
 * not be written; the quantized file is complete either way.
 * ts_quantize_cancel ends a run with TS_ERR_CANCELLED and leaves no file.
 */
int ts_quantize_gguf(const char *options_json, TsInstallCallback cb,
                     void *userdata, char **result_json);

/* Asks the quantization in flight to stop at its next batch, or during the
 * provenance hashes that follow the last one. Returns 1 when one was running
 * and was signalled, 0 when none was (not an error). */
int ts_quantize_cancel(void);

/* Reads the per-tensor types of the GGUF at `path` and writes the recipe JSON
 * that would reproduce them (the `recipe` format of ts_quantize_gguf) to *out.
 * Free with ts_string_free. */
int ts_quantize_recipe_from_gguf_json(const char *path, char **out);

/* The types the quantizer can produce, as a JSON array of {"name","ggmlType",
 * "bitsPerWeight","blockElements","requiresImatrix","executable",
 * "readableByStockLlamaCpp"}. `readableByStockLlamaCpp` is false for the
 * Unsloth fork types (ggml ids 64 and up), which a stock llama.cpp refuses.
 * `requiresImatrix` is ggml's hard rule; `executable` says whether this
 * engine's install gate lists the type. Free *out with ts_string_free. */
int ts_quantize_types_json(char **out);

/* Asks Hugging Face whether the inputs recorded in a provenance file still
 * have the recorded hashes. BLOCKS ON THE NETWORK (up to about 30 seconds per
 * repo): call it off the main thread. Writes a JSON array of {"role",
 * "fileName","status","detail","commit","needsAttention"} where status is
 * upToDate, changed, sizeOnly, missing, untracked or unreachable. An
 * unreachable Hub is reported per input, never as up to date. Free *out with
 * ts_string_free. */
int ts_quantize_check_updates_json(const char *provenance_path, char **out);

#ifdef __cplusplus
}
#endif

#endif /* TURBOSPARK_H */
