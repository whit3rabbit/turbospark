//! Opening an install, macOS only.
//!
//! This mirrors `crates/cli/src/generate.rs::open_session` step for step, and
//! it was written by reading that function rather than by reinventing the
//! sequence. **One deliberate divergence**: this file also opts into
//! `set_prefix_reuse(true)`, which `open_session` does not -- that call is
//! `crates/cli/src/chat.rs`'s alone, because a GUI session is multi-turn by
//! construction in exactly the same way `--chat` is, and `open_session`
//! backs the CLI's single-shot `--prompt` path instead. Two traps it
//! documents are live here too:
//!
//! - The resolved context window is carried on the [`Session`] and never
//!   re-read from the caller's request. Under `auto` the request carries no
//!   number at all, and the KV cache has already been allocated at the
//!   resolved one, so every downstream consumer has to agree with what was
//!   allocated rather than with what was asked for.
//! - The resolved SLOT COUNT is reported, not the requested one, for the same
//!   reason: under `auto` there is no requested one, and the count is worth
//!   44.2 tok/s against 51.2 on the same install.
//!
//! The window is resolved BEFORE opening because the failure it catches is an
//! allocation: `KvCacheManager::new` sizes every layer up front, so a window
//! that does not fit surfaces as a Metal allocation error with no number in
//! it pointing back at the caller's setting.

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use tokenizer::MfTokenizer;

use crate::session::{Engine, Session, SessionCore};
use crate::wire::{
    expert_residency, expert_slots_wiring, int4_strips, kv_bits, load_guard, sized, OpenOptions,
    SessionInfo, SpeculationInfo,
};

/// Maps the wire spelling of a power profile.
fn power_profile(name: &str) -> Result<runtime::PowerProfile, String> {
    match name {
        "performance" => Ok(runtime::PowerProfile::Performance),
        "balanced" => Ok(runtime::PowerProfile::Balanced),
        "efficiency" => Ok(runtime::PowerProfile::Efficiency),
        other => Err(format!(
            "powerProfile must be performance, balanced or efficiency, got {other:?}"
        )),
    }
}

/// Maps the wire spelling of `speculation`, which is `"off"`, `"auto"`, or a
/// block size written either as a number or as a string.
///
/// Both spellings of a block are accepted for the reason [`sized`] accepts
/// three spellings of automatic: a Swift enum encoding a mixed number/string
/// value may reasonably choose either, and making them mean different things
/// would be a trap invisible from the header. Any other string is an error
/// rather than a fallback to `auto`, so `"of"` is heard about.
///
/// The allowed range is READ from `foundation` rather than restated, exactly
/// as `turbospark-server`'s parser reads it, so the three front ends cannot
/// come to accept different blocks (AGENTS.md Gotcha 2).
pub(crate) fn speculation(
    value: &Option<serde_json::Value>,
) -> Result<runtime::Speculation, String> {
    let allowed = foundation::runtime_config::ALLOWED_SPECULATION_BLOCKS;
    let block = |n: u64| {
        u32::try_from(n)
            .ok()
            .filter(|v| allowed.contains(v))
            .map(runtime::Speculation::Block)
            .ok_or_else(|| format!("speculation block must be in {allowed:?}, got {n}"))
    };
    match value {
        None | Some(serde_json::Value::Null) => Ok(runtime::Speculation::Auto),
        Some(serde_json::Value::String(s)) if s.eq_ignore_ascii_case("auto") => {
            Ok(runtime::Speculation::Auto)
        }
        Some(serde_json::Value::String(s)) if s.eq_ignore_ascii_case("off") => {
            Ok(runtime::Speculation::Off)
        }
        // Experimental and step-drafter only; the same spellings the CLI
        // takes. The cap bounds are read from `foundation` like the block's.
        Some(serde_json::Value::String(s)) if s.eq_ignore_ascii_case("adaptive") => Ok(
            runtime::Speculation::Adaptive(foundation::runtime_config::DEFAULT_ADAPTIVE_CAP),
        ),
        Some(serde_json::Value::String(s))
            if s.len() > "adaptive:".len()
                && s.get(.."adaptive:".len())
                    .is_some_and(|prefix| prefix.eq_ignore_ascii_case("adaptive:")) =>
        {
            let min = foundation::runtime_config::MIN_ADAPTIVE_CAP;
            match s["adaptive:".len()..].parse::<u32>() {
                Ok(n) if allowed.contains(&n) && n >= min => Ok(runtime::Speculation::Adaptive(n)),
                _ => Err(format!(
                    "speculation \"adaptive:N\" needs N in {min}..={}, got {s:?}",
                    allowed.end()
                )),
            }
        }
        Some(serde_json::Value::String(s)) => match s.parse::<u64>() {
            Ok(n) => block(n),
            Err(_) => Err(format!(
                "speculation must be \"off\", \"auto\" or a block in {allowed:?}, got {s:?}"
            )),
        },
        Some(serde_json::Value::Number(n)) => match n.as_u64() {
            Some(n) => block(n),
            None => Err(format!("speculation block must be in {allowed:?}, got {n}")),
        },
        Some(other) => Err(format!(
            "speculation must be \"off\", \"auto\" or a block in {allowed:?}, got {other}"
        )),
    }
}

/// Maps the wire spelling of a drafter.
pub(crate) fn drafter(name: Option<&str>) -> Result<runtime::SpeculativeDrafter, String> {
    match name {
        None | Some("auto") => Ok(runtime::SpeculativeDrafter::Auto),
        Some("mtp") => Ok(runtime::SpeculativeDrafter::Mtp),
        Some("dflash") => Ok(runtime::SpeculativeDrafter::Dflash),
        Some("dflash2") => Ok(runtime::SpeculativeDrafter::Dflash2),
        Some(other) => Err(format!(
            "speculativeDrafter must be auto, mtp, dflash or dflash2, got {other:?}"
        )),
    }
}

/// The wire name of a resolved drafter. Only ever reported beside an ENABLED
/// block, so `Auto` -- which `resolve_drafter` has already replaced by the
/// time this is called -- has no spelling of its own to invent.
fn drafter_name(drafter: runtime::SpeculativeDrafter) -> &'static str {
    match drafter {
        runtime::SpeculativeDrafter::Dflash => "dflash",
        runtime::SpeculativeDrafter::Dflash2 => "dflash2",
        _ => "mtp",
    }
}

/// Maps the wire spelling of a steering mode (`ablate`, `add`, `clamp`, `renorm`).
fn steering_mode(name: &str) -> Result<foundation::SteeringMode, String> {
    foundation::SteeringMode::parse(name).ok_or_else(|| {
        format!(
            "steeringMode must be one of {:?}, got {name:?}",
            foundation::STEERING_MODE_NAMES
        )
    })
}

/// Maps a layer range string (`START:END`, inclusive and 0-based).
fn layer_range(range_str: &str) -> Result<(usize, usize), String> {
    let bad =
        || format!("steeringLayers must be START:END, inclusive and 0-based, got {range_str:?}");
    let (a, b) = range_str.split_once(':').ok_or_else(bad)?;
    let start: usize = a.trim().parse().map_err(|_| bad())?;
    let end: usize = b.trim().parse().map_err(|_| bad())?;
    if end < start {
        return Err(bad());
    }
    Ok((start, end))
}

/// Maps a steering scale multiplier (finite number, default 1.0).
fn steering_scale(scale: Option<f64>) -> Result<f32, String> {
    match scale {
        None => Ok(1.0),
        Some(s) if s.is_finite() => Ok(s as f32),
        Some(s) => Err(format!("steeringScale must be a finite number, got {s}")),
    }
}

/// Maps a steering clamp target (finite number, default 0.0).
fn steering_target(target: Option<f64>) -> Result<f32, String> {
    match target {
        None => Ok(0.0),
        Some(t) if t.is_finite() => Ok(t as f32),
        Some(t) => Err(format!("steeringTarget must be a finite number, got {t}")),
    }
}

/// Maps a steering gate threshold (finite number >= 0.0, default 0.0).
fn steering_gate(gate: Option<f64>) -> Result<f32, String> {
    match gate {
        None => Ok(0.0),
        Some(g) if g.is_finite() && g >= 0.0 => Ok(g as f32),
        Some(g) => Err(format!(
            "steeringGate must be a finite number >= 0, got {g}"
        )),
    }
}

/// Maps the wire spelling of `anePrefill`: `auto`, `split`, `off`, `break`.
pub(crate) fn ane_prefill_mode(value: Option<&str>) -> Result<runtime::AnePrefillMode, String> {
    match value {
        None | Some("auto") => Ok(runtime::AnePrefillMode::Auto),
        Some(s) => runtime::AnePrefillMode::parse(s)
            .ok_or_else(|| format!("anePrefill must be auto, split, off or break, got {s:?}")),
    }
}

#[derive(Debug)]
pub(crate) enum OpenFailure {
    ContextRefused(runtime::ContextRefused),
    Failed(String),
}

impl std::fmt::Display for OpenFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ContextRefused(error) => error.fmt(f),
            Self::Failed(detail) => f.write_str(detail),
        }
    }
}

impl From<String> for OpenFailure {
    fn from(detail: String) -> Self {
        Self::Failed(detail)
    }
}

pub(crate) fn open(model: &str, options: &OpenOptions) -> Result<Session, String> {
    open_with_failure(model, options).map_err(|error| error.to_string())
}

/// Holds the runtime's process-wide open settings (the expert-slot wiring and
/// INT4 strips requests) for one open, from setting them to the engine having
/// read them. Without it two opens at once can take each other's.
fn hold_open_settings() -> std::sync::MutexGuard<'static, ()> {
    static SETTINGS: std::sync::Mutex<()> = std::sync::Mutex::new(());
    // It guards no data, so a panicked open leaves nothing to distrust.
    SETTINGS.lock().unwrap_or_else(|p| p.into_inner())
}

/// What an open of `dir` with default options commits before its KV cache.
/// The open adds the cache and any drafter, so this never overstates it.
/// `None` when the install cannot be read, which the open reports better.
pub(crate) fn committed_floor(dir: &Path) -> Option<u64> {
    let arch = repack::peek_manifest_arch(dir).ok()?;
    let physical = runtime::physical_memory();
    let residency = runtime::resolve_expert_residency_for_install(
        dir,
        arch.family,
        expert_residency(&None).ok()?,
        physical,
    )
    .ok()?;
    let _settings = hold_open_settings();
    runtime::set_expert_slot_wiring(expert_slots_wiring(&None).ok()?);
    Some(
        model_io::committed_breakdown_with_wiring(
            dir,
            physical,
            crate::wire::expert_cache_slots(&None).ok()?,
            residency,
            runtime::effective_expert_slot_wiring(),
        )
        .total(),
    )
}

pub(crate) fn open_with_failure(
    model: &str,
    options: &OpenOptions,
) -> Result<Session, OpenFailure> {
    // EVERY OPTION IS MAPPED BEFORE ANYTHING IS READ FROM DISK, and that
    // ordering is worth keeping. A misspelled key is the caller's own
    // mistake and is answerable in microseconds, so answering it first
    // means a caller who sent both a bad path and a bad option hears about
    // the one they can fix from the header alone -- and it is what lets the
    // SwiftPM target, the only thing that can check `turbospark.h`
    // (`CLAUDE.md` Gotcha 2), reach these spellings with no install on the
    // machine.
    let max_context = sized(&options.max_context, "maxContext")?;
    // `sized` only proves a non-negative integer, and 0 is one: a session
    // opened at it allocates fine (`resolve_max_context` passes `Fixed(0)`
    // through as `resolved = 0`) and then every `ts_generate` fails with
    // "context overflow ... resolved window is 0", after the multi-GB open
    // already ran. Refused here, before anything is read from disk, for the
    // same reason the slot-count check below is.
    if max_context == Some(0) {
        return Err(OpenFailure::Failed(
            "maxContext must be at least 1, or \"auto\"".to_string(),
        ));
    }
    // **A SLOT COUNT OUTSIDE THE ALLOWED SET IS A PANIC LATER, IN PROCESS.**
    // `sized` only proves a non-negative integer; `ExpertCacheSlots::Fixed`
    // was built from it unvalidated, and this engine is linked into its host
    // (`swift/TurboSparkApp` has no server and no IPC), so the failure is not
    // an error a GUI can show -- it aborts the whole app. Every other front
    // end validates: `crates/invocation`'s parser, `crates/bench`'s and
    // `crates/server`'s argument loops, and `catalog::entry`. Root Gotcha 64
    // is the concrete case -- at `slots == top_k` a stale reservation leaves
    // no room for the next token's misses and `expert_cache.rs` panics on the
    // first multi-token prompt.
    //
    // The check lives in `wire::expert_cache_slots` because `ts_recommend_json`
    // and `ts_probe_json` take the same knob now, and a second copy of an
    // allowed set is the thing that goes stale.
    let expert_cache_slots = crate::wire::expert_cache_slots(&options.expert_cache_slots)?;
    let requested_expert_residency = expert_residency(&options.expert_residency)?;
    let requested_wiring = expert_slots_wiring(&options.expert_slots_wiring)?;
    let requested_strips = int4_strips(&options.int4_strips)?;
    // Mapped here with the rest, BEFORE anything is read from disk, so a
    // misspelled tier outranks a bad path in the error -- the rule this file
    // already follows, and what lets the SwiftPM target reach these spellings
    // with no install on the machine.
    let load_policy = runtime::LoadPolicy {
        guard: load_guard(&options.load_guard)?,
        min_auto_context: options.min_auto_context.unwrap_or(0),
    };
    let asked = speculation(&options.speculation)?;
    let requested_drafter = drafter(options.speculative_drafter.as_deref())?;
    let requested_steering_mode = options
        .steering_mode
        .as_deref()
        .map(steering_mode)
        .transpose()?;
    let requested_steering_scale = steering_scale(options.steering_scale)?;
    let requested_steering_target = steering_target(options.steering_target)?;
    let requested_steering_gate = steering_gate(options.steering_gate)?;
    let requested_steering_layers = options
        .steering_layers
        .as_deref()
        .map(layer_range)
        .transpose()?;
    // The SPELLING only. `resolve_profile` is where the OS is asked about
    // Low Power Mode and it stays below, next to the rate control it feeds.
    let requested_profile = options
        .power_profile
        .as_deref()
        .map(power_profile)
        .transpose()?;
    let kv_quant = kv_bits(&options.kv_bits)?;
    let requested_ane_mode = ane_prefill_mode(options.ane_prefill.as_deref())?;

    if options.steering.is_none()
        && (requested_steering_mode.is_some()
            || options.steering_scale.is_some()
            || requested_steering_layers.is_some()
            || options.steering_target.is_some()
            || options.steering_gate.is_some())
    {
        return Err(OpenFailure::Failed(
            "steering options given without a steering vector path".to_string(),
        ));
    }

    // `model` takes a path OR a `turbospark-model` alias, and an existing
    // directory always wins: a bare name that silently preferred an alias
    // would run a DIFFERENT model than the caller named, fluently and with
    // no error.
    let resolved = catalog::resolve_model_arg(model);
    let dir: &Path = resolved.as_path();
    if !dir.is_dir() {
        return Err(OpenFailure::Failed(format!(
            "{} is not a directory (and matched no installed alias)",
            dir.display()
        )));
    }
    let arch = repack::peek_manifest_arch(dir)?;
    // Captured before `arch` is moved into the runner. The manifest's own
    // spelling, which is what every other surface in this repo prints.
    let family = arch.family.as_str().to_string();
    // The enum form plus the width, for `visionSidecar == "auto"`'s store
    // resolution after the open below; both are Copy.
    let trunk_family = arch.family;
    let trunk_hidden_size = arch.hidden_size;

    let mut tokenizer = MfTokenizer::load_from_dir(dir)
        .map_err(|e| format!("failed to load a tokenizer from {}: {e}", dir.display()))?;

    let trained = repack::trained_context_meta::peek(dir);
    // Bound rather than computed inline: the vision pixel budget (Part B3)
    // needs the SAME committed-bytes figure `max_context` resolved against,
    // not a second read of the install. `committed_breakdown` resolves the
    // slot cache to what THIS open will actually request (`expert_cache_slots`,
    // already mapped above), not `committed_bytes`'s worst case, so a
    // `loadGuard: "custom"` ceiling is checked against a real allocation.
    let resolved_expert_residency = runtime::resolve_expert_residency_for_install(
        dir,
        arch.family,
        requested_expert_residency,
        runtime::physical_memory(),
    )?;
    // Set before the sizing below and the open, so both see the same
    // request (the environment override included).
    let open_settings = hold_open_settings();
    runtime::set_expert_slot_wiring(requested_wiring);
    let committed = model_io::committed_breakdown_with_wiring(
        dir,
        runtime::physical_memory(),
        expert_cache_slots,
        resolved_expert_residency,
        runtime::effective_expert_slot_wiring(),
    );
    // The drafter before the context: a qwen4_exp open that names an MTP
    // depth allocates the head's KV, scratch, expert slots and per-row
    // verify state on top of the trunk, and the window is sized with them
    // counted (`runtime::resolve_open_context`). See the drafter comment
    // further down for why it is resolved before the open at all.
    let choice = runtime::resolve_drafter(requested_drafter, dir);
    let policies = runtime::draft_policies(&choice, asked);
    let open_context = runtime::resolve_open_context(
        match max_context {
            Some(n) => runtime::MaxContext::Fixed(n),
            None => runtime::MaxContext::Auto,
        },
        dir,
        &arch,
        trained,
        // The window an install declaring NO trained context resolves to.
        // Deliberately not "whatever memory allows": that is every install
        // written before the field existed, and sizing those from free RAM
        // would take a 13 GB install from its documented 4,096 to a
        // six-figure window the first time anyone re-ran the same call.
        // Taken from `foundation` rather than restated, so it cannot drift
        // from what `turbospark-check` resolves for the same install.
        foundation::runtime_config::DEFAULT_MAX_CONTEXT,
        runtime::physical_memory(),
        committed,
        &load_policy,
        kv_quant,
        resolved_expert_residency,
        &policies,
    )
    .map_err(OpenFailure::ContextRefused)?;
    let plan = open_context.plan;
    // The policies the check settled on: an `auto` qwen4_exp head it
    // declined (no room beside the window, residency, vision) is `Off`, so
    // the open does not build what was not counted.
    let policies = open_context.policies;
    let mtp_declined = open_context.mtp_declined;
    // With an MTP head this carries the drafter's fixed bytes too, for the
    // prefill-bank limit and the vision pixel budget below.
    let committed = open_context.committed;

    // Steering policy is loaded before open, following CLI and server pattern.
    // The FFI wire shape carries ONE vector; the runtime's policy is a list,
    // so a single-vector open constructs `single` rather than hand-rolling a
    // one-element list it would then have to keep in step with.
    let steering_policy = if let Some(path_str) = options.steering.as_deref() {
        let path = Path::new(path_str);
        let mut set = repack::control_vector::load_control_vector(path)
            .map_err(|e| format!("steering {path_str}: {e}"))?;
        if let Some((start, end)) = requested_steering_layers {
            set.restrict_to_range(start, end);
        }
        let mode = requested_steering_mode
            .or(set.declared_mode)
            .unwrap_or_default();
        runtime::SteeringPolicy::single(
            set,
            mode,
            requested_steering_scale,
            requested_steering_target,
            requested_steering_gate,
        )
    } else {
        runtime::SteeringPolicy::off()
    };

    let profile = runtime::resolve_profile(requested_profile);
    let rate = runtime::rate_control_for(profile, options.max_tokens_per_sec);
    // The temperature is per turn and unknown here. A host that only samples
    // asks for `off` (`turbospark.h`, int4Strips).
    runtime::set_int4_strips(
        requested_strips,
        rate.is_active()
            .then_some("DFlash2 does not run under a rate limit"),
    );

    // THE DRAFTER IS RESOLVED BEFORE THE OPEN, exactly as the CLI's
    // `open_session` and the server's `RealChatModel::open` do it: the
    // policies below name exactly one drafter, and the wrong one is
    // indistinguishable from an install carrying none at all -- pinned at
    // `Mtp`, a DFlash2 install reports "carries no multi-token-prediction
    // head" and decodes sequentially with a working drafter on disk. `Auto`
    // reads the resident INDEX, which is kilobytes and not the weights.
    //
    // The three decisions are `runtime::speculation_policy`'s and are not
    // restated here: a second copy names the wrong cause the first time two
    // front ends disagree, which is why that module left `crates/cli` when
    // the server needed it.
    let mut runner = runtime::RealForwardRunner::open_with_residency(
        dir,
        arch,
        plan.resolved as usize,
        expert_cache_slots,
        policies,
        steering_policy.clone(),
        1,
        kv_quant,
        requested_expert_residency,
    )
    .map_err(|e| e.to_string())?;
    drop(open_settings);
    // **THE ONE PLACE THIS FILE DELIBERATELY DOES NOT MIRROR
    // `open_session`.** A GUI session is multi-turn by construction --
    // `swift/TurboSparkApp` opens one session per loaded model and calls
    // `generate` on it once per chat message for the session's whole
    // lifetime, exactly the shape `crates/cli/src/chat.rs`'s `--chat` REPL
    // is built on, and that file opts in for the identical reason ("the ONE
    // caller that opts in by default, because it is the one that is
    // multi-turn by construction and is named by no frozen row"). `generate`
    // already re-renders the WHOLE conversation every call
    // (`docs/SWIFT_BINDINGS.md`'s "Generating" section), which is exactly
    // what `runtime::kv_prefix`'s longest-common-prefix match needs to find
    // anything to reuse. Safe to enable unconditionally: a family with
    // recurrent state or a sliding-window ring past its slack silently
    // returns 0 reused tokens and falls back to a full prefill rather than
    // erroring (`crates/runtime/CLAUDE.md` Gotcha 30), so this cannot turn a
    // working session into a failing one, only a slower-than-necessary one
    // into a faster one.
    let prefix_reuse = options.prefix_reuse.unwrap_or(true);
    runner.set_prefix_reuse(prefix_reuse);
    if let Some(marker) = runner.image_part_marker() {
        tokenizer.set_image_part_marker(marker);
    }
    let temporary_limit = load_policy
        .guard
        .budget()
        .hard_cap
        .map(|cap| cap.saturating_sub(committed.slot_cache.saturating_add(plan.kv_bytes)));
    runner.configure_moe_prefill_bank(options.moe_prefill_bank, load_policy.guard, temporary_limit);
    runner.set_ane_prefill(
        requested_ane_mode,
        options
            .ane_prefill_dir
            .as_deref()
            .map(std::path::PathBuf::from),
    );

    // Vision memory sidecar (Part A4): attach BEFORE any image is ever
    // processed and before `vision_info` below reads `has_vision_tower` /
    // `vision_config` -- both already read whichever tower is current,
    // trunk's own or sidecar's, with no further change needed.
    //
    // `visionSidecar == "auto"` resolves against the default store AFTER
    // the trunk is open, by the trunk's own family and hidden size. A no-op
    // (own tower already present) or an absent tower stays text-only with
    // the reason in the returned diagnostics; an ambiguity is still a
    // failed open, because the revision pin is load-bearing and `auto`
    // never picks between towers.
    //
    // `verify_image_markers` catches a mismatched sidecar/tokenizer pairing
    // HERE, naming the actual ids, rather than letting it surface deep
    // inside `turbospark_vision_io::splice_and_walk` at the first image a
    // caller attaches.
    let requested_auto = options.vision_sidecar.as_deref() == Some("auto");
    let vision_sidecar_dir: Option<std::path::PathBuf> = if requested_auto {
        let store =
            catalog::Store::default_store().map_err(|e| format!("visionSidecar auto: {e}"))?;
        match catalog::resolve_vision_sidecar_auto(
            &store,
            runner.has_vision_tower(),
            trunk_family,
            trunk_hidden_size,
        )
        .map_err(|e| format!("visionSidecar auto: {e}"))?
        {
            catalog::AutoVisionSidecar::Attached(dir) => Some(dir),
            catalog::AutoVisionSidecar::TextOnly(reason) => {
                eprintln!("vision: auto -- {reason}");
                None
            }
        }
    } else {
        options
            .vision_sidecar
            .as_deref()
            .map(std::path::PathBuf::from)
    };
    let vision_sidecar_dir: Option<std::path::PathBuf> = match vision_sidecar_dir {
        Some(dir) => {
            runner
                .attach_vision_sidecar(&dir)
                .map_err(|e| format!("visionSidecar {}: {e}", dir.display()))?;
            let vision = runner.vision_config();
            // A CLIP tower (LLaVA) has no start token to pair with the marker; a
            // tower whose template renders a bare placeholder (Muse-Glimmer) wraps it.
            let verified = if runner.clip_image_ids().is_some()
                || runner.siglip_image_ids().is_some()
                || runner.deepseek_ocr_image_ids().is_some()
            {
                tokenizer.verify_bare_image_marker(vision.image_token_id as i32)
            } else if let Some((start, end)) = runner.image_wrap_ids() {
                tokenizer.verify_bare_image_placeholder(start, vision.image_token_id as i32, end)
            } else {
                tokenizer.verify_image_markers(
                    vision.vision_start_token_id as i32,
                    vision.image_token_id as i32,
                )
            };
            verified.map_err(|e| format!("visionSidecar {}: {e}", dir.display()))?;
            Some(dir)
        }
        None => None,
    };
    // After the sidecar attach above: LLaVA 1.6's tower arrives that way.
    if runner.is_llava_next_vision() {
        tokenizer.set_string_content_as_parts();
    }

    // **RESOLVED AS THOUGH EVERY TURN WERE DETERMINISTIC, which is the one
    // place this binding follows the SERVER rather than the CLI.** On the
    // CLI a process has one shaping, so `open_session` can settle both
    // halves at once. Here, as on a server, the temperature belongs to the
    // request: what is fixed at open is the INSTALL half -- does it carry a
    // drafter this engine can verify with -- and the per-turn half is
    // applied in `generate`.
    //
    // A NAMED block that cannot be served fails HERE, which is the whole
    // hard-fail/warn split: a caller who named a block is measuring, and a
    // session that quietly did not speculate is the number that ends up in
    // a table. `auto` opens and reports the reason instead.
    let speculation_plan = runtime::resolve_speculation(
        asked,
        choice.drafter,
        match choice.drafter {
            d if d.is_block_drafter() => runner.dflash_speculation_blocker(),
            // The note outranks the engine's own blocker where there is
            // one: both are true of a DFlash2-only install under `auto`,
            // and only one names something the caller can act on.
            // A head the context check declined comes next: the runner
            // opened without it and cannot know why.
            _ => choice
                .note
                .clone()
                .or(mtp_declined)
                .or_else(|| runner.speculation_blocker()),
        },
        true,
        runner.dflash_serving_block(),
    )?;
    let speculation_block = match &speculation_plan {
        runtime::SpeculationPlan::Enabled { block } => Some(*block),
        runtime::SpeculationPlan::Disabled { .. } => None,
    };
    // Only meaningful with a block: a plan that resolved to Disabled has no
    // cap to adapt under, and `info` must not report one.
    let speculation_adaptive =
        speculation_block.is_some() && matches!(asked, runtime::Speculation::Adaptive(_));
    // Which drafter decides whether a SAMPLED turn may speculate
    // (`generate::turn_block`): the step drafter yes, a block drafter no.
    let speculation_step_drafter =
        speculation_block.is_some() && !choice.drafter.is_block_drafter();

    let info = SessionInfo {
        model_path: dir.display().to_string(),
        family,
        max_context: plan.resolved,
        trained_context: plan.trained,
        // Reported rather than refused: RoPE extrapolates past the trained
        // context rather than failing, some checkpoints carry YaRN scaling
        // meant to exceed it, and an install written before the field
        // existed declares none -- so refusing would be enforced on some
        // installs and not others.
        past_trained_context: plan.past_trained,
        expert_cache_slots: runner.expert_cache_slots(),
        expert_residency: runner.resolved_expert_residency().as_str().to_string(),
        vocab_size: runner.vocab_size(),
        dialect: format!("{:?}", tokenizer.dialect),
        reasoning_support: match tokenizer.reasoning_support() {
            tokenizer::ReasoningSupport::Level => "level",
            tokenizer::ReasoningSupport::ToggleOnly => "toggleOnly",
            tokenizer::ReasoningSupport::None => "none",
        }
        .to_string(),
        // Five renders of a two-line conversation, at open only. The
        // alternative a GUI is otherwise forced into is a per-family table,
        // which is a second and staler copy of what the template states by
        // name (root Gotcha 56).
        reasoning_levels: tokenizer
            .accepted_reasoning_levels()
            .into_iter()
            .map(|level| level.as_str().to_string())
            .collect(),
        // `supported` is filled on BOTH arms and never left to `default()`.
        // An unsteered session on a family that steers perfectly well answers
        // `active: false, supported: true`, and a `default()` here would have
        // said `supported: false` -- a caller reading it would disable the
        // control for every model that is not already steering, i.e. all of
        // them at first open.
        steering: crate::wire::SteeringInfo {
            active: runner.steering_line().is_some(),
            supported: runner.steering_supported(),
            reason: runner.steering_unsupported_reason(),
            // The wire shape carries one mode and one scale, so a
            // multi-vector run reports vector 0's here and the full list on
            // `summary` (SteeringPolicy::primary's documented contract).
            mode: steering_policy
                .primary()
                .map(|v| v.mode.as_str().to_string()),
            scale: steering_policy.primary().map(|v| v.alpha as f64),
            summary: runner.steering_line(),
        },
        tool_calling: crate::wire::ToolCallingInfo {
            native: tokenizer.dialect.tool_call_support() == tokenizer::ToolCallSupport::Native,
            reason: tokenizer.dialect.tool_call_unsupported_reason(),
        },
        speculation: SpeculationInfo {
            block: speculation_block,
            adaptive: speculation_adaptive,
            drafter: speculation_block.map(|_| drafter_name(choice.drafter).to_string()),
            reason: match speculation_plan {
                runtime::SpeculationPlan::Disabled { reason } => reason,
                runtime::SpeculationPlan::Enabled { .. } => None,
            },
        },
        vision: vision_info(
            &runner,
            &tokenizer,
            vision_sidecar_dir.as_deref(),
            load_policy.guard,
            committed.total(),
            plan.kv_bytes,
        ),
        kv_bits: kv_quant.label(),
        prefix_reuse,
        prefix_rewind: runner.supports_prefix_rewind(),
        moe_prefill_bank_supported: runner.supports_moe_prefill_bank(),
        moe_prefill_bank_enabled: runner.moe_prefill_bank_enabled(),
        expert_slots_wiring: {
            let outcome = runner.expert_slot_wiring();
            crate::wire::ExpertSlotsWiringInfo {
                requested: outcome.requested.as_str().to_string(),
                active: outcome.active,
                wired_bytes: outcome.wired_bytes,
                reason: outcome.reason.clone(),
            }
        },
        int4_strips: {
            let outcome = runner.int4_strips();
            crate::wire::Int4StripsInfo {
                requested: outcome.requested.as_str().to_string(),
                active: outcome.active,
                reason: outcome.reason.clone(),
            }
        },
        ane_prefill: ane_prefill_info(
            requested_ane_mode,
            runner.ane_prefill_mode(),
            trunk_family == model_io::ModelFamily::QwenGdnDense,
            runtime::hardware_supports_ane_prefill(),
            runtime::ANE_PREFILL_BUILT,
            runner
                .ane_prefill_programs()
                .map(|p| p.display().to_string()),
        ),
        special_tokens: crate::wire::SpecialTokensInfo {
            bos_id: (tokenizer.bos_id >= 0).then_some(tokenizer.bos_id),
            eos_id: (tokenizer.eos_id >= 0).then_some(tokenizer.eos_id),
            pad_id: (tokenizer.pad_id >= 0).then_some(tokenizer.pad_id),
            end_of_turn_id: (tokenizer.end_of_turn_id >= 0).then_some(tokenizer.end_of_turn_id),
            stop_token_ids: tokenizer.stop_token_ids.iter().copied().collect(),
            think_start_id: tokenizer.think_start_id,
            think_end_id: tokenizer.think_end_id,
        },
    };

    let server_vision = crate::server_model::resolve_vision(
        &runner,
        &tokenizer,
        info.vision.active,
        load_policy.guard,
        committed.total(),
        plan.kv_bytes,
    );

    Ok(Session::new(SessionCore {
        engine: Mutex::new(Engine::Real(Box::new(runner))),
        tokenizer,
        cancel: Arc::new(AtomicBool::new(false)),
        max_context: plan.resolved,
        rate,
        speculation_block,
        speculation_adaptive,
        speculation_step_drafter,
        info,
        load_policy,
        committed_bytes: committed.total(),
        kv_bytes: plan.kv_bytes,
        server_vision,
    }))
}

/// Whether this install would actually SERVE an image, and why not when it
/// carries a tower and would not.
///
/// The config read is a `stat` and a parse of a few KB, done once at open so a
/// host can gate a control on the answer rather than discovering it on the
/// first attachment. Deliberately the same two conditions `attach_images`
/// checks, in the same order, so the gate and the refusal cannot disagree --
/// a detection probe must not be able to pass where its own resolver fails
/// (AGENTS.md Gotcha 52).
///
/// `sidecar_dir` is THIS session's own record of whether `visionSidecar` was
/// given and attached successfully, not a re-derivation from the runner:
/// `RealForwardRunner::vision_is_sidecar()` answers `None` until the tower
/// has actually been opened (lazily, on the first image), so it cannot tell
/// "install" from "sidecar" at OPEN time, which is when this struct is built.
fn vision_info(
    runner: &runtime::RealForwardRunner,
    tokenizer: &MfTokenizer,
    sidecar_dir: Option<&Path>,
    guard: model_io::LoadGuard,
    committed: u64,
    kv_bytes: u64,
) -> crate::wire::VisionInfo {
    if !runner.has_vision_tower() {
        return crate::wire::VisionInfo::default();
    }
    let image_token_id = runner.vision_config().image_token_id as i32;
    let (source, sidecar_path) = match sidecar_dir {
        Some(dir) => (Some("sidecar".to_string()), Some(dir.display().to_string())),
        None => (Some("install".to_string()), None),
    };
    // The Gemma 4 tower has no pixel-budget config: it serves the default
    // soft-token budget its install's KV ring is sized for, and reports the
    // resized-image ceiling that budget implies.
    if runner.gemma4_image_ids().is_some() {
        let soft = turbospark_vision_io::GEMMA4_DEFAULT_SOFT_TOKENS;
        let side = turbospark_vision_io::GEMMA4_PATCH;
        let pool = turbospark_vision_io::GEMMA4_POOL;
        return if sidecar_dir.is_some() {
            crate::wire::VisionInfo {
                active: false,
                image_token_id: None,
                reason: Some("a Gemma 4 vision tower cannot run from a sidecar yet".to_string()),
                source,
                sidecar_path,
                max_pixels: None,
            }
        } else {
            crate::wire::VisionInfo {
                active: true,
                image_token_id: Some(image_token_id),
                reason: None,
                source,
                sidecar_path,
                max_pixels: Some(soft * pool * pool * side * side),
            }
        };
    }
    // A CLIP tower (LLaVA) crops every image to one fixed square, so it has no
    // pixel budget to clamp: the answer is whether its processor config reads,
    // and the ceiling is the crop's own area.
    if runner.clip_image_ids().is_some() {
        return match crate::vision::clip_params(runner) {
            Ok(params) => crate::wire::VisionInfo {
                active: true,
                image_token_id: Some(image_token_id),
                reason: None,
                source,
                sidecar_path,
                max_pixels: Some(params.max_source_pixels()),
            },
            Err(reason) => crate::wire::VisionInfo {
                active: false,
                image_token_id: None,
                reason: Some(reason),
                source,
                sidecar_path,
                max_pixels: None,
            },
        };
    }
    // MiniCPM-V has no pixel budget: its best-fit resize holds every image to
    // about 448 squared, so the ceiling reported is that area. A sidecar is
    // refused by name (its pairing cannot tell its trunk from a Qwen3.6 one).
    if runner.is_minicpm_vision() {
        let path = runner.vision_dir().join("preprocessor_config.json");
        let readable = std::fs::read_to_string(&path)
            .map_err(|e| format!("{}: {e}", path.display()))
            .and_then(|json| {
                turbospark_vision_io::MiniCpmParams::from_preprocessor_config_json(&json)
                    .map_err(|e| format!("{}: {e}", path.display()))
            });
        return match (sidecar_dir.is_some(), readable) {
            (true, _) => crate::wire::VisionInfo {
                active: false,
                image_token_id: None,
                reason: Some("a MiniCPM-V vision tower cannot run from a sidecar".to_string()),
                source,
                sidecar_path,
                max_pixels: None,
            },
            (false, Ok(params)) => crate::wire::VisionInfo {
                active: true,
                image_token_id: Some(image_token_id),
                reason: None,
                source,
                sidecar_path,
                max_pixels: Some(params.scale_resolution * params.scale_resolution),
            },
            (false, Err(reason)) => crate::wire::VisionInfo {
                active: false,
                image_token_id: None,
                reason: Some(reason),
                source,
                sidecar_path,
                max_pixels: None,
            },
        };
    }
    // A SigLIP tower (DeepSeek-VL2) pads and tiles at fixed sizes, so it has no
    // pixel budget to clamp either: the ceiling is the largest candidate
    // resolution's area.
    if runner.siglip_image_ids().is_some() {
        return match crate::vision::siglip_params(runner) {
            Ok(params) => crate::wire::VisionInfo {
                active: true,
                image_token_id: Some(image_token_id),
                reason: None,
                source,
                sidecar_path,
                max_pixels: params.candidates.iter().map(|(w, h)| w * h).max(),
            },
            Err(reason) => crate::wire::VisionInfo {
                active: false,
                image_token_id: None,
                reason: Some(reason),
                source,
                sidecar_path,
                max_pixels: None,
            },
        };
    }
    // The Inkling 2 tower never resizes below its cap: an image is padded to
    // 40 px tiles, one token each, and only an image past 4,096 tiles is
    // downscaled. The ceiling reported is the cap's area.
    if runner.inkling2_image_ids().is_some() {
        let tile = turbospark_vision_io::INKLING2_TILE;
        return crate::wire::VisionInfo {
            active: true,
            image_token_id: Some(image_token_id),
            reason: None,
            source,
            sidecar_path,
            max_pixels: Some(turbospark_vision_io::INKLING2_MAX_TOKENS * tile * tile),
        };
    }
    // The Idefics3 / SmolVLM processor sizes every image off its own config
    // (longest edge, then whole tiles), so there is no pixel budget to clamp.
    if runner.idefics3_image_ids().is_some() {
        let path = runner.vision_dir().join("preprocessor_config.json");
        let params = std::fs::read_to_string(&path)
            .map_err(|e| format!("{}: {e}", path.display()))
            .and_then(|json| {
                turbospark_vision_io::Idefics3Params::from_preprocessor_config_json(&json)
                    .map_err(|e| format!("{}: {e}", path.display()))
            });
        return match params {
            Ok(params) => crate::wire::VisionInfo {
                active: true,
                image_token_id: Some(image_token_id),
                reason: None,
                source,
                sidecar_path,
                max_pixels: Some(params.longest_edge * params.longest_edge),
            },
            Err(reason) => crate::wire::VisionInfo {
                active: false,
                image_token_id: None,
                reason: Some(reason),
                source,
                sidecar_path,
                max_pixels: None,
            },
        };
    }
    // InternVL tiles every image into its own fixed squares, so there is no
    // pixel budget to clamp: the ceiling is the largest tile grid's area.
    if runner.internvl_image_ids().is_some() {
        return match crate::vision::internvl_layout(runner, tokenizer) {
            Ok(layout) => crate::wire::VisionInfo {
                active: true,
                image_token_id: Some(image_token_id),
                reason: None,
                source,
                sidecar_path,
                max_pixels: Some(
                    layout.params.max_dynamic * layout.params.tile * layout.params.tile,
                ),
            },
            Err(reason) => crate::wire::VisionInfo {
                active: false,
                image_token_id: None,
                reason: Some(reason),
                source,
                sidecar_path,
                max_pixels: None,
            },
        };
    }
    // A DeepSeek-OCR tower pads every image to one base view (1024 px, or
    // 2048 for Unlimited-SVG), so its ceiling is that view's area and there is
    // no pixel budget to clamp.
    if runner.deepseek_ocr_image_ids().is_some() {
        return match crate::vision::deepseek_ocr_params(runner) {
            Ok(params) => crate::wire::VisionInfo {
                active: true,
                image_token_id: Some(image_token_id),
                reason: None,
                source,
                sidecar_path,
                max_pixels: Some(params.base_size * params.base_size),
            },
            Err(reason) => crate::wire::VisionInfo {
                active: false,
                image_token_id: None,
                reason: Some(reason),
                source,
                sidecar_path,
                max_pixels: None,
            },
        };
    }
    match crate::vision::preprocess_params(
        runner,
        guard,
        runtime::physical_memory(),
        committed,
        kv_bytes,
    ) {
        Ok(params) => crate::wire::VisionInfo {
            active: true,
            image_token_id: Some(image_token_id),
            reason: None,
            source,
            sidecar_path,
            max_pixels: Some(params.max_pixels),
        },
        Err(reason) => crate::wire::VisionInfo {
            active: false,
            image_token_id: None,
            reason: Some(reason),
            source,
            sidecar_path,
            max_pixels: None,
        },
    }
}

pub(crate) const ANE_NOT_BUILT: &str = "this build does not include the ANE prefill split";
pub(crate) const ANE_DENSE_QWEN_ONLY: &str = "only supported for dense Qwen models";
pub(crate) const ANE_AUTO_NEEDS_M4: &str = "Auto enables it only on Apple Silicon M4 or newer";
pub(crate) const ANE_BREAK_DIAGNOSTIC: &str = "break diagnostic: every row runs on Steel";

/// The session's ANE split report, from what was asked (`requested`), what
/// the runner stored (`resolved`: `set_ane_prefill` keeps an explicit mode
/// as-is on every family and resolves `Auto`), and the facts that decide it.
///
/// `active` means the dense qwen prefill will try the split. Only that
/// family's prefill consults the mode, so an explicit `split` stored on any
/// other family is a no-op and must not read as active: the app's global
/// "On" sends `split` to every model it opens. An explicit `split` runs on
/// any chip (`docs/ENV.md`); M4+ is only `Auto`'s threshold, so `supported`
/// keeps meaning "Auto would turn it on". Programs that fail to load turn the
/// split off at the first chunk, after this report, so `active` cannot see
/// that.
pub(crate) fn ane_prefill_info(
    requested: runtime::AnePrefillMode,
    resolved: runtime::AnePrefillMode,
    dense_qwen: bool,
    chip_m4_or_newer: bool,
    built: bool,
    programs_dir: Option<String>,
) -> crate::wire::AnePrefillInfo {
    let runs = built && dense_qwen;
    let active = runs && resolved.is_split();
    let reason = if !built {
        Some(ANE_NOT_BUILT)
    } else if !dense_qwen {
        Some(ANE_DENSE_QWEN_ONLY)
    } else if active || requested == runtime::AnePrefillMode::Off {
        None
    } else if resolved == runtime::AnePrefillMode::Break {
        Some(ANE_BREAK_DIAGNOSTIC)
    } else if requested == runtime::AnePrefillMode::Auto && !chip_m4_or_newer {
        Some(ANE_AUTO_NEEDS_M4)
    } else {
        Some("prefill programs not found or inactive")
    };
    crate::wire::AnePrefillInfo {
        active,
        mode: resolved.as_str().to_string(),
        supported: runs && chip_m4_or_newer,
        reason: reason.map(str::to_string),
        programs_dir,
    }
}

/// The option MAPPERS, which are the half of this module reachable without a
/// multi-gigabyte install.
///
/// `tests/c_surface.rs` drives everything else here through a scripted
/// session; `open` itself needs a real one, so the wire spellings would
/// otherwise be covered by nothing at all.
#[cfg(test)]
#[path = "open_tests.rs"]
mod open_tests;
