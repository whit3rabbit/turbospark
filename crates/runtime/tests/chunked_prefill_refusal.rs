#![cfg(target_os = "macos")]
//! The refuse-by-name contract for a chunked driver's INSTALL-level
//! refusals: `supports_chunked_prefill` and the driver's own refusal must
//! agree, so `--prefill-chunk`'s default routing falls back to sequential
//! silently while `prefill_chunk` itself, reached directly or via
//! `TURBOSPARK_PREFILL_CHUNK`, still names what it does not serve
//! (`crates/runtime/CLAUDE.md` Gotcha 14 / 7's A/B-seam contract).
//!
//! Until 2026-10-14 this file pinned that the whole qwen MoE flow
//! (`qwenGdnMoe`) was refused. It has a driver now
//! (`families/qwen/moe_prefill.rs`), and what is still refused at the install
//! level is `TURBOSPARK_QWEN_SHARED_READ_OVERLAP` and the driver's own kill
//! switch, `TURBOSPARK_QWEN_MOE_CHUNKED=0`, both read once at open. Each test
//! sets its variable under `ENV_LOCK`, so the two cannot leak into each other.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use half::f16;
use turbospark_repack::{build_synthetic_mistral5_install, build_synthetic_qwen_gdn_moe_install};
use turbospark_runtime::{ChunkedPrefillRunner, LogitProducer, RealForwardRunner};

/// Serializes the env mutations below: tests in one binary run in parallel.
static ENV_LOCK: Mutex<()> = Mutex::new(());

fn tempdir() -> std::path::PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "turbospark-chunked-refusal-{}-{unique}",
        std::process::id()
    ));
    std::fs::create_dir_all(&path).unwrap();
    path
}

#[test]
fn the_shared_read_overlap_seam_is_refused_by_name_and_by_the_predicate() {
    let dir = tempdir();
    let arch = build_synthetic_qwen_gdn_moe_install(&dir, 128, 4, 8, "tiny-qwen-refusal")
        .expect("qwen install builds");
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("TURBOSPARK_QWEN_SHARED_READ_OVERLAP", "1");
    let opened = RealForwardRunner::open(&dir, arch);
    std::env::remove_var("TURBOSPARK_QWEN_SHARED_READ_OVERLAP");
    let mut runner = opened.expect("qwen install opens");
    assert!(
        !runner.supports_chunked_prefill(),
        "an install the MoE driver refuses must not report chunked-prefill support"
    );
    let mut logits = vec![f16::from_f32(0.0); 128];
    let err = runner
        .prefill_chunk(&[5, 9], 0, &mut logits)
        .expect_err("the driver must refuse by name, not fall back");
    assert!(
        err.contains("TURBOSPARK_QWEN_SHARED_READ_OVERLAP"),
        "the refusal must name the seam; got {err}"
    );
}

#[test]
fn the_kill_switch_falls_back_to_sequential_and_is_refused_by_name() {
    let dir = tempdir();
    let arch = build_synthetic_qwen_gdn_moe_install(&dir, 128, 4, 8, "tiny-qwen-killswitch")
        .expect("qwen install builds");
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("TURBOSPARK_QWEN_MOE_CHUNKED", "0");
    let opened = RealForwardRunner::open(&dir, arch);
    std::env::remove_var("TURBOSPARK_QWEN_MOE_CHUNKED");
    let mut runner = opened.expect("qwen install opens");
    // `false` is what makes the CLI and server take the sequential path
    // without an error, which is the switch's whole purpose.
    assert!(
        !runner.supports_chunked_prefill(),
        "TURBOSPARK_QWEN_MOE_CHUNKED=0 must turn the MoE driver off"
    );
    let mut logits = vec![f16::from_f32(0.0); 128];
    let err = runner
        .prefill_chunk(&[5, 9], 0, &mut logits)
        .expect_err("a direct call must still be refused by name");
    assert!(err.contains("TURBOSPARK_QWEN_MOE_CHUNKED"), "got {err}");
}

/// Mistral 5's switch turns the same chunk into a token walk, so both arms of
/// an A/B take one chunk size. The default chunk is what shows which ran: with
/// the driver off a long one would only coarsen cancellation.
#[test]
fn the_mistral5_kill_switch_walks_the_chunk_to_the_same_logits() {
    let dir = tempdir();
    let arch = build_synthetic_mistral5_install(&dir, 64, "tiny-ml5-killswitch")
        .expect("mistral5 install builds");
    let tokens: Vec<i32> = (0..20).map(|i| (i * 7 + 3) % 64).collect();
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut runs = ["0", "1"].map(|value| {
        std::env::set_var("TURBOSPARK_MISTRAL5_CHUNKED_PREFILL", value);
        let opened = RealForwardRunner::open(&dir, arch.clone());
        std::env::remove_var("TURBOSPARK_MISTRAL5_CHUNKED_PREFILL");
        let mut runner = opened.expect("mistral5 install opens");
        assert!(runner.supports_chunked_prefill());
        let mut logits = vec![f16::from_f32(0.0); 64];
        // A chunk that does not end the prompt, then the one that does.
        runner
            .prefill_chunk_with_status(&tokens[..9], 0, &mut logits, false)
            .expect("first chunk");
        assert!(logits.iter().all(|l| l.to_f32() == 0.0), "the head ran");
        runner
            .prefill_chunk_with_status(&tokens[9..], 9, &mut logits, true)
            .expect("last chunk");
        (runner.default_prefill_chunk(), logits)
    });
    let [(walk_chunk, walk), (chunk, chunked)] = &mut runs;
    assert_eq!((*walk_chunk, *chunk), (128, 1024));
    assert_eq!(walk, chunked);
}

/// Routing before the mixer changes when the experts are read, not what any
/// kernel reads: every decoded row has the same bits with it off.
#[test]
fn the_mistral5_decode_overlap_switch_does_not_change_a_bit() {
    let dir = tempdir();
    let arch = build_synthetic_mistral5_install(&dir, 64, "tiny-ml5-overlap")
        .expect("mistral5 install builds");
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let [off, on] = ["0", "1"].map(|value| {
        std::env::set_var("TURBOSPARK_MISTRAL5_DECODE_OVERLAP", value);
        let opened = RealForwardRunner::open(&dir, arch.clone());
        std::env::remove_var("TURBOSPARK_MISTRAL5_DECODE_OVERLAP");
        let mut runner = opened.expect("mistral5 install opens");
        let mut logits = vec![f16::from_f32(0.0); 64];
        // Past the sparse attention's budget of 8 positions.
        let rows: Vec<Vec<f16>> = (0..20)
            .map(|i| {
                let token = (i as i32 * 7 + 3) % 64;
                runner.produce(token, i, &mut logits).expect("decode");
                logits.clone()
            })
            .collect();
        (rows, runner.phase_counters().routed_read_aheads)
    });
    let routed = arch.routed_layers().len() as u64;
    assert_eq!((off.1, on.1), (0, 20 * routed), "which arm ran");
    assert_eq!(off.0, on.0);
}
