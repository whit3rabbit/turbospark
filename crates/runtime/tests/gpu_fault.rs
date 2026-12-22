#![cfg(target_os = "macos")]
//! A command buffer the GPU does not finish must fail the call it served.
//!
//! Metal's wait returns normally on such a buffer, so without the check the
//! loop samples from whatever the buffer left behind and the user reads
//! fluent, wrong text. The fault is injected at the reporting seam
//! (`inject_gpu_fault_after`): the GPU still runs the work, so these cases
//! cover the reporting and the state rules, not a real hang.
//!
//! Every buffer of a step is failed in turn, because the routed flows commit
//! buffers nobody waits on and a check at the waits alone would miss them.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use foundation::LogitValue;
use turbospark_repack::{
    build_synthetic_gemma4_real_install, build_synthetic_qwen_gdn_dense_install_with_dflash,
    peek_manifest_arch,
};
use turbospark_runtime::{
    launch_count, ChunkedPrefillRunner, DflashDraftPolicy, DraftPolicies, LogitProducer,
    MtpDraftPolicy, RealForwardRunner, SpeculativeProducer,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);
const VOCAB: usize = 128;
const PROMPT: [i32; 6] = [5, 9, 2, 7, 1, 3];
/// More than any step below commits, so the walk ends by running out.
const MOST_BUFFERS: u32 = 64;

/// The launch counters are process-wide, so the cases here take turns.
fn alone() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    let guard = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    std::env::set_var("TURBOSPARK_LAUNCH_COUNT", "1");
    assert!(launch_count::enabled());
    guard
}

fn temp_dir() -> PathBuf {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("turbospark-gpu-fault-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn moe_runner() -> RealForwardRunner {
    let dir = temp_dir();
    let arch = build_synthetic_gemma4_real_install(&dir, VOCAB as i64, 2, 16, 4, 8, "gpu-fault")
        .expect("install builds");
    let mut runner =
        RealForwardRunner::open_with_options(&dir, arch, 4096, 16).expect("install opens");
    let _ = std::fs::remove_dir_all(&dir);
    runner.set_prefix_reuse(true);
    runner
}

fn bits(logits: &[LogitValue]) -> Vec<u16> {
    logits.iter().map(|v| v.to_bits()).collect()
}

fn feed(runner: &mut RealForwardRunner, tokens: &[i32], from: usize) -> Vec<LogitValue> {
    let mut logits = vec![LogitValue::from_f32(0.0); VOCAB];
    for (i, &token) in tokens.iter().enumerate() {
        runner
            .produce(token, from + i, &mut logits)
            .expect("a sound step");
    }
    logits
}

/// Fails each buffer `step` submits in turn. After every fault the call
/// errors, the state offers no reuse, the next call still errors, and a reset
/// makes the runner sound again. The walk ends at the first step no fault
/// reached, which must have checked every buffer it launched.
fn fail_every_buffer(
    runner: &mut RealForwardRunner,
    clean: &[u16],
    mut step: impl FnMut(&mut RealForwardRunner) -> Result<(), String>,
) {
    let mut longer = PROMPT.to_vec();
    longer.push(8);
    for n in 1..=MOST_BUFFERS {
        runner.reset();
        assert_eq!(
            bits(&feed(runner, &PROMPT, 0)),
            clean,
            "sound after reset {n}"
        );
        runner.inject_gpu_fault_after(n);
        let _ = launch_count::take();
        let Err(message) = step(runner) else {
            runner.inject_gpu_fault_after(0);
            assert_eq!(
                u64::from(n - 1),
                launch_count::take().command_buffers,
                "buffers checked against buffers launched"
            );
            return;
        };
        assert!(
            message.contains("did not finish command buffer"),
            "{n}: {message}"
        );
        assert_eq!(runner.try_reuse_prefix(&longer), 0, "buffer {n}");
        let mut logits = vec![LogitValue::from_f32(0.0); VOCAB];
        assert!(
            runner.produce(4, PROMPT.len() + 1, &mut logits).is_err(),
            "buffer {n}: the state stays refused until a reset"
        );
    }
    panic!("a step committed more than {MOST_BUFFERS} buffers");
}

#[test]
fn a_failed_buffer_fails_the_decode_step_it_belongs_to() {
    let _turn = alone();
    let mut runner = moe_runner();
    let clean = bits(&feed(&mut runner, &PROMPT, 0));
    fail_every_buffer(&mut runner, &clean, |runner| {
        let mut logits = vec![LogitValue::from_f32(0.0); VOCAB];
        runner.produce(4, PROMPT.len(), &mut logits)
    });
}

#[test]
fn a_failed_buffer_fails_the_prefill_chunk_it_belongs_to() {
    let _turn = alone();
    let mut runner = moe_runner();
    let clean = bits(&feed(&mut runner, &PROMPT, 0));
    fail_every_buffer(&mut runner, &clean, |runner| {
        let mut logits = vec![LogitValue::from_f32(0.0); VOCAB];
        runner.prefill_chunk(&[4, 6, 0, 11], PROMPT.len(), &mut logits)
    });
}

#[test]
fn without_a_fault_the_same_state_is_reused() {
    let _turn = alone();
    let mut runner = moe_runner();
    feed(&mut runner, &PROMPT, 0);
    let mut longer = PROMPT.to_vec();
    longer.push(8);
    assert_eq!(runner.try_reuse_prefix(&longer), PROMPT.len());
}

/// A speculative round's own calls: the draft, the verify, and the fold that
/// commits the accepted rows without waiting for them.
#[test]
fn a_failed_buffer_fails_the_speculative_round() {
    const WIDE_VOCAB: usize = 248_100;
    const BLOCK: usize = 2;
    let _turn = alone();
    let dir = temp_dir();
    build_synthetic_qwen_gdn_dense_install_with_dflash(&dir, WIDE_VOCAB as i64, 64, "fault", 4)
        .expect("install builds");
    let arch = peek_manifest_arch(&dir).expect("manifest");
    let policies = DraftPolicies {
        mtp: MtpDraftPolicy::Off,
        dflash: DflashDraftPolicy::Fixed(BLOCK),
    };
    let mut runner =
        RealForwardRunner::open_with_options_and_speculation(&dir, arch, 4096, 16, policies)
            .expect("install opens");
    let _ = std::fs::remove_dir_all(&dir);

    runner.set_prefix_reuse(true);

    let base = PROMPT.len();
    let mut logits = vec![LogitValue::from_f32(0.0); WIDE_VOCAB];
    let mut prefill = |runner: &mut RealForwardRunner| {
        runner.reset();
        runner
            .prefill_chunk_priming_drafter(&PROMPT, 0, &mut logits, None)
            .expect("a sound prefill");
    };
    let mut verified = vec![LogitValue::from_f32(0.0); WIDE_VOCAB];
    let mut round = |runner: &mut RealForwardRunner| -> Result<Vec<i32>, String> {
        let mut proposals = Vec::new();
        runner.draft_block(9, base, BLOCK, &mut proposals)?;
        // One row, the shape of a round whose proposals were all refused: it
        // leaves the drafter one row behind, which reuse accepts.
        let feed = vec![9];
        runner.verify(&feed, base, &mut verified)?;
        runner.commit_pending(feed.len())?;
        runner.record_committed(&feed, base);
        Ok(feed)
    };
    let mut prompt = PROMPT.to_vec();
    prompt.push(9);
    prefill(&mut runner);
    assert_eq!(runner.try_reuse_prefix(&prompt), base, "a sound prefix");

    for n in 1..=MOST_BUFFERS {
        prefill(&mut runner);
        runner.inject_gpu_fault_after(n);
        match round(&mut runner) {
            Err(message) => {
                assert!(
                    message.contains("did not finish command buffer"),
                    "{n}: {message}"
                );
                assert_eq!(runner.try_reuse_prefix(&prompt), 0, "buffer {n}");
            }
            // The fold runs behind the host, so its failure is still unseen
            // when the round returns. The next turn must see it.
            Ok(feed) => {
                let mut next = PROMPT.to_vec();
                next.extend_from_slice(&feed);
                next.push(9);
                assert_eq!(runner.try_reuse_prefix(&next), 0, "the fold's failure");
                assert!(n > 2, "only {} buffers were checked", n - 1);

                runner.inject_gpu_fault_after(0);
                prefill(&mut runner);
                let feed = round(&mut runner).expect("a sound round");
                next.truncate(base);
                next.extend_from_slice(&feed);
                next.push(9);
                assert_eq!(runner.try_reuse_prefix(&next), base + feed.len());
                return;
            }
        }
    }
    panic!("a round committed more than {MOST_BUFFERS} buffers");
}
