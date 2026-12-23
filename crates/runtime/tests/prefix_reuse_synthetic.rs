#![cfg(target_os = "macos")]
//! What a reused turn computes, against the same prompt prefilled in full.
//! Synthetic installs, no network.
//!
//! A drafter ends a turn one row behind the trunk, and `try_reuse_prefix`
//! must write that row before the continued turn's prefill overwrites what it
//! is made from. A missing row is an error on some paths and a silently worse
//! draft on others, so the oracle is the next draft's own logits, not just
//! the reuse count. The last case is the target's side: a sliding-window ring
//! must not be read past rows that earlier rewinds let the writes overwrite.

use foundation::LogitValue;
use model_io::ArchConfig;
use turbospark_repack as repack;
use turbospark_runtime::{
    DflashDraftPolicy, DraftPolicies, LogitProducer, MtpDraftPolicy, RealForwardRunner,
    SpeculativeProducer,
};

const DEPTH: usize = 2;
const PROMPT: [i32; 8] = [5, 7, 9, 11, 13, 15, 17, 19];
const TAIL: [i32; 5] = [23, 29, 31, 37, 41];
const ANCHOR: i32 = 21;

struct TempDir(std::path::PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(tag: &str) -> TempDir {
    let dir = std::env::temp_dir().join(format!("turbospark-reuse-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    TempDir(dir)
}

fn open(dir: &TempDir, arch: ArchConfig, policies: DraftPolicies) -> RealForwardRunner {
    let mut runner =
        RealForwardRunner::open_with_options_and_speculation(&dir.0, arch, 1024, 16, policies)
            .expect("the synthetic install opens");
    runner.set_prefix_reuse(true);
    // The scalar arm is bit-equal to a token walk; Steel is not.
    runner.set_batched_gemv_prefill(true);
    runner.set_prefill_steel(false);
    runner
}

fn dflash(block: usize) -> DraftPolicies {
    DraftPolicies {
        mtp: MtpDraftPolicy::Off,
        dflash: DflashDraftPolicy::Fixed(block),
    }
}

/// The speculative loop's prefill of `ids[from..]`, by whichever route the
/// producer offers it.
fn prefill(runner: &mut RealForwardRunner, ids: &[i32], from: usize, vocab: usize) {
    let mut logits = vec![LogitValue::from_f32(0.0); vocab];
    if runner.supports_chunked_drafter_prefill() {
        runner
            .prefill_chunk_priming_drafter(&ids[from..], from, &mut logits, None)
            .expect("chunked prefill priming the drafter");
        return;
    }
    for i in from..ids.len() {
        runner.produce(ids[i], i, &mut logits).expect("produce");
        if i + 1 < ids.len() {
            runner.prime_drafter(ids[i + 1], i).expect("prime");
        }
    }
}

/// The next draft off a prefilled prompt: every logit the drafter computed.
fn draft(runner: &mut RealForwardRunner, base: usize, vocab: usize) -> Vec<f32> {
    let mut row = vec![LogitValue::from_f32(0.0); vocab];
    let mut all = Vec::new();
    if runner.drafts_block_passes() {
        let mut proposals = Vec::new();
        runner
            .draft_block(ANCHOR, base, DEPTH, &mut proposals)
            .expect("draft block");
        for r in 0..=DEPTH {
            runner.dflash_probe_logits(r, &mut row).expect("probe");
            all.extend(row.iter().map(|v| v.to_f32()));
        }
    } else {
        runner
            .draft_step(ANCHOR, base - 1, &mut row)
            .expect("draft step");
        all.extend(row.iter().map(|v| v.to_f32()));
    }
    all
}

/// One round that accepts nothing, in the shipped loop's order.
fn rejected_round(runner: &mut RealForwardRunner, next: i32, base: usize, vocab: usize) {
    let mut proposals = Vec::new();
    if runner.drafts_block_passes() {
        runner
            .draft_block(next, base, DEPTH, &mut proposals)
            .expect("draft block");
    } else {
        let mut row = vec![LogitValue::from_f32(0.0); vocab];
        let mut token = next;
        for i in 0..=DEPTH {
            runner
                .draft_step(token, base - 1 + i, &mut row)
                .expect("draft step");
            token = 43 + i as i32;
        }
        proposals = vec![43, 44];
    }
    let mut feed = vec![next];
    feed.extend_from_slice(&proposals);
    let mut logits = vec![LogitValue::from_f32(0.0); feed.len() * vocab];
    let point = SpeculativeProducer::checkpoint(runner);
    runner.verify(&feed, base, &mut logits).expect("verify");
    SpeculativeProducer::rollback_retaining(runner, &point, 1).expect("rollback");
    runner.commit_pending(1).expect("commit");
    runner.record_committed(&feed[..1], base);
    runner.rewind_drafter(base).expect("rewind the drafter");
}

/// Both ways a turn leaves the drafter one row behind: it stopped right after
/// the prompt, or after a round that accepted nothing.
fn a_reused_turn_drafts_as_a_full_prefill_does(mut runner: RealForwardRunner, vocab: usize) {
    for rounds in [0, 1] {
        let mut fed = PROMPT.to_vec();
        runner.reset();
        prefill(&mut runner, &fed, 0, vocab);
        for _ in 0..rounds {
            rejected_round(&mut runner, 27, fed.len(), vocab);
            fed.push(27);
        }

        let mut next_turn = fed.clone();
        next_turn.extend_from_slice(&TAIL);
        assert_eq!(
            runner.try_reuse_prefix(&next_turn),
            fed.len(),
            "{rounds} rounds: an exact continuation reuses everything fed"
        );
        prefill(&mut runner, &next_turn, fed.len(), vocab);
        let reused = draft(&mut runner, next_turn.len(), vocab);

        runner.reset();
        prefill(&mut runner, &next_turn, 0, vocab);
        let fresh = draft(&mut runner, next_turn.len(), vocab);
        assert!(
            fresh.iter().any(|v| *v != fresh[0]),
            "a constant draft would compare equal whatever the drafter read"
        );
        assert!(
            reused == fresh,
            "{rounds} rounds: the reused turn's draft differs from a full prefill's"
        );
    }
}

#[test]
fn an_mtp_head_is_level_after_reuse() {
    const VOCAB: i64 = 128;
    let dir = temp_dir("mtp");
    let arch = repack::build_synthetic_qwen_gdn_dense_install_with_mtp(&dir.0, VOCAB, 4, "mtp", 4)
        .expect("install");
    let runner = open(&dir, arch, DraftPolicies::mtp(MtpDraftPolicy::Fixed(DEPTH)));
    a_reused_turn_drafts_as_a_full_prefill_does(runner, VOCAB as usize);
}

#[test]
fn a_dflash_drafter_is_level_after_reuse_on_dense_qwen() {
    const VOCAB: i64 = 248_100;
    let dir = temp_dir("dflash-dense");
    let arch =
        repack::build_synthetic_qwen_gdn_dense_install_with_dflash(&dir.0, VOCAB, 64, "d", 4)
            .expect("install");
    a_reused_turn_drafts_as_a_full_prefill_does(open(&dir, arch, dflash(DEPTH)), VOCAB as usize);
}

/// The routed flow primes one token at a time, where the missing row was an
/// error rather than a stale one.
#[test]
fn a_dflash_drafter_is_level_after_reuse_on_moe_qwen() {
    const VOCAB: i64 = 256;
    let dir = temp_dir("dflash-moe");
    let (arch, _) =
        repack::build_synthetic_qwen_gdn_moe_install_with_dflash(&dir.0, VOCAB, 12, 8, "m")
            .expect("install");
    a_reused_turn_drafts_as_a_full_prefill_does(open(&dir, arch, dflash(DEPTH)), VOCAB as usize);
}

/// Two trunk passes with no priming between them: the capture holds only the
/// second row, and writing it alone would step the cursor over the first.
#[test]
fn a_drafter_context_gap_is_refused() {
    const VOCAB: usize = 256;
    let dir = temp_dir("dflash-gap");
    let (arch, _) = repack::build_synthetic_qwen_gdn_moe_install_with_dflash(
        &dir.0,
        VOCAB as i64,
        12,
        8,
        "gap",
    )
    .expect("install");
    let mut runner = open(&dir, arch, dflash(DEPTH));
    let mut logits = vec![LogitValue::from_f32(0.0); VOCAB];
    runner.produce(5, 0, &mut logits).expect("produce");
    runner.produce(7, 1, &mut logits).expect("produce");
    let err = runner
        .draft_block(ANCHOR, 2, DEPTH, &mut Vec::new())
        .expect_err("row 0 was never written");
    assert!(err.contains("gap"), "{err}");
}

#[test]
fn a_dflash_drafter_is_level_after_reuse_on_muse() {
    const VOCAB: i64 = 256;
    let dir = temp_dir("dflash-muse");
    let arch = repack::build_synthetic_muse_glimmer_install_with_dflash(&dir.0, VOCAB, 12, "g")
        .expect("install");
    a_reused_turn_drafts_as_a_full_prefill_does(open(&dir, arch, dflash(DEPTH)), VOCAB as usize);
}

/// Window 64 in a 192-row ring: 128 rows of slack. Turns that each step back
/// 100 tokens pass a per-rewind check, and the third read rows the first
/// prompt had overwritten.
#[test]
fn turns_that_keep_stepping_back_match_a_full_prefill() {
    const VOCAB: usize = 128;
    let dir = temp_dir("ring");
    let arch =
        repack::build_synthetic_gemma4_real_install(&dir.0, VOCAB as i64, 2, 16, 4, 64, "ring")
            .expect("install");
    let mut runner = open(&dir, arch, DraftPolicies::off());
    let walk = |runner: &mut RealForwardRunner, ids: &[i32], from: usize| {
        let mut logits = vec![LogitValue::from_f32(0.0); VOCAB];
        for (i, &id) in ids.iter().enumerate().skip(from) {
            if i + 1 == ids.len() {
                runner.produce(id, i, &mut logits).expect("produce");
            } else {
                runner.produce_prefill(id, i, &mut logits).expect("prefill");
            }
        }
        logits.iter().map(|v| v.to_f32()).collect::<Vec<f32>>()
    };

    let base: Vec<i32> = (0..400)
        .map(|i: i32| (i * 37 + i * i * 11) % 120 + 2)
        .collect();
    runner.reset();
    walk(&mut runner, &base, 0);
    let mut turns = Vec::new();
    for (i, keep) in [300usize, 200, 100].into_iter().enumerate() {
        let mut ids = base[..keep].to_vec();
        ids.push((base[keep] + 1 + i as i32) % 120);
        let reused = runner.try_reuse_prefix(&ids);
        if reused == 0 {
            runner.reset();
        }
        turns.push((reused, walk(&mut runner, &ids, reused), ids));
    }
    assert_eq!(turns[0].0, 300, "one step back within the slack is reused");
    for (reused, got, ids) in &turns {
        runner.reset();
        let fresh = walk(&mut runner, ids, 0);
        assert!(
            *got == fresh,
            "{} tokens, {reused} reused: logits differ from a full prefill",
            ids.len()
        );
    }
}
