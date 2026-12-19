//! `mistral_large5`'s draft head on a synthetic install: the head against a
//! CPU transcription of the reference, and the verify, rollback and loop
//! around it against plain decode.
//!
//! The weights are untrained, so nothing here says how often a real draft is
//! accepted, or what a round costs.

#![cfg(target_os = "macos")]

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use half::f16;
use model_io::ArchConfig;
use selection::ShapingConfig;
use turbospark_repack::{build_synthetic_mistral5_install_with, SyntheticMistral5};
use turbospark_runtime::{
    run_raw_completion, run_raw_completion_speculative, run_raw_completion_speculative_adaptive,
    spec_probe, ChunkedPrefillRunner, DflashDraftPolicy, DraftPolicies, ExpertCacheSlots,
    GenerationConfig, KvQuant, LogitProducer, MtpDraftPolicy, RealForwardRunner,
    SpeculativeProducer, SteeringPolicy,
};

// The trunk's tests use parts this file does not.
#[allow(dead_code)]
#[path = "common/mistral5_reference.rs"]
mod mistral5_reference;
use mistral5_reference::Reference;

const VOCAB: usize = 64;
const CONTEXT: usize = 96;

struct Install {
    dir: PathBuf,
    arch: ArchConfig,
}

impl Install {
    fn new() -> Self {
        Self::with(SyntheticMistral5::default())
    }

    fn with(options: SyntheticMistral5) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "turbospark-ml5-mtp-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let arch =
            build_synthetic_mistral5_install_with(&dir, VOCAB as i64, "ml5-mtp-toy", options)
                .expect("write install");
        Self { dir, arch }
    }

    fn try_open(&self, mtp: MtpDraftPolicy, slots: usize) -> Result<RealForwardRunner, String> {
        let policies = DraftPolicies {
            mtp,
            dflash: DflashDraftPolicy::Off,
        };
        RealForwardRunner::open_with_kv_quant(
            &self.dir,
            self.arch.clone(),
            CONTEXT,
            ExpertCacheSlots::Fixed(slots),
            policies,
            SteeringPolicy::off(),
            1,
            KvQuant::Off,
        )
        .map_err(|e| e.to_string())
    }

    /// With the head open `depth` deep, or closed at 0.
    fn open(&self, depth: usize) -> RealForwardRunner {
        let policy = if depth == 0 {
            MtpDraftPolicy::Off
        } else {
            MtpDraftPolicy::Fixed(depth)
        };
        let mut runner = self.try_open(policy, 8).expect("the install opens");
        runner.reset();
        runner
    }
}

impl Drop for Install {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

fn zeros(rows: usize) -> Vec<f16> {
    vec![f16::from_f32(0.0); rows * VOCAB]
}

fn step(runner: &mut RealForwardRunner, token: i32, position: usize) -> Vec<f16> {
    let mut logits = zeros(1);
    runner
        .produce(token, position, &mut logits)
        .unwrap_or_else(|e| panic!("token at {position}: {e}"));
    logits
}

fn draft(runner: &mut RealForwardRunner, next: i32, position: usize) -> Vec<f16> {
    let mut logits = zeros(1);
    runner
        .draft_step(next, position, &mut logits)
        .unwrap_or_else(|e| panic!("draft at {position}: {e}"));
    logits
}

fn tokens(len: usize) -> Vec<i32> {
    (0..len)
        .map(|i| ((i * i + 3 * i + 5) % VOCAB) as i32)
        .collect()
}

fn rel_err(got: &[f16], want: &[f32]) -> f32 {
    let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g.to_f32() - w).abs())
        .fold(0.0f32, f32::max);
    assert!(worst.is_finite() && peak > 0.0);
    worst / peak
}

/// A first draft from the trunk's row and a second from the first's, at every
/// position on both sides of the indexer's budget of 8. As in
/// `real_forward_mistral5.rs`, a sequence stops at its first near tie.
///
/// Only the first draft is bounded at its worst. The second starts from the
/// first's output, so it carries that rounding too, and this untrained layer
/// amplifies some inputs a lot: one draft 0.15 off was 0.008 off once the
/// reference was given the engine's own input (2026-12-19).
#[test]
fn a_draft_matches_the_reference_head() {
    const NEAR_TIE: f32 = 0.01;
    let install = Install::new();
    let mut runner = install.open(2);
    let mut errs = [Vec::new(), Vec::new()];
    let mut sparse = 0;
    for seed in 0..224i32 {
        let token = |i: usize| (seed * 29 + i as i32 * (37 + 2 * (seed / 64)) + 5) % VOCAB as i32;
        let mut reference = Reference::load(&install.dir, &install.arch);
        runner.reset();
        'positions: for position in 0..20 {
            reference.step(token(position) as usize);
            if reference.margin < NEAR_TIE {
                break;
            }
            step(&mut runner, token(position), position);
            let mut hidden = reference.hidden.clone();
            for (depth, errs) in errs.iter_mut().enumerate() {
                let next = token(position + 1 + depth);
                let (want, out) = reference.draft(&hidden, next as usize);
                if reference.margin < NEAR_TIE {
                    break 'positions;
                }
                let got = draft(&mut runner, next, position + depth);
                errs.push(rel_err(&got, &want));
                sparse += usize::from(position + depth >= 8);
                hidden = out;
            }
            reference.truncate_head(position + 1);
        }
    }
    for (depth, errs) in errs.iter_mut().enumerate() {
        errs.sort_by(f32::total_cmp);
        let at = |share: f32| errs[(errs.len() as f32 * share) as usize];
        let (median, most, worst) = (at(0.5), at(0.95), errs[errs.len() - 1]);
        println!(
            "draft {depth}: {} compared, median {median}, 95% {most}, worst {worst}",
            errs.len()
        );
        assert!(errs.len() >= 100, "{} drafts compared", errs.len());
        assert!(
            median <= 0.005 && most <= 0.02 && (depth > 0 || worst <= 0.03),
            "{median}, {most}, {worst}"
        );
    }
    assert!(sparse >= 50, "{sparse} sparse drafts");
}

/// Opening the head must not move a trunk bit, on either prompt path.
#[test]
fn an_open_head_leaves_the_trunk_alone() {
    let install = Install::new();
    let prompt = tokens(45);
    let run = |depth: usize| {
        let mut runner = install.open(depth);
        let walk: Vec<_> = (0..45).map(|i| step(&mut runner, prompt[i], i)).collect();
        runner.reset();
        let mut chunk = zeros(1);
        runner.prefill_chunk(&prompt, 0, &mut chunk).unwrap();
        (walk, chunk, step(&mut runner, 7, 45))
    };
    assert!(run(0) == run(3));
}

/// Chunks, single tokens and headless prefill leave the head the same cache,
/// which a draft reads all of.
#[test]
fn every_prompt_path_keeps_the_head_level() {
    let install = Install::new();
    let prompt = tokens(45);
    let mut runner = install.open(2);
    let finish = |runner: &mut RealForwardRunner| {
        assert_eq!(runner.mtp_kv_position(), 44, "one row waits for its token");
        let first = draft(runner, 9, 44);
        assert_eq!(
            runner.mtp_kv_position(),
            45,
            "a draft's own row is not kept"
        );
        (first, draft(runner, 21, 45))
    };
    for (i, &token) in prompt.iter().enumerate() {
        step(&mut runner, token, i);
    }
    let want = finish(&mut runner);
    runner.reset();
    for (i, &token) in prompt.iter().enumerate() {
        runner.produce_prefill(token, i, &mut zeros(1)).unwrap();
    }
    assert!(finish(&mut runner) == want, "headless prefill");
    for chunk in [1, 5, 16, 17, 45] {
        runner.reset();
        let mut at = 0;
        for part in prompt.chunks(chunk) {
            let next = prompt.get(at + part.len()).copied();
            runner
                .prefill_chunk_priming_drafter(part, at, &mut zeros(1), next)
                .unwrap();
            at += part.len();
        }
        assert!(finish(&mut runner) == want, "chunks of {chunk}");
    }
}

/// Every row of a verify is the row plain decode computes, and whatever is
/// kept of it leaves the state plain decode leaves: the next tokens and the
/// next drafts are the same bits. Two slots evict on almost every pass.
#[test]
fn a_verify_is_plain_decode_for_every_row_kept() {
    const DEPTH: usize = 4;
    let install = Install::new();
    // Below, across and past the indexer's budget.
    for prompt_len in [3, 6, 20] {
        let history = tokens(prompt_len);
        let feed = [11, 40, 3, 58, 26];
        let after = [7, 33, 12];
        for slots in [2, 8] {
            let open = |policy| {
                let mut runner = install.try_open(policy, slots).expect("opens");
                runner.reset();
                runner
                    .prefill_chunk(&history, 0, &mut zeros(1))
                    .expect("prompt");
                runner
            };
            for keep in 1..=feed.len() {
                let mut plain = open(MtpDraftPolicy::Fixed(DEPTH));
                let mut want = Vec::new();
                for (i, &t) in feed[..keep].iter().enumerate() {
                    want.extend(step(&mut plain, t, prompt_len + i));
                }

                let mut runner = open(MtpDraftPolicy::Fixed(DEPTH));
                // Drafts as a round would, from tokens the verify rejects.
                let base = prompt_len;
                draft(&mut runner, feed[0], base - 1);
                draft(&mut runner, 50, base);
                let point = SpeculativeProducer::checkpoint(&mut runner);
                let mut rows = zeros(feed.len());
                runner.verify(&feed, base, &mut rows).expect("verify");
                assert!(rows[..want.len()] == want[..], "verify rows");
                if keep < feed.len() {
                    SpeculativeProducer::rollback_retaining(&mut runner, &point, keep).unwrap();
                }
                SpeculativeProducer::commit_pending(&mut runner, keep).unwrap();
                runner.rewind_drafter(base + keep - 1).unwrap();

                let label = format!("prompt {prompt_len}, {slots} slots, kept {keep}");
                for (i, &t) in after.iter().enumerate() {
                    let at = base + keep + i;
                    let want = (draft(&mut plain, t, at - 1), draft(&mut plain, 19, at));
                    let got = (draft(&mut runner, t, at - 1), draft(&mut runner, 19, at));
                    assert!(got == want, "{label}: draft at {at}");
                    let want = step(&mut plain, t, at);
                    assert!(step(&mut runner, t, at) == want, "{label}: token at {at}");
                }
            }
        }
    }
}

fn tokenizer() -> tokenizer::MfTokenizer {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../tokenizer/tests/fixtures/ChatMLTokenizer");
    tokenizer::MfTokenizer::load_from_dir(&dir).expect("fixture tokenizer")
}

fn config(temperature: f64, max_new_tokens: u32) -> GenerationConfig {
    let shaping = if temperature == 0.0 {
        ShapingConfig::new(0.0, 0, None, 1.0, None)
    } else {
        ShapingConfig::new(temperature, 64, Some(0.95), 1.0, Some(7))
    };
    GenerationConfig {
        shaping: shaping.unwrap(),
        max_new_tokens,
        stop_strings: Vec::new(),
        extra_stop_tokens: Vec::new(),
        rate: Default::default(),
    }
}

/// The shipped loop commits plain greedy decode's tokens, and a second turn
/// continues from what it left.
#[test]
fn speculation_commits_the_plain_greedy_stream() {
    let install = Install::new();
    let tok = tokenizer();
    let prompt = tokens(13);
    let greedy = config(0.0, 40);
    let context = CONTEXT as u32;
    let plain = |ids: &[i32]| {
        let mut runner = install.open(0);
        run_raw_completion(&mut runner, &tok, ids, &greedy, context, VOCAB, |_| {})
            .expect("plain")
            .kv_backed_token_ids
    };
    let want = plain(&prompt);
    assert!(want.len() > prompt.len() + 20, "{} tokens", want.len());
    let mut second = want.clone();
    second.extend([4, 18, 31]);
    let want_second = plain(&second);
    for depth in [1, 2, 3] {
        let mut runner = install.open(depth);
        runner.set_prefix_reuse(true);
        for (ids, want, reused) in [
            (&prompt, &want, 0),
            (&second, &want_second, want.len() as u32),
        ] {
            let got = run_raw_completion_speculative(
                &mut runner,
                &tok,
                ids,
                &greedy,
                context,
                VOCAB,
                depth,
                |_| {},
            )
            .expect("speculative");
            assert_eq!(&got.kv_backed_token_ids, want, "depth {depth}");
            assert_eq!(got.reused_prefix_tokens as u32, reused, "depth {depth}");
        }
    }
}

/// A head with a hole in its cache cannot draft the next turn, so the prompt
/// starts over rather than failing at the first draft.
#[test]
fn a_prefix_is_reused_only_with_a_level_head() {
    let install = Install::new();
    let mut runner = install.open(2);
    runner.set_prefix_reuse(true);
    let prompt = tokens(12);
    for (rewind, reused) in [(None, 11), (Some(3), 0)] {
        runner.reset();
        for (i, &token) in prompt[..11].iter().enumerate() {
            step(&mut runner, token, i);
        }
        if let Some(position) = rewind {
            runner.rewind_drafter(position).unwrap();
        }
        assert_eq!(runner.try_reuse_prefix(&prompt), reused, "{rewind:?}");
    }
}

/// An untrained head is almost never accepted, so acceptance is forced here:
/// rounds that keep some, none and all of their drafts. Replaying the tokens
/// they committed must land on the state they left.
#[test]
fn forced_acceptance_leaves_the_state_of_the_tokens_it_committed() {
    let install = Install::new();
    let tok = tokenizer();
    let prompt = tokens(13);
    for (chance, depth) in [(0.5, 3), (0.8, 2), (1.0, 3), (0.5, 1)] {
        let mut runner = install.open(depth);
        spec_probe::install(Some(chance));
        let got = run_raw_completion_speculative(
            &mut runner,
            &tok,
            &prompt,
            &config(0.0, 40),
            CONTEXT as u32,
            VOCAB,
            depth,
            |_| {},
        );
        let record = spec_probe::take().expect("installed above");
        let ids = got.expect("speculative").kv_backed_token_ids;
        let kept: usize = record.rounds.iter().map(|r| r.accepted).sum();
        assert!(kept >= 8, "{kept} drafts kept at {chance}");

        let mut replay = install.open(depth);
        for (i, &t) in ids.iter().enumerate() {
            step(&mut replay, t, i);
        }
        let at = ids.len();
        let label = format!("chance {chance}, depth {depth}");
        assert!(
            draft(&mut runner, 9, at - 1) == draft(&mut replay, 9, at - 1),
            "{label}: the head's cache"
        );
        assert!(
            step(&mut runner, 9, at) == step(&mut replay, 9, at),
            "{label}: the trunk's state"
        );
    }
}

/// An adaptive run mixes plain rounds in, which must keep the head level for
/// the drafting round after them. This head is rarely right, so most rounds
/// end up plain.
#[test]
fn an_adaptive_run_falls_back_to_plain_rounds() {
    let install = Install::new();
    let tok = tokenizer();
    let prompt = tokens(13);
    let (greedy, context) = (config(0.0, 60), CONTEXT as u32);
    let mut plain = install.open(0);
    let want = run_raw_completion(&mut plain, &tok, &prompt, &greedy, context, VOCAB, |_| {})
        .expect("plain")
        .kv_backed_token_ids;
    let mut runner = install.open(3);
    spec_probe::install(None);
    let got = run_raw_completion_speculative_adaptive(
        &mut runner,
        &tok,
        &prompt,
        &greedy,
        context,
        VOCAB,
        3,
        1,
        |_| {},
    );
    let record = spec_probe::take().expect("installed above");
    assert_eq!(got.expect("adaptive").kv_backed_token_ids, want);
    let drafted: usize = record
        .rounds
        .iter()
        .filter(|r| r.width > 0)
        .map(|r| r.accepted + 1)
        .sum();
    let made = want.len() - prompt.len();
    assert!(drafted > 0 && drafted * 2 < made, "{drafted} of {made}");
    assert!(record.rounds.iter().all(|r| r.width <= 2));
    let at = want.len();
    let mut replay = install.open(3);
    for (i, &t) in want.iter().enumerate() {
        step(&mut replay, t, i);
    }
    assert!(draft(&mut runner, 9, at - 1) == draft(&mut replay, 9, at - 1));
}

/// Sampled rounds take the exact rejection path, which must run to the budget.
#[test]
fn sampled_speculation_runs() {
    let install = Install::new();
    let mut runner = install.open(2);
    let got = run_raw_completion_speculative(
        &mut runner,
        &tokenizer(),
        &tokens(13),
        &config(0.7, 24),
        CONTEXT as u32,
        VOCAB,
        2,
        |_| {},
    )
    .expect("sampled");
    assert!(got.kv_backed_token_ids.len() > 13);
}

#[test]
fn nothing_runs_until_a_verify_settles() {
    let install = Install::new();
    let mut runner = install.open(2);
    let prompt = tokens(5);
    runner.prefill_chunk(&prompt, 0, &mut zeros(1)).unwrap();
    runner.verify(&[1, 2], 5, &mut zeros(2)).unwrap();
    let pending = |runner: &mut RealForwardRunner| {
        let one = runner.produce(3, 7, &mut zeros(1)).unwrap_err();
        let chunk = runner.prefill_chunk(&[3], 7, &mut zeros(1)).unwrap_err();
        assert!(one.contains("which of its rows to keep"), "{one}");
        assert!(chunk.contains("which of its rows to keep"), "{chunk}");
        assert!(runner.draft_step(3, 6, &mut zeros(1)).is_err());
    };
    pending(&mut runner);
    assert!(runner.commit_pending(0).is_err());
    assert!(runner.commit_pending(3).is_err());
    pending(&mut runner);

    // A round that died keeps rows nobody vouched for.
    runner.discard_pending();
    let err = runner.produce(3, 7, &mut zeros(1)).unwrap_err();
    assert!(err.contains("reset before decoding again"), "{err}");
    runner.reset();
    step(&mut runner, 3, 0);
}

#[test]
fn a_bad_draft_or_verify_is_refused_and_changes_nothing() {
    let install = Install::new();
    let mut runner = install.open(2);
    let prompt = tokens(12);
    runner.prefill_chunk(&prompt, 0, &mut zeros(1)).unwrap();
    for (token, position, rows) in [(3, 10, 1), (3, 12, 1), (64, 11, 1), (-1, 11, 1), (3, 11, 2)] {
        assert!(
            runner
                .draft_step(token, position, &mut zeros(rows))
                .is_err(),
            "draft of {token} at {position}"
        );
    }
    for (feed, rows) in [(&[][..], 0), (&[1, 2, 3, 4][..], 4), (&[1, 2][..], 1)] {
        assert!(runner.verify(feed, 12, &mut zeros(rows)).is_err());
    }
    let mut clean = install.open(2);
    clean.prefill_chunk(&prompt, 0, &mut zeros(1)).unwrap();
    assert!(draft(&mut runner, 3, 11) == draft(&mut clean, 3, 11));
    assert!(step(&mut runner, 3, 12) == step(&mut clean, 3, 12));
}

/// The install carries a head by default; drafting waits to be asked.
#[test]
fn the_head_opens_only_for_a_named_depth() {
    let install = Install::new();
    for policy in [MtpDraftPolicy::Off, MtpDraftPolicy::Auto] {
        let runner = install.try_open(policy, 8).unwrap();
        assert_eq!(runner.mtp_draft_depth(), 0);
        let why = runner.speculation_blocker().expect("closed");
        assert!(why.contains("only when asked"), "{why}");
    }
    let runner = install.open(2);
    assert_eq!(runner.mtp_draft_depth(), 2);
    assert_eq!(runner.speculation_blocker(), None);
    let err = install
        .try_open(MtpDraftPolicy::Fixed(16), 8)
        .err()
        .expect("too deep");
    assert!(err.contains("holds 16 rows"), "{err}");

    let headless = Install::with(SyntheticMistral5 {
        headless: true,
        ..Default::default()
    });
    let runner = headless.try_open(MtpDraftPolicy::Auto, 8).unwrap();
    let why = runner.speculation_blocker().expect("no head");
    assert!(why.contains("no multi-token-prediction head"), "{why}");
    let err = headless
        .try_open(MtpDraftPolicy::Fixed(1), 8)
        .err()
        .expect("opened without a head");
    assert!(err.contains("no multi-token-prediction head"), "{err}");
}
