//! The DFlash2 verify against the one-token flow, on a synthetic install.
//!
//! The bar is `==` on logits: a verify that is only close commits a
//! different token than plain decode sooner or later, and nothing in the
//! output would say so. Run the file a second time with
//! `TURBOSPARK_INT4_MMA8=1 TURBOSPARK_INT4_MMA8_MIN_ROWS=1`, the 8-row tile a
//! real DFlash2 run takes, which this 128-wide fixture is otherwise too
//! small to reach.

use foundation::LogitValue;
use model_io::{ExpertCacheSlots, KvQuant};
use turbospark_repack::build_synthetic_muse_glimmer_install_with_dflash;

use crate::families::qwen::{DflashDraftPolicy, DraftPolicies, MtpDraftPolicy};
use crate::producer::{LogitProducer, SpeculativeProducer};
use crate::real_forward::RealForwardRunner;

const VOCAB: usize = 64;
const LAYERS: i64 = 8;
const BLOCK: usize = 7;
const MAX_CONTEXT: usize = 512;

fn install(tag: &str) -> (std::path::PathBuf, model_io::ArchConfig) {
    let dir = std::env::temp_dir().join(format!(
        "turbospark-muse-verify-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let arch =
        build_synthetic_muse_glimmer_install_with_dflash(&dir, VOCAB as i64, LAYERS, "tiny-muse")
            .expect("the install with a drafter writes");
    (dir, arch)
}

fn open_at(
    dir: &std::path::Path,
    arch: &model_io::ArchConfig,
    dflash: DflashDraftPolicy,
    kv_quant: KvQuant,
) -> RealForwardRunner {
    let mut runner = RealForwardRunner::open_with_kv_quant(
        dir,
        arch.clone(),
        MAX_CONTEXT,
        ExpertCacheSlots::Fixed(4),
        DraftPolicies {
            mtp: MtpDraftPolicy::Off,
            dflash,
        },
        crate::steering::SteeringPolicy::off(),
        1,
        kv_quant,
    )
    .expect("the install opens");
    // Whatever the shell exports: the exact arm, so a chunked prompt and a
    // walked one leave the same bits.
    runner.batched_gemv_prefill = false;
    runner.batched_gemv_prefill_auto = true;
    runner.prefill_steel = false;
    runner
}

/// The drafting runner and a plain one over the same install.
fn pair(tag: &str) -> (RealForwardRunner, RealForwardRunner) {
    let (dir, arch) = install(tag);
    let drafting = open_at(&dir, &arch, DflashDraftPolicy::Fixed(BLOCK), KvQuant::Off);
    let plain = open_at(&dir, &arch, DflashDraftPolicy::Off, KvQuant::Off);
    let _ = std::fs::remove_dir_all(&dir);
    (drafting, plain)
}

fn zeros(rows: usize) -> Vec<LogitValue> {
    vec![LogitValue::from_f32(0.0); rows * VOCAB]
}

fn bits(logits: &[LogitValue]) -> Vec<u16> {
    logits.iter().map(|v| v.to_bits()).collect()
}

fn token(i: usize) -> i32 {
    ((i * 37 + 11) % (VOCAB - 1)) as i32
}

fn step(runner: &mut RealForwardRunner, token: i32, position: usize) -> Vec<u16> {
    let mut logits = zeros(1);
    runner.produce(token, position, &mut logits).unwrap();
    bits(&logits)
}

fn argmax(row: &[u16]) -> i32 {
    let v = |i: usize| half::f16::from_bits(row[i]).to_f32();
    (0..row.len()).fold(0, |best, i| if v(i) > v(best) { i } else { best }) as i32
}

/// Every row of every verify is the plain run's step at that position,
/// through batches that start at every offset of the ring and cross its end.
#[test]
fn verify_rows_are_the_sequential_logits_across_a_ring_wrap() {
    let (mut drafting, mut plain) = pair("rows");
    let ring = drafting.kv.ring_capacity(0);
    assert!(ring > 0 && ring + 40 < MAX_CONTEXT, "ring {ring}");
    let mut position = 0;
    let mut straddled = 0;
    for round in 0.. {
        if position > 2 * ring + 20 {
            break;
        }
        let m = 1 + round % (BLOCK + 1);
        straddled += usize::from(position % ring + m > ring);
        let feed: Vec<i32> = (position..position + m).map(token).collect();
        let mut logits = zeros(m);
        drafting.verify(&feed, position, &mut logits).unwrap();
        drafting.commit_pending(m).unwrap();
        for (t, row) in logits.chunks(VOCAB).enumerate() {
            assert_eq!(
                bits(row),
                step(&mut plain, feed[t], position + t),
                "row {t} of {m} at {position}"
            );
        }
        position += m;
    }
    assert!(straddled > 0, "no verify crossed the ring's wrap");
}

/// Keeping any prefix of a verify leaves the runner where a plain run of
/// those tokens stands: the next steps agree bit for bit.
#[test]
fn a_kept_prefix_continues_as_the_plain_run() {
    let (mut drafting, mut plain) = pair("keep");
    let ring = drafting.kv.ring_capacity(0);
    let rows = BLOCK + 1;
    // The second start puts the wrap inside the verified rows.
    for start in [5, ring - 3] {
        for keep in 1..=rows {
            drafting.reset();
            plain.reset();
            for i in 0..start {
                step(&mut drafting, token(i), i);
                step(&mut plain, token(i), i);
            }
            let feed: Vec<i32> = (0..rows).map(|t| token(start + t)).collect();
            let point = SpeculativeProducer::checkpoint(&mut drafting);
            let mut logits = zeros(rows);
            drafting.verify(&feed, start, &mut logits).unwrap();
            if keep < rows {
                SpeculativeProducer::rollback_retaining(&mut drafting, &point, keep).unwrap();
            }
            drafting.commit_pending(keep).unwrap();
            for (t, &fed) in feed.iter().take(keep).enumerate() {
                step(&mut plain, fed, start + t);
            }
            for t in 0..3 {
                let next = token(1000 + t);
                assert_eq!(
                    step(&mut drafting, next, start + keep + t),
                    step(&mut plain, next, start + keep + t),
                    "step {t} after keeping {keep} of {rows} rows at {start}"
                );
            }
        }
    }
}

/// An unsettled verify blocks the next pass, and discarding it rewinds.
#[test]
fn an_unsettled_verify_is_refused_then_discarded() {
    let (mut drafting, mut plain) = pair("discard");
    for i in 0..4 {
        step(&mut drafting, token(i), i);
        step(&mut plain, token(i), i);
    }
    let point = SpeculativeProducer::checkpoint(&mut drafting);
    drafting.verify(&[1, 2, 3], 4, &mut zeros(3)).unwrap();
    assert!(drafting.commit_pending(4).is_err(), "more rows than fed");
    if crate::real_forward_rollback::gdn_lazy_tape() {
        assert!(drafting.produce(9, 7, &mut zeros(1)).is_err());
    }
    drafting.discard_pending();
    assert!(
        SpeculativeProducer::rollback_retaining(&mut drafting, &point, 1).is_err(),
        "nothing is left to keep"
    );
    assert_eq!(step(&mut drafting, 9, 4), step(&mut plain, 9, 4));
}

/// Whole speculative rounds commit the plain run's greedy stream. The
/// drafter is untrained, so nearly every round exercises the rollback; the
/// oracle proposals of every third round exercise acceptance.
#[test]
fn speculative_rounds_commit_the_plain_stream() {
    let (mut drafting, mut plain) = pair("stream");
    let wanted = drafting.kv.ring_capacity(0) + 40;
    let prompt: Vec<i32> = (0..6).map(token).collect();
    let mut reference = prompt.clone();
    let mut last = Vec::new();
    for (i, &t) in prompt.iter().enumerate() {
        last = step(&mut plain, t, i);
    }
    while reference.len() < wanted + BLOCK + 2 {
        let next = argmax(&last);
        reference.push(next);
        last = step(&mut plain, next, reference.len() - 1);
    }

    let mut logits = zeros(1);
    drafting
        .prefill_chunk_priming_drafter(&prompt, 0, &mut logits, None)
        .unwrap();
    let mut stream = prompt.clone();
    let mut next = argmax(&bits(&logits));
    let (mut full, mut partial) = (0, 0);
    for round in 0.. {
        if stream.len() >= wanted {
            break;
        }
        let base = stream.len();
        let mut proposals = Vec::new();
        drafting
            .draft_block(next, base, BLOCK, &mut proposals)
            .unwrap();
        assert_eq!(proposals.len(), BLOCK);
        if round % 3 == 0 {
            let good = 1 + round % BLOCK;
            proposals[..good].copy_from_slice(&reference[base + 1..base + 1 + good]);
        }
        let mut feed = vec![next];
        feed.extend(&proposals);
        let point = SpeculativeProducer::checkpoint(&mut drafting);
        let mut logits = zeros(feed.len());
        drafting.verify(&feed, base, &mut logits).unwrap();
        let rows: Vec<i32> = logits.chunks(VOCAB).map(|r| argmax(&bits(r))).collect();
        let hits = (0..BLOCK).take_while(|&i| proposals[i] == rows[i]).count();
        if hits < BLOCK {
            partial += 1;
            SpeculativeProducer::rollback_retaining(&mut drafting, &point, hits + 1).unwrap();
        } else {
            full += 1;
        }
        drafting.commit_pending(hits + 1).unwrap();
        drafting.rewind_drafter(base + hits).unwrap();
        stream.extend(&feed[..hits + 1]);
        next = rows[hits];
    }
    assert!(full > 0 && partial > 0, "{full} full, {partial} partial");
    assert_eq!(stream, reference[..stream.len()]);
}

/// The drafter conditions on the same captures and KV whichever trunk pass
/// fed it: a token walk, either prefill arm, or a verify.
#[test]
fn every_trunk_path_primes_the_drafter_identically() {
    let (mut runner, _) = pair("prime");
    let ids: Vec<i32> = (0..41).map(token).collect();
    let last = ids.len() - 1;
    let draft = |runner: &mut RealForwardRunner| {
        assert_eq!(runner.dflash_handoff_state(), Some((last, last, 1)));
        let mut proposals = Vec::new();
        runner
            .dflash_draft_block(9, ids.len(), &mut proposals)
            .unwrap();
        let rows: Vec<Vec<u16>> = (0..=BLOCK)
            .map(|r| {
                let mut row = zeros(1);
                runner.dflash_probe_logits(r, &mut row).unwrap();
                bits(&row)
            })
            .collect();
        (proposals, rows)
    };
    for (i, &t) in ids.iter().enumerate() {
        step(&mut runner, t, i);
        if i < last {
            runner.prime_drafter(ids[i + 1], i).unwrap();
        }
    }
    let walk = draft(&mut runner);

    for batched in [true, false] {
        runner.reset();
        runner.batched_gemv_prefill_auto = batched;
        for (start, end) in [(0, 23), (23, ids.len())] {
            let next = ids.get(end).copied();
            runner
                .prefill_chunk_priming_drafter(&ids[start..end], start, &mut zeros(1), next)
                .unwrap();
        }
        assert_eq!(draft(&mut runner), walk, "batched prefill {batched}");
    }

    // A verify's captured rows, written one by one as the walk writes them.
    runner.reset();
    let split = ids.len() - 6;
    for (i, &t) in ids[..split].iter().enumerate() {
        step(&mut runner, t, i);
        runner.prime_drafter(ids[i + 1], i).unwrap();
    }
    runner
        .verify(&ids[split..last], split, &mut zeros(last - split))
        .unwrap();
    runner.commit_pending(last - split).unwrap();
    runner.dflash_context_write(0, last - split).unwrap();
    step(&mut runner, ids[last], last);
    assert_eq!(draft(&mut runner), walk, "verify capture");
}

/// The reply to an image is text, so it verifies like any other. A row on
/// the image itself is refused, since the verify would embed its pad token.
#[test]
fn a_verify_after_an_image_is_the_sequential_run() {
    let (mut drafting, mut plain) = pair("image");
    let hidden = drafting.arch.hidden_size as usize;
    let prompt: Vec<i32> = (0..6).map(token).collect();
    for runner in [&mut drafting, &mut plain] {
        let image = crate::vision::VisionEmbedding {
            rows: vec![half::f16::from_f32(0.25).to_bits(); 2 * hidden],
            merged_tokens: 2,
            out_hidden: hidden,
            deepstack: Vec::new(),
            grid: turbospark_vision_io::GridThw::new(1, 2, 4),
        };
        let positions = turbospark_vision_io::MropePositions {
            triples: vec![(0, 0, 0); prompt.len()],
            spans: vec![turbospark_vision_io::ImageSpan { start: 2, len: 2 }],
            rope_delta: 0,
        };
        let vision =
            crate::vision::PromptVision::new(&[image], &positions, prompt.len(), hidden).unwrap();
        runner.prompt_vision = Some(vision);
    }
    assert!(!drafting.supports_chunked_drafter_prefill());

    step(&mut drafting, prompt[0], 0);
    let why = drafting
        .verify(&prompt[1..4], 1, &mut zeros(3))
        .expect_err("rows 2 and 3 are the image");
    assert!(why.to_string().contains("position 2"), "{why}");

    for (i, &t) in prompt.iter().enumerate() {
        if i > 0 {
            step(&mut drafting, t, i);
        }
        step(&mut plain, t, i);
    }
    let fed: Vec<i32> = (20..20 + BLOCK + 1).map(token).collect();
    let mut logits = zeros(fed.len());
    drafting.verify(&fed, prompt.len(), &mut logits).unwrap();
    for (i, (row, &t)) in logits.chunks(VOCAB).zip(&fed).enumerate() {
        assert_eq!(bits(row), step(&mut plain, t, prompt.len() + i), "row {i}");
    }
}

#[test]
fn the_blocker_names_what_it_refuses() {
    let (dir, arch) = install("blocker");
    let open = |policy, kv| open_at(&dir, &arch, policy, kv);
    let fixed = DflashDraftPolicy::Fixed(BLOCK);
    assert_eq!(open(fixed, KvQuant::Off).dflash_speculation_blocker(), None);
    let why = open(DflashDraftPolicy::Off, KvQuant::Off)
        .dflash_speculation_blocker()
        .expect("no drafter is open");
    assert!(why.contains("no DFlash2 drafter"), "{why}");
    let quant = KvQuant::TurboQuant {
        k_bits: 3,
        v_bits: 4,
    };
    let why = open(fixed, quant)
        .dflash_speculation_blocker()
        .expect("a quantized cache cannot take an M-row write");
    assert!(why.contains("TurboQuant"), "{why}");
    // The taps are in the sidecar and nowhere else.
    std::fs::remove_file(dir.join("dflash2/config.json")).unwrap();
    let opened = RealForwardRunner::open_with_options_and_speculation(
        &dir,
        arch.clone(),
        MAX_CONTEXT,
        4,
        DraftPolicies {
            mtp: MtpDraftPolicy::Off,
            dflash: fixed,
        },
    );
    assert!(opened.is_err(), "a Muse drafter has no default taps");
    let _ = std::fs::remove_dir_all(&dir);
}
