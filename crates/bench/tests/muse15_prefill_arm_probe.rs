#![cfg(target_os = "macos")]
//! The gates of the `muse_glimmer` Steel prefill arm (INT4 GEMMs on the
//! matrix units at a 64-row micro-batch,
//! `families/museglimmer/prefill_batched.rs`) on a REAL Muse-Glimmer-1.5-30B
//! INT4 install, alone and with the GQA-shared attention kernel (the shipped
//! pair). The memory oracle and the quality gate prefill per token, so
//! neither ever runs the Steel arm.
//!
//! The reference is the exact batched arm, which must equal the per-token
//! loop bit for bit; the quality gate re-checks that on its first two cases.
//! It compares the next-token distribution at the prompt's end and then at 32
//! teacher-forced decode steps on the reference's own greedy ids. Decode is
//! the same code in both arms, so those steps measure the K/V cache the
//! prefill wrote. Every other case starts with a 37-token span, as a reused
//! prefix does, so its batches sit off the ring's grid; the 3000-token case
//! wraps the 2176-slot ring.
//!
//! Bars, the Qwen2 matrix arm's, fixed before the first run: mean
//! KL(reference || arm) under 1e-3 nats and top-1 agreement of at least 99%,
//! each over the prompt ends and the decode steps separately.
//!
//! One test per process, one process at a time:
//!
//! ```sh
//! TURBOSPARK_MUSEGLIMMER15_INSTALL_DIR=~/.turbospark/models/text/museglimmer-1.5-ij.gturbo \
//!   cargo test -p turbospark-bench --release --test muse15_prefill_arm_probe -- \
//!   --ignored --nocapture --exact muse15_steel_prefill_quality
//! ```

use foundation::LogitValue;
use gpu::DecodeAttentionKernel;
use runtime::{ChunkedPrefillRunner, LogitProducer, RealForwardRunner};
use turbospark_bench::logit_compare;
use turbospark_bench::real_model::open_model_runner_with_context;

const CHUNK: usize = 128;
const DECODE_STEPS: usize = 32;
/// (prompt length, how many different corpus slices of it).
const CASES: [(usize, usize); 5] = [(64, 3), (200, 3), (500, 3), (1000, 2), (3000, 1)];
const MEAN_KL_BOUND: f64 = 1e-3;
const TOP1_FLOOR: f64 = 0.99;

#[derive(Clone, Copy, PartialEq)]
enum Arm {
    PerToken,
    Exact,
    Steel,
    /// Steel prefill with the GQA-shared attention kernel, which decode and
    /// every prefill row then run; the other arms keep the barrier kernel.
    SteelGqa,
}

fn select(runner: &mut RealForwardRunner, arm: Arm) {
    runner.set_batched_gemv_prefill(arm != Arm::PerToken);
    runner.set_prefill_steel(matches!(arm, Arm::Steel | Arm::SteelGqa));
    runner.set_decode_attention_kernel(if arm == Arm::SteelGqa {
        DecodeAttentionKernel::GqaShared
    } else {
        DecodeAttentionKernel::Barrier
    });
}

fn open(context: u32) -> (RealForwardRunner, tokenizer::MfTokenizer) {
    for var in [
        "TURBOSPARK_BATCHED_GEMV",
        "TURBOSPARK_PREFILL_STEEL",
        "TURBOSPARK_ATTN_DECODE_KERNEL",
    ] {
        assert!(
            std::env::var_os(var).is_none(),
            "{var} is set; this probe chooses the arms itself"
        );
    }
    let dir = std::env::var_os("TURBOSPARK_MUSEGLIMMER15_INSTALL_DIR")
        .expect("TURBOSPARK_MUSEGLIMMER15_INSTALL_DIR");
    open_model_runner_with_context(std::path::Path::new(&dir), 16, context).expect("open")
}

/// Feeds `ids` as one `first`-token span and then `CHUNK`-token ones. Returns
/// the last logits and the slowest span's wall time in milliseconds.
fn prefill(
    runner: &mut RealForwardRunner,
    ids: &[i32],
    first: usize,
    vocab: usize,
) -> (Vec<LogitValue>, f64) {
    runner.reset();
    let mut logits = vec![LogitValue::from_f32(0.0); vocab];
    let (mut offset, mut take, mut slowest) = (0, first, 0.0f64);
    while offset < ids.len() {
        let end = (offset + take).min(ids.len());
        let started = std::time::Instant::now();
        runner
            .prefill_chunk(&ids[offset..end], offset, &mut logits)
            .expect("chunked prefill");
        slowest = slowest.max(started.elapsed().as_secs_f64() * 1e3);
        (offset, take) = (end, CHUNK);
    }
    (logits, slowest)
}

fn wide(logits: &[LogitValue]) -> Vec<f64> {
    logits.iter().map(|v| v.to_f32() as f64).collect()
}

fn greedy(logits: &[LogitValue]) -> i32 {
    (0..logits.len())
        .max_by(|&a, &b| logits[a].to_f32().total_cmp(&logits[b].to_f32()))
        .expect("vocabulary") as i32
}

/// The prompt-end logits, then one per decode step. `forced` replays those
/// ids; without it the arm chooses greedily and returns what it chose.
fn run(
    runner: &mut RealForwardRunner,
    arm: Arm,
    prompt: &[i32],
    first: usize,
    vocab: usize,
    forced: Option<&[i32]>,
) -> (Vec<Vec<LogitValue>>, Vec<i32>) {
    select(runner, arm);
    let (mut logits, _) = prefill(runner, prompt, first, vocab);
    let mut outputs = vec![logits.clone()];
    let mut ids = Vec::new();
    for step in 0..DECODE_STEPS {
        let id = forced.map_or_else(|| greedy(&logits), |f| f[step]);
        ids.push(id);
        runner
            .produce(id, prompt.len() + step, &mut logits)
            .expect("decode");
        outputs.push(logits.clone());
    }
    (outputs, ids)
}

/// Prints one tally and holds it to the bars.
fn judge(label: &str, comparisons: &[logit_compare::Comparison]) {
    let n = comparisons.len();
    let mean = comparisons.iter().map(|c| c.kl).sum::<f64>() / n as f64;
    let max = comparisons.iter().map(|c| c.kl).fold(0.0, f64::max);
    let agree = comparisons.iter().filter(|c| c.top1_agree).count();
    println!("{label}: {n} positions, mean KL {mean:.3e}, max {max:.3e}, top-1 {agree}/{n}");
    assert!(mean < MEAN_KL_BOUND, "{label}: mean KL {mean}");
    assert!(agree as f64 >= TOP1_FLOOR * n as f64, "{label}: top-1");
}

#[test]
#[ignore = "needs a real Muse-Glimmer-1.5-30B INT4 install and a release build"]
fn muse15_steel_prefill_quality() {
    arm_quality(Arm::Steel);
}

/// The GQA-shared kernel on top of Steel, which is what ships: its drift is
/// in every decode step as well as in the cache the prefill wrote.
#[test]
#[ignore = "needs a real Muse-Glimmer-1.5-30B INT4 install and a release build"]
fn muse15_steel_gqa_quality() {
    arm_quality(Arm::SteelGqa);
}

fn arm_quality(candidate: Arm) {
    let (mut runner, tokenizer) = open(4096);
    let vocab = runner.vocab_size();
    let docs = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs");
    let mut files: Vec<_> = std::fs::read_dir(&docs)
        .expect("docs dir")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "md"))
        .collect();
    files.sort();
    let text: String = files
        .iter()
        .take(12)
        .map(|f| std::fs::read_to_string(f).unwrap_or_default() + "\n\n")
        .collect();
    let ids = tokenizer.encode(&text, false);

    let (mut ends, mut steps) = (Vec::new(), Vec::new());
    let lengths = CASES
        .iter()
        .flat_map(|&(n, slices)| std::iter::repeat_n(n, slices));
    for (case, n) in lengths.enumerate() {
        assert!(ids.len() > n, "corpus too short");
        let start = (case * 1999) % (ids.len() - n);
        let prompt = &ids[start..start + n];
        let first = if case % 2 == 1 { 37 } else { CHUNK };
        let (reference, forced) = run(&mut runner, Arm::Exact, prompt, first, vocab, None);
        if case < 2 {
            let (walk, _) = run(
                &mut runner,
                Arm::PerToken,
                prompt,
                first,
                vocab,
                Some(&forced),
            );
            assert!(walk == reference, "case {case}: the exact arm moved a bit");
        }
        let (moved, _) = run(&mut runner, candidate, prompt, first, vocab, Some(&forced));
        assert!(moved[0] != reference[0], "case {case}: the arm did not run");
        let compared: Vec<_> = reference
            .iter()
            .zip(&moved)
            .map(|(r, s)| logit_compare::compare(&wide(r), &wide(s)))
            .collect();
        println!(
            "case {case}: {n} tokens, first span {first}, prompt-end KL {:.3e}",
            compared[0].kl
        );
        ends.push(compared[0]);
        steps.extend_from_slice(&compared[1..]);
    }
    judge("prompt end", &ends);
    judge("decode", &steps);
}

/// Paired prefill time, arms interleaved with the order alternating.
/// `TURBOSPARK_PROBE_TOKENS` sets the prompt length (default 512),
/// `TURBOSPARK_PROBE_ROUNDS` the pairs (default 3).
#[test]
#[ignore = "needs a real Muse-Glimmer-1.5-30B INT4 install and a release build"]
fn muse15_prefill_arm_timing() {
    let setting = |name: &str, default: usize| {
        std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
    };
    let tokens = setting("TURBOSPARK_PROBE_TOKENS", 512);
    let (mut runner, _) = open(12_288);
    let vocab = runner.vocab_size();
    // Ids only need to be in range: nothing here reads what they say.
    let ids: Vec<i32> = (0..tokens)
        .map(|i| (100 + (i * 7919) % 20_000) as i32)
        .collect();
    let arms = [
        ("exact", Arm::Exact),
        ("steel", Arm::Steel),
        ("steel+gqa", Arm::SteelGqa),
    ];
    for (_, arm) in arms {
        select(&mut runner, arm);
        prefill(&mut runner, &ids[..tokens.min(64)], CHUNK, vocab);
    }
    let mut ratios = [Vec::new(), Vec::new(), Vec::new()];
    for round in 0..setting("TURBOSPARK_PROBE_ROUNDS", 3) {
        let mut seconds = [0.0f64; 3];
        let mut line = format!("round {round}, {tokens} tokens:");
        for turn in 0..arms.len() {
            let side = (turn + round) % arms.len();
            select(&mut runner, arms[side].1);
            let started = std::time::Instant::now();
            let slowest = prefill(&mut runner, &ids, CHUNK, vocab).1;
            seconds[side] = started.elapsed().as_secs_f64();
            line += &format!(
                " {} {:.1} tok/s (slowest span {slowest:.0} ms)",
                arms[side].0,
                tokens as f64 / seconds[side]
            );
        }
        println!("{line}");
        for (side, r) in ratios.iter_mut().enumerate() {
            r.push(seconds[0] / seconds[side]);
        }
    }
    for ((label, _), r) in arms.iter().zip(&mut ratios) {
        r.sort_by(f64::total_cmp);
        println!("{label}: median paired speedup {:.2}x", r[r.len() / 2]);
    }
}

/// Paired decode time of the two attention kernels at a short, a medium and a
/// long context. One prefill per context, then blocks of 16 tokens that
/// alternate A B B A while the context grows, so its growth and a slow drift
/// cost both kernels the same.
#[test]
#[ignore = "needs a real Muse-Glimmer-1.5-30B INT4 install and a release build"]
fn muse15_decode_kernel_timing() {
    const BLOCK: usize = 16;
    let (mut runner, _) = open(12_288);
    let vocab = runner.vocab_size();
    for context in [198usize, 1000, 2916] {
        let ids: Vec<i32> = (0..context as i32)
            .map(|i| 100 + (i * 7919) % 20_000)
            .collect();
        select(&mut runner, Arm::Steel);
        let (mut logits, _) = prefill(&mut runner, &ids, CHUNK, vocab);
        let mut position = context;
        let mut block = |arm: Arm, runner: &mut RealForwardRunner| {
            select(runner, arm);
            let started = std::time::Instant::now();
            for _ in 0..BLOCK {
                let id = 100 + (position as i32 * 7919) % 20_000;
                runner.produce(id, position, &mut logits).expect("decode");
                position += 1;
            }
            started.elapsed().as_secs_f64()
        };
        // Warm both pipelines before the first timed block.
        block(Arm::Steel, &mut runner);
        block(Arm::SteelGqa, &mut runner);
        let (mut barrier, mut gqa, mut ratios) = (0.0, 0.0, Vec::new());
        for _ in 0..3 {
            let a = block(Arm::Steel, &mut runner);
            let b = block(Arm::SteelGqa, &mut runner) + block(Arm::SteelGqa, &mut runner);
            let a = a + block(Arm::Steel, &mut runner);
            ratios.push(a / b);
            barrier += a;
            gqa += b;
        }
        let tokens = (6 * BLOCK) as f64;
        println!(
            "context {context}: barrier {:.2} tok/s, gqa {:.2} tok/s, ABBA ratios {ratios:.3?}",
            tokens / barrier,
            tokens / gqa
        );
    }
}

/// Peak footprint of one arm (`TURBOSPARK_PROBE_ARM=exact|steel|steel-gqa`) at the
/// memory oracle's context, one arm per process so neither inherits the
/// other's allocations.
#[test]
#[ignore = "needs a real Muse-Glimmer-1.5-30B INT4 install and a release build"]
fn muse15_prefill_arm_footprint() {
    let name = std::env::var("TURBOSPARK_PROBE_ARM").expect("TURBOSPARK_PROBE_ARM");
    let arm = match name.as_str() {
        "exact" => Arm::Exact,
        "steel" => Arm::Steel,
        "steel-gqa" => Arm::SteelGqa,
        other => panic!("unknown arm {other}"),
    };
    let (mut runner, _) = open(12_288);
    let vocab = runner.vocab_size();
    let ids: Vec<i32> = (0..2916).map(|i| 100 + (i * 7919) % 20_000).collect();
    select(&mut runner, arm);
    let mut sampler = turbospark_bench::memory::AppMemorySampler::new();
    sampler.sample();
    let (mut logits, _) = prefill(&mut runner, &ids, CHUNK, vocab);
    sampler.sample();
    for step in 0..DECODE_STEPS {
        let id = greedy(&logits);
        runner
            .produce(id, ids.len() + step, &mut logits)
            .expect("decode");
        sampler.sample();
    }
    let mib = sampler.peak_bytes().expect("footprint") as f64 / (1024.0 * 1024.0);
    println!("{name}: peak {mib:.1} MiB");
    // The family's frozen per-token ceiling, which both arms fit under.
    if is_m4_max() {
        assert!(mib <= 700.0, "{name}: {mib:.1} MiB over 700 MiB");
    }
}

fn is_m4_max() -> bool {
    std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains("Apple M4 Max"))
}
