//! The 5 Hz LM planner against `tools/gen_ace_step15_planner_reference.py`
//! (upstream's own `LLMHandler`, pt backend, CPU f32). The YAML grid and
//! prompt texts are committed fixtures; the real-checkpoint gate is
//! ignored and needs TURBOSPARK_ACE_STEP15_LM (the `acestep-5Hz-lm-0.6B`
//! folder) and TURBOSPARK_ACE_STEP15_PLANNER_REF (the script's output).

use std::path::{Path, PathBuf};

use super::planner::{
    cot, filter, prompts, sample, target_codes, PlanRequest, Planner, CODEBOOK, COLUMNS,
    DEFAULT_CFG_SCALE, DEFAULT_TEMPERATURE, DEFAULT_TOP_P,
};
use super::tests::{read_npy, rel_err};

fn fixture(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("testdata/ace_step15_planner")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn request<'a>(
    caption: &'a str,
    lyrics: &'a str,
    meta: &'a serde_json::Value,
    key: &'a str,
    meter: &'a str,
) -> PlanRequest<'a> {
    PlanRequest {
        caption,
        lyrics,
        bpm: meta["bpm"].as_u64().map(|b| b as u32),
        key_scale: key,
        time_signature: meter,
        duration_seconds: meta["duration"].as_f64().unwrap(),
        temperature: DEFAULT_TEMPERATURE,
        cfg_scale: DEFAULT_CFG_SCALE,
        top_p: DEFAULT_TOP_P,
        seed: 0,
    }
}

#[test]
fn cot_matches_upstream_yaml() {
    let grid = fixture("cot_grid.json");
    let grid = grid.as_array().unwrap();
    assert!(grid.len() >= 30);
    for case in grid {
        let meta = &case["metadata"];
        let key = meta["keyscale"].as_str().unwrap_or("");
        let meter = meta["timesignature"].as_str().unwrap_or("");
        let req = request("", "", meta, key, meter);
        assert_eq!(cot(&req).unwrap(), case["cot"].as_str().unwrap(), "{meta}");
    }
}

#[test]
fn prompts_match_upstream_text() {
    for case in fixture("prompts.json").as_array().unwrap() {
        let key = case["keyscale"].as_str().unwrap_or("");
        let meter = case["timesignature"].as_str().unwrap_or("");
        let req = request(
            case["caption"].as_str().unwrap(),
            case["lyrics"].as_str().unwrap(),
            case,
            key,
            meter,
        );
        let (cond, uncond) = prompts(&req).unwrap();
        assert_eq!(
            cond,
            case["cond_text"].as_str().unwrap(),
            "{}",
            case["name"]
        );
        assert_eq!(
            uncond,
            case["uncond_text"].as_str().unwrap(),
            "{}",
            case["name"]
        );
    }
    // int(duration * 5): 10.5 s is 52 codes.
    assert_eq!(target_codes(10.5), 52);
    assert_eq!(target_codes(12.0), 60);
    assert_eq!(target_codes(0.1), 0);
}

#[test]
fn cot_refuses_values_yaml_would_quote() {
    let meta = serde_json::json!({"duration": 30});
    for key in ["H major", "c minor", "C# Minor", "Cb", "C## major", "yes"] {
        assert!(cot(&request("", "", &meta, key, "")).is_err(), "{key}");
    }
    for meter in ["4/x", "x", "/4", "3:4", "-4"] {
        assert!(cot(&request("", "", &meta, "", meter)).is_err(), "{meter}");
    }
    let mut req = request("", "", &meta, "", "");
    req.duration_seconds = 0.0;
    assert!(cot(&req).is_err());
    req.duration_seconds = f64::NAN;
    assert!(cot(&req).is_err());
}

/// Columns: EOS first, then codes.
fn logits(values: &[(usize, f32)]) -> Vec<f32> {
    let mut v = vec![-30.0f32; COLUMNS];
    for &(i, x) in values {
        v[i] = x;
    }
    v
}

#[test]
fn filter_applies_cfg_length_rule_and_top_p() {
    // CFG: uncond + s * (cond - uncond).
    let cond = logits(&[(0, 9.0), (5, 2.0), (6, 1.0)]);
    let uncond = logits(&[(0, 9.0), (5, 1.0), (6, 1.5)]);
    let f = filter(&cond, &uncond, 2.0, 0, 10, 1.0);
    assert_eq!(f[5], 3.0);
    assert_eq!(f[6], 0.5);
    // EOS is barred before the target, even when it leads.
    assert_eq!(f[0], f32::NEG_INFINITY);
    // At the target only EOS remains.
    let f = filter(&cond, &uncond, 2.0, 10, 10, 1.0);
    assert_eq!(f[0], 9.0);
    assert!(f[1..].iter().all(|v| *v == f32::NEG_INFINITY));

    // Top-p keeps the token whose cumulative probability crosses p:
    // probabilities 0.5, 0.3, 0.2 (rest negligible) at p 0.6 keep two.
    let (a, b, c) = (0.5f32.ln(), 0.3f32.ln(), 0.2f32.ln());
    let raw = logits(&[(1, a), (2, b), (3, c)]);
    let f = filter(&raw, &raw, 1.0, 0, 10, 0.6);
    let kept: Vec<usize> = (0..COLUMNS).filter(|&i| f[i].is_finite()).collect();
    assert_eq!(kept, vec![1, 2]);
    // The top token alone already past p stays alone.
    let f = filter(&raw, &raw, 1.0, 0, 10, 0.3);
    let kept: Vec<usize> = (0..COLUMNS).filter(|&i| f[i].is_finite()).collect();
    assert_eq!(kept, vec![1]);
}

#[test]
fn sample_walks_tempered_cumulative_probabilities() {
    let mut f = vec![f32::NEG_INFINITY; COLUMNS];
    f[3] = 0.0;
    f[7] = 0.0;
    assert_eq!(sample(&f, 0.85, 0.0), 3);
    assert_eq!(sample(&f, 0.85, 0.49), 3);
    assert_eq!(sample(&f, 0.85, 0.51), 7);
    assert_eq!(sample(&f, 0.85, 0.999_999), 7);
    // Temperature sharpens: 1:2 odds in logit space at T 0.5 are e^2:1.
    f[3] = 1.0;
    let split = (2.0f64).exp() / (1.0 + (2.0f64).exp());
    assert_eq!(sample(&f, 0.5, split - 1e-6), 3);
    assert_eq!(sample(&f, 0.5, split + 1e-6), 7);
}

/// The 0.6B LM against upstream, per case: prompt ids, then STEPS steps
/// teacher-forced on upstream's sampled codes, comparing the cond and
/// uncond logits at the allowed columns, the filtered set from upstream's
/// own logits (the filter alone), and from ours (the whole step).
#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_LM and TURBOSPARK_ACE_STEP15_PLANNER_REF; CPU, minutes"]
fn real_planner_matches_upstream() {
    let lm = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_LM").unwrap());
    let refs = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_PLANNER_REF").unwrap());
    let mut planner = Planner::load(&lm, None).unwrap();
    let mut worst = [0.0f32; 3];
    let mut boundary = 0f64;
    let mut filter_edge = 0f64;
    for case in ["meta", "duration_only"] {
        let dir = refs.join(case);
        let meta: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("prompt.json")).unwrap())
                .unwrap();
        let ids = |k: &str| -> Vec<i32> {
            meta[k]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_i64().unwrap() as i32)
                .collect()
        };
        let (cond_ids, uncond_ids) = (ids("cond_ids"), ids("uncond_ids"));
        let req = request(
            meta["caption"].as_str().unwrap(),
            meta["lyrics"].as_str().unwrap(),
            &meta,
            meta["keyscale"].as_str().unwrap_or(""),
            meta["timesignature"].as_str().unwrap_or(""),
        );
        let (cond_text, uncond_text) = prompts(&req).unwrap();
        assert_eq!(planner.encode(&cond_text).unwrap(), cond_ids, "{case}");
        assert_eq!(planner.encode(&uncond_text).unwrap(), uncond_ids, "{case}");
        assert_eq!(planner.token(0), meta["eos_id"].as_i64().unwrap() as i32);
        assert_eq!(planner.token(1), meta["code0_id"].as_i64().unwrap() as i32);

        let codes = super::text_tests::read_i32(&dir.join("codes.npy"));
        let target = target_codes(req.duration_seconds);
        assert_eq!(codes.len(), target);
        let (shape, want_cond) = read_npy(&dir.join("cond.npy"));
        let (_, want_uncond) = read_npy(&dir.join("uncond.npy"));
        let (_, want_filtered) = read_npy(&dir.join("filtered.npy"));
        assert_eq!(shape[1], COLUMNS);
        let started = std::time::Instant::now();
        let mut state = planner.start(&cond_ids, &uncond_ids).unwrap();
        for step in 0..shape[0] {
            let row = |v: &[f32]| v[step * COLUMNS..(step + 1) * COLUMNS].to_vec();
            let (wc, wu, wf) = (row(&want_cond), row(&want_uncond), row(&want_filtered));
            let ec = rel_err(&state.cond_logits, &wc);
            let eu = rel_err(&state.uncond_logits, &wu);
            // The filter on upstream's own logits: the same values, and the
            // same kept set but for tokens at the top-p edge (torch's f32
            // softmax and cumsum against f64 here), whose probability
            // `EDGE_MASS` bounds.
            let fu = filter(&wc, &wu, DEFAULT_CFG_SCALE, step, target, DEFAULT_TOP_P);
            let guided = filter(&wc, &wu, DEFAULT_CFG_SCALE, step, target, 1.0);
            let edge = edge_mass(&guided, &fu, &wf);
            assert!(
                edge <= EDGE_MASS,
                "{case} step {step}: filter edge mass {edge:.2e}"
            );
            filter_edge = filter_edge.max(edge);
            let ef = finite_err(&fu, &wf);
            // The whole step: ours may differ only at the top-p edge.
            let ours = filter(
                &state.cond_logits,
                &state.uncond_logits,
                DEFAULT_CFG_SCALE,
                step,
                target,
                DEFAULT_TOP_P,
            );
            let edge = edge_mass(&guided, &ours, &wf);
            assert!(
                edge <= EDGE_MASS,
                "{case} step {step}: step edge mass {edge:.2e}"
            );
            boundary = boundary.max(edge);
            for (w, e) in worst.iter_mut().zip([ec, eu, ef]) {
                *w = w.max(e);
            }
            planner
                .advance(&mut state, planner.token(codes[step] as usize + 1))
                .unwrap();
        }
        eprintln!(
            "planner {case}: {} steps in {:.1} s; worst cond, uncond, filter {worst:?}",
            shape[0],
            started.elapsed().as_secs_f64()
        );
    }
    eprintln!("worst top-p edge mass: filter alone {filter_edge:.2e}, whole step {boundary:.2e}");
    for (error, tol) in worst.iter().zip(PLANNER_TOL) {
        assert!(*error <= tol, "worst {worst:?} against {PLANNER_TOL:?}");
    }

    // A whole plan: the target count of in-range codes, the same for a seed.
    let meta = serde_json::json!({"duration": 4.4, "bpm": 100});
    let mut req = request("lofi piano", "[Instrumental]", &meta, "A minor", "4");
    req.seed = 9;
    let started = std::time::Instant::now();
    let a = planner.plan(&req, |_, _| true).unwrap().unwrap();
    let elapsed = started.elapsed().as_secs_f64();
    assert_eq!(a.len(), 22);
    assert!(a.iter().all(|&c| (0..CODEBOOK as i32).contains(&c)));
    assert_eq!(planner.plan(&req, |_, _| true).unwrap().unwrap(), a);
    req.seed = 10;
    assert_ne!(planner.plan(&req, |_, _| true).unwrap().unwrap(), a);
    assert!(planner.plan(&req, |n, _| n < 3).unwrap().is_none());
    eprintln!("plan of 22 codes: {elapsed:.1} s");
}

/// Bounds for the cond and uncond logits at the allowed columns and the
/// filtered values. Measured on CPU (M4 Max) over 48 steps: 2.1e-6, 1.8e-6,
/// 0 (CFG is the same f32 arithmetic); about 3x headroom. A head row off
/// by one fails at step 0 (the kept set moves by 0.12 of the mass); prompt
/// ids are asserted equal to upstream's.
const PLANNER_TOL: [f32; 3] = [6e-6, 6e-6, 1e-6];

/// Probability (under upstream's guided logits, before top-p) of the
/// tokens one kept set holds and the other does not. Measured worst 4.5e-5
/// (a few tokens of about 1e-5 each, where the cumulative sum passes 0.9
/// within 1e-6), the same with this port's logits as with upstream's. Too
/// loose to see the crossing token dropped; the unit test pins that.
const EDGE_MASS: f64 = 2e-4;

fn edge_mass(guided: &[f32], a: &[f32], b: &[f32]) -> f64 {
    let max = guided.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f64> = guided.iter().map(|&l| ((l - max) as f64).exp()).collect();
    let total: f64 = exp.iter().sum();
    kept(a)
        .symmetric_difference(&kept(b))
        .map(|&i| exp[i] / total)
        .sum()
}

fn kept(v: &[f32]) -> std::collections::BTreeSet<usize> {
    (0..v.len()).filter(|&i| v[i].is_finite()).collect()
}

/// Relative error over the columns both keep.
fn finite_err(got: &[f32], want: &[f32]) -> f32 {
    let both: Vec<usize> = (0..want.len())
        .filter(|&i| want[i].is_finite() && got[i].is_finite())
        .collect();
    let g: Vec<f32> = both.iter().map(|&i| got[i]).collect();
    let w: Vec<f32> = both.iter().map(|&i| want[i]).collect();
    rel_err(&g, &w)
}
