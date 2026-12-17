//! LoRA adapter parsing, refusals and the unmerged forward against a dense
//! merge, on tiny synthetic factors. The real-checkpoint parity against
//! PEFT is `pipeline_tests::real_lora_matches_reference`.

use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::json;
use turbospark_model_io::safetensors::SafetensorsFile;

use super::lora::{base_variant, parse_config, Lora};
use super::transformer::{linear, Loader, Proj};

/// A safetensors file of f32 tensors.
fn write(path: &Path, tensors: &[(&str, Vec<usize>, Vec<f32>)]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape, values) in tensors {
        let start = data.len();
        data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        header.insert(
            name.to_string(),
            json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header);
    out.extend(data);
    std::fs::write(path, out).unwrap();
}

fn ramp(n: usize, scale: f32, offset: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32 * 0.37 + offset).sin()) * scale)
        .collect()
}

fn config(rank: usize, alpha: f64) -> serde_json::Value {
    json!({"peft_type": "LORA", "r": rank, "lora_alpha": alpha, "bias": "none",
           "target_modules": ["q_proj"], "use_dora": false, "modules_to_save": null,
           "rank_pattern": {}, "alpha_pattern": {}, "fan_in_fan_out": false})
}

#[test]
fn config_scaling_follows_peft() {
    assert_eq!(parse_config(&config(8, 16.0)).unwrap(), (8, 2.0));
    let mut rs = config(16, 8.0);
    rs["use_rslora"] = json!(true);
    assert_eq!(parse_config(&rs).unwrap(), (16, 2.0));
}

#[test]
fn config_refuses_what_is_not_plain_lora() {
    let refuse = |edit: &dyn Fn(&mut serde_json::Value)| {
        let mut c = config(8, 16.0);
        edit(&mut c);
        parse_config(&c).unwrap_err().to_string()
    };
    assert!(refuse(&|c| c["peft_type"] = json!("LOKR")).contains("LOKR"));
    assert!(refuse(&|c| c["use_dora"] = json!(true)).contains("use_dora"));
    assert!(refuse(&|c| c["modules_to_save"] = json!(["proj_out"])).contains("modules_to_save"));
    assert!(refuse(&|c| c["alpha_pattern"] = json!({"q_proj": 4})).contains("alpha_pattern"));
    assert!(refuse(&|c| c["rank_pattern"] = json!({"q_proj": 4})).contains("rank_pattern"));
    assert!(refuse(&|c| c["fan_in_fan_out"] = json!(true)).contains("fan_in_fan_out"));
    assert!(refuse(&|c| c["bias"] = json!("lora_only")).contains("biases"));
    assert!(refuse(&|c| c["r"] = json!(0)).contains("r"));
    assert!(refuse(&|c| c["r"] = json!(4096)).contains("r"));
    assert!(refuse(&|c| c["lora_alpha"] = json!(-1)).contains("lora_alpha"));
    assert!(refuse(&|c| {
        c.as_object_mut().unwrap().remove("lora_alpha");
    })
    .contains("lora_alpha"));
}

/// A base projection file plus an adapter folder for it, removed on drop.
struct Fixture {
    dir: PathBuf,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

static NEXT: AtomicUsize = AtomicUsize::new(0);

const IN: usize = 6;
const OUT: usize = 5;
const RANK: usize = 2;
const NAME: &str = "decoder.layers.0.self_attn.q_proj";
const KEY: &str = "base_model.model.layers.0.self_attn.q_proj";

impl Fixture {
    fn new(tensors: &[(&str, Vec<usize>, Vec<f32>)], cfg: serde_json::Value) -> Self {
        let dir = std::env::temp_dir().join(format!(
            "turbospark_ace_lora_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        write(
            &dir.join("base.safetensors"),
            &[(
                &format!("{NAME}.weight"),
                vec![OUT, IN],
                ramp(OUT * IN, 0.5, 0.0),
            )],
        );
        write(&dir.join("adapter_model.safetensors"), tensors);
        std::fs::write(dir.join("adapter_config.json"), cfg.to_string()).unwrap();
        Self { dir }
    }

    fn plain() -> Self {
        Self::new(
            &[
                (
                    &format!("{KEY}.lora_A.weight"),
                    vec![RANK, IN],
                    ramp(RANK * IN, 0.3, 1.0),
                ),
                (
                    &format!("{KEY}.lora_B.weight"),
                    vec![OUT, RANK],
                    ramp(OUT * RANK, 0.2, 2.0),
                ),
            ],
            config(RANK, 3.0),
        )
    }

    fn lora(&self) -> crate::Result<Lora> {
        Lora::load(&self.dir)
    }
}

#[test]
fn adapted_projection_equals_the_dense_merge_and_strength_zero_is_the_base() {
    let fx = Fixture::plain();
    let lora = Rc::new(fx.lora().unwrap());
    assert_eq!((lora.count(), lora.factor()), (1, 1.5));
    let file = SafetensorsFile::open(&fx.dir.join("base.safetensors")).unwrap();
    let base = linear(&Loader::cpu(&file), NAME, IN, OUT, false).unwrap();
    let adapted = linear(
        &Loader::cpu(&file).with_lora(Some(lora.clone())),
        NAME,
        IN,
        OUT,
        false,
    )
    .unwrap();
    assert!(matches!(adapted, Proj::Adapted { .. }));
    lora.finish().unwrap();

    let rows = 3;
    let x = ramp(rows * IN, 1.0, 0.5);
    // The dense merge W + scaling * B @ A, in f64.
    let w = ramp(OUT * IN, 0.5, 0.0);
    let (a, b) = (ramp(RANK * IN, 0.3, 1.0), ramp(OUT * RANK, 0.2, 2.0));
    for strength in [1.0, 0.4] {
        lora.set_strength(strength).unwrap();
        let got = adapted.forward(&x, rows).unwrap();
        let scaling = 1.5 * strength;
        for r in 0..rows {
            for o in 0..OUT {
                let mut want = 0.0f64;
                for i in 0..IN {
                    let ba: f64 = (0..RANK)
                        .map(|k| (b[o * RANK + k] * a[k * IN + i]) as f64)
                        .sum();
                    want += (w[o * IN + i] as f64 + scaling * ba) * x[r * IN + i] as f64;
                }
                assert!(
                    (got[r * OUT + o] as f64 - want).abs() < 1e-5,
                    "{strength} {r} {o}"
                );
            }
        }
    }
    lora.set_strength(0.0).unwrap();
    assert_eq!(
        adapted.forward(&x, rows).unwrap(),
        base.forward(&x, rows).unwrap()
    );
    assert!(lora.set_strength(1.5).is_err());
    assert!(lora.set_strength(-0.1).is_err());
}

#[test]
fn adapter_refusals() {
    let a = |key: &str| {
        (
            format!("{key}.lora_A.weight"),
            vec![RANK, IN],
            ramp(RANK * IN, 0.3, 1.0),
        )
    };
    let b = |key: &str| {
        (
            format!("{key}.lora_B.weight"),
            vec![OUT, RANK],
            ramp(OUT * RANK, 0.2, 2.0),
        )
    };
    let load = |tensors: Vec<(String, Vec<usize>, Vec<f32>)>, cfg| {
        let refs: Vec<(&str, Vec<usize>, Vec<f32>)> = tensors
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
            .collect();
        Fixture::new(&refs, cfg)
            .lora()
            .map(|_| ())
            .unwrap_err()
            .to_string()
    };
    // A missing half of a pair.
    assert!(load(vec![a(KEY)], config(RANK, 3.0)).contains("lora_B is missing"));
    assert!(load(vec![b(KEY)], config(RANK, 3.0)).contains("lora_A is missing"));
    // A rank that disagrees with the config.
    assert!(load(vec![a(KEY), b(KEY)], config(4, 3.0)).contains("rank 2"));
    // A key that is not a PEFT factor of the DiT.
    let foreign = "lora_unet_layers_0_q.lora_down.weight";
    assert!(load(
        vec![(foreign.into(), vec![RANK, IN], vec![0.0; RANK * IN])],
        config(RANK, 3.0)
    )
    .contains("not a PEFT LoRA factor"));
    let bias = (format!("{KEY}.lora_B.bias"), vec![OUT], vec![0.0; OUT]);
    assert!(load(vec![a(KEY), b(KEY), bias], config(RANK, 3.0)).contains("not a PEFT LoRA factor"));
    // A non-finite value.
    let mut nan = a(KEY);
    nan.2[3] = f32::NAN;
    assert!(load(vec![nan, b(KEY)], config(RANK, 3.0)).contains("not finite"));
    // A module path that is not plain identifiers.
    let odd = "base_model.model.layers..q_proj";
    assert!(load(vec![a(odd), b(odd)], config(RANK, 3.0)).contains("not a PEFT LoRA factor"));
}

#[test]
fn a_target_the_dit_does_not_load_or_a_wrong_shape_is_refused() {
    let fx = Fixture::plain();
    let file = SafetensorsFile::open(&fx.dir.join("base.safetensors")).unwrap();
    // Never taken: the adapter targets a projection no loader asked for.
    let lora = Rc::new(fx.lora().unwrap());
    assert!(lora.finish().unwrap_err().to_string().contains(NAME));
    // An adapter one column wider than the projection it names: the base
    // loads, the LoRA's own shape check refuses it.
    let wide = Fixture::new(
        &[
            (
                &format!("{KEY}.lora_A.weight"),
                vec![RANK, IN + 1],
                ramp(RANK * (IN + 1), 0.3, 1.0),
            ),
            (
                &format!("{KEY}.lora_B.weight"),
                vec![OUT, RANK],
                ramp(OUT * RANK, 0.2, 2.0),
            ),
        ],
        config(RANK, 3.0),
    );
    let l = Loader::cpu(&file).with_lora(Some(Rc::new(wide.lora().unwrap())));
    let err = linear(&l, NAME, IN, OUT, false).unwrap_err().to_string();
    assert!(err.contains("the DiT projection is 5x6"), "{err}");
}

#[test]
fn the_base_model_variant_must_match_turbo_or_not() {
    let named = |path: &str| base_variant(&json!({"base_model_name_or_path": path}));
    assert_eq!(named("ACE-Step/acestep-v15-sft").as_deref(), Some("sft"));
    assert_eq!(named("/ckpt/acestep-v15-turbo/").as_deref(), Some("turbo"));
    assert_eq!(named("acestep-v15-xl-turbo").as_deref(), Some("xl-turbo"));
    assert_eq!(named("some/other-model"), None);
    assert_eq!(base_variant(&json!({})), None);

    let mut cfg = config(RANK, 3.0);
    cfg["base_model_name_or_path"] = json!("ACE-Step/acestep-v15-turbo");
    let fx = Fixture::new(
        &[
            (
                &format!("{KEY}.lora_A.weight"),
                vec![RANK, IN],
                ramp(RANK * IN, 0.3, 1.0),
            ),
            (
                &format!("{KEY}.lora_B.weight"),
                vec![OUT, RANK],
                ramp(OUT * RANK, 0.2, 2.0),
            ),
        ],
        cfg.clone(),
    );
    let lora = fx.lora().unwrap();
    assert_eq!(lora.variant(), Some("turbo"));
    lora.check_variant(true, false).unwrap();
    assert!(lora
        .check_variant(false, false)
        .unwrap_err()
        .to_string()
        .contains("acestep-v15-turbo"));
    // A 2B turbo adapter on XL turbo names the size.
    assert!(lora
        .check_variant(true, true)
        .unwrap_err()
        .to_string()
        .contains("XL turbo"));
    // No name: nothing to check.
    Fixture::plain()
        .lora()
        .unwrap()
        .check_variant(false, true)
        .unwrap();

    // An XL adapter loads on XL only, and on its own kind.
    cfg["base_model_name_or_path"] = json!("ACE-Music/acestep-v15-xl-sft");
    let xl = Fixture::new(
        &[
            (
                &format!("{KEY}.lora_A.weight"),
                vec![RANK, IN],
                ramp(RANK * IN, 0.3, 1.0),
            ),
            (
                &format!("{KEY}.lora_B.weight"),
                vec![OUT, RANK],
                ramp(OUT * RANK, 0.2, 2.0),
            ),
        ],
        cfg,
    )
    .lora()
    .unwrap();
    assert_eq!(xl.variant(), Some("xl-sft"));
    xl.check_variant(false, true).unwrap();
    assert!(xl.check_variant(false, false).is_err(), "XL on 2B");
    assert!(xl.check_variant(true, true).is_err(), "SFT on turbo");
}
