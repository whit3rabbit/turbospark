//! DiT LoRA adapters, applied the way upstream runs them.
//!
//! Reference: upstream `ACE-Step-1.5` at the pinned commit loads a LoRA with
//! `PeftModel.from_pretrained(model.decoder, path)` (`core/generation/
//! handler/lora/lifecycle.py`, `add_lora`) and sets its strength by scaling
//! each LoRA layer's `scaling` (`core/lora/scaling.py`, `set_lora_scale`
//! clamps it to 0 through 1). PEFT then computes, unmerged,
//!
//! ```text
//! y = base(x) + lora_B(lora_A(x)) * scaling,   scaling = alpha / r * strength
//! ```
//!
//! with `alpha / sqrt(r)` under rsLoRA. [`Lora`] holds the factors in f32
//! and [`super::transformer::linear`] wraps each targeted projection in
//! [`super::transformer::Proj::Adapted`], which runs that sum. The base
//! weights are never rewritten: merging into the bf16 checkpoint would round
//! the delta onto bf16's grid, and the strength stays a per-request value.
//!
//! The adapter is an untrusted folder: `adapter_config.json` (PEFT) and
//! `adapter_model.safetensors`. Only standard linear LoRA is taken. DoRA,
//! per-module rank or alpha patterns, extra trained modules, LoRA biases,
//! fan-in-fan-out layouts, LoKr and every key this module does not map are
//! refused, as is a target the DiT does not load as a projection.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::Path;
use std::rc::Rc;

use serde_json::Value;
use turbospark_model_io::safetensors::SafetensorsFile;

use crate::{Result, SpeechError};

/// The PEFT config is a few hundred bytes; this only bounds a hostile file.
const MAX_CONFIG_BYTES: u64 = 64 * 1024;
/// Far above any published adapter (upstream trains rank 8 to 64).
pub const MAX_RANK: usize = 1024;
/// The DiT has fewer than 300 projections.
const MAX_PAIRS: usize = 4096;
/// Upstream's strength range (`set_lora_scale`).
pub const MAX_STRENGTH: f64 = 1.0;

/// Keys PEFT writes for a LoRA trained on `model.decoder`:
/// `base_model.model.<module>.lora_A.weight`, the module relative to the
/// decoder. Their checkpoint name gains the `decoder.` prefix.
const PEFT_PREFIX: &str = "base_model.model.";
const A_SUFFIX: &str = ".lora_A.weight";
const B_SUFFIX: &str = ".lora_B.weight";
const CHECKPOINT_PREFIX: &str = "decoder.";

/// PEFT features this port does not run. Each is refused when present and
/// not empty, false or null, so an adapter that needs one never loads as a
/// plain LoRA that would sound different.
const REFUSED: [&str; 10] = [
    "use_dora",
    "fan_in_fan_out",
    "modules_to_save",
    "rank_pattern",
    "alpha_pattern",
    "layer_replication",
    "lora_bias",
    "use_qalora",
    "trainable_token_indices",
    "target_parameters",
];

/// One adapted projection: `A [rank, input]`, `B [output, rank]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Pair {
    pub rank: usize,
    pub input: usize,
    pub output: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

/// A loaded adapter, shared by every projection it adapts.
#[derive(Debug)]
pub struct Lora {
    /// Keyed by the checkpoint's projection name without `.weight`, as
    /// [`super::transformer::linear`] receives it. Loading the DiT moves
    /// each pair out into its projection; what is left was never taken.
    pairs: RefCell<BTreeMap<String, Pair>>,
    /// How many projections the adapter targets, and their f32 bytes.
    count: usize,
    bytes: u64,
    /// `alpha / r`, or `alpha / sqrt(r)` with rsLoRA, as PEFT computes it
    /// in Python floats.
    factor: f64,
    /// The current request's strength; 0 runs the base projections alone.
    strength: Cell<f64>,
    /// The DiT variant `base_model_name_or_path` names, if any.
    variant: Option<String>,
}

fn bad_config(field: &str, why: impl Into<String>) -> SpeechError {
    SpeechError::BadConfig {
        field: format!("adapter_config.json {field}"),
        why: why.into(),
    }
}

fn bad_tensor(name: &str, why: impl Into<String>) -> SpeechError {
    SpeechError::Tensor {
        name: name.to_string(),
        why: why.into(),
    }
}

/// Whether a config value turns a feature on: anything but absent, null,
/// false, zero, an empty string, list or object.
fn enabled(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// The scaling factor and rank a PEFT `adapter_config.json` declares, after
/// refusing every feature this port does not run.
pub fn parse_config(config: &Value) -> Result<(usize, f64)> {
    let obj = config
        .as_object()
        .ok_or_else(|| bad_config("", "must be a JSON object"))?;
    match obj.get("peft_type").and_then(Value::as_str) {
        Some("LORA") => {}
        Some(other) => return Err(bad_config("peft_type", format!("{other} is not LORA"))),
        None => return Err(bad_config("peft_type", "missing")),
    }
    for key in REFUSED {
        if obj.get(key).is_some_and(enabled) {
            return Err(SpeechError::Unsupported {
                why: format!("LoRA adapter uses {key}, which is not supported"),
            });
        }
    }
    match obj.get("bias") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) if s == "none" => {}
        Some(other) => {
            return Err(SpeechError::Unsupported {
                why: format!("LoRA adapter trains biases ({other}), which is not supported"),
            })
        }
    }
    let rank = obj
        .get("r")
        .and_then(Value::as_u64)
        .and_then(|r| usize::try_from(r).ok())
        .filter(|r| (1..=MAX_RANK).contains(r))
        .ok_or_else(|| bad_config("r", format!("must be an integer from 1 to {MAX_RANK}")))?;
    // PEFT's default alpha is 8; upstream always writes it, so a missing
    // value is refused rather than guessed.
    let alpha = obj
        .get("lora_alpha")
        .and_then(Value::as_f64)
        .filter(|a| a.is_finite() && *a > 0.0)
        .ok_or_else(|| bad_config("lora_alpha", "must be a positive number"))?;
    let rslora = match obj.get("use_rslora") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(bad_config("use_rslora", "must be true or false")),
    };
    let factor = if rslora {
        alpha / (rank as f64).sqrt()
    } else {
        alpha / rank as f64
    };
    Ok((rank, factor))
}

/// The ACE-Step 1.5 DiT a `base_model_name_or_path` names
/// (`.../acestep-v15-sft` gives `sft`), as ACE-Music's `lora.py` reads it.
pub fn base_variant(config: &Value) -> Option<String> {
    let path = config
        .get("base_model_name_or_path")?
        .as_str()?
        .to_ascii_lowercase();
    let rest = &path[path.find("acestep-v15-")? + "acestep-v15-".len()..];
    ["xl-turbo", "xl-sft", "xl-base", "turbo", "sft", "base"]
        .into_iter()
        .find(|v| rest.starts_with(v))
        .map(str::to_string)
}

/// The checkpoint projection a PEFT key adapts, and which factor it is.
fn target(key: &str) -> Option<(String, bool)> {
    let module = key.strip_prefix(PEFT_PREFIX)?;
    let (module, is_a) = if let Some(m) = module.strip_suffix(A_SUFFIX) {
        (m, true)
    } else {
        (module.strip_suffix(B_SUFFIX)?, false)
    };
    // A module path of plain identifiers and indices only.
    let ok = !module.is_empty()
        && module
            .split('.')
            .all(|p| !p.is_empty() && p.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_'));
    ok.then(|| (format!("{CHECKPOINT_PREFIX}{module}"), is_a))
}

impl Lora {
    /// Reads and checks an adapter folder (`adapter_config.json`,
    /// `adapter_model.safetensors`). Shapes against the DiT are checked as
    /// each projection loads, and [`Lora::finish`] refuses targets no
    /// projection took.
    pub fn load(dir: &Path) -> Result<Self> {
        let config_path = dir.join("adapter_config.json");
        let size = std::fs::metadata(&config_path)
            .map_err(|e| bad_config("", format!("cannot read {}: {e}", config_path.display())))?
            .len();
        if size > MAX_CONFIG_BYTES {
            return Err(bad_config(
                "",
                format!("{size} bytes, at most {MAX_CONFIG_BYTES}"),
            ));
        }
        let text = std::fs::read(&config_path).map_err(|e| bad_config("", e.to_string()))?;
        let config: Value =
            serde_json::from_slice(&text).map_err(|e| bad_config("", e.to_string()))?;
        let (rank, factor) = parse_config(&config)?;
        let file = SafetensorsFile::open(&dir.join("adapter_model.safetensors"))?;
        let mut lora = Self::from_file(&file, rank, factor)?;
        lora.variant = base_variant(&config);
        Ok(lora)
    }

    /// The tensor half of [`Lora::load`], for a file already open.
    pub fn from_file(file: &SafetensorsFile, rank: usize, factor: f64) -> Result<Self> {
        let names = file.tensor_names();
        let names: Vec<&str> = names.collect();
        if names.len() > 2 * MAX_PAIRS {
            return Err(bad_tensor("adapter_model.safetensors", "too many tensors"));
        }
        let mut a: BTreeMap<String, (usize, Vec<f32>)> = BTreeMap::new();
        let mut b: BTreeMap<String, (usize, Vec<f32>)> = BTreeMap::new();
        for name in names {
            let (module, is_a) = target(name).ok_or_else(|| {
                bad_tensor(
                    name,
                    "not a PEFT LoRA factor of the DiT (base_model.model.<module>.lora_A.weight)",
                )
            })?;
            let d = file
                .descriptor(name)
                .ok_or_else(|| bad_tensor(name, "descriptor missing"))?;
            if !matches!(d.dtype.as_str(), "BF16" | "F16" | "F32") {
                return Err(bad_tensor(
                    name,
                    format!("dtype {} is not a float factor", d.dtype),
                ));
            }
            let [rows, cols] = d.shape[..] else {
                return Err(bad_tensor(
                    name,
                    format!("expected 2 dimensions, got {:?}", d.shape),
                ));
            };
            // A is [r, input], B is [output, r]; r must be the config's, as
            // PEFT scales by the config's rank.
            let (r, other) = if is_a { (rows, cols) } else { (cols, rows) };
            if r != rank {
                return Err(bad_tensor(
                    name,
                    format!("rank {r}, the config says {rank}"),
                ));
            }
            if other == 0 {
                return Err(bad_tensor(name, "empty factor"));
            }
            let values = file.load_as_f32(name)?;
            if values.iter().any(|v| !v.is_finite()) {
                return Err(bad_tensor(name, "holds a value that is not finite"));
            }
            let table = if is_a { &mut a } else { &mut b };
            // PEFT never writes a factor twice under one name; two keys
            // that map to one module would be ambiguous.
            if table.insert(module.clone(), (other, values)).is_some() {
                return Err(bad_tensor(name, "a second factor for the same projection"));
            }
        }
        let mut pairs = BTreeMap::new();
        for (module, (input, av)) in a {
            let (output, bv) = b
                .remove(&module)
                .ok_or_else(|| bad_tensor(&format!("{module}{B_SUFFIX}"), "lora_B is missing"))?;
            pairs.insert(
                module,
                Pair {
                    rank,
                    input,
                    output,
                    a: av,
                    b: bv,
                },
            );
        }
        if let Some(module) = b.keys().next() {
            return Err(bad_tensor(
                &format!("{module}{A_SUFFIX}"),
                "lora_A is missing",
            ));
        }
        if pairs.is_empty() {
            return Err(bad_tensor(
                "adapter_model.safetensors",
                "holds no LoRA factors",
            ));
        }
        let bytes = pairs
            .values()
            .map(|p| ((p.a.len() + p.b.len()) * 4) as u64)
            .sum();
        Ok(Self {
            count: pairs.len(),
            bytes,
            pairs: RefCell::new(pairs),
            factor,
            strength: Cell::new(1.0),
            variant: None,
        })
    }

    /// Moves out the pair adapting projection `name` (`[output, input]`).
    /// A shape that disagrees with the projection is refused.
    pub(crate) fn take(&self, name: &str, input: usize, output: usize) -> Result<Option<Pair>> {
        let mut pairs = self.pairs.borrow_mut();
        let Some(pair) = pairs.get(name) else {
            return Ok(None);
        };
        if (pair.input, pair.output) != (input, output) {
            return Err(bad_tensor(
                name,
                format!(
                    "LoRA is {}x{}, the DiT projection is {output}x{input}",
                    pair.output, pair.input
                ),
            ));
        }
        Ok(pairs.remove(name))
    }

    /// Refuses an adapter with a target the DiT never loaded as a
    /// projection (another model's layer, a norm, a convolution).
    pub fn finish(&self) -> Result<()> {
        match self.pairs.borrow().keys().next() {
            Some(name) => Err(SpeechError::Unsupported {
                why: format!("LoRA targets {name}, which this DiT has no projection for"),
            }),
            None => Ok(()),
        }
    }

    /// Refuses an adapter trained on a turbo DiT for a guided one, or the
    /// other way round, and a 2B adapter for an XL DiT or the other way
    /// round (their widths differ, so it would not fit anyway; this names
    /// why). SFT and base share every shape and no marker in their
    /// configs, so an adapter that names neither loads on both.
    pub fn check_variant(&self, is_turbo: bool, xl: bool) -> Result<()> {
        let Some(v) = &self.variant else {
            return Ok(());
        };
        if v.ends_with("turbo") != is_turbo || v.starts_with("xl-") != xl {
            let size = if xl { "XL " } else { "" };
            let kind = if is_turbo { "turbo" } else { "SFT or base" };
            return Err(SpeechError::Unsupported {
                why: format!("LoRA was trained on acestep-v15-{v}, the loaded DiT is {size}{kind}"),
            });
        }
        Ok(())
    }

    pub fn variant(&self) -> Option<&str> {
        self.variant.as_deref()
    }

    /// Sets the strength the next forward passes use: 0 through
    /// [`MAX_STRENGTH`].
    pub fn set_strength(&self, strength: f64) -> Result<()> {
        if !(0.0..=MAX_STRENGTH).contains(&strength) {
            return Err(SpeechError::Unsupported {
                why: format!("LoRA strength {strength} must be 0 through {MAX_STRENGTH}"),
            });
        }
        self.strength.set(strength);
        Ok(())
    }

    pub fn strength(&self) -> f64 {
        self.strength.get()
    }

    /// PEFT's `scaling` for the current strength, as the f32 the tensor
    /// multiply uses; `None` at strength 0, where only the base runs.
    pub fn scaling(&self) -> Option<f32> {
        let s = self.strength.get();
        (s != 0.0).then_some((self.factor * s) as f32)
    }

    pub fn factor(&self) -> f64 {
        self.factor
    }

    /// How many projections the adapter targets.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Bytes the factors take as f32.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// The shared handle a pipeline keeps to change the strength per request.
pub type SharedLora = Rc<Lora>;
