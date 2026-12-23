//! Checks the `config.json` parsers share.

use serde_json::Value;

use crate::gemma4_checkpoint::Gemma4Error;

/// Far past any real trunk. The parsers allocate one mask byte per declared
/// layer, and an allocation that fails aborts the process, which the FFI's
/// panic guard cannot contain.
const MAX_MODEL_LAYERS: i64 = 4096;

pub(crate) fn check_layer_count(num_layers: i64) -> Result<(), Gemma4Error> {
    if num_layers > MAX_MODEL_LAYERS {
        return Err(Gemma4Error::Config(format!(
            "num_hidden_layers {num_layers} exceeds the maximum supported layer count of \
             {MAX_MODEL_LAYERS}"
        )));
    }
    Ok(())
}

/// Refuses a config whose rotary scaling kind is not in `plain`. For parsers
/// that carry no scaling into the arch: dropping one decodes fluently with
/// the wrong frequencies.
///
/// `rope_parameters` is the spelling of transformers v5, `rope_scaling` the
/// one before it, and `type` the older name of `rope_type` in either.
pub(crate) fn refuse_scaled_rope(tc: &Value, plain: &[&str]) -> Result<(), Gemma4Error> {
    for key in ["rope_scaling", "rope_parameters"] {
        let Some(rope) = tc.get(key).filter(|v| !v.is_null()) else {
            continue;
        };
        let kind = ["rope_type", "type"]
            .iter()
            .find_map(|k| rope.get(k).filter(|v| !v.is_null()));
        let known = match kind {
            None => rope.is_object(),
            Some(kind) => kind.as_str().is_some_and(|k| plain.contains(&k)),
        };
        if !known {
            return Err(Gemma4Error::Config(format!(
                "{key} type {} is not wired for this family; only plain RoPE is",
                kind.unwrap_or(rope)
            )));
        }
    }
    Ok(())
}
