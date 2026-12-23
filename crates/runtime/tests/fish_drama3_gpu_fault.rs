#![cfg(target_os = "macos")]
//! A command buffer the GPU does not finish must fail the Drama 3 tower call
//! it served. Metal's wait returns normally on such a buffer and the logits
//! still hold the previous head's values, which sample as plausible codes.

use audio::tts::fish_drama3::tower::{TowerConfig, TowerModel};
use audio::tts::sampling::argmax;
use model_io::safetensors::SafetensorsFile;
use std::path::PathBuf;
use turbospark_runtime::fish_drama3_tower::MetalTower;

const PROMPT_ROWS: usize = 4;

struct Fixture {
    tower: MetalTower,
    prompt: Vec<Vec<i32>>,
    hidden: Vec<f32>,
}

fn fixture() -> Fixture {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../audio/testdata/fish_drama3");
    let text = std::fs::read_to_string(dir.join("tower.json")).expect("tower fixture");
    let value: serde_json::Value = serde_json::from_str(&text).expect("fixture parses");
    let file = SafetensorsFile::open(&dir.join("tower_side.safetensors")).expect("weights");
    let config = TowerConfig::from_json(&value["tower"]).expect("config");
    let int = |v: &serde_json::Value| v.as_i64().expect("int") as i32;
    let band = int(&value["semantic_begin"])..=int(&value["semantic_end"]);
    let rows = |key: &str| value[key].as_array().expect("rows").clone();
    Fixture {
        tower: MetalTower::load(&file, config, band, 64).expect("metal tower"),
        prompt: rows("prompt")
            .iter()
            .map(|row| row.as_array().expect("row").iter().map(int).collect())
            .collect(),
        hidden: rows("prompt_hidden")
            .iter()
            .flat_map(|row| row.as_array().expect("row").clone())
            .map(|v| v.as_f64().expect("number") as f32)
            .collect(),
    }
}

impl Fixture {
    /// A prompt, the semantic head and one whole frame, from an empty tower.
    /// Returns every logit the host read.
    fn frame(&mut self) -> audio::Result<Vec<u32>> {
        let tower = &mut self.tower;
        let dim = tower.config().dim;
        let frames: Vec<&[i32]> = self.prompt[..PROMPT_ROWS].iter().map(|r| &r[..]).collect();
        let labels: Vec<&[i32]> = self.prompt[1..=PROMPT_ROWS]
            .iter()
            .map(|r| &r[..])
            .collect();
        let last = &self.hidden[PROMPT_ROWS * dim..][..dim];
        let last_frame = &self.prompt[PROMPT_ROWS];
        tower.truncate(0)?;
        tower.prefill(&self.hidden[..PROMPT_ROWS * dim], &frames, &labels)?;
        let mut read = tower.semantic_logits(last)?;
        tower.residual_codes(last, last_frame[0], last_frame, &mut |_, logits| {
            read.extend_from_slice(logits);
            argmax(logits) as i32
        })?;
        assert_eq!(tower.position(), PROMPT_ROWS + 1);
        Ok(read.iter().map(|v| v.to_bits()).collect())
    }
}

#[test]
fn a_failed_gpu_pass_fails_its_call_and_only_that() {
    let mut fixture = fixture();
    assert!(fixture.prompt.len() > PROMPT_ROWS, "fixture too short");
    let clean = fixture.frame().expect("a sound frame");
    // The prefill, the semantic head and one pass per residual codebook.
    let passes = fixture.tower.config().num_codebooks as u32 + 1;
    for n in 1..=passes {
        fixture.tower.inject_gpu_fault_after(n);
        let error = fixture.frame().expect_err("the injected fault").to_string();
        assert!(error.contains("did not finish command buffer"), "{error}");
        let again = fixture.frame().expect("the tower is usable again");
        assert!(again == clean, "after pass {n}");
    }
    fixture.tower.inject_gpu_fault_after(passes + 1);
    assert!(fixture.frame().expect("no pass left") == clean);
}
