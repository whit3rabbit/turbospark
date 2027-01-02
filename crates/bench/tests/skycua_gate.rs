//! SkyCUA on the real install: 16 buttons, one step each. Every step has to
//! land on its button, on the fast route, with memory that does not grow from
//! step to step, and the reasoning route has to read as if no fast step had
//! run.
//!
//! The screen is drawn here, so a run needs only the install:
//!
//! ```sh
//! TURBOSPARK_SKYCUA_INSTALL_DIR=~/.turbospark/models/text/skycua-27b.gturbo \
//!   cargo test -p turbospark-bench --test skycua_gate --release -- \
//!   --ignored --nocapture
//! ```
//!
//! Plan for about 20 GB of memory, and five minutes on an M4 Max. The
//! publisher reports 16 of 16 on a grid of its own at the same size.
#![cfg(target_os = "macos")]

use std::path::PathBuf;
use std::time::Instant;

use runtime::skycua::actions::Domain;
use runtime::skycua::types::{ActRequest, ActResult, Frame, Mode, Status};
use runtime::skycua::CuaPolicy;
use serde_json::json;
use tokenizer::MfTokenizer;
use turbospark_bench::memory::{chip_brand_string, AppMemorySampler};
use turbospark_bench::real_model::open_model_runner_with_context;

const SIDE: usize = 1024;
const CELL: usize = SIDE / 4;
/// The button inside its cell.
const MARGIN: usize = 48;
const CONTEXT: u32 = 16_384;
/// What later steps may hold over the first two.
const GROWTH_MIB: u64 = 64;

/// 5x7 bitmaps, one byte a row, for the characters on the buttons.
const GLYPHS: [(char, [u8; 7]); 8] = [
    ('A', [0x0e, 0x11, 0x11, 0x1f, 0x11, 0x11, 0x11]),
    ('B', [0x1e, 0x11, 0x11, 0x1e, 0x11, 0x11, 0x1e]),
    ('C', [0x0e, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0e]),
    ('D', [0x1e, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1e]),
    ('1', [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e]),
    ('2', [0x0e, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1f]),
    ('3', [0x1f, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0e]),
    ('4', [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02]),
];

struct Screen(Vec<u8>);

impl Screen {
    fn fill(&mut self, (x, y): (usize, usize), (w, h): (usize, usize), color: [u8; 3]) {
        for row in y..y + h {
            for px in self.0[(row * SIDE + x) * 3..][..w * 3].chunks_exact_mut(3) {
                px.copy_from_slice(&color);
            }
        }
    }

    fn text(&mut self, text: &str, (x, y): (usize, usize), dot: usize) {
        for (i, c) in text.chars().enumerate() {
            let rows = GLYPHS.iter().find(|(g, _)| *g == c).expect("a glyph").1;
            for (row, bits) in rows.iter().enumerate() {
                for col in (0..5).filter(|col| bits >> (4 - col) & 1 == 1) {
                    let at = (x + (i * 6 + col) * dot, y + row * dot);
                    self.fill(at, (dot, dot), [255; 3]);
                }
            }
        }
    }
}

/// `(label, left, top)` of every button. All are the same color, so only the
/// label tells them apart.
fn buttons() -> Vec<(String, usize, usize)> {
    let cells = (0..4).flat_map(|row| (0..4).map(move |col| (row, col)));
    cells
        .map(|(row, col)| {
            let label = format!("{}{}", ['A', 'B', 'C', 'D'][row], col + 1);
            (label, col * CELL + MARGIN, row * CELL + MARGIN)
        })
        .collect()
}

fn screen() -> Vec<u8> {
    let mut screen = Screen(vec![242; SIDE * SIDE * 3]);
    let side = CELL - 2 * MARGIN;
    for (label, x, y) in buttons() {
        screen.fill((x, y), (side, side), [28, 84, 178]);
        // Eleven dots wide and seven high, centered.
        let dot = 8;
        let at = (x + (side - 11 * dot) / 2, y + (side - 7 * dot) / 2);
        screen.text(&label, at, dot);
    }
    screen.0
}

/// A request carries raw pixels as base64.
fn base64(bytes: &[u8]) -> String {
    const DIGITS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    assert_eq!(bytes.len() % 3, 0, "no padding here");
    let groups = bytes.chunks_exact(3);
    groups
        .flat_map(|g| {
            let bits = g.iter().fold(0, |b, &x| b << 8 | u32::from(x));
            [18, 12, 6, 0].map(|shift| DIGITS[(bits >> shift & 63) as usize] as char)
        })
        .collect()
}

fn step(task: &str, mode: Mode, frame: &Frame) -> ActRequest {
    let mut request = ActRequest::new(task.to_string(), Domain::Desktop, frame.clone());
    request.mode = mode;
    request
}

fn frame() -> Frame {
    serde_json::from_value(json!({
        "width": SIDE, "height": SIDE, "encoding": "rgb", "data": base64(&screen()),
    }))
    .unwrap()
}

fn mib(bytes: u64) -> u64 {
    bytes / (1024 * 1024)
}

#[test]
fn the_drawn_screen_has_its_buttons_where_the_gate_looks() {
    let screen = screen();
    let side = CELL - 2 * MARGIN;
    assert_eq!(buttons().len(), 16);
    for (label, x, y) in buttons() {
        let corners = [(x, y), (x + side - 1, y + side - 1)];
        for (x, y) in corners {
            assert_eq!(screen[(y * SIDE + x) * 3..][..3], [28, 84, 178], "{label}");
        }
        assert_eq!(screen[((y - 1) * SIDE + x) * 3], 242, "{label}");
    }
}

#[test]
#[ignore = "needs a real SkyCUA install via TURBOSPARK_SKYCUA_INSTALL_DIR"]
fn every_button_is_clicked_and_the_reasoning_route_is_untouched() {
    let dir = std::env::var("TURBOSPARK_SKYCUA_INSTALL_DIR").unwrap_or_default();
    let dir = match dir.strip_prefix("~/") {
        Some(rest) => PathBuf::from(std::env::var("HOME").unwrap()).join(rest),
        None => PathBuf::from(&dir),
    };
    if dir.as_os_str().is_empty() {
        eprintln!("skycua_gate: TURBOSPARK_SKYCUA_INSTALL_DIR is not set; skipping.");
        return;
    }
    let (mut runner, tokenizer): (_, MfTokenizer) =
        open_model_runner_with_context(&dir, 16, CONTEXT).unwrap();
    let mut policy = CuaPolicy::open(&mut runner, &tokenizer, &dir).unwrap();
    let mut act = |request: &ActRequest| -> ActResult {
        policy
            .act(&mut runner, &tokenizer, CONTEXT, request, &|| false)
            .unwrap()
    };
    let frame = frame();
    let plain = step("Click the button labeled C2", Mode::NoThink, &frame);
    let before = act(&plain);

    let mut memory = AppMemorySampler::new();
    let (mut hits, mut times, mut peaks) = (0, Vec::new(), Vec::new());
    for (label, x, y) in buttons() {
        let task = format!("Click the button labeled {label}");
        memory.reset_peak();
        let start = Instant::now();
        let result = act(&step(&task, Mode::Fast, &frame));
        times.push(start.elapsed().as_secs_f64());
        memory.sample();
        peaks.push(memory.peak_bytes().unwrap_or(0));
        let point = match result.plan.actions.as_slice() {
            [action] if action.kind == "click" => action.point,
            _ => None,
        };
        let at = point.map(|p| p.map(|v| v * SIDE as f64));
        let side = (CELL - 2 * MARGIN) as f64;
        let (x, y) = (x as f64, y as f64);
        let hit =
            at.is_some_and(|[px, py]| (x..x + side).contains(&px) && (y..y + side).contains(&py));
        hits += usize::from(hit);
        println!(
            "{label}: {} at {:?}, center ({}, {}), {:.1} s, {} MiB, uncertainty {:?}",
            if hit { "hit" } else { "MISS" },
            at.map(|p| p.map(f64::round)),
            x + side / 2.0,
            y + side / 2.0,
            times.last().unwrap(),
            mib(*peaks.last().unwrap()),
            result.route.uncertainty,
        );
    }
    let after = act(&plain);
    println!(
        "{}: {hits}/16 hits, mean {:.2} s a step after the first ({:.2} s), footprint after \
         each step at most {} MiB, context {CONTEXT}",
        chip_brand_string().unwrap_or_default(),
        times[1..].iter().sum::<f64>() / 15.0,
        times[0],
        mib(*peaks.iter().max().unwrap()),
    );
    println!("reasoning route: {:?}", before.raw_model_output);
    assert_eq!(before.status, Status::Ok, "{:?}", before.error_message);
    assert_eq!(
        before.raw_model_output, after.raw_model_output,
        "a fast step changed the reasoning route"
    );
    assert_eq!(hits, 16);
    let settled = peaks[..2].iter().max().unwrap();
    let last = peaks[2..].iter().max().unwrap();
    assert!(
        mib(last.saturating_sub(*settled)) <= GROWTH_MIB,
        "the footprint grew from {} to {} MiB",
        mib(*settled),
        mib(*last)
    );
}
