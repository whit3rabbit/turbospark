//! Builds both routes' prompts: the chat template, the episode so far, and
//! the fast route's 4,096-token window (upstream `native_protocol.py` and
//! `prompt_compiler.py`).
//!
//! The template is written out here instead of going through the install's
//! Jinja source, because the prompt must be the exact ids the policy was
//! trained on. [`check_template`] refuses an install with another one.

use std::ops::Range;

use tokenizer::MfTokenizer;
use turbospark_vision_io::{
    resize::resize_lanczos_pil, resized_dims, splice_and_walk, GridThw, MropePositions,
    PreprocessParams, Rgb8Image, VisionSpecialIds,
};

use super::actions::Domain;
use super::policy::LATENT_SLOTS;
use super::text::{count, is_safe, strip, thought_of, truncate_thought, THINK_CLOSE};
use super::tools::{calls_of, past_calls, render, response_text, tool_lines, Call};
use super::types::{invalid, ActRequest, CuaError, Mode, RouteName, MAX_IMAGES};

/// Apache-2.0, from upstream's `agent_venus_assets`. See `NOTICE`.
const SYSTEM: &str = include_str!("assets/system.txt");
/// FNV-1a over the chat template this module writes out.
const TEMPLATE_DIGEST: u64 = 0x7e76_000a_218b_9289;

const FAST_WINDOW: usize = 4096;
const THOUGHT_BUDGET: usize = 384;
/// Rows the fast prompt adds to the rendered one: the latent and action rows
/// and a newline.
const ADDED_ROWS: usize = LATENT_SLOTS + 2;
/// Pixels behind one image token.
const TOKEN_SIDE: usize = 32;
const TOKEN_PIXELS: usize = TOKEN_SIDE * TOKEN_SIDE;

const REASONING: &str = "Reasoning effort is set to xhigh. Please think carefully through the \
task, validate key assumptions, consider plausible alternatives, and prioritize correctness, \
consistency, and clarity in the final answer.\n\n";
const TOOL_RULES: &str = "\n</tools>\n\nIf you choose to call a function ONLY reply in the \
following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n\
<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\n\
This is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n\
</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified \
format: an inner <function=...></function> block must be nested within <tool_call></tool_call> \
XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your \
function call in natural language BEFORE the function call, but NOT after\n- If there is no \
function call available, answer the question like normal with your current knowledge and do not \
tell the user about function calls\n</IMPORTANT>\n\n";
const PLAN_HANDOFF: &str = "\n\nInside <think>, diagnose current progress or the blocker and \
outline a concise, actionable 3\u{2013}6 step plan. End with explicit next steps for the fast \
executor. Execute only Step 1 now using the required action or tool call.";
/// Added to the task when the slow route is asked to check a finish.
pub(crate) const FINISH_VERIFICATION: &str = "\n\nVerify the proposed completion or infeasibility \
against the visible evidence for every requirement. Finish only if verified. Otherwise perform a \
concrete corrective action.";

const RETRY_FEEDBACK: [&str; 3] = [
    "Previous output was truncated. Return one short, complete action.",
    "Previous output was invalid. Return one correctly formatted action.",
    "Previous action was unsupported. Return one supported action.",
];
const UNCHANGED: &str = "[screen_unchanged]";
const CHANGED: &str = "[page_changed]";

/// Refuses a tokenizer folder whose chat template is not the one written out
/// here.
pub(crate) fn check_template(source: &str) -> Result<(), String> {
    let digest = source.bytes().fold(0xcbf2_9ce4_8422_2325, |h: u64, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    if digest != TEMPLATE_DIGEST {
        return Err(format!(
            "this chat template is not SkyCUA's ({digest:016x})"
        ));
    }
    Ok(())
}

/// The ids the prompt layout is built from.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Marks {
    newline: i32,
    blank_line: i32,
    think_open: i32,
    think_close: i32,
    special: VisionSpecialIds,
}

impl Marks {
    pub(crate) fn resolve(tokenizer: &MfTokenizer) -> Result<Self, String> {
        let one = |text: &str| match tokenizer.encode(text, false).as_slice() {
            [id] => Ok(*id),
            ids => Err(format!("{text:?} is {} tokens, not one", ids.len())),
        };
        Ok(Self {
            newline: one("\n")?,
            blank_line: one("\n\n")?,
            think_open: one("<think>")?,
            think_close: one(THINK_CLOSE)?,
            special: VisionSpecialIds {
                vision_start: one("<|vision_start|>")?,
                image_pad: one("<|image_pad|>")?,
            },
        })
    }
}

/// What a route may spend on pictures.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Profile {
    pub(crate) min_pixels: usize,
    pub(crate) max_pixels: usize,
    max_images: usize,
    /// Each earlier screenshot, except the older ones.
    history: Option<usize>,
    far: Option<usize>,
    /// Earlier screenshots that count as recent.
    recent: usize,
}

impl Profile {
    fn of(request: &ActRequest, route: RouteName) -> Result<Self, CuaError> {
        let base = match request.domain {
            Domain::Grounding => Self {
                min_pixels: 3136,
                max_pixels: 4_194_304,
                max_images: 1,
                history: None,
                far: None,
                recent: 2,
            },
            _ => Self {
                min_pixels: 65_536,
                max_pixels: 2_073_600,
                max_images: MAX_IMAGES,
                history: Some(589_824),
                far: Some(131_072),
                recent: 1,
            },
        };
        let set = &request.context.visual_profile;
        let fast = route == RouteName::Fast;
        let profile = Self {
            min_pixels: set.min_pixels.unwrap_or(base.min_pixels),
            max_pixels: set.max_pixels.unwrap_or(base.max_pixels),
            max_images: set
                .fast_max_images
                .filter(|_| fast)
                .or(set.max_images)
                .unwrap_or(base.max_images),
            history: set.history_max_pixels.or(base.history),
            far: set.far_history_max_pixels.or(base.far),
            recent: set.recent_history_frames.unwrap_or(base.recent),
        };
        let least = profile.min_pixels.max(TOKEN_PIXELS);
        let far_fits = profile.far.is_none_or(|far| {
            let history = profile.history.unwrap_or(0);
            (least..=history).contains(&far)
        });
        let fits = profile.min_pixels <= profile.max_pixels
            && profile.max_pixels >= TOKEN_PIXELS
            && profile.history.is_none_or(|history| history >= least)
            && far_fits;
        match fits {
            true => Ok(profile),
            false => invalid("the visual profile's limits contradict each other"),
        }
    }

    pub(crate) fn params(&self, base: &PreprocessParams) -> PreprocessParams {
        PreprocessParams {
            min_pixels: self.min_pixels,
            max_pixels: self.max_pixels,
            ..base.clone()
        }
    }
}

/// An earlier screenshot, or its place in the conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shot {
    Shown,
    /// Dropped for room. The turn stays, empty.
    Empty,
    Absent,
}

struct Turn {
    shot: Shot,
    thought: Option<String>,
    calls: String,
    count: usize,
}

/// A picture to show: which original, and the size it is shown at.
#[derive(Clone, Copy)]
struct Picture<'a> {
    image: &'a Rgb8Image,
    size: (usize, usize),
}

impl<'a> Picture<'a> {
    fn whole(image: &'a Rgb8Image) -> Self {
        let size = (image.width, image.height);
        Self { image, size }
    }

    /// Shrinks the original to a whole number of tokens within `cap` pixels.
    fn capped(self, cap: usize, profile: &Profile) -> Self {
        let (w, h) = (self.image.width, self.image.height);
        let limit = cap.min(profile.max_pixels);
        let scale = (limit as f64 / (w * h) as f64).sqrt().min(1.0);
        let side = |n: usize| ((n as f64 * scale / TOKEN_SIDE as f64) as usize).max(1);
        let cols = side(w).min(limit / TOKEN_PIXELS);
        let rows = side(h).min(limit / TOKEN_PIXELS / cols);
        let near = |n: usize| (n as f64 / TOKEN_SIDE as f64).round_ties_even() as usize;
        let size = match w * h > limit || near(w) * near(h) * TOKEN_PIXELS > limit {
            true => (cols * TOKEN_SIDE, rows * TOKEN_SIDE),
            false => (w, h),
        };
        Self { size, ..self }
    }

    fn pixels(&self) -> Result<Rgb8Image, CuaError> {
        let (src, (w, h)) = (self.image, self.size);
        if (src.width, src.height) == (w, h) {
            return Ok(src.clone());
        }
        // Pillow 13, which upstream pins, runs the vertical pass first when the
        // height loses this much more than the width. Each pass rounds.
        let lost = |from: usize, to: usize| from as i64 - to as i64;
        let (lost_w, lost_h) = (lost(src.width, w), lost(src.height, h));
        let data = if lost_h > 0 && lost_h > 2 * lost_w {
            let short = resize_lanczos_pil(&src.data, src.width, src.height, src.width, h);
            resize_lanczos_pil(&short, src.width, h, w, h)
        } else {
            resize_lanczos_pil(&src.data, src.width, src.height, w, h)
        };
        Rgb8Image::new(w, h, data).map_err(|e| CuaError::Invalid(e.to_string()))
    }
}

/// `(rows, columns)` of image tokens.
type Grid = (usize, usize);

fn grid(picture: &Picture<'_>, params: &PreprocessParams) -> Result<Grid, CuaError> {
    let (w, h) = picture.size;
    let (h, w) = resized_dims(h, w, params).map_err(|e| CuaError::Invalid(e.to_string()))?;
    Ok((h / TOKEN_SIDE, w / TOKEN_SIDE))
}

/// A finished prompt.
#[derive(Debug)]
pub(crate) struct Compiled {
    pub(crate) ids: Vec<i32>,
    pub(crate) positions: MropePositions,
    /// In prompt order. The last one is the current screenshot.
    pub(crate) images: Vec<Rgb8Image>,
    /// The current screenshot's image tokens, down and across.
    pub(crate) grid: Grid,
    pub(crate) profile: Profile,
    /// The step whose reasoning the fast prompt kept, and its tokens.
    pub(crate) plan: Option<(usize, usize)>,
}

/// What a prompt is built with.
#[derive(Clone, Copy)]
pub(crate) struct Compiler<'a> {
    pub(crate) tokenizer: &'a MfTokenizer,
    pub(crate) marks: Marks,
    pub(crate) params: &'a PreprocessParams,
}

/// The conversation before it is rendered.
struct Window<'a> {
    compiler: Compiler<'a>,
    route: RouteName,
    thinking: bool,
    domain: Domain,
    system: String,
    turns: Vec<Turn>,
    /// The feedback and notes before the current screenshot.
    remarks: String,
    pictures: Vec<Picture<'a>>,
    params: PreprocessParams,
}

impl Compiler<'_> {
    /// `image` is the decoded observation.
    pub(crate) fn compile(
        &self,
        request: &ActRequest,
        image: &Rgb8Image,
        route: RouteName,
    ) -> Result<Compiled, CuaError> {
        let profile = Profile::of(request, route)?;
        let shown = profile.max_images - 1;
        let low = request.context.instruction_mode.as_deref() == Some("low");
        let steps = match request.domain {
            Domain::Grounding => &[][..],
            _ => &request.history[..],
        };
        let frames = decode_frames(request, steps.len(), route, shown)?;
        let remarks = remarks(request, steps.len(), &frames, image, route)?;

        let mut turns = Vec::with_capacity(steps.len());
        let mut pictures = Vec::new();
        let mut thoughts = Vec::new();
        for (i, item) in steps.iter().enumerate() {
            let calls: Vec<Call> = match (item.response(), item.plan.actions.as_slice()) {
                (Some(raw), _) => response_text(raw, false)
                    .and_then(|text| {
                        let calls = past_calls(&text, request.domain)?;
                        thoughts.extend(thought_of(&text).map(|t| (i, t.to_string())));
                        Ok(calls)
                    })
                    .map_err(|refusal| refusal.why),
                (None, [action]) => calls_of(request.domain, action),
                _ => Err("it has neither one action nor a native response".into()),
            }
            .or_else(|why| invalid(format!("history step {i}: {why}")))?;
            let calls_text = render(&calls).map_err(CuaError::Invalid)?;
            let frame = frames[i].as_ref().filter(|_| i + shown >= steps.len());
            pictures.extend(frame.map(Picture::whole));
            turns.push(Turn {
                shot: frame.map_or(Shot::Absent, |_| Shot::Shown),
                thought: None,
                calls: calls_text,
                count: calls.len(),
            });
        }
        if low {
            turns.clear();
            pictures.clear();
            thoughts.clear();
        }
        pictures.push(Picture::whole(image));
        let mut plan = None;
        if route == RouteName::Fast {
            if let Some((i, thought)) = thoughts.iter().rfind(|(_, t)| is_safe(t)) {
                plan = Some(*i);
                let kept = truncate_thought(self.tokenizer, thought, THOUGHT_BUDGET);
                turns[*i].thought = Some(kept).filter(|kept| !kept.is_empty());
            }
        } else if request.context.preserve_thinking {
            for (i, thought) in thoughts {
                if !is_safe(&thought) {
                    return invalid(format!("history step {i}: its reasoning has reserved text"));
                }
                turns[i].thought = Some(thought);
            }
        }

        let mut window = Window {
            compiler: *self,
            route,
            thinking: route == RouteName::Native && request.mode != Mode::NoThink,
            domain: request.domain,
            system: system(request, route)?,
            turns,
            remarks,
            pictures,
            params: profile.params(self.params),
        };
        window.fit_pictures(&profile)?;
        // Upstream leaves a single screenshot with no history as it is.
        if route == RouteName::Fast && (profile.far.is_some() || !window.turns.is_empty()) {
            window.fit_tokens()?;
        }
        let kept = window.turns.iter().find_map(|turn| turn.thought.as_ref());
        let plan = plan.zip(kept.map(|kept| count(self.tokenizer, kept)));
        window.finish(profile, plan)
    }
}

/// The screen before each step, where the route can show or compare it.
fn decode_frames(
    request: &ActRequest,
    steps: usize,
    route: RouteName,
    shown: usize,
) -> Result<Vec<Option<Rgb8Image>>, CuaError> {
    let sent = &request.history_frames;
    let steps = request.history.iter().take(steps).enumerate();
    steps
        .map(|(i, item)| {
            // The last frames belong to the last steps, unless a step says.
            let named = item.frame_ref.as_deref();
            let index = match named.and_then(|name| name.strip_prefix("history_")) {
                Some(n) => {
                    let index = n.parse().ok().filter(|&n: &usize| n < sent.len());
                    index.map_or_else(|| invalid("an unknown frame_ref"), |n| Ok(Some(n)))?
                }
                None => (i + sent.len()).checked_sub(request.history.len()),
            };
            let visible = i + shown >= request.history.len();
            let compared = route == RouteName::Native && i + 1 == request.history.len();
            match index.filter(|_| visible || compared) {
                Some(n) => sent[n].decode().map(Some),
                None => Ok(None),
            }
        })
        .collect()
}

fn system(request: &ActRequest, route: RouteName) -> Result<String, CuaError> {
    let password = request.context.sudo_password.as_deref();
    let password = password
        .filter(|_| request.domain == Domain::Desktop)
        .unwrap_or("unavailable");
    if !is_safe(&request.task) || !is_safe(password) {
        return invalid("the task contains reserved text");
    }
    let mut text = SYSTEM
        .replace("{sudo_password}", password)
        .replace("{user_task}", &request.task);
    match route {
        RouteName::Native => {
            let handoff = request.context.slow_plan_handoff.unwrap_or(true);
            if handoff && request.mode != Mode::NoThink {
                text += PLAN_HANDOFF;
            }
        }
        RouteName::Fast => {
            let controls = match request.domain {
                Domain::Grounding => "Click(point) or CallUser if absent.",
                Domain::Desktop | Domain::Browser => {
                    "Pointer, keyboard, Type(content), Swipe, Wait, Finished, CallUser."
                }
                Domain::Mobile => {
                    "Touch, Swipe, Type(content), LaunchApp(app), PressBack, PressHome, Wait, \
                     Finished."
                }
            };
            text += &format!("\n\n{} controls: {controls}", request.domain.name());
        }
    }
    Ok(text)
}

/// What the executor reported about the last step, then the caller's notes.
fn remarks(
    request: &ActRequest,
    steps: usize,
    frames: &[Option<Rgb8Image>],
    image: &Rgb8Image,
    route: RouteName,
) -> Result<String, CuaError> {
    let last = request.history[..steps].last();
    let previous = last.and_then(|item| item.feedback.as_deref()).unwrap_or("");
    let receipt = frames.last().and_then(Option::as_ref).map(|before| {
        if before == image {
            UNCHANGED
        } else {
            CHANGED
        }
    });
    let is_retry = |text: &str| RETRY_FEEDBACK.contains(&text);
    let mut feedback = request.context.feedback.as_deref().unwrap_or(previous);
    if feedback.is_empty() && steps > 0 {
        let receipts = request.domain != Domain::Grounding;
        feedback = match previous {
            text if is_retry(text) || text == "[action_error]" => text,
            UNCHANGED | CHANGED if receipts => previous,
            _ => receipt.filter(|_| receipts).unwrap_or(""),
        };
    }
    let mut feedback = feedback.to_string();
    if route == RouteName::Fast && request.domain == Domain::Browser && !is_retry(&feedback) {
        if let Some(receipt) = receipt.filter(|receipt| !feedback.contains(receipt)) {
            if !feedback.is_empty() {
                feedback.push('\n');
            }
            feedback += receipt;
        }
    }
    let mut all = feedback;
    if !is_safe(&all) || request.context.notes.iter().any(|note| !is_safe(note)) {
        return invalid("the feedback or a note contains reserved text");
    }
    all.extend(request.context.notes.iter().map(String::as_str));
    Ok(all)
}

const SCREENSHOT: &str = "Current Screenshot:\n<|vision_start|><|image_pad|><|vision_end|>";

impl Window<'_> {
    fn render(&self) -> String {
        let mut out = String::from("<|im_start|>system\n");
        if self.thinking {
            out += REASONING;
        }
        if self.route == RouteName::Native {
            out += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
            for tool in tool_lines(self.domain) {
                out.push('\n');
                out += tool;
            }
            out += TOOL_RULES;
        }
        out += strip(&self.system);
        out += "<|im_end|>\n";
        for turn in &self.turns {
            match turn.shot {
                Shot::Shown => out += &format!("<|im_start|>user\n{SCREENSHOT}<|im_end|>\n"),
                Shot::Empty => out += "<|im_start|>user\n<|im_end|>\n",
                Shot::Absent => {}
            }
            let thought = strip(turn.thought.as_deref().unwrap_or(""));
            out += &format!(
                "<|im_start|>assistant\n<think>\n{thought}\n</think>\n\n{}<|im_end|>\n",
                turn.calls
            );
            out += "<|im_start|>user";
            out += &"\n<tool_response>\n\n</tool_response>".repeat(turn.count);
            out += "<|im_end|>\n";
        }
        let current = format!("{}{SCREENSHOT}", self.remarks);
        out += &format!("<|im_start|>user\n{}<|im_end|>\n", strip(&current));
        out += "<|im_start|>assistant\n<think>\n";
        if !self.thinking {
            out += "\n</think>\n\n";
        }
        out
    }

    fn cost(&self, picture: &Picture<'_>) -> Result<usize, CuaError> {
        grid(picture, &self.params).map(|(rows, cols)| rows * cols)
    }

    fn costs(&self, pictures: &[Picture<'_>]) -> Result<Vec<usize>, CuaError> {
        pictures.iter().map(|p| self.cost(p)).collect()
    }

    /// Takes the oldest picture out of the conversation.
    fn drop_oldest_picture(&mut self) {
        self.pictures.remove(0);
        let shown = self.turns.iter_mut().find(|t| t.shot == Shot::Shown);
        shown.expect("a turn for each earlier picture").shot = Shot::Empty;
    }

    /// Shrinks the earlier screenshots, the older ones further. The fast
    /// route divides what its window has left between them.
    fn fit_pictures(&mut self, profile: &Profile) -> Result<(), CuaError> {
        let earlier = self.pictures.len() - 1;
        let Some(history) = profile.history else {
            return Ok(());
        };
        let fast = self.route == RouteName::Fast;
        let mut older = match profile.far {
            Some(_) => earlier.saturating_sub(profile.recent),
            None => 0,
        };
        let mut far = profile.far.unwrap_or(history);
        if fast && older == 0 {
            (older, far) = (earlier, history);
        }
        let originals = self.pictures.clone();
        let shrink = |range: Range<usize>, cap: usize| {
            let pictures = originals[range].iter();
            pictures.map(|p| p.capped(cap, profile)).collect::<Vec<_>>()
        };
        let least = profile.min_pixels.max(TOKEN_PIXELS);
        let current = originals[earlier];
        let mut recent = shrink(older..earlier, history);
        if !fast || older == 0 {
            self.pictures = shrink(0..older, far);
            self.pictures.extend(recent);
            self.pictures.push(current);
            return Ok(());
        }

        // Each picture is already one placeholder token in the text.
        let text = count(self.compiler.tokenizer, &self.render());
        let seen: usize = self.costs(&recent)?.iter().sum::<usize>() + self.cost(&current)?;
        let room = FAST_WINDOW as i64 - (text - originals.len() + ADDED_ROWS + seen) as i64;
        let share = |room: i64, n: usize| {
            let pixels = room.div_euclid(n as i64) * TOKEN_PIXELS as i64;
            pixels.max(least as i64) as usize
        };
        let cap = profile.far.unwrap_or(history);
        let old = shrink(0..older, cap.min(share(room, older)));
        let mut costs = self.costs(&old)?;
        let needed = |costs: &[usize]| costs.iter().sum::<usize>() as i64;
        let mut room = room;
        if needed(&costs) > room && !recent.is_empty() {
            let before = needed(&self.costs(&recent)?);
            let spare = before + room - needed(&costs);
            recent = shrink(older..earlier, history.min(share(spare, recent.len())));
            room += before - needed(&self.costs(&recent)?);
        }
        self.pictures = old;
        self.pictures.extend(recent);
        self.pictures.push(current);
        while !costs.is_empty() && needed(&costs) > room {
            costs.remove(0);
            self.drop_oldest_picture();
        }
        Ok(())
    }

    fn tokens(&self) -> Result<usize, CuaError> {
        let text = count(self.compiler.tokenizer, &self.render());
        let images: usize = self.costs(&self.pictures)?.iter().sum();
        Ok(text - self.pictures.len() + images + ADDED_ROWS)
    }

    /// Makes the fast prompt fit its window: screenshots go first, then the
    /// oldest steps, then the kept plan.
    fn fit_tokens(&mut self) -> Result<(), CuaError> {
        loop {
            let tokens = self.tokens()?;
            let Some(mut excess) = tokens.checked_sub(FAST_WINDOW).filter(|&n| n > 0) else {
                return Ok(());
            };
            if self.pictures.len() > 1 {
                for cost in self.costs(&self.pictures[..self.pictures.len() - 1])? {
                    self.drop_oldest_picture();
                    excess = excess.saturating_sub(cost);
                    if excess == 0 {
                        break;
                    }
                }
                continue;
            }
            let plan = |turn: &Turn| turn.thought.as_ref().is_some_and(|t| !t.is_empty());
            if let Some(at) = self.turns.iter().position(|turn| !plan(turn)) {
                self.turns.remove(at);
                continue;
            }
            let Some(thought) = self.turns.last_mut().and_then(|t| t.thought.as_mut()) else {
                return invalid(format!(
                    "the task and the screenshot exceed the fast route's {FAST_WINDOW}-token window"
                ));
            };
            let tokenizer = self.compiler.tokenizer;
            match count(tokenizer, thought).checked_sub(excess) {
                None | Some(0) => self.turns.clear(),
                Some(left) => *thought = truncate_thought(tokenizer, thought, left),
            }
        }
    }

    fn finish(self, profile: Profile, plan: Option<(usize, usize)>) -> Result<Compiled, CuaError> {
        let Marks {
            newline,
            blank_line,
            think_open,
            think_close,
            special,
        } = self.compiler.marks;
        let mut ids = self.compiler.tokenizer.encode(&self.render(), false);
        let end: &[i32] = match self.thinking {
            true => &[think_open, newline],
            false => &[think_open, blank_line, think_close, blank_line],
        };
        let pads = ids.iter().filter(|&&id| id == special.image_pad).count();
        if !ids.ends_with(end) || pads != self.pictures.len() {
            return Err(CuaError::Engine(
                "the tokenizer does not split the prompt as SkyCUA's does".into(),
            ));
        }
        if self.route == RouteName::Fast {
            // The thought stays open over the latent rows, then closes.
            ids.truncate(ids.len() - 3);
            ids.extend([newline; 1 + LATENT_SLOTS]);
            ids.extend([newline, think_close, blank_line, newline]);
        }
        let merge = self.params.merge_size;
        let grids: Vec<Grid> = self
            .pictures
            .iter()
            .map(|p| grid(p, &self.params))
            .collect::<Result<_, _>>()?;
        let patches: Vec<GridThw> = grids
            .iter()
            .map(|&(rows, cols)| GridThw {
                t: 1,
                h: rows * merge,
                w: cols * merge,
            })
            .collect();
        let walked = splice_and_walk(&ids, &patches, special, merge)
            .map_err(|e| CuaError::Engine(e.to_string()))?;
        Ok(Compiled {
            ids: walked.ids,
            positions: walked.positions,
            images: self
                .pictures
                .iter()
                .map(Picture::pixels)
                .collect::<Result<_, _>>()?,
            grid: *grids.last().expect("the current screenshot"),
            profile,
            plan,
        })
    }
}
