//! One request in, one action out: which route answers, when the slow route
//! takes over, and what a bad answer becomes (upstream `serving/policy.py`).
//!
//! A bad answer is reported as one. It is never turned into an action.

use std::path::Path;
use std::time::Instant;

use foundation::LogitValue;
use selection::ShapingConfig;
use serde_json::{json, Map, Value};
use tokenizer::MfTokenizer;
use turbospark_vision_io::{preprocess, PreprocessParams, Rgb8Image};

use super::actions::{Action, Domain, Op, Support};
use super::engine::{FastInput, ImageRows, SkyCua};
use super::heads::Decision;
use super::prompt::{check_template, Compiled, Compiler, Marks, FINISH_VERIFICATION};
use super::text::{has_call_delimiter, is_safe, THINK_CLOSE, THINK_OPEN};
use super::tools::{parse_response, Refusal};
use super::types::{
    ActRequest, ActResult, ActionPlan, AtomicAction, CuaError, Failure, Mode, Route, RouteName,
    Status, Terminal, Timing, Usage,
};
use crate::config::GenerationConfig;
use crate::power::RateControl;
use crate::raw_completion::{
    run_raw_completion_chunked_cancellable, CancelFlag, RawDecodeProgress, StopReason,
};
use crate::real_forward::RealForwardRunner;
use crate::real_forward_types::RealForwardError;
use crate::LogitProducer;

/// Above this, a fast decision goes to the slow route in `skycua_dual`.
const UNSURE: f64 = 0.8;
const WRITER_TOKENS: usize = 96;
/// What the writer can add to the decided prompt, its opener included.
const WRITER_ROWS: usize = WRITER_TOKENS + 32;
const THINKING_TOKENS: u32 = 8192;
const ANSWER_TOKENS: u32 = 2048;
const RETRY_TOKENS: u32 = 4096;
/// Closes the value the writer fills in.
const VALUE_END: &str = "\n</parameter>";

const TEMPLATE_FILE: &str = "chat_template.jinja";
const IMAGE_CONFIG_FILE: &str = "preprocessor_config.json";

/// What runs the two routes. Tests script it.
pub(crate) trait Backend {
    fn decide(
        &mut self,
        prompt: &Compiled,
        domain: Domain,
        support: &Support,
    ) -> Result<Decision, CuaError>;
    /// Appends to the decided prompt and returns the next token's logits.
    fn write(&mut self, tokens: &[i32]) -> Result<Vec<LogitValue>, CuaError>;
    /// Drops the decided prompt.
    fn finish(&mut self);
    /// The slow route's tokens, with the one that ended it.
    fn generate(
        &mut self,
        prompt: &Compiled,
        config: &GenerationConfig,
    ) -> Result<Vec<i32>, CuaError>;
}

/// The SkyCUA policy, ready to serve requests with the trunk it was opened
/// on.
pub struct CuaPolicy {
    engine: SkyCua,
    marks: Marks,
    params: PreprocessParams,
}

impl CuaPolicy {
    /// Opens the policy in `dir` for `runner`, which must be the trunk in the
    /// same folder without steering.
    pub fn open(
        runner: &mut RealForwardRunner,
        tokenizer: &MfTokenizer,
        dir: &Path,
    ) -> Result<Self, RealForwardError> {
        let read = |path: &Path| {
            std::fs::read_to_string(path)
                .map_err(|e| RealForwardError::Unsupported(format!("{}: {e}", path.display())))
        };
        let unsupported = |why| RealForwardError::Unsupported(format!("SkyCUA: {why}"));
        check_template(&read(&dir.join(TEMPLATE_FILE))?).map_err(unsupported)?;
        let params = read(&runner.vision_dir().join(IMAGE_CONFIG_FILE))?;
        let params = PreprocessParams::from_preprocessor_config_json(&params)
            .map_err(|e| unsupported(e.to_string()))?;
        Ok(Self {
            marks: Marks::resolve(tokenizer).map_err(unsupported)?,
            engine: SkyCua::attach(runner, dir)?,
            params,
        })
    }

    /// Decides one step. `runner` must be the one this was opened on, and
    /// holds no trace of the request afterwards. Nothing is carried out.
    pub fn act(
        &mut self,
        runner: &mut RealForwardRunner,
        tokenizer: &MfTokenizer,
        max_context: u32,
        request: &ActRequest,
        cancel: CancelFlag<'_>,
    ) -> Result<ActResult, CuaError> {
        let mut backend = Device {
            runner,
            engine: &mut self.engine,
            tokenizer,
            params: &self.params,
            max_context,
            cancel,
        };
        Agent {
            compiler: Compiler {
                tokenizer,
                marks: self.marks,
                params: &self.params,
            },
            backend: &mut backend,
            max_context,
            cancel,
        }
        .act(request)
    }
}

/// What `GET /v1/cua/info` answers.
pub fn info() -> Value {
    json!({
        "ready": true,
        "status": "ready",
        "backend": "turbospark",
        "supported_modes": Mode::ALL.map(Mode::name),
        "protocol_version": 1,
        "format_version": "qwen38_tool_v1",
        "max_images": super::types::MAX_IMAGES,
    })
}

struct Device<'a> {
    runner: &'a mut RealForwardRunner,
    engine: &'a mut SkyCua,
    tokenizer: &'a MfTokenizer,
    params: &'a PreprocessParams,
    max_context: u32,
    cancel: CancelFlag<'a>,
}

fn engine(e: impl std::fmt::Display) -> CuaError {
    CuaError::Engine(e.to_string())
}

impl Backend for Device<'_> {
    fn decide(
        &mut self,
        prompt: &Compiled,
        domain: Domain,
        support: &Support,
    ) -> Result<Decision, CuaError> {
        let params = prompt.profile.params(self.params);
        let mut merged = Vec::with_capacity(prompt.images.len());
        let mut pre_merger = Vec::new();
        for (i, image) in prompt.images.iter().enumerate() {
            stop_if(self.cancel)?;
            let pixels = preprocess(image, &params).map_err(engine)?;
            // The heads read the current screenshot's patches too.
            merged.push(if i + 1 == prompt.images.len() {
                let (rows, stages) = self
                    .runner
                    .encode_image_with_stages(&pixels, &params)
                    .map_err(engine)?;
                pre_merger = stages.block_last;
                rows.rows
            } else {
                let rows = self.runner.encode_image(&pixels, &params);
                rows.map_err(engine)?.rows
            });
        }
        stop_if(self.cancel)?;
        let spans = &prompt.positions.spans;
        let images: Vec<ImageRows<'_>> = spans
            .iter()
            .zip(&merged)
            .map(|(span, merged)| ImageRows {
                start: span.start,
                merged,
            })
            .collect();
        let axis = |x: i32| u32::try_from(x).map_err(engine);
        let positions = prompt.positions.triples.iter();
        let positions = positions
            .map(|&(t, h, w)| Ok((axis(t)?, axis(h)?, axis(w)?)))
            .collect::<Result<Vec<_>, CuaError>>()?;
        let input = FastInput {
            ids: &prompt.ids,
            positions: &positions,
            images: &images,
            grid: prompt.grid,
            pre_merger: &pre_merger,
        };
        self.engine
            .on(self.runner)
            .decide(&input, domain, support, &mut |_, _| {})
            .map_err(engine)
    }

    fn write(&mut self, tokens: &[i32]) -> Result<Vec<LogitValue>, CuaError> {
        stop_if(self.cancel)?;
        self.engine.on(self.runner).write(tokens).map_err(engine)
    }

    fn finish(&mut self) {
        self.engine.on(self.runner).finish();
    }

    fn generate(
        &mut self,
        prompt: &Compiled,
        config: &GenerationConfig,
    ) -> Result<Vec<i32>, CuaError> {
        let params = prompt.profile.params(self.params);
        let mut rows = Vec::with_capacity(prompt.images.len());
        for image in &prompt.images {
            stop_if(self.cancel)?;
            let pixels = preprocess(image, &params).map_err(engine)?;
            let encoded = self.runner.encode_image(&pixels, &params);
            rows.push(encoded.map_err(engine)?);
        }
        self.runner
            .set_prompt_vision(&rows, &prompt.positions, prompt.ids.len())
            .map_err(engine)?;
        let mut ids = Vec::new();
        let (vocab, chunk) = (
            self.runner.vocab_size(),
            self.runner.default_prefill_chunk(),
        );
        let result = run_raw_completion_chunked_cancellable(
            &mut *self.runner,
            self.tokenizer,
            &prompt.ids,
            config,
            self.max_context,
            vocab,
            chunk,
            self.cancel,
            |event| {
                if let RawDecodeProgress::Token { id, .. } = event {
                    ids.push(id);
                }
            },
        );
        // Dropped on either outcome, or the next prompt would read these
        // pictures.
        self.runner.clear_prompt_vision();
        self.runner.reset();
        match result.map_err(engine)?.reason {
            StopReason::Cancelled => return Err(CuaError::Cancelled),
            StopReason::MaxTokens | StopReason::StopString => {}
            // The loop reports the token that stopped it only as a reason.
            StopReason::EndOfTurn | StopReason::ToolCalls | StopReason::Eos => {
                ids.push(self.tokenizer.end_of_turn_id)
            }
        }
        Ok(ids)
    }
}

fn stop_if(cancel: CancelFlag<'_>) -> Result<(), CuaError> {
    match cancel() {
        true => Err(CuaError::Cancelled),
        false => Ok(()),
    }
}

pub(crate) struct Agent<'a, B> {
    pub(crate) compiler: Compiler<'a>,
    pub(crate) backend: &'a mut B,
    pub(crate) max_context: u32,
    pub(crate) cancel: CancelFlag<'a>,
}

/// What one run of one route came to.
#[derive(Default)]
struct Attempt {
    /// Has no actions when there is a refusal.
    plan: Option<ActionPlan>,
    refusal: Option<Refusal>,
    raw: Option<String>,
    finish: Option<String>,
    entropy: Option<f64>,
    uncertainty: Option<f64>,
    usage: Usage,
    timing: Timing,
    ids: Vec<i32>,
    metadata: Map<String, Value>,
}

impl Attempt {
    fn refuse(mut self, kind: Failure, why: impl Into<String>) -> Self {
        self.plan = None;
        self.refusal = Some(Refusal {
            kind,
            why: why.into(),
        });
        self
    }

    /// Takes a parsed answer, unless it asks for something the caller cannot
    /// carry out.
    fn answer(mut self, request: &ActRequest, answer: Result<ActionPlan, Refusal>) -> Self {
        let plan = match answer {
            Ok(plan) => plan,
            Err(refusal) => return self.refuse(refusal.kind, refusal.why),
        };
        if let Some(can) = &request.capabilities {
            let kinds = plan.actions.iter().map(|a| a.kind.as_str());
            let missing: Vec<&str> = kinds.filter(|k| !can.iter().any(|c| c == k)).collect();
            if !missing.is_empty() {
                let mut refused = self.refuse(Failure::UnsupportedAction, missing.join(", "));
                refused.plan = Some(ActionPlan::new(plan.raw_text));
                return refused;
            }
        }
        self.plan = Some(plan);
        self
    }

    fn failure(&self) -> Option<Failure> {
        self.refusal.as_ref().map(|refusal| refusal.kind)
    }

    fn into_result(self, request: &ActRequest, route: Route) -> ActResult {
        let failed = self.refusal.is_some();
        let finished = if failed { "error" } else { "completed" };
        ActResult {
            status: if failed { Status::Error } else { Status::Ok },
            plan: self
                .plan
                .unwrap_or_else(|| ActionPlan::new(self.raw.clone())),
            route,
            usage: self.usage,
            timing_ms: self.timing,
            request_id: request.request_id.clone(),
            profile_id: request.profile.clone(),
            failure_kind: self.refusal.as_ref().map(|refusal| refusal.kind),
            error_message: self.refusal.map(|refusal| refusal.why),
            version: 1,
            raw_model_output: self.raw,
            finish_reason: self.finish.unwrap_or_else(|| finished.into()),
            generated_ids: request.return_token_ids.then_some(self.ids),
            metadata: self.metadata,
        }
    }
}

impl<B: Backend> Agent<'_, B> {
    pub(crate) fn act(&mut self, request: &ActRequest) -> Result<ActResult, CuaError> {
        let start = Instant::now();
        request.validate()?;
        let image = request.observation.decode()?;
        let decoded = ms_since(start);
        let mut result = self.routed(request, &image)?;
        let timing = &mut result.timing_ms;
        timing.preprocess = timing.preprocess.map(|ms| ms + decoded);
        timing.server_total = Some(ms_since(start));
        Ok(result)
    }

    fn routed(&mut self, request: &ActRequest, image: &Rgb8Image) -> Result<ActResult, CuaError> {
        if request.mode.is_native() {
            return self.slow(request, image, request.mode.name(), None);
        }
        let routing = &request.routing;
        let remaining = match routing.max_slow_steps_per_ep {
            0 => u64::MAX,
            cap => cap.saturating_sub(routing.escalations_used),
        };
        let dual = request.mode == Mode::Dual;
        let verify = dual && routing.verify_before_finish;
        // The last slow turn is kept for checking the finish.
        let mut may_escalate = dual && remaining > u64::from(verify);
        if routing.sticky_remaining > 0 && may_escalate {
            return self.slow(request, image, "sticky", None);
        }

        let mut fast = self.fast(request, image)?;
        let score = fast.uncertainty.or(fast.entropy);
        if fast.entropy.is_some_and(|entropy| !entropy.is_finite()) {
            fast.entropy = None;
            fast = fast.refuse(Failure::InvalidModelOutput, "nonfinite action distribution");
            fast.raw = None;
        }
        let finished = fast
            .plan
            .as_ref()
            .is_some_and(|plan| plan.terminal == Some(Terminal::Finished));
        let reason = if let Some(failure) = fast.failure() {
            failure.name()
        } else if verify && finished {
            may_escalate = remaining > 0;
            if may_escalate {
                "verify_finish"
            } else {
                fast.raw = None;
                fast = fast.refuse(
                    Failure::UnsupportedAction,
                    "no slow turn is left to check the finish",
                );
                "budget_exhausted"
            }
        } else if !may_escalate {
            "fast_default"
        } else if routing.stall_detected {
            "stall"
        } else if score.is_some_and(|score| !score.is_finite() || score > UNSURE) {
            "uncertainty"
        } else {
            "fast_default"
        };
        let finite = |x: Option<f64>| x.filter(|x| x.is_finite());
        let route = Route {
            attempted: vec![RouteName::Fast],
            accepted: RouteName::Fast,
            reason: reason.into(),
            fallback: false,
            entropy: fast.entropy,
            uncertainty: finite(fast.uncertainty),
        };
        let fast = fast.into_result(request, route);
        if !may_escalate || reason == "fast_default" {
            return Ok(fast);
        }
        self.slow(request, image, reason, Some(fast))
    }

    /// One slow turn, and one more when it ran out of tokens.
    fn slow(
        &mut self,
        request: &ActRequest,
        image: &Rgb8Image,
        reason: &str,
        fast: Option<ActResult>,
    ) -> Result<ActResult, CuaError> {
        let verifying = reason == "verify_finish";
        let mut asked = request.clone();
        // A check has to judge the evidence, not plan another handoff.
        if verifying
            && request.domain == Domain::Desktop
            && request.context.slow_plan_handoff == Some(true)
        {
            if !asked.task.ends_with(FINISH_VERIFICATION) {
                asked.task += FINISH_VERIFICATION;
            }
            asked.context.slow_plan_handoff = Some(false);
        }
        let mut attempted = match fast {
            Some(_) => vec![RouteName::Fast, RouteName::Native],
            None => vec![RouteName::Native],
        };
        let mut metadata = fast.as_ref().map_or_else(Map::new, |f| f.metadata.clone());
        let mut slow = self.native(&asked, image)?;
        if slow.failure() == Some(Failure::TruncatedOutput) && !request.mode.is_native() {
            let limit = asked.max_new_tokens.unwrap_or(THINKING_TOKENS);
            let retry = match verifying {
                true => Some((2 * limit).clamp(RETRY_TOKENS, THINKING_TOKENS)),
                false => Some(RETRY_TOKENS).filter(|&retry| limit < retry),
            };
            if let Some(retry) = retry {
                asked.max_new_tokens = Some(retry);
                let (usage, timing) = (slow.usage, slow.timing);
                slow = self.native(&asked, image)?;
                slow.usage = usage.plus(slow.usage);
                slow.timing = timing.plus(slow.timing);
                attempted.push(RouteName::Native);
                metadata.insert("slow_retry_max_new_tokens".into(), retry.into());
            }
        }

        let mut route = Route {
            attempted,
            accepted: RouteName::Native,
            reason: reason.into(),
            fallback: false,
            entropy: fast.as_ref().and_then(|fast| fast.route.entropy),
            uncertainty: fast.as_ref().and_then(|fast| fast.route.uncertainty),
        };
        if let Some(fast) = fast {
            slow.usage = fast.usage.plus(slow.usage);
            slow.timing = fast.timing_ms.plus(slow.timing);
            // An unchecked finish is never returned, and a grounding score
            // is about the answer itself.
            let usable = fast.status == Status::Ok && !verifying;
            if usable && request.domain != Domain::Grounding && slow.failure().is_some() {
                route.accepted = RouteName::Fast;
                route.fallback = true;
                return Ok(ActResult {
                    route,
                    usage: slow.usage,
                    timing_ms: slow.timing,
                    failure_kind: slow.failure(),
                    metadata,
                    ..fast
                });
            }
        }
        slow.metadata = metadata;
        Ok(slow.into_result(request, route))
    }

    fn compile(
        &self,
        request: &ActRequest,
        image: &Rgb8Image,
        route: RouteName,
    ) -> Result<(Compiled, Attempt), CuaError> {
        stop_if(self.cancel)?;
        let start = Instant::now();
        let prompt = self.compiler.compile(request, image, route)?;
        let mut attempt = Attempt::default();
        attempt.timing.preprocess = Some(ms_since(start));
        Ok((prompt, attempt))
    }

    fn native(&mut self, request: &ActRequest, image: &Rgb8Image) -> Result<Attempt, CuaError> {
        let (prompt, mut attempt) = self.compile(request, image, RouteName::Native)?;
        let expected = request.context.expected_prompt_ids.as_ref();
        if expected.is_some_and(|ids| *ids != prompt.ids) {
            return super::types::invalid("the prompt differs from expected_prompt_ids");
        }
        let thinking = request.mode != Mode::NoThink;
        let default = if thinking {
            THINKING_TOKENS
        } else {
            ANSWER_TOKENS
        };
        let room = self.max_context.saturating_sub(prompt.ids.len() as u32);
        let budget = request.max_new_tokens.unwrap_or(default).min(room);
        if budget == 0 {
            attempt.finish = Some("length".into());
            return Ok(attempt.refuse(Failure::TruncatedOutput, "the prompt fills the context"));
        }
        let config = GenerationConfig {
            shaping: shaping(request)?,
            max_new_tokens: budget,
            stop_strings: Vec::new(),
            extra_stop_tokens: Vec::new(),
            rate: RateControl::default(),
        };
        let start = Instant::now();
        let ids = self.backend.generate(&prompt, &config)?;
        attempt.timing.model_total = Some(ms_since(start));
        let tokenizer = self.compiler.tokenizer;
        let raw = tokenizer.decode(&ids, false);
        let ended = ids.last().is_some_and(|&id| is_end(tokenizer, id));
        attempt.usage = native_usage(tokenizer, prompt.ids.len(), &ids, thinking);
        attempt.finish = Some(if ended { "eos" } else { "length_truncated" }.into());
        attempt.ids = ids;
        attempt.raw = Some(raw.clone());
        if !ended {
            return Ok(attempt.refuse(Failure::TruncatedOutput, "length_truncated"));
        }
        Ok(attempt.answer(request, parse_response(&raw, request.domain, thinking)))
    }

    fn fast(&mut self, request: &ActRequest, image: &Rgb8Image) -> Result<Attempt, CuaError> {
        let support = support(request);
        if support.is_empty() {
            let mut attempt = Attempt {
                finish: Some("unsupported_action".into()),
                ..Attempt::default()
            };
            attempt.metadata = plan_metadata(None);
            return Ok(attempt.refuse(Failure::UnsupportedAction, "unsupported_action"));
        }
        let (prompt, mut attempt) = self.compile(request, image, RouteName::Fast)?;
        attempt.metadata = plan_metadata(prompt.plan);
        let needed = prompt.ids.len() + WRITER_ROWS;
        if needed > self.max_context as usize {
            return super::types::invalid(format!(
                "this step needs a context of {needed} tokens and the model was opened with {}",
                self.max_context
            ));
        }
        let start = Instant::now();
        let decided = self.decide(request, &prompt, &support);
        // The prefix must not outlive the action, whatever became of it.
        self.backend.finish();
        let (mut decision, written) = decided?;
        attempt.timing.model_total = Some(ms_since(start));
        attempt.entropy = Some(decision.entropy.into());
        attempt.uncertainty = Some(decision.uncertainty.into());
        let prompt_tokens = Some(prompt.ids.len() as u64);
        attempt.usage = Usage {
            input_tokens: prompt_tokens,
            prompt_tokens,
            ..Usage::default()
        };
        if let Some(written) = written {
            let tokenizer = self.compiler.tokenizer;
            attempt.usage.writer_tokens = written.ids.len() as u64;
            attempt.usage.decode_tokens = written.ids.len() as u64;
            attempt.raw = Some(tokenizer.decode(&written.ids, false));
            attempt.ids = written.ids;
            attempt.finish = Some(written.finish.clone());
            let Some(text) = written.text else {
                let cut = written.finish.contains("unclosed");
                let kind = match cut {
                    true => Failure::TruncatedOutput,
                    false => Failure::InvalidModelOutput,
                };
                return Ok(attempt.refuse(kind, written.finish));
            };
            match decision.action.kind {
                Op::Type => decision.action.text = Some(text),
                _ => decision.action.name = Some(text),
            }
        }
        Ok(attempt.answer(request, Ok(fast_plan(&decision.action, request.domain))))
    }

    fn decide(
        &mut self,
        request: &ActRequest,
        prompt: &Compiled,
        support: &Support,
    ) -> Result<(Decision, Option<Written>), CuaError> {
        let decision = self.backend.decide(prompt, request.domain, support)?;
        let written = match decision.action.needs_text() {
            true => Some(self.write(decision.action.kind, request.max_new_tokens)?),
            false => None,
        };
        Ok((decision, written))
    }

    /// Continues the decided prompt with the action's text, greedily.
    fn write(&mut self, kind: Op, budget: Option<u32>) -> Result<Written, CuaError> {
        let tokenizer = self.compiler.tokenizer;
        let opener = match kind {
            Op::Type => "<tool_call>\n<function=Type>\n<parameter=content>\n",
            _ => "<tool_call>\n<function=LaunchApp>\n<parameter=app>\n",
        };
        let budget = budget.map_or(WRITER_TOKENS, |n| WRITER_TOKENS.min(n as usize));
        let mut ids: Vec<i32> = Vec::new();
        let mut next = tokenizer.encode(opener, false);
        loop {
            stop_if(self.cancel)?;
            let logits = self.backend.write(&next)?;
            let token = greedy(&logits)
                .ok_or_else(|| CuaError::Engine("the writer's logits are not finite".into()))?;
            ids.push(token);
            next = vec![token];
            let (text, finish) = match read_value(tokenizer, &ids) {
                Some(Ok(text)) => (Some(text), "closed".into()),
                Some(Err(why)) => (None, why.into()),
                None if ids.len() >= budget => (None, format!("unclosed_at_{budget}")),
                None => continue,
            };
            return Ok(Written { text, finish, ids });
        }
    }
}

struct Written {
    /// `None` when the writer did not close a usable value.
    text: Option<String>,
    finish: String,
    ids: Vec<i32>,
}

/// The value in `ids` once it is closed, or why there will be none. `None`
/// while it is still open.
pub(crate) fn read_value(
    tokenizer: &MfTokenizer,
    ids: &[i32],
) -> Option<Result<String, &'static str>> {
    let last = *ids.last()?;
    if is_end(tokenizer, last) {
        return Some(Err("eos_unclosed"));
    }
    let token = tokenizer.id_to_token(last).unwrap_or_default();
    if token.len() > 4 && token.starts_with("<|") && token.ends_with("|>") {
        return Some(Err("reserved_control"));
    }
    let raw = tokenizer.decode(ids, false);
    let (value, rest) = raw.split_once(VALUE_END)?;
    Some(if !rest.is_empty() || has_call_delimiter(value) {
        Err("invalid_escape")
    } else if !is_safe(value) {
        Err("reserved_control")
    } else {
        Ok(value.to_string())
    })
}

fn greedy(logits: &[LogitValue]) -> Option<i32> {
    let mut best: Option<(usize, LogitValue)> = None;
    for (id, &score) in logits.iter().enumerate() {
        if score.is_finite() && best.is_none_or(|(_, top)| score > top) {
            best = Some((id, score));
        }
    }
    best.map(|(id, _)| id as i32)
}

fn is_end(tokenizer: &MfTokenizer, id: i32) -> bool {
    id == tokenizer.end_of_turn_id || tokenizer.stop_token_ids.contains(&id)
}

/// Only what comes before the first closing tag counts as thinking.
fn native_usage(tokenizer: &MfTokenizer, prompt: usize, ids: &[i32], thinking: bool) -> Usage {
    let (open, close) = (
        tokenizer.token_to_id(THINK_OPEN),
        tokenizer.token_to_id(THINK_CLOSE),
    );
    let find = |ids: &[i32], id: Option<i32>| ids.iter().position(|&x| Some(x) == id);
    let mut thought = 0;
    if thinking {
        let end = find(ids, close).unwrap_or_else(|| {
            let ended = ids.last().is_some_and(|&id| id == tokenizer.end_of_turn_id);
            ids.len() - usize::from(ended)
        });
        thought = end - find(&ids[..end], open).map_or(0, |at| at + 1);
    }
    let (prompt, n) = (Some(prompt as u64), ids.len() as u64);
    Usage {
        input_tokens: prompt,
        writer_tokens: 0,
        native_tokens: n,
        decode_tokens: n,
        thinking_tokens: thought as u64,
        prompt_tokens: prompt,
    }
}

fn shaping(request: &ActRequest) -> Result<ShapingConfig, CuaError> {
    let set = &request.context.sampling;
    let (temperature, top_p, top_k, seed) = match request.mode {
        Mode::NoThink => (0.0, None, 0, None),
        _ => (1.0, Some(0.95), 20, Some(42)),
    };
    let top_k = set.top_k.map_or(top_k, |k| k.max(0) as u32);
    ShapingConfig::new(
        set.temperature.unwrap_or(temperature),
        top_k,
        set.top_p.or(top_p),
        1.0,
        set.seed.or(seed),
    )
    .map_err(|e| CuaError::Invalid(e.to_string()))
}

/// The operators the fast route may choose from.
fn support(request: &ActRequest) -> Support {
    use Op::*;
    let context = &request.context;
    let mut support = request.domain.support();
    if let Some(can) = &request.capabilities {
        let can: Vec<Op> = can.iter().filter_map(|name| Op::parse(name)).collect();
        support.intersect(&Support::of(&can));
    } else {
        let mut phone = Domain::Mobile.support();
        phone.remove(OpenApp);
        match context.platform.as_deref() {
            Some("web") => support.intersect(&Support::of(&[
                Click,
                DoubleClick,
                RightClick,
                Scroll,
                Key,
                Hotkey,
                NavigateBack,
                Type,
                Done,
            ])),
            Some("game") => support.intersect(&Support::of(&[
                Click,
                DoubleClick,
                Hover,
                LongPress,
                Drag,
                Scroll,
                Wait,
                Done,
            ])),
            Some("mobile") => support.intersect(&phone),
            Some("desktop") => support.intersect(&Domain::Desktop.support()),
            _ => {}
        }
    }
    if context.terminal {
        support = Support::of(&[]);
    }
    if context.can_go_back == Some(false) {
        support.remove(NavigateBack);
    }
    if context.can_type == Some(false) {
        support.remove(Type);
    }
    support
}

fn plan_metadata(plan: Option<(usize, usize)>) -> Map<String, Value> {
    Map::from_iter([
        ("plan_event_index".into(), plan.map(|(i, _)| i).into()),
        ("plan_visible".into(), plan.is_some().into()),
        (
            "retained_plan_tokens".into(),
            plan.map_or(0, |(_, tokens)| tokens).into(),
        ),
    ])
}

fn fast_plan(a: &Action, domain: Domain) -> ActionPlan {
    let mut plan = ActionPlan::new(None);
    plan.terminal = match a.kind {
        Op::Done if domain == Domain::Grounding => Some(Terminal::GroundingRefusal),
        Op::Done => Some(Terminal::Finished),
        Op::Fail => Some(Terminal::Infeasible),
        _ => None,
    };
    if plan.terminal.is_some() {
        return plan;
    }
    let point = |x: Option<f64>, y: Option<f64>| {
        let unit = super::actions::COORDINATE_MAX;
        x.zip(y).map(|(x, y)| [x / unit, y / unit])
    };
    let mut action = AtomicAction::new(a.kind.name());
    action.point = point(a.x, a.y);
    action.end_point = point(a.x2, a.y2);
    action.text = a.text.clone();
    action.key = a.key.map(str::to_string);
    action.keys = a
        .combo
        .map_or_else(Vec::new, |c| c.split('+').map(str::to_string).collect());
    action.direction = a.direction.map(str::to_string);
    action.amount = (a.kind == Op::Scroll).then_some(a.amount.into());
    action.enter = a.enter;
    action.clear = a.clear;
    action.app = a.name.clone();
    if let Ok(Value::Object(raw)) = serde_json::to_value(a) {
        action.raw_args = raw;
    }
    plan.actions.push(action);
    plan
}

fn ms_since(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}
