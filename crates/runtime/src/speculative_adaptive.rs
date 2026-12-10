//! Adaptive draft depth for the step-wise (MTP) speculative loop.
//!
//! A fixed block is the measured optimum on prose (`docs/MTP.md`: block 2
//! pays 1.66x, block 8 pays 1.17x) and the wrong answer on content the head
//! predicts almost perfectly, where a deeper round commits more tokens per
//! verify. [`AdaptiveDepth`] moves the per-round block between a floor and a
//! cap from the acceptance it just saw.
//!
//! The shape is a hysteresis controller, after ggml-org/llama.cpp#27210
//! (`draft-mtp-adaptive`): a streak of fully accepted rounds climbs one step,
//! and accumulated miss pressure drops one step. The idea is theirs. The
//! code and the constants are not: that PR's floor of 3 and its 3->4 barrier
//! were tuned on another engine, where verify and rollback cost differently.
//!
//! **THE CONSTANTS BELOW ARE UNMEASURED HYPOTHESES ON THIS ENGINE.** The
//! floor is [`DEFAULT_SPECULATION_BLOCK`] because block 2 is the measured
//! optimum here, and the barrier sits one step above it for the same reason.
//! Nothing in this module is a performance claim until the paired gate in
//! `crates/bench` has been run; an adaptive run that does not beat fixed
//! block 2 on code, or that loses on prose, ships nothing.
//!
//! [`EstimatedDepth`] is the second controller, for a producer that prices
//! its rounds (`SpeculativeProducer::depth_costs`, qwen4_exp's MTP head
//! today): a running per-position acceptance estimate and the producer's
//! cost table pick the depth with the most committed tokens per unit cost,
//! and depth 0 (a plain decode round) is its floor. It exists because on
//! that family a drafting round is a fixed verify cost of about two plain
//! steps, so the right answer on chat-like text is not a shallower draft
//! but no draft (`docs/QWEN4_EXP.md`, "Adaptive draft depth").

use std::sync::OnceLock;

use crate::speculative::DEFAULT_SPECULATION_BLOCK;

/// The controller's tuning: how long a clean streak must be to climb from a
/// depth band, and how many missed proposals drop one step.
///
/// [`Default`] is the shipped tuning ([`AdaptiveDepth::climb_threshold`] and
/// [`AdaptiveDepth::drop_pressure`]). `TURBOSPARK_ADAPTIVE_DEPTH=LOW,MID,HIGH,DROP`
/// overrides it for a process, read once, so a paired A/B or an offline
/// replay (`tslab depth-replay`) can try other values without a rebuild.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdaptiveParams {
    /// Clean rounds needed to climb from depth 2 or 3.
    pub climb_low: usize,
    /// Clean rounds needed to climb from depth 4.
    pub climb_mid: usize,
    /// Clean rounds needed to climb from depth 5 and above.
    pub climb_high: usize,
    /// Accumulated missed proposals that drop one step.
    pub drop: usize,
}

impl Default for AdaptiveParams {
    fn default() -> Self {
        Self {
            climb_low: AdaptiveDepth::climb_threshold(2),
            climb_mid: AdaptiveDepth::climb_threshold(4),
            climb_high: AdaptiveDepth::climb_threshold(5),
            drop: AdaptiveDepth::drop_pressure(2),
        }
    }
}

impl AdaptiveParams {
    /// Clean rounds to climb one step from `depth`. Depth 0 or 1 keeps the
    /// shipped 2, since only a floor below 2 ever sits there.
    pub fn climb(&self, depth: usize) -> usize {
        match depth {
            0..=1 => AdaptiveDepth::climb_threshold(depth),
            2 | 3 => self.climb_low,
            4 => self.climb_mid,
            _ => self.climb_high,
        }
    }

    /// `LOW,MID,HIGH,DROP`, every field at least 1.
    pub fn parse(s: &str) -> Option<Self> {
        let v: Vec<usize> = s
            .split(',')
            .map(|x| x.trim().parse().ok().filter(|&n: &usize| n >= 1))
            .collect::<Option<_>>()?;
        match v.as_slice() {
            [low, mid, high, drop] => Some(Self {
                climb_low: *low,
                climb_mid: *mid,
                climb_high: *high,
                drop: *drop,
            }),
            _ => None,
        }
    }

    /// The process's tuning: `TURBOSPARK_ADAPTIVE_DEPTH` when it parses,
    /// else the default. Read once; an unparseable value says so once and
    /// falls back rather than silently running some other tuning.
    pub fn from_env() -> Self {
        static PARAMS: OnceLock<AdaptiveParams> = OnceLock::new();
        *PARAMS.get_or_init(|| match std::env::var("TURBOSPARK_ADAPTIVE_DEPTH") {
            Ok(v) => Self::parse(&v)
                .inspect(|_| foundation::engaged!("adaptive_depth_tuned"))
                .unwrap_or_else(|| {
                    eprintln!(
                        "TURBOSPARK_ADAPTIVE_DEPTH={v:?} is not LOW,MID,HIGH,DROP (each >= 1); \
                     using the default tuning"
                    );
                    Self::default()
                }),
            Err(_) => Self::default(),
        })
    }
}

/// Per-round draft depth controller. Pure state, no GPU, no I/O.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdaptiveDepth {
    floor: usize,
    cap: usize,
    cur: usize,
    /// Consecutive rounds that accepted every proposal.
    climb: usize,
    /// Sum of `offered - accepted` since the last full accept or depth change.
    pressure: usize,
    params: AdaptiveParams,
}

impl AdaptiveDepth {
    /// Starts at the floor. `cap` below `floor` collapses to a fixed depth at
    /// the cap, and both are clamped to at least 1 so a degenerate request can
    /// never ask for a round that proposes nothing.
    pub fn new(floor: usize, cap: usize) -> Self {
        Self::with_params(floor, cap, AdaptiveParams::from_env())
    }

    /// [`Self::new`] with explicit tuning instead of the process's.
    pub fn with_params(floor: usize, cap: usize, params: AdaptiveParams) -> Self {
        let cap = cap.max(1);
        let floor = floor.max(1).min(cap);
        Self {
            floor,
            cap,
            cur: floor,
            climb: 0,
            pressure: 0,
            params,
        }
    }

    /// The floor [`Self::new`] should get unless a caller measured otherwise.
    pub const DEFAULT_FLOOR: usize = DEFAULT_SPECULATION_BLOCK;

    /// `cap` held to the widest verify one pass of a row tile serves. A
    /// round at block B verifies B + 1 rows, so with a tile of `rows` rows
    /// the block past `rows - 1` pays a second tile pass for its last row.
    /// `None` (no tile in the verify path) leaves the cap alone.
    ///
    /// Under the INT4 MMA8 tile (8 rows) that second pass doubled the verify
    /// phase at block 8 while blocks 3 to 7 verified in about the same time,
    /// and the tuned controller at cap 7 decoded the same rounds a quarter
    /// faster than at cap 8 on a quote-back prompt, within noise on code
    /// (`docs/KAPITSA_KERNELS.md`, "Measured: the hybrid replay"). On prose
    /// the controller never nears the cap, so the clamp changes nothing
    /// there. A fixed block is the caller's choice and is not clamped.
    pub fn tile_cap(cap: usize, tile_rows: Option<usize>) -> usize {
        match tile_rows {
            Some(rows) => cap.min(rows.saturating_sub(1).max(1)),
            None => cap,
        }
    }

    /// The depth the next round should propose.
    pub fn depth(&self) -> usize {
        self.cur
    }

    /// Consecutive full-accept rounds needed to climb one step from `depth`.
    ///
    /// **Strict at every step, and that is the second iteration.** The first
    /// one climbed after 2 clean rounds from depth 5 up and measured 0.61x of
    /// fixed 2 on code, because it spent most rounds at depth 4 to 7 where
    /// per-position acceptance had decayed to 0.72-0.50 (`docs/MTP_SPECULATIVE.md`).
    /// The break-even arithmetic says why: a round at depth B pays for B draft
    /// steps and B+1 verify rows, so depth beyond 2 only wins while the whole
    /// accept chain stays near 1.0. A long clean streak is the evidence of
    /// that, and a short one is not.
    const fn climb_threshold(depth: usize) -> usize {
        match depth {
            0..=1 => 2,
            2 | 3 => 8,
            4 => 6,
            _ => 4,
        }
    }

    /// Accumulated `offered - accepted` that drops one step from `depth`.
    /// Two missed tokens, whatever the depth: a single total miss at any
    /// depth above the floor drops, and so do two separate one-token misses
    /// with no clean round between them. Falling back is cheap (the floor is
    /// the measured optimum) and staying deep on a decaying chain is not.
    const fn drop_pressure(_depth: usize) -> usize {
        2
    }

    /// Feeds one verified round. `offered` is how many proposals the round
    /// made and `accepted` how many the target kept.
    ///
    /// A round truncated by the generation budget or the context window is
    /// not an acceptance signal and the caller must not feed it: a short
    /// round that fully accepts would otherwise count toward a climb it did
    /// not earn. `offered == 0` is ignored here for the same reason.
    pub fn observe(&mut self, offered: usize, accepted: usize) {
        if offered == 0 {
            return;
        }
        let accepted = accepted.min(offered);
        if accepted == offered {
            self.pressure = 0;
            if self.cur < self.cap {
                self.climb += 1;
                if self.climb >= self.params.climb(self.cur) {
                    self.cur += 1;
                    self.climb = 0;
                }
            }
        } else {
            self.climb = 0;
            // At the floor there is nowhere to fall, so no pressure builds
            // and a later deep run is not charged for old misses.
            if self.cur > self.floor {
                self.pressure += offered - accepted;
                if self.pressure >= self.params.drop {
                    self.cur -= 1;
                    self.pressure = 0;
                }
            }
        }
    }
}

/// Where an adaptive run's per-round depth comes from. The speculative loop
/// asks [`Self::depth`] before every round, clamps it to the cap it was
/// given, and reports what the round did.
///
/// Depth 0 is a PLAIN round: the target decodes one token through
/// `SpeculativeProducer::plain_step` (its `produce`), nothing is proposed or
/// verified, and the drafter is kept level so a later round can draft. Only
/// a controller that prices its rounds ([`EstimatedDepth`]) or a test's
/// forced schedule returns 0; [`AdaptiveDepth`] never does.
pub trait DepthControl {
    /// The depth the next round should propose; 0 is a plain round.
    fn depth(&self) -> usize;
    /// A verified drafting round: `offered` proposals, the first `accepted`
    /// kept. Not called for a round the budget or window shortened, one a
    /// stop cut short, or a prompt-copy round (none is an acceptance signal).
    fn observe(&mut self, offered: usize, accepted: usize);
    /// A plain round ran.
    fn observe_plain(&mut self) {}
}

impl DepthControl for AdaptiveDepth {
    fn depth(&self) -> usize {
        AdaptiveDepth::depth(self)
    }

    fn observe(&mut self, offered: usize, accepted: usize) {
        AdaptiveDepth::observe(self, offered, accepted)
    }
}

/// What a round costs, in plain decode steps (one `produce`), for the
/// producer that offers it (`SpeculativeProducer::depth_costs`). The
/// producer knows its verify kind (exact or matrix-unit) and how it keeps
/// its drafter level through a plain round, so the table is its to give.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthCosts {
    /// A plain round, including the drafter's share of staying level.
    pub plain: f64,
    /// `round[d - 1]`: a drafting round at depth `d`: its draft steps, its
    /// verify of `d + 1` rows and its expected rollback. The table's length
    /// is the deepest round the producer prices, and caps the controller.
    pub round: Vec<f64>,
}

impl DepthCosts {
    /// `None` unless every cost is finite and positive and at least one
    /// drafting depth is priced.
    pub fn new(plain: f64, round: Vec<f64>) -> Option<Self> {
        let ok = |c: f64| c.is_finite() && c > 0.0;
        (ok(plain) && !round.is_empty() && round.iter().all(|&c| ok(c)))
            .then_some(Self { plain, round })
    }

    /// The deepest priced round.
    pub fn max_depth(&self) -> usize {
        self.round.len()
    }

    /// The cost of a round at `depth` (0 is plain). Past the table: the
    /// deepest priced round's cost, which [`EstimatedDepth`] never asks for
    /// because its cap is clamped to the table.
    pub fn round_cost(&self, depth: usize) -> f64 {
        match depth {
            0 => self.plain,
            d => self.round[(d - 1).min(self.round.len() - 1)],
        }
    }
}

/// [`EstimatedDepth`]'s tuning.
///
/// **UNMEASURED HYPOTHESES**, like [`AdaptiveParams`]: picked so a chat-like
/// stream (per-position acceptance about 0.6, `docs/QWEN4_EXP.md`) leaves
/// drafting within a handful of rounds and a code-like one (about 0.9) does
/// not, and so the probes cost a few percent on the former. No paired gate
/// has tuned them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EstimateParams {
    /// Every per-position estimate starts here, so a fresh run drafts and
    /// learns rather than sitting at depth 0 with nothing to learn from.
    pub prior: f64,
    /// EWMA weight of one observation (1/8: about eight rounds of memory).
    pub alpha: f64,
    /// Plain rounds before the first probe of a depth-0 stretch.
    pub probe_min: usize,
    /// The probe interval doubles after each probe that leaves the estimate
    /// at depth 0, up to this.
    pub probe_max: usize,
}

impl Default for EstimateParams {
    fn default() -> Self {
        Self {
            prior: 0.8,
            alpha: 0.125,
            probe_min: 4,
            probe_max: 32,
        }
    }
}

/// A per-round depth from a running acceptance estimate and a cost table,
/// with depth 0 (a plain round) as its floor.
///
/// Per draft position `i` it keeps an EWMA of the conditional acceptance
/// `p_i` (the chance the target keeps proposal `i` given it kept the ones
/// before; a position past a round's first miss is not observed). A round at
/// depth `d` then commits `E(d) = 1 + p_0 + p_0 p_1 + ...` tokens in
/// expectation, and the next round takes the `d` in `0..=cap` with the most
/// tokens per unit cost, `E(d) / DepthCosts::round_cost(d)`, the shallower
/// on a tie. That is the break-even the sweep measured, in the controller:
/// on this family an exact depth-2 round costs about 2.3 plain steps, so it
/// pays from about 2.3 committed tokens a round.
///
/// A plain round observes nothing, so a depth-0 stretch would freeze the
/// estimate. After `probe_min` plain rounds the controller runs one round at
/// the best drafting depth (a probe); a probe that leaves the estimate at 0
/// doubles the interval (to `probe_max`), one that does not, or that
/// accepted everything, resets it.
#[derive(Debug, Clone, PartialEq)]
pub struct EstimatedDepth {
    cap: usize,
    costs: DepthCosts,
    accept: Vec<f64>,
    plain_streak: usize,
    probe_every: usize,
    params: EstimateParams,
}

impl EstimatedDepth {
    /// `cap` is clamped to `1..=costs.max_depth()`: a round deeper than the
    /// table has no price, and a cap of 0 would be plain decode with a
    /// drafter open for nothing.
    pub fn new(cap: usize, costs: DepthCosts) -> Self {
        Self::with_params(cap, costs, EstimateParams::default())
    }

    /// [`Self::new`] with explicit tuning.
    pub fn with_params(cap: usize, costs: DepthCosts, params: EstimateParams) -> Self {
        let cap = cap.clamp(1, costs.max_depth());
        Self {
            cap,
            accept: vec![params.prior; cap],
            costs,
            plain_streak: 0,
            probe_every: params.probe_min.max(1),
            params,
        }
    }

    /// The clamped cap.
    pub fn cap(&self) -> usize {
        self.cap
    }

    /// The per-position acceptance estimates.
    pub fn estimates(&self) -> &[f64] {
        &self.accept
    }

    /// Expected committed tokens of a round at `depth`.
    fn expected(&self, depth: usize) -> f64 {
        let (mut total, mut reach) = (1.0, 1.0);
        for p in &self.accept[..depth] {
            reach *= p;
            total += reach;
        }
        total
    }

    /// The best depth in `from..=cap` by expected tokens per unit cost.
    fn best(&self, from: usize) -> usize {
        let mut best = (from, f64::NEG_INFINITY);
        for d in from..=self.cap {
            let rate = self.expected(d) / self.costs.round_cost(d);
            if rate > best.1 {
                best = (d, rate);
            }
        }
        best.0
    }
}

impl DepthControl for EstimatedDepth {
    fn depth(&self) -> usize {
        match self.best(0) {
            0 if self.plain_streak >= self.probe_every => self.best(1),
            d => d,
        }
    }

    fn observe(&mut self, offered: usize, accepted: usize) {
        if offered == 0 {
            return;
        }
        let probe = self.best(0) == 0;
        let alpha = self.params.alpha;
        for (i, p) in self.accept.iter_mut().take(offered).enumerate() {
            let hit = i < accepted;
            *p += alpha * (f64::from(u8::from(hit)) - *p);
            if !hit {
                break;
            }
        }
        self.plain_streak = 0;
        if probe {
            self.probe_every = if self.best(0) > 0 || accepted >= offered {
                self.params.probe_min.max(1)
            } else {
                (self.probe_every * 2).min(self.params.probe_max.max(1))
            };
        }
    }

    fn observe_plain(&mut self) {
        self.plain_streak += 1;
    }
}

#[cfg(test)]
#[path = "speculative_adaptive_tests.rs"]
mod tests;
