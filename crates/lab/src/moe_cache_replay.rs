//! `tslab moe-cache-replay`: offline replay of MoE expert-cache policies,
//! optimistic GPU-routing hit rates, and multi-token verify-block expert
//! sharing.
//!
//! Compares TurboSpark's existing per-layer policies (LRU, cumulative LFU,
//! LFU with 32-plan decay) against Inferrax-style global cross-layer pools
//! (global LRU, 75/25 global SLRU, and scan-resistant global SLRU with
//! prefill `promote_hot`) on equal total expert capacity.
//!
//! The simulation core is pure and portable so its tests run on any host.
//! It does NOT model macOS memory-compressor pressure, wired-memory cliffs,
//! SSD bandwidth, or command-buffer overhead; those require real-install
//! `tslab ab`, `~ballast`, the memory oracle, and KL/digest gates.

use std::collections::{BTreeMap, HashMap};

use serde::Serialize;
use serde_json::{json, Value};

/// Execution phase of a captured or synthetic router pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Prefill,
    Decode,
}

/// One layer pass: `tokens[t]` holds the distinct top-k expert IDs for token `t`.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayPass {
    pub phase: Phase,
    pub layer: usize,
    pub tokens: Vec<Vec<usize>>,
}

/// A sequence of MoE routing passes across one or more layers.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayTrace {
    pub num_layers: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub expert_bytes: Option<u64>,
    pub source: String,
    pub passes: Vec<ReplayPass>,
}

impl ReplayTrace {
    /// Active MoE layer indices appearing in `passes`, sorted ascending.
    pub fn active_layers(&self) -> Vec<usize> {
        let mut layers: Vec<usize> = self.passes.iter().map(|p| p.layer).collect();
        layers.sort_unstable();
        layers.dedup();
        layers
    }
}

/// Cache eviction policy evaluated by [`replay_policy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CachePolicy {
    PerLayerLru,
    PerLayerLfu,
    PerLayerLfuDecay32,
    GlobalLru,
    GlobalSlru,
    GlobalSlruScan,
}

impl CachePolicy {
    pub const ALL: [Self; 6] = [
        Self::PerLayerLru,
        Self::PerLayerLfu,
        Self::PerLayerLfuDecay32,
        Self::GlobalLru,
        Self::GlobalSlru,
        Self::GlobalSlruScan,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PerLayerLru => "per_layer_lru",
            Self::PerLayerLfu => "per_layer_lfu",
            Self::PerLayerLfuDecay32 => "per_layer_lfu_decay32",
            Self::GlobalLru => "global_lru",
            Self::GlobalSlru => "global_slru",
            Self::GlobalSlruScan => "global_slru_scan",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim() {
            "per_layer_lru" => Ok(Self::PerLayerLru),
            "per_layer_lfu" => Ok(Self::PerLayerLfu),
            "per_layer_lfu_decay32" => Ok(Self::PerLayerLfuDecay32),
            "global_lru" => Ok(Self::GlobalLru),
            "global_slru" => Ok(Self::GlobalSlru),
            "global_slru_scan" => Ok(Self::GlobalSlruScan),
            other => {
                let valid: Vec<&str> = Self::ALL.iter().map(|p| p.as_str()).collect();
                Err(format!(
                    "unknown cache policy {other:?}: expected one of {}",
                    valid.join(", ")
                ))
            }
        }
    }
}

/// Request-level hit/miss summary for one phase.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct PhaseCounters {
    pub requests: u64,
    pub hits: u64,
    pub misses: u64,
    pub hit_rate: f64,
}

impl PhaseCounters {
    fn record(&mut self, hit: bool) {
        self.requests += 1;
        if hit {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
    }

    fn finish(&mut self) {
        self.hit_rate = if self.requests == 0 {
            0.0
        } else {
            self.hits as f64 / self.requests as f64
        };
    }
}

/// Per-layer residency spread across active MoE layers at the end of replay.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LayerResidency {
    pub min: usize,
    pub max: usize,
    pub mean: f64,
}

/// Outcome of replaying one policy at one total entry budget.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ReplayResult {
    pub policy: String,
    pub budget_entries: usize,
    pub slots_per_layer_equiv: f64,
    pub budget_bytes: Option<u64>,
    pub prefill: PhaseCounters,
    pub decode: PhaseCounters,
    pub total: PhaseCounters,
    /// Fraction of decode (token, layer) calls where all top-k experts were
    /// already resident before admitting any misses.
    pub optimistic_layer_hit_rate: f64,
    pub decode_layer_calls: u64,
    pub decode_layer_all_hits: u64,
    /// Fraction of decode tokens where every active layer hit with zero host
    /// fallback.
    pub optimistic_token_hit_rate: f64,
    pub decode_tokens: u64,
    pub decode_tokens_all_hits: u64,
    pub evictions: u64,
    pub layer_residency: LayerResidency,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skipped: Option<String>,
}

/// Multi-token verify-block expert sharing stats at one window width.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct VerifySharingRow {
    pub width: usize,
    pub slots_per_window: usize,
    pub windows: usize,
    pub source_phase: String,
    pub unique_experts_mean: f64,
    pub unique_experts_p90: f64,
    pub unique_experts_max: usize,
    pub unique_weight_ratio: f64,
    /// Mean sum over unique experts of `ceil(count(e) / 4.0)`: the number of
    /// weight-read groups under Inferrax's 4-token-per-expert verify pairing.
    pub coalesced_4way_groups_mean: f64,
    pub coalesced_4way_ratio: f64,
}

fn usize_of(v: &Value, what: &str) -> Result<usize, String> {
    v.as_u64()
        .map(|n| n as usize)
        .ok_or_else(|| format!("{what}: expected a non-negative integer, got {v}"))
}

fn validate_route(
    route: &[usize],
    num_experts: usize,
    top_k: usize,
    ctx: &str,
) -> Result<(), String> {
    if route.len() != top_k {
        return Err(format!(
            "{ctx}: expected {top_k} experts, got {}",
            route.len()
        ));
    }
    let mut seen = route.to_vec();
    seen.sort_unstable();
    seen.dedup();
    if seen.len() != top_k || seen.iter().any(|&e| e >= num_experts) {
        return Err(format!(
            "{ctx}: route must hold {top_k} distinct experts below {num_experts}"
        ));
    }
    Ok(())
}

/// Parse either a version-1 `batches` capture (`TURBOSPARK_ROUTER_BATCHES=1`)
/// or a flat `trace` capture (`TURBOSPARK_ROUTER_TRACE=1`).
pub fn parse_capture_json(v: &Value) -> Result<ReplayTrace, String> {
    let num_experts = usize_of(&v["num_experts"], "num_experts")?;
    let top_k = usize_of(&v["top_k"], "top_k")?;
    if num_experts == 0 || top_k == 0 || top_k > num_experts {
        return Err(format!(
            "capture has {num_experts} experts and top-k {top_k}"
        ));
    }
    let num_layers = v["num_layers"]
        .as_u64()
        .map(|n| n as usize)
        .or_else(|| v["trace"].as_array().map(Vec::len))
        .ok_or("capture has no num_layers or trace array")?;

    if v["batches"]["version"].as_u64() == Some(1) {
        let rows = v["batches"]["rows"]
            .as_array()
            .ok_or("batches.rows must be an array")?;
        let mut passes = Vec::new();
        for (i, row) in rows.iter().enumerate() {
            let layer = usize_of(&row["layer"], &format!("row {i} layer"))?;
            if layer >= num_layers {
                return Err(format!(
                    "row {i}: layer {layer} outside {num_layers} layers"
                ));
            }
            let token_count = usize_of(&row["token_count"], &format!("row {i} token_count"))?;
            let completed = row["completed"]
                .as_bool()
                .ok_or_else(|| format!("row {i}: completed must be a boolean"))?;
            let routes_val = row["routes"]
                .as_array()
                .ok_or_else(|| format!("row {i}: routes must be an array"))?;
            let mut tokens = Vec::with_capacity(routes_val.len());
            for (t, r) in routes_val.iter().enumerate() {
                let ids: Vec<usize> = r
                    .as_array()
                    .ok_or_else(|| format!("row {i} token {t}: route must be an array"))?
                    .iter()
                    .map(|e| usize_of(e, &format!("row {i} token {t} expert")))
                    .collect::<Result<_, _>>()?;
                validate_route(&ids, num_experts, top_k, &format!("row {i} token {t}"))?;
                tokens.push(ids);
            }
            if !completed || tokens.len() != token_count {
                continue;
            }
            let phase = match row["phase"].as_str() {
                Some("prefill") => Phase::Prefill,
                _ => Phase::Decode,
            };
            passes.push(ReplayPass {
                phase,
                layer,
                tokens,
            });
        }
        return Ok(ReplayTrace {
            num_layers,
            num_experts,
            top_k,
            expert_bytes: None,
            source: "capture:batches_v1".into(),
            passes,
        });
    }

    let rows = v["trace"]
        .as_array()
        .ok_or("capture has neither version-1 batches nor trace array")?;
    let mut active: Vec<(usize, Vec<Vec<usize>>)> = Vec::new();
    let mut max_passes = 0usize;
    for (layer, row) in rows.iter().enumerate() {
        let ids = row
            .as_array()
            .ok_or_else(|| format!("trace[{layer}] is not an array"))?;
        if ids.is_empty() {
            continue;
        }
        if ids.len() % top_k != 0 {
            return Err(format!(
                "trace[{layer}] holds {} ids, not a multiple of top-{top_k}",
                ids.len()
            ));
        }
        let mut layer_tokens = Vec::with_capacity(ids.len() / top_k);
        for (t, group) in ids.chunks_exact(top_k).enumerate() {
            let route: Vec<usize> = group
                .iter()
                .map(|e| usize_of(e, &format!("trace[{layer}] pass {t}")))
                .collect::<Result<_, _>>()?;
            validate_route(
                &route,
                num_experts,
                top_k,
                &format!("trace[{layer}] pass {t}"),
            )?;
            layer_tokens.push(route);
        }
        max_passes = max_passes.max(layer_tokens.len());
        active.push((layer, layer_tokens));
    }
    if active.is_empty() {
        return Err("capture has an empty trace".into());
    }
    // Interleave by token step across active layers to match real decode order.
    let mut passes = Vec::with_capacity(max_passes * active.len());
    for t in 0..max_passes {
        for (layer, layer_tokens) in &active {
            if let Some(tok) = layer_tokens.get(t) {
                passes.push(ReplayPass {
                    phase: Phase::Decode,
                    layer: *layer,
                    tokens: vec![tok.clone()],
                });
            }
        }
    }
    Ok(ReplayTrace {
        num_layers,
        num_experts,
        top_k,
        expert_bytes: None,
        source: "capture:trace".into(),
        passes,
    })
}

fn draw_zipf_token(weights: &[f64], top_k: usize, rng: &mut u64) -> Vec<usize> {
    let mut uniform = || {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        ((*rng >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut keys: Vec<(f64, usize)> = weights
        .iter()
        .enumerate()
        .map(|(i, w)| (-uniform().ln() / w, i))
        .collect();
    keys.sort_by(|a, b| a.0.total_cmp(&b.0));
    keys.truncate(top_k);
    keys.into_iter().map(|(_, i)| i).collect()
}

/// Deterministic synthetic trace with prefill passes (layer-major, chunks of
/// up to 64 tokens) followed by decode passes (token-major across all layers).
/// `layer_skew` linearly offsets each layer's Zipf exponent across
/// `[-layer_skew, +layer_skew]` to test cross-layer pool redistribution.
#[allow(clippy::too_many_arguments)]
pub fn synthetic_trace(
    num_layers: usize,
    num_experts: usize,
    top_k: usize,
    prefill_tokens: usize,
    decode_tokens: usize,
    zipf_s: f64,
    layer_skew: f64,
    expert_bytes: Option<u64>,
    seed: u64,
) -> ReplayTrace {
    let mut layer_weights: Vec<Vec<f64>> = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let offset = if num_layers <= 1 || layer_skew == 0.0 {
            0.0
        } else {
            let frac = l as f64 / (num_layers - 1) as f64;
            -layer_skew + 2.0 * layer_skew * frac
        };
        let eff_s = (zipf_s + offset).max(0.0);
        let weights: Vec<f64> = (0..num_experts)
            .map(|i| ((i + 1) as f64).powf(-eff_s))
            .collect();
        layer_weights.push(weights);
    }

    let mut passes = Vec::new();
    let mut rngs: Vec<u64> = (0..num_layers)
        .map(|l| (seed ^ (l as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) | 1)
        .collect();

    // Prefill: layer-major chunks of up to 64 tokens.
    let chunk = 64usize;
    for l in 0..num_layers {
        let mut remaining = prefill_tokens;
        while remaining > 0 {
            let n = remaining.min(chunk);
            let mut tokens = Vec::with_capacity(n);
            for _ in 0..n {
                tokens.push(draw_zipf_token(&layer_weights[l], top_k, &mut rngs[l]));
            }
            passes.push(ReplayPass {
                phase: Phase::Prefill,
                layer: l,
                tokens,
            });
            remaining -= n;
        }
    }

    // Decode: token-major across all layers.
    for _ in 0..decode_tokens {
        for l in 0..num_layers {
            let tok = draw_zipf_token(&layer_weights[l], top_k, &mut rngs[l]);
            passes.push(ReplayPass {
                phase: Phase::Decode,
                layer: l,
                tokens: vec![tok],
            });
        }
    }

    let source = if zipf_s == 0.0 && layer_skew == 0.0 {
        "synthetic:uniform".into()
    } else if layer_skew > 0.0 {
        format!("synthetic:zipf({zipf_s},skew={layer_skew})")
    } else {
        format!("synthetic:zipf({zipf_s})")
    };
    ReplayTrace {
        num_layers,
        num_experts,
        top_k,
        expert_bytes,
        source,
        passes,
    }
}

const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct ListNode {
    layer: usize,
    expert: usize,
    prev: u32,
    next: u32,
    segment: u8,
    delivered: bool,
}

#[derive(Clone, Copy, Default)]
struct Queue {
    head: u32,
    tail: u32,
    len: usize,
}

/// O(1) intrusive 2-segment cache supporting global LRU, global SLRU (75/25),
/// and scan-resistant global SLRU with `promote_hot`.
struct GlobalCache {
    budget: usize,
    protected_cap: usize,
    slru: bool,
    index: HashMap<(usize, usize), u32>,
    nodes: Vec<Option<ListNode>>,
    free: Vec<u32>,
    queues: [Queue; 2],
    per_layer_count: Vec<usize>,
    evictions: u64,
}

impl GlobalCache {
    fn new(num_layers: usize, budget: usize, slru: bool) -> Self {
        let protected_cap = budget.saturating_sub(budget / 4);
        Self {
            budget,
            protected_cap,
            slru,
            index: HashMap::with_capacity(budget.min(65536)),
            nodes: Vec::new(),
            free: Vec::new(),
            queues: [Queue {
                head: NONE,
                tail: NONE,
                len: 0,
            }; 2],
            per_layer_count: vec![0; num_layers],
            evictions: 0,
        }
    }

    fn resident_count(&self) -> usize {
        self.queues[0].len + self.queues[1].len
    }

    fn contains(&self, layer: usize, expert: usize) -> bool {
        self.index.contains_key(&(layer, expert))
    }

    fn unlink(&mut self, slot: u32) {
        let node = self.nodes[slot as usize].unwrap();
        let q = &mut self.queues[node.segment as usize];
        if node.prev != NONE {
            self.nodes[node.prev as usize].as_mut().unwrap().next = node.next;
        } else {
            q.head = node.next;
        }
        if node.next != NONE {
            self.nodes[node.next as usize].as_mut().unwrap().prev = node.prev;
        } else {
            q.tail = node.prev;
        }
        q.len -= 1;
    }

    fn append(&mut self, slot: u32, segment: u8) {
        let q = &mut self.queues[segment as usize];
        let tail = q.tail;
        let node = self.nodes[slot as usize].as_mut().unwrap();
        node.prev = tail;
        node.next = NONE;
        node.segment = segment;
        q.len += 1;
        if tail != NONE {
            self.nodes[tail as usize].as_mut().unwrap().next = slot;
        } else {
            q.head = slot;
        }
        q.tail = slot;
    }

    fn find_victim(&self, layer: usize, pinned: &[usize]) -> Option<u32> {
        let segments: &[usize] = if self.slru { &[0, 1] } else { &[0] };
        for &seg in segments {
            let mut cur = self.queues[seg].head;
            while cur != NONE {
                let n = self.nodes[cur as usize].unwrap();
                if n.layer != layer || !pinned.contains(&n.expert) {
                    return Some(cur);
                }
                cur = n.next;
            }
        }
        None
    }

    fn evict_one(&mut self, layer: usize, pinned: &[usize]) {
        if let Some(victim) = self.find_victim(layer, pinned) {
            self.unlink(victim);
            let node = self.nodes[victim as usize].take().unwrap();
            self.index.remove(&(node.layer, node.expert));
            self.per_layer_count[node.layer] -= 1;
            self.free.push(victim);
            self.evictions += 1;
        }
    }

    fn demote_if_over(&mut self) {
        while self.queues[1].len > self.protected_cap && self.queues[1].head != self.queues[1].tail
        {
            let demoted = self.queues[1].head;
            self.unlink(demoted);
            self.append(demoted, 0);
        }
    }

    fn access(&mut self, layer: usize, expert: usize, scan: bool, pinned: &[usize]) -> bool {
        if let Some(&slot) = self.index.get(&(layer, expert)) {
            if !self.slru {
                self.unlink(slot);
                self.append(slot, 0);
                return true;
            }
            let node = self.nodes[slot as usize].unwrap();
            if scan {
                self.unlink(slot);
                let n = self.nodes[slot as usize].as_mut().unwrap();
                n.delivered = true;
                let target_seg = if node.segment == 1 || self.queues[1].len < self.protected_cap {
                    1
                } else {
                    0
                };
                self.append(slot, target_seg);
                return true;
            }
            if node.delivered && node.segment == 1 {
                if self.queues[1].tail != slot {
                    self.unlink(slot);
                    self.append(slot, 1);
                }
                return true;
            }
            self.unlink(slot);
            let n = self.nodes[slot as usize].as_mut().unwrap();
            let target_seg = if n.delivered { 1 } else { 0 };
            n.delivered = true;
            self.append(slot, target_seg);
            if target_seg == 1 {
                self.demote_if_over();
            }
            return true;
        }

        if self.budget == 0 {
            return false;
        }
        while self.resident_count() >= self.budget {
            self.evict_one(layer, pinned);
        }
        let slot = if let Some(s) = self.free.pop() {
            s
        } else {
            let s = self.nodes.len() as u32;
            self.nodes.push(None);
            s
        };
        let initial_seg = if self.slru && scan && self.queues[1].len < self.protected_cap {
            1
        } else {
            0
        };
        self.nodes[slot as usize] = Some(ListNode {
            layer,
            expert,
            prev: NONE,
            next: NONE,
            segment: initial_seg,
            delivered: true,
        });
        self.index.insert((layer, expert), slot);
        self.per_layer_count[layer] += 1;
        self.append(slot, initial_seg);
        false
    }

    fn promote_hot(&mut self, layer: usize, expert: usize) {
        let Some(&slot) = self.index.get(&(layer, expert)) else {
            return;
        };
        let node = self.nodes[slot as usize].unwrap();
        if node.segment == 1 {
            return;
        }
        self.unlink(slot);
        self.nodes[slot as usize].as_mut().unwrap().delivered = true;
        self.append(slot, 1);
        self.demote_if_over();
    }
}

struct PerLayerCache {
    slots: usize,
    use_lfu: bool,
    decay_interval: Option<u32>,
    slot_expert: Vec<Option<usize>>,
    slot_last_use: Vec<u64>,
    expert_use_count: Vec<u64>,
    use_clock: u64,
    plans_since_decay: u32,
    evictions: u64,
}

impl PerLayerCache {
    fn new(slots: usize, num_experts: usize, use_lfu: bool, decay_interval: Option<u32>) -> Self {
        Self {
            slots,
            use_lfu,
            decay_interval,
            slot_expert: vec![None; slots],
            slot_last_use: vec![0; slots],
            expert_use_count: vec![0; num_experts.max(1)],
            use_clock: 0,
            plans_since_decay: 0,
            evictions: 0,
        }
    }

    fn resident_count(&self) -> usize {
        self.slot_expert.iter().filter(|e| e.is_some()).count()
    }

    fn contains(&self, expert: usize) -> bool {
        self.slot_expert.contains(&Some(expert))
    }

    fn access_token(&mut self, experts: &[usize]) -> usize {
        let clock = self.use_clock + 1;
        let mut reserved = vec![false; self.slots];
        let mut hits = 0usize;
        let mut misses = Vec::new();
        for &e in experts {
            if let Some(s) =
                (0..self.slots).find(|&s| !reserved[s] && self.slot_expert[s] == Some(e))
            {
                reserved[s] = true;
                hits += 1;
                self.slot_last_use[s] = clock;
            } else {
                misses.push(e);
            }
        }
        if !misses.is_empty() {
            let mut evictable: Vec<usize> = (0..self.slots).filter(|&s| !reserved[s]).collect();
            evictable.sort_by(|&a, &b| self.eviction_order(a, b));
            for (i, &e) in misses.iter().enumerate() {
                let s = evictable[i];
                if self.slot_expert[s].is_some() {
                    self.evictions += 1;
                }
                self.slot_expert[s] = Some(e);
                self.slot_last_use[s] = clock;
            }
        }
        self.use_clock = clock;
        if self.use_lfu {
            for &e in experts {
                if e < self.expert_use_count.len() {
                    self.expert_use_count[e] = self.expert_use_count[e].saturating_add(1);
                }
            }
            if let Some(interval) = self.decay_interval {
                self.plans_since_decay += 1;
                if self.plans_since_decay >= interval {
                    for c in &mut self.expert_use_count {
                        *c >>= 1;
                    }
                    self.plans_since_decay = 0;
                }
            }
        }
        hits
    }

    fn eviction_order(&self, a: usize, b: usize) -> std::cmp::Ordering {
        let empty_a = self.slot_expert[a].is_none();
        let empty_b = self.slot_expert[b].is_none();
        match (empty_a, empty_b) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            (true, true) => a.cmp(&b),
            (false, false) => {
                if self.use_lfu {
                    let ca = self.expert_use_count[self.slot_expert[a].unwrap()];
                    let cb = self.expert_use_count[self.slot_expert[b].unwrap()];
                    ca.cmp(&cb)
                        .then_with(|| self.slot_last_use[a].cmp(&self.slot_last_use[b]))
                        .then_with(|| a.cmp(&b))
                } else {
                    self.slot_last_use[a]
                        .cmp(&self.slot_last_use[b])
                        .then_with(|| a.cmp(&b))
                }
            }
        }
    }
}

/// Replay a single cache policy at `budget_entries` total capacity across all
/// active layers in `trace`.
pub fn replay_policy(
    trace: &ReplayTrace,
    policy: CachePolicy,
    budget_entries: usize,
) -> ReplayResult {
    let active = trace.active_layers();
    let active_count = active.len().max(1);
    let slots_per_layer_equiv = budget_entries as f64 / active_count as f64;
    let budget_bytes = trace
        .expert_bytes
        .map(|b| b.saturating_mul(budget_entries as u64));

    let make_skipped = |why: String| ReplayResult {
        policy: policy.as_str().into(),
        budget_entries,
        slots_per_layer_equiv,
        budget_bytes,
        prefill: PhaseCounters::default(),
        decode: PhaseCounters::default(),
        total: PhaseCounters::default(),
        optimistic_layer_hit_rate: 0.0,
        decode_layer_calls: 0,
        decode_layer_all_hits: 0,
        optimistic_token_hit_rate: 0.0,
        decode_tokens: 0,
        decode_tokens_all_hits: 0,
        evictions: 0,
        layer_residency: LayerResidency {
            min: 0,
            max: 0,
            mean: 0.0,
        },
        skipped: Some(why),
    };

    if active.is_empty() {
        return make_skipped("trace has no active MoE passes".into());
    }
    if budget_entries < trace.top_k {
        return make_skipped(format!(
            "budget {budget_entries} entries < top_k {}",
            trace.top_k
        ));
    }

    let mut prefill = PhaseCounters::default();
    let mut decode = PhaseCounters::default();
    let mut decode_layer_calls = 0u64;
    let mut decode_layer_all_hits = 0u64;

    // Track per-layer decode token index so optimistic_token_hit_rate works on
    // both interleaved token-major traces and grouped layer-major captures.
    let mut layer_decode_idx: Vec<usize> = vec![0; trace.num_layers];
    let mut decode_tok_seen: Vec<usize> = Vec::new();
    let mut decode_tok_all_hit: Vec<bool> = Vec::new();

    let mut record_decode_layer = |layer: usize, all_hit: bool| {
        decode_layer_calls += 1;
        if all_hit {
            decode_layer_all_hits += 1;
        }
        let idx = layer_decode_idx[layer];
        layer_decode_idx[layer] += 1;
        if idx >= decode_tok_seen.len() {
            decode_tok_seen.resize(idx + 1, 0);
            decode_tok_all_hit.resize(idx + 1, true);
        }
        decode_tok_seen[idx] += 1;
        decode_tok_all_hit[idx] &= all_hit;
    };

    let (evictions, counts): (u64, Vec<usize>) = match policy {
        CachePolicy::PerLayerLru | CachePolicy::PerLayerLfu | CachePolicy::PerLayerLfuDecay32 => {
            let per_layer_slots = budget_entries / active_count;
            if per_layer_slots < trace.top_k {
                return make_skipped(format!(
                    "per-layer slots {per_layer_slots} ({budget_entries} / {active_count} layers) < top_k {}",
                    trace.top_k
                ));
            }
            let (use_lfu, decay) = match policy {
                CachePolicy::PerLayerLru => (false, None),
                CachePolicy::PerLayerLfu => (true, None),
                CachePolicy::PerLayerLfuDecay32 => (true, Some(32)),
                _ => unreachable!(),
            };
            let mut caches: Vec<PerLayerCache> = (0..trace.num_layers)
                .map(|_| PerLayerCache::new(per_layer_slots, trace.num_experts, use_lfu, decay))
                .collect();
            for pass in &trace.passes {
                let cache = &mut caches[pass.layer];
                for tok in &pass.tokens {
                    let all_hit = tok.iter().all(|&e| cache.contains(e));
                    let hits = cache.access_token(tok);
                    let target = match pass.phase {
                        Phase::Prefill => &mut prefill,
                        Phase::Decode => &mut decode,
                    };
                    target.requests += tok.len() as u64;
                    target.hits += hits as u64;
                    target.misses += (tok.len() - hits) as u64;
                    if pass.phase == Phase::Decode {
                        record_decode_layer(pass.layer, all_hit);
                    }
                }
            }
            let ev: u64 = active.iter().map(|&l| caches[l].evictions).sum();
            let cts: Vec<usize> = active.iter().map(|&l| caches[l].resident_count()).collect();
            (ev, cts)
        }
        CachePolicy::GlobalLru | CachePolicy::GlobalSlru | CachePolicy::GlobalSlruScan => {
            let slru = !matches!(policy, CachePolicy::GlobalLru);
            let scan_mode = matches!(policy, CachePolicy::GlobalSlruScan);
            let mut cache = GlobalCache::new(trace.num_layers, budget_entries, slru);
            for pass in &trace.passes {
                let is_prefill = pass.phase == Phase::Prefill;
                let scan = scan_mode && is_prefill;
                let mut counts_in_pass: HashMap<usize, usize> = HashMap::new();
                for tok in &pass.tokens {
                    let all_hit = tok.iter().all(|&e| cache.contains(pass.layer, e));
                    for &e in tok {
                        let hit = cache.access(pass.layer, e, scan, tok);
                        let target = if is_prefill {
                            &mut prefill
                        } else {
                            &mut decode
                        };
                        target.record(hit);
                        if scan && pass.tokens.len() >= 16 {
                            *counts_in_pass.entry(e).or_default() += 1;
                        }
                    }
                    if !is_prefill {
                        record_decode_layer(pass.layer, all_hit);
                    }
                }
                if scan && pass.tokens.len() >= 16 && counts_in_pass.len() > 16 {
                    let mut freqs: Vec<usize> = counts_in_pass.values().copied().collect();
                    freqs.sort_unstable();
                    let hot_threshold = freqs[freqs.len() / 2].max(2);
                    for (e, c) in counts_in_pass {
                        if c >= hot_threshold {
                            cache.promote_hot(pass.layer, e);
                        }
                    }
                }
            }
            let cts: Vec<usize> = active.iter().map(|&l| cache.per_layer_count[l]).collect();
            (cache.evictions, cts)
        }
    };

    prefill.finish();
    decode.finish();
    let mut total = PhaseCounters {
        requests: prefill.requests + decode.requests,
        hits: prefill.hits + decode.hits,
        misses: prefill.misses + decode.misses,
        hit_rate: 0.0,
    };
    total.finish();

    let optimistic_layer_hit_rate = if decode_layer_calls == 0 {
        0.0
    } else {
        decode_layer_all_hits as f64 / decode_layer_calls as f64
    };
    let mut decode_tokens = 0u64;
    let mut decode_tokens_all_hits = 0u64;
    for (seen, all_hit) in decode_tok_seen.into_iter().zip(decode_tok_all_hit) {
        if seen == active_count {
            decode_tokens += 1;
            if all_hit {
                decode_tokens_all_hits += 1;
            }
        }
    }
    let optimistic_token_hit_rate = if decode_tokens == 0 {
        0.0
    } else {
        decode_tokens_all_hits as f64 / decode_tokens as f64
    };
    let min = counts.iter().copied().min().unwrap_or(0);
    let max = counts.iter().copied().max().unwrap_or(0);
    let mean = counts.iter().sum::<usize>() as f64 / counts.len().max(1) as f64;

    ReplayResult {
        policy: policy.as_str().into(),
        budget_entries,
        slots_per_layer_equiv,
        budget_bytes,
        prefill,
        decode,
        total,
        optimistic_layer_hit_rate,
        decode_layer_calls,
        decode_layer_all_hits,
        optimistic_token_hit_rate,
        decode_tokens,
        decode_tokens_all_hits,
        evictions,
        layer_residency: LayerResidency { min, max, mean },
        skipped: None,
    }
}

/// Analyze multi-token verify-block expert sharing across non-overlapping
/// windows of each width in `widths`.
pub fn verify_sharing(trace: &ReplayTrace, widths: &[usize]) -> Vec<VerifySharingRow> {
    let mut per_layer_decode: BTreeMap<usize, Vec<&[usize]>> = BTreeMap::new();
    let mut per_layer_all: BTreeMap<usize, Vec<&[usize]>> = BTreeMap::new();
    for pass in &trace.passes {
        for tok in &pass.tokens {
            per_layer_all
                .entry(pass.layer)
                .or_default()
                .push(tok.as_slice());
            if pass.phase == Phase::Decode {
                per_layer_decode
                    .entry(pass.layer)
                    .or_default()
                    .push(tok.as_slice());
            }
        }
    }

    let mut rows = Vec::new();
    for &width in widths {
        if width == 0 {
            continue;
        }
        let has_decode_window = per_layer_decode.values().any(|v| v.len() >= width);
        let (source_phase, map) = if has_decode_window {
            ("decode", &per_layer_decode)
        } else {
            ("all", &per_layer_all)
        };
        let mut uniques: Vec<usize> = Vec::new();
        let mut groups_4way: Vec<usize> = Vec::new();
        for toks in map.values() {
            for win in toks.chunks_exact(width) {
                let mut counts: HashMap<usize, usize> = HashMap::new();
                for tok in win {
                    for &e in *tok {
                        *counts.entry(e).or_default() += 1;
                    }
                }
                uniques.push(counts.len());
                let g: usize = counts.values().map(|&c| c.div_ceil(4)).sum();
                groups_4way.push(g);
            }
        }
        if uniques.is_empty() {
            continue;
        }
        let windows = uniques.len();
        let slots_per_window = width * trace.top_k;
        let unique_mean = uniques.iter().sum::<usize>() as f64 / windows as f64;
        let unique_max = uniques.iter().copied().max().unwrap_or(0);
        uniques.sort_unstable();
        let p90_idx = ((windows as f64 * 0.9).ceil() as usize)
            .saturating_sub(1)
            .min(windows - 1);
        let unique_p90 = uniques[p90_idx] as f64;
        let g4_mean = groups_4way.iter().sum::<usize>() as f64 / windows as f64;
        rows.push(VerifySharingRow {
            width,
            slots_per_window,
            windows,
            source_phase: source_phase.into(),
            unique_experts_mean: unique_mean,
            unique_experts_p90: unique_p90,
            unique_experts_max: unique_max,
            unique_weight_ratio: unique_mean / slots_per_window.max(1) as f64,
            coalesced_4way_groups_mean: g4_mean,
            coalesced_4way_ratio: g4_mean / slots_per_window.max(1) as f64,
        });
    }
    rows
}

/// Build the full replay payload object for the ledger and `--json` envelope.
pub fn run_replay(
    trace: &ReplayTrace,
    budgets: &[usize],
    policies: &[CachePolicy],
    verify_widths: &[usize],
    expert_bytes_source: Option<&str>,
) -> Value {
    let mut results = Vec::new();
    for &budget in budgets {
        for &policy in policies {
            results.push(replay_policy(trace, policy, budget));
        }
    }
    let verify = verify_sharing(trace, verify_widths);
    let active = trace.active_layers();
    json!({
        "source": trace.source,
        "num_layers": trace.num_layers,
        "active_layers": active.len(),
        "num_experts": trace.num_experts,
        "top_k": trace.top_k,
        "expert_bytes": trace.expert_bytes,
        "expert_bytes_source": expert_bytes_source,
        "passes": trace.passes.len(),
        "results": results,
        "verify_sharing": verify,
    })
}

#[cfg(target_os = "macos")]
pub use cmd::moe_cache_replay_cmd;

#[cfg(target_os = "macos")]
mod cmd {
    use std::path::{Path, PathBuf};

    use serde_json::{json, Value};

    use super::{parse_capture_json, run_replay, synthetic_trace, CachePolicy, ReplayTrace};
    use crate::args::Args;
    use crate::kernel::Subject;
    use crate::ledger::Ledger;
    use crate::paths::{experiment_dir, lab_dir};
    use crate::schema::CmdOutput;

    fn read_capture_from_experiment(
        lab: &Path,
        exp: &str,
    ) -> Result<(PathBuf, Option<String>), String> {
        let path = experiment_dir(lab, exp)?.join("ledger.jsonl");
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut found: Option<(PathBuf, Option<String>)> = None;
        for line in text.lines() {
            if line.trim().is_empty() {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            if v["kind"] == "expert_census" {
                if let Some(cap) = v["capture"].as_str() {
                    found = Some((PathBuf::from(cap), v["model"].as_str().map(str::to_string)));
                }
            }
        }
        found.ok_or_else(|| {
            format!("experiment {exp:?} has no expert_census record with a capture path")
        })
    }

    fn expert_bytes_from_install(
        dir: &Path,
        arch: &model_io::ArchConfig,
    ) -> (Option<u64>, &'static str) {
        let layout_path = dir.join("packed_experts/layout.json");
        if let Ok(text) = std::fs::read_to_string(&layout_path) {
            if let Ok(v) = serde_json::from_str::<Value>(&text) {
                let stride = v["expertStride"]
                    .as_u64()
                    .or_else(|| v["layers"][0]["expertStride"].as_u64());
                if let Some(s) = stride.filter(|&s| s > 0) {
                    return (Some(s), "layout_json");
                }
            }
        }
        if arch.hidden_size > 0 && arch.moe_intermediate_size > 0 {
            let planes = if arch.family == model_io::ModelFamily::MistralLarge5 {
                2u64
            } else {
                3u64
            };
            let elems = planes
                .saturating_mul(arch.hidden_size as u64)
                .saturating_mul(arch.moe_intermediate_size as u64);
            let bytes = elems.saturating_mul(9) / 16;
            let src = if planes == 2 {
                "estimated_int4_g64_2plane"
            } else {
                "estimated_int4_g64_3plane"
            };
            return (Some(bytes), src);
        }
        (None, "unknown")
    }

    fn parse_zipf_arg(s: &str) -> Result<f64, String> {
        if s == "uniform" {
            return Ok(0.0);
        }
        if let Some(v) = s.strip_prefix("zipf:") {
            let exp: f64 = v
                .parse()
                .map_err(|_| format!("--routes {s:?}: invalid exponent"))?;
            if !exp.is_finite() || exp < 0.0 {
                return Err(format!("--routes {s:?}: exponent must be finite and >= 0"));
            }
            return Ok(exp);
        }
        Err(format!("--routes {s:?}: expected uniform or zipf:<s>"))
    }

    fn parse_csv_usize(s: &str, what: &str) -> Result<Vec<usize>, String> {
        let mut out = Vec::new();
        for item in s.split(',') {
            let trimmed = item.trim();
            if trimmed.is_empty() {
                continue;
            }
            let n: usize = trimmed
                .parse()
                .map_err(|_| format!("{what}: invalid integer {trimmed:?}"))?;
            out.push(n);
        }
        if out.is_empty() {
            return Err(format!("{what}: must name at least one value"));
        }
        Ok(out)
    }

    fn parse_csv_f64(s: &str, what: &str) -> Result<Vec<f64>, String> {
        let mut out = Vec::new();
        for item in s.split(',') {
            let trimmed = item.trim();
            if trimmed.is_empty() {
                continue;
            }
            let v: f64 = trimmed
                .parse()
                .map_err(|_| format!("{what}: invalid number {trimmed:?}"))?;
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("{what}: values must be finite and > 0"));
            }
            out.push(v);
        }
        if out.is_empty() {
            return Err(format!("{what}: must name at least one value"));
        }
        Ok(out)
    }

    /// `tslab moe-cache-replay`: offline replay of MoE cache policies,
    /// optimistic GPU-routing hit rates, and verify-block expert sharing.
    pub fn moe_cache_replay_cmd(mut args: Args) -> Result<CmdOutput, String> {
        let capture_arg = args.take("--capture")?;
        let from_exp = args.take("--from-experiment")?;
        let model_arg = args.take("--model")?;
        let routes_arg = args.take("--routes")?.unwrap_or_else(|| "zipf:1.1".into());
        let prefill_tokens: usize = args.parsed("--prefill-tokens", 512)?;
        let decode_tokens: usize = args.parsed("--decode-tokens", 128)?;
        let layer_skew: f64 = args.parsed("--layer-skew", 0.0)?;
        let seed: u64 = args.parsed("--seed", 0x1AFE_2026)?;
        let slots_arg = args.take("--slots")?;
        let budget_gib_arg = args.take("--budget-gib")?;
        let policies_arg = args.take("--policies")?;
        let verify_widths_arg = args
            .take("--verify-widths")?
            .unwrap_or_else(|| "2,4,8".into());
        let expert_bytes_flag: Option<u64> = args
            .take("--expert-bytes")?
            .map(|s| {
                s.parse::<u64>()
                    .map_err(|_| format!("--expert-bytes {s:?}: expected positive integer"))
            })
            .transpose()?;
        let experiment = args
            .take("--experiment")?
            .unwrap_or_else(|| "moe-cache-replay".into());
        args.finish()?;

        if !layer_skew.is_finite() || layer_skew < 0.0 {
            return Err("--layer-skew must be finite and >= 0".into());
        }
        let sources = u8::from(capture_arg.is_some())
            + u8::from(from_exp.is_some())
            + u8::from(model_arg.is_some());
        if sources != 1 {
            return Err(
                "give exactly one of --capture PATH, --from-experiment EXP, or --model M".into(),
            );
        }

        let lab = lab_dir();
        let mut expert_bytes = expert_bytes_flag;
        let mut expert_bytes_source = expert_bytes_flag.map(|_| "flag");

        let trace: ReplayTrace = if let Some(path_str) = capture_arg {
            let path = Path::new(&path_str);
            let text =
                std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let v: Value =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            let mut t = parse_capture_json(&v)?;
            t.expert_bytes = expert_bytes;
            t
        } else if let Some(exp) = from_exp {
            let (path, maybe_model) = read_capture_from_experiment(&lab, &exp)?;
            if expert_bytes.is_none() {
                if let Some(m) = maybe_model {
                    if let Ok(subject) = Subject::open(&m) {
                        if let Ok(arch) = subject.arch() {
                            let (eb, src) = expert_bytes_from_install(&subject.dir, arch);
                            expert_bytes = eb;
                            expert_bytes_source = Some(src);
                        }
                    }
                }
            }
            let text =
                std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let v: Value =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            let mut t = parse_capture_json(&v)?;
            t.expert_bytes = expert_bytes;
            t.source = format!("experiment:{exp}:{}", path.display());
            t
        } else {
            let model = model_arg.unwrap();
            let subject = Subject::open(&model)?;
            let arch = subject.arch()?;
            if arch.num_experts == 0 || arch.top_k_experts == 0 {
                return Err(format!(
                    "{} routes no experts (dense model)",
                    subject.family
                ));
            }
            if expert_bytes.is_none() {
                let (eb, src) = expert_bytes_from_install(&subject.dir, arch);
                expert_bytes = eb;
                expert_bytes_source = Some(src);
            }
            let zipf_s = parse_zipf_arg(&routes_arg)?;
            let num_layers = (arch.num_layers as usize).max(1);
            let mut t = synthetic_trace(
                num_layers,
                arch.num_experts as usize,
                arch.top_k_experts as usize,
                prefill_tokens,
                decode_tokens,
                zipf_s,
                layer_skew,
                expert_bytes,
                seed,
            );
            t.source = format!("{}:{}", subject.family, t.source);
            t
        };

        let active_layers = trace.active_layers().len().max(1);
        let mut budgets: Vec<usize> = Vec::new();
        if let Some(s) = slots_arg.as_deref() {
            for slots in parse_csv_usize(s, "--slots")? {
                budgets.push(slots.saturating_mul(active_layers));
            }
        } else if budget_gib_arg.is_none() {
            for slots in [16usize, 32, 64, 96] {
                budgets.push(slots.saturating_mul(active_layers));
            }
        }
        if let Some(bg) = budget_gib_arg.as_deref() {
            let eb = expert_bytes
                .ok_or("--budget-gib requires --expert-bytes or a model with known expert size")?;
            if eb == 0 {
                return Err("--expert-bytes must be positive".into());
            }
            for gib in parse_csv_f64(bg, "--budget-gib")? {
                let bytes = (gib * (1024.0 * 1024.0 * 1024.0)) as u64;
                budgets.push((bytes / eb) as usize);
            }
        }
        budgets.sort_unstable();
        budgets.dedup();

        let policies: Vec<CachePolicy> = match policies_arg.as_deref() {
            None => CachePolicy::ALL.to_vec(),
            Some(s) => s
                .split(',')
                .filter(|v| !v.trim().is_empty())
                .map(CachePolicy::parse)
                .collect::<Result<_, _>>()?,
        };
        if policies.is_empty() {
            return Err("--policies must name at least one policy".into());
        }
        let verify_widths = parse_csv_usize(&verify_widths_arg, "--verify-widths")?;

        let payload = run_replay(
            &trace,
            &budgets,
            &policies,
            &verify_widths,
            expert_bytes_source,
        );

        crate::say!(
            "moe-cache-replay: {} (layers {}/{}, experts {}, top-k {}, passes {})",
            payload["source"].as_str().unwrap_or(""),
            payload["active_layers"],
            payload["num_layers"],
            payload["num_experts"],
            payload["top_k"],
            payload["passes"],
        );
        if let Some(eb) = payload["expert_bytes"].as_u64() {
            crate::say!(
                "  expert bytes: {:.2} MiB ({})",
                eb as f64 / (1024.0 * 1024.0),
                payload["expert_bytes_source"].as_str().unwrap_or("unknown"),
            );
        }
        crate::say!(
            "  {:<22} {:>6} {:>7} {:>8} {:>8} {:>9} {:>9} {:>9}",
            "policy",
            "slots",
            "budget",
            "prefill%",
            "decode%",
            "optLayer%",
            "optTok%",
            "resMin/Max"
        );
        for row in payload["results"].as_array().into_iter().flatten() {
            if let Some(why) = row["skipped"].as_str() {
                crate::say!(
                    "  {:<22} {:>6.1} {:>7} SKIPPED: {}",
                    row["policy"].as_str().unwrap_or(""),
                    row["slots_per_layer_equiv"].as_f64().unwrap_or(0.0),
                    row["budget_entries"],
                    why
                );
                continue;
            }
            let budget_str = row["budget_bytes"]
                .as_u64()
                .map(|b| format!("{:.1}G", b as f64 / (1024.0 * 1024.0 * 1024.0)))
                .unwrap_or_else(|| format!("{}", row["budget_entries"]));
            crate::say!(
                "  {:<22} {:>6.1} {:>7} {:>7.1}% {:>7.1}% {:>8.1}% {:>8.1}% {:>4}/{}",
                row["policy"].as_str().unwrap_or(""),
                row["slots_per_layer_equiv"].as_f64().unwrap_or(0.0),
                budget_str,
                100.0 * row["prefill"]["hit_rate"].as_f64().unwrap_or(0.0),
                100.0 * row["decode"]["hit_rate"].as_f64().unwrap_or(0.0),
                100.0 * row["optimistic_layer_hit_rate"].as_f64().unwrap_or(0.0),
                100.0 * row["optimistic_token_hit_rate"].as_f64().unwrap_or(0.0),
                row["layer_residency"]["min"],
                row["layer_residency"]["max"],
            );
        }
        if let Some(vs) = payload["verify_sharing"].as_array() {
            if !vs.is_empty() {
                crate::say!("  verify sharing (non-overlapping windows):");
                for r in vs {
                    crate::say!(
                        "    M={} ({}): unique {:.1} (p90 {:.0}, max {}, {:.2}x slots), 4-way {:.1} ({:.2}x slots), {} windows",
                        r["width"],
                        r["source_phase"].as_str().unwrap_or(""),
                        r["unique_experts_mean"].as_f64().unwrap_or(0.0),
                        r["unique_experts_p90"].as_f64().unwrap_or(0.0),
                        r["unique_experts_max"],
                        r["unique_weight_ratio"].as_f64().unwrap_or(0.0),
                        r["coalesced_4way_groups_mean"].as_f64().unwrap_or(0.0),
                        r["coalesced_4way_ratio"].as_f64().unwrap_or(0.0),
                        r["windows"],
                    );
                }
            }
        }

        let ledger = Ledger::open(&experiment_dir(&lab, &experiment)?)?;
        let mut rec = payload.clone();
        rec["provenance"] = json!(crate::provenance::collect());
        ledger.append("moe_cache_replay", rec)?;
        Ok(CmdOutput::ok(payload))
    }
}
