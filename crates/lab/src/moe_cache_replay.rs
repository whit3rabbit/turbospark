//! `tslab moe-cache-replay`: offline replay of MoE expert-cache policies,
//! optimistic GPU-routing hit rates, and multi-token verify-block expert
//! sharing.
//!
//! Compares TurboSpark's existing per-layer policies (LRU, cumulative LFU,
//! LFU with 32-plan decay) against Inferrax-style global cross-layer pools
//! (global LRU, 75/25 global SLRU, and scan-resistant global SLRU with
//! prefill `promote_hot`) on equal total expert capacity, beside upstream
//! llama.cpp's ClassLRU and the offline optimum in both placements. Several
//! captures replay back to back through one cache, the shape of a server.
//!
//! `scripts/expert_policy_replay.py` prices the lossy arms and agrees with
//! this module on the arms both carry.
//!
//! The simulation core is pure and portable so its tests run on any host.
//! It does NOT model macOS memory-compressor pressure, wired-memory cliffs,
//! SSD bandwidth, or command-buffer overhead; those require real-install
//! `tslab ab`, `~ballast`, the memory oracle, and KL/digest gates.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::Serialize;
use serde_json::{json, Value};

/// Execution phase of a captured or synthetic router pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Prefill,
    Decode,
    /// A decode-shaped pass that fills the cache and is counted nowhere
    /// ([`mark_warmup`]). A flat trace does not say which passes were the
    /// prompt, so its first tokens would otherwise read as decode misses.
    Warmup,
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
    PerLayerClassLru,
    GlobalClassLru,
    /// Belady's rule: evict the expert whose next use is farthest away. No
    /// online policy in the same placement misses less, so read it first.
    PerLayerOracle,
    GlobalOracle,
}

impl CachePolicy {
    pub const ALL: [Self; 10] = [
        Self::PerLayerLru,
        Self::PerLayerLfu,
        Self::PerLayerLfuDecay32,
        Self::GlobalLru,
        Self::GlobalSlru,
        Self::GlobalSlruScan,
        Self::PerLayerClassLru,
        Self::GlobalClassLru,
        Self::PerLayerOracle,
        Self::GlobalOracle,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PerLayerLru => "per_layer_lru",
            Self::PerLayerLfu => "per_layer_lfu",
            Self::PerLayerLfuDecay32 => "per_layer_lfu_decay32",
            Self::GlobalLru => "global_lru",
            Self::GlobalSlru => "global_slru",
            Self::GlobalSlruScan => "global_slru_scan",
            Self::PerLayerClassLru => "per_layer_class_lru",
            Self::GlobalClassLru => "global_class_lru",
            Self::PerLayerOracle => "per_layer_oracle",
            Self::GlobalOracle => "global_oracle",
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        let name = s.trim();
        Self::ALL
            .into_iter()
            .find(|p| p.as_str() == name)
            .ok_or_else(|| {
                let valid: Vec<&str> = Self::ALL.iter().map(|p| p.as_str()).collect();
                format!(
                    "unknown cache policy {name:?}: expected one of {}",
                    valid.join(", ")
                )
            })
    }

    /// Whether every layer draws on one budget.
    const fn is_global(self) -> bool {
        matches!(
            self,
            Self::GlobalLru
                | Self::GlobalSlru
                | Self::GlobalSlruScan
                | Self::GlobalClassLru
                | Self::GlobalOracle
        )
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
    fn record(&mut self, hits: usize, requests: usize) {
        self.requests += requests as u64;
        self.hits += hits as u64;
        self.misses += (requests - hits) as u64;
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
    /// Layers per decode token with at least one absent expert: the host
    /// fallbacks a GPU-routed token would still pay. Whole tokens only.
    pub missed_layers_mean: f64,
    pub missed_layers_p90: usize,
    pub evictions: u64,
    pub layer_residency: LayerResidency,
    /// Set when the budget puts the policy in a regime it was not built for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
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

/// Upstream llama.cpp's ClassLRU (PR #31233), ported from the Python port in
/// `scripts/expert_policy_replay.py`, whose miss counts are pinned against
/// upstream's own simulator. A continuously decaying use score buckets each
/// expert into a frequency class with its own LRU list; the victim is the
/// class head with the largest age / 2^class. A score outlives eviction.
struct ClassLru {
    num_experts: usize,
    /// Slot of each `(layer, expert)`, [`NONE`] when absent.
    slot_of: Vec<u32>,
    key_of: Vec<Option<usize>>,
    list_of: Vec<usize>,
    prev: Vec<u32>,
    next: Vec<u32>,
    head: [u32; Self::CLASSES],
    tail: [u32; Self::CLASSES],
    score: Vec<f32>,
    last_use: Vec<u64>,
    /// Tokens served per layer.
    clock: Vec<u64>,
    evictions: u64,
}

impl ClassLru {
    const CLASSES: usize = 8;
    const HALF_LIFE_TOKENS: f32 = 128.0;

    fn new(num_layers: usize, num_experts: usize, slots: usize) -> Self {
        let mut head = [NONE; Self::CLASSES];
        let mut tail = [NONE; Self::CLASSES];
        head[0] = 0;
        tail[0] = slots as u32 - 1;
        let keys = num_layers * num_experts;
        Self {
            num_experts,
            slot_of: vec![NONE; keys],
            key_of: vec![None; slots],
            list_of: vec![0; slots],
            prev: (0..slots as u32)
                .map(|s| s.checked_sub(1).unwrap_or(NONE))
                .collect(),
            next: (1..=slots as u32)
                .map(|s| if s < slots as u32 { s } else { NONE })
                .collect(),
            head,
            tail,
            score: vec![0.0; keys],
            last_use: vec![0; keys],
            clock: vec![0; num_layers],
            evictions: 0,
        }
    }

    fn class_of(&self, key: usize) -> usize {
        (f64::from(self.score[key]).log2() as f32 as usize).min(Self::CLASSES - 1)
    }

    fn touch(&mut self, layer: usize, key: usize) {
        let now = self.clock[layer];
        let decayed = if self.score[key] == 0.0 {
            0.0
        } else {
            let age = -((now - self.last_use[key]) as f32) / Self::HALF_LIFE_TOKENS;
            self.score[key] * f64::from(age).exp2() as f32
        };
        self.score[key] = decayed + 1.0;
        self.last_use[key] = now;
    }

    /// Move `slot` to the recent end of class `class`.
    fn relist(&mut self, slot: u32, class: usize) {
        let i = slot as usize;
        let from = self.list_of[i];
        let (p, n) = (self.prev[i], self.next[i]);
        match p {
            NONE => self.head[from] = n,
            p => self.next[p as usize] = n,
        }
        match n {
            NONE => self.tail[from] = p,
            n => self.prev[n as usize] = p,
        }
        let last = self.tail[class];
        self.prev[i] = last;
        self.next[i] = NONE;
        match last {
            NONE => self.head[class] = slot,
            last => self.next[last as usize] = slot,
        }
        self.tail[class] = slot;
        self.list_of[i] = class;
    }

    fn victim(&self, pinned: &[usize]) -> u32 {
        let mut best: Option<(u32, f64)> = None;
        for class in 0..Self::CLASSES {
            let mut s = self.head[class];
            while s != NONE && self.key_of[s as usize].is_some_and(|k| pinned.contains(&k)) {
                s = self.next[s as usize];
            }
            if s == NONE {
                continue;
            }
            let Some(key) = self.key_of[s as usize] else {
                return s; // Never used.
            };
            let age = (self.clock[key / self.num_experts] - self.last_use[key]) as f64;
            let score = age / f64::from(1u32 << class);
            if best.is_none_or(|(_, b)| score > b) {
                best = Some((s, score));
            }
        }
        best.expect("a budget of at least top-k leaves an unpinned slot")
            .0
    }

    fn access_token(&mut self, layer: usize, experts: &[usize]) -> usize {
        let keys: Vec<usize> = experts
            .iter()
            .map(|e| layer * self.num_experts + e)
            .collect();
        let mut misses = Vec::new();
        for &key in &keys {
            self.touch(layer, key);
            match self.slot_of[key] {
                NONE => misses.push(key),
                slot => self.relist(slot, self.class_of(key)),
            }
        }
        misses.sort_unstable();
        for &key in &misses {
            let slot = self.victim(&keys);
            if let Some(old) = self.key_of[slot as usize].replace(key) {
                self.slot_of[old] = NONE;
                self.evictions += 1;
            }
            self.slot_of[key] = slot;
            self.relist(slot, self.class_of(key));
        }
        self.clock[layer] += 1;
        keys.len() - misses.len()
    }

    fn layer_count(&self, layer: usize) -> usize {
        self.slot_of[layer * self.num_experts..][..self.num_experts]
            .iter()
            .filter(|&&s| s != NONE)
            .count()
    }
}

/// Belady's offline optimum, one cache per layer or one for all.
struct Oracle {
    num_experts: usize,
    capacity: usize,
    /// Times each `(layer, expert)` is requested, ascending, and how many of
    /// them have passed.
    uses: Vec<Vec<u64>>,
    passed: Vec<usize>,
    /// Residents by `(next use, key)`; one set per layer, or one in all.
    caches: Vec<BTreeSet<(u64, usize)>>,
    evictions: u64,
}

impl Oracle {
    fn new(trace: &ReplayTrace, capacity: usize, global: bool) -> Self {
        let mut uses = vec![Vec::new(); trace.num_layers * trace.num_experts];
        let mut now = 0u64;
        for pass in &trace.passes {
            for tok in &pass.tokens {
                for e in tok {
                    uses[pass.layer * trace.num_experts + e].push(now);
                }
                now += 1;
            }
        }
        Self {
            num_experts: trace.num_experts,
            capacity,
            passed: vec![0; uses.len()],
            uses,
            caches: vec![BTreeSet::new(); if global { 1 } else { trace.num_layers }],
            evictions: 0,
        }
    }

    fn next_use(&self, key: usize) -> u64 {
        self.uses[key]
            .get(self.passed[key])
            .copied()
            .unwrap_or(u64::MAX)
    }

    fn access_token(&mut self, layer: usize, experts: &[usize]) -> usize {
        let which = if self.caches.len() == 1 { 0 } else { layer };
        let mut hits = 0;
        // Take the requested experts out first, so none can be a victim.
        for e in experts {
            let key = layer * self.num_experts + e;
            let entry = (self.next_use(key), key);
            hits += usize::from(self.caches[which].remove(&entry));
        }
        while self.caches[which].len() + experts.len() > self.capacity {
            self.caches[which].pop_last();
            self.evictions += 1;
        }
        for e in experts {
            let key = layer * self.num_experts + e;
            self.passed[key] += 1;
            let entry = (self.next_use(key), key);
            self.caches[which].insert(entry);
        }
        hits
    }

    fn layer_count(&self, layer: usize) -> usize {
        self.caches
            .iter()
            .flatten()
            .filter(|(_, key)| key / self.num_experts == layer)
            .count()
    }
}

/// Hits and misses as they are served, for every policy alike.
struct Tally {
    prefill: PhaseCounters,
    decode: PhaseCounters,
    layer_calls: u64,
    layer_all_hits: u64,
    /// Decode tokens seen per layer, so token rows line up on both
    /// interleaved token-major traces and grouped layer-major captures.
    layer_tokens: Vec<usize>,
    /// Per decode token: layers served, and layers with a miss.
    tokens: Vec<(usize, usize)>,
}

impl Tally {
    fn new(num_layers: usize) -> Self {
        Self {
            prefill: PhaseCounters::default(),
            decode: PhaseCounters::default(),
            layer_calls: 0,
            layer_all_hits: 0,
            layer_tokens: vec![0; num_layers],
            tokens: Vec::new(),
        }
    }

    /// One token at one layer. A served token's own experts are never
    /// evicted for each other, so `hits == requests` is exactly "every
    /// expert was resident before any miss was admitted".
    fn record(&mut self, phase: Phase, layer: usize, hits: usize, requests: usize) {
        match phase {
            Phase::Warmup => return,
            Phase::Prefill => return self.prefill.record(hits, requests),
            Phase::Decode => self.decode.record(hits, requests),
        }
        let all_hit = hits == requests;
        self.layer_calls += 1;
        self.layer_all_hits += u64::from(all_hit);
        let token = self.layer_tokens[layer];
        self.layer_tokens[layer] += 1;
        if token >= self.tokens.len() {
            self.tokens.resize(token + 1, (0, 0));
        }
        self.tokens[token].0 += 1;
        self.tokens[token].1 += usize::from(!all_hit);
    }

    /// Layers with a miss, one entry per token every active layer served.
    fn missed_layers(&self, active_layers: usize) -> Vec<usize> {
        let mut missed: Vec<usize> = self
            .tokens
            .iter()
            .filter(|(served, _)| *served == active_layers)
            .map(|&(_, missed)| missed)
            .collect();
        missed.sort_unstable();
        missed
    }
}

fn ratio(part: u64, whole: u64) -> f64 {
    if whole == 0 {
        0.0
    } else {
        part as f64 / whole as f64
    }
}

/// Value at the 90th percentile of ascending, non-empty `sorted`.
fn p90(sorted: &[usize]) -> usize {
    let rank = (sorted.len() as f64 * 0.9).ceil() as usize;
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

/// Once the protected segment fills, a new expert has only the probationary
/// quarter to live in. When that is smaller than one token's routes, it is
/// evicted before the next token can reuse it and nothing new ever promotes.
fn slru_warning(policy: CachePolicy, budget: usize, routes: usize) -> Option<String> {
    let slru = matches!(
        policy,
        CachePolicy::GlobalSlru | CachePolicy::GlobalSlruScan
    );
    let probationary = budget / 4;
    (slru && probationary < routes).then(|| {
        format!(
            "the probationary quarter holds {probationary} experts and one token routes to \
             {routes}: once the protected segment fills, new experts are evicted before reuse"
        )
    })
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
        missed_layers_mean: 0.0,
        missed_layers_p90: 0,
        evictions: 0,
        layer_residency: LayerResidency {
            min: 0,
            max: 0,
            mean: 0.0,
        },
        warning: None,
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
    let per_layer_slots = budget_entries / active_count;
    if !policy.is_global() && per_layer_slots < trace.top_k {
        return make_skipped(format!(
            "per-layer slots {per_layer_slots} ({budget_entries} / {active_count} layers) < top_k {}",
            trace.top_k
        ));
    }

    let mut tally = Tally::new(trace.num_layers);
    let mut serve_all = |serve: &mut dyn FnMut(usize, &[usize]) -> usize| {
        for pass in &trace.passes {
            for tok in &pass.tokens {
                let hits = serve(pass.layer, tok);
                tally.record(pass.phase, pass.layer, hits, tok.len());
            }
        }
    };

    let (evictions, counts): (u64, Vec<usize>) = match policy {
        CachePolicy::PerLayerLru | CachePolicy::PerLayerLfu | CachePolicy::PerLayerLfuDecay32 => {
            let use_lfu = policy != CachePolicy::PerLayerLru;
            let decay = (policy == CachePolicy::PerLayerLfuDecay32).then_some(32);
            let mut caches: Vec<PerLayerCache> = (0..trace.num_layers)
                .map(|_| PerLayerCache::new(per_layer_slots, trace.num_experts, use_lfu, decay))
                .collect();
            serve_all(&mut |layer, tok| caches[layer].access_token(tok));
            (
                active.iter().map(|&l| caches[l].evictions).sum(),
                active.iter().map(|&l| caches[l].resident_count()).collect(),
            )
        }
        CachePolicy::PerLayerClassLru => {
            let mut caches: Vec<ClassLru> = (0..trace.num_layers)
                .map(|_| ClassLru::new(trace.num_layers, trace.num_experts, per_layer_slots))
                .collect();
            serve_all(&mut |layer, tok| caches[layer].access_token(layer, tok));
            (
                active.iter().map(|&l| caches[l].evictions).sum(),
                active.iter().map(|&l| caches[l].layer_count(l)).collect(),
            )
        }
        CachePolicy::GlobalClassLru => {
            let mut cache = ClassLru::new(trace.num_layers, trace.num_experts, budget_entries);
            serve_all(&mut |layer, tok| cache.access_token(layer, tok));
            (
                cache.evictions,
                active.iter().map(|&l| cache.layer_count(l)).collect(),
            )
        }
        CachePolicy::PerLayerOracle | CachePolicy::GlobalOracle => {
            let global = policy.is_global();
            let capacity = if global {
                budget_entries
            } else {
                per_layer_slots
            };
            let mut cache = Oracle::new(trace, capacity, global);
            serve_all(&mut |layer, tok| cache.access_token(layer, tok));
            (
                cache.evictions,
                active.iter().map(|&l| cache.layer_count(l)).collect(),
            )
        }
        CachePolicy::GlobalLru | CachePolicy::GlobalSlru | CachePolicy::GlobalSlruScan => {
            let slru = !matches!(policy, CachePolicy::GlobalLru);
            let scan_mode = matches!(policy, CachePolicy::GlobalSlruScan);
            let mut cache = GlobalCache::new(trace.num_layers, budget_entries, slru);
            for pass in &trace.passes {
                let scan = scan_mode && pass.phase == Phase::Prefill;
                // Ordered by expert id, as upstream promotes: the order decides
                // later victims, so an unordered map would not repeat.
                let mut counts_in_pass: BTreeMap<usize, usize> = BTreeMap::new();
                for tok in &pass.tokens {
                    let mut hits = 0;
                    for &e in tok {
                        hits += usize::from(cache.access(pass.layer, e, scan, tok));
                        if scan && pass.tokens.len() >= 16 {
                            *counts_in_pass.entry(e).or_default() += 1;
                        }
                    }
                    tally.record(pass.phase, pass.layer, hits, tok.len());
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
            let counts = active.iter().map(|&l| cache.per_layer_count[l]).collect();
            (cache.evictions, counts)
        }
    };

    let (mut prefill, mut decode) = (tally.prefill.clone(), tally.decode.clone());
    prefill.finish();
    decode.finish();
    let mut total = PhaseCounters {
        requests: prefill.requests + decode.requests,
        hits: prefill.hits + decode.hits,
        misses: prefill.misses + decode.misses,
        hit_rate: 0.0,
    };
    total.finish();

    let missed = tally.missed_layers(active_count);
    let decode_tokens = missed.len() as u64;
    let decode_tokens_all_hits = missed.iter().filter(|&&m| m == 0).count() as u64;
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
        optimistic_layer_hit_rate: ratio(tally.layer_all_hits, tally.layer_calls),
        decode_layer_calls: tally.layer_calls,
        decode_layer_all_hits: tally.layer_all_hits,
        optimistic_token_hit_rate: ratio(decode_tokens_all_hits, decode_tokens),
        decode_tokens,
        decode_tokens_all_hits,
        missed_layers_mean: ratio(missed.iter().sum::<usize>() as u64, decode_tokens),
        missed_layers_p90: if missed.is_empty() { 0 } else { p90(&missed) },
        evictions,
        layer_residency: LayerResidency { min, max, mean },
        // Nothing evicted means the budget held the whole trace.
        warning: (evictions > 0)
            .then(|| slru_warning(policy, budget_entries, active_count * trace.top_k))
            .flatten(),
        skipped: None,
    }
}

/// Mark the first `tokens` decode tokens of every layer as [`Phase::Warmup`]:
/// they fill the cache and are counted nowhere.
pub fn mark_warmup(trace: &mut ReplayTrace, tokens: usize) -> Result<(), String> {
    if tokens == 0 {
        return Ok(());
    }
    let mut left: BTreeMap<usize, usize> = BTreeMap::new();
    let mut decode: BTreeMap<usize, usize> = BTreeMap::new();
    for pass in trace.passes.iter().filter(|p| p.phase == Phase::Decode) {
        *decode.entry(pass.layer).or_default() += pass.tokens.len();
        left.insert(pass.layer, tokens);
    }
    let shortest = decode.values().copied().min().unwrap_or(0);
    if tokens >= shortest {
        return Err(format!(
            "skipping {tokens} tokens leaves nothing of {shortest} decode tokens to count"
        ));
    }
    let mut passes = Vec::with_capacity(trace.passes.len());
    for mut pass in std::mem::take(&mut trace.passes) {
        let warm = match left.get_mut(&pass.layer) {
            Some(left) if pass.phase == Phase::Decode => {
                let warm = pass.tokens.len().min(*left);
                *left -= warm;
                warm
            }
            _ => 0,
        };
        let counted = pass.tokens.split_off(warm);
        if !pass.tokens.is_empty() {
            passes.push(ReplayPass {
                phase: Phase::Warmup,
                layer: pass.layer,
                tokens: pass.tokens,
            });
        }
        if !counted.is_empty() {
            passes.push(ReplayPass {
                phase: pass.phase,
                layer: pass.layer,
                tokens: counted,
            });
        }
    }
    trace.passes = passes;
    Ok(())
}

/// One session of several captures, replayed in order through one cache: a
/// server opens its cache once, so a request inherits what the last one left.
pub fn join_session(captures: &[ReplayTrace]) -> Result<ReplayTrace, String> {
    let first = captures.first().ok_or("a session needs a capture")?;
    let shape = |t: &ReplayTrace| (t.num_layers, t.num_experts, t.top_k, t.active_layers());
    for (i, t) in captures.iter().enumerate().skip(1) {
        if shape(t) != shape(first) {
            return Err(format!(
                "capture {} routes {} of {} experts over {} layers, capture 1 {} of {} over {}: \
                 a session is one model",
                i + 1,
                t.top_k,
                t.num_experts,
                t.active_layers().len(),
                first.top_k,
                first.num_experts,
                first.active_layers().len()
            ));
        }
    }
    let mut session = first.clone();
    if captures.len() > 1 {
        let sources: Vec<&str> = captures.iter().map(|t| t.source.as_str()).collect();
        session.source = format!("session:{}", sources.join("+"));
        for t in &captures[1..] {
            session.passes.extend(t.passes.iter().cloned());
        }
    }
    Ok(session)
}

/// Analyze multi-token verify-block expert sharing across non-overlapping
/// windows of each width in `widths`.
pub fn verify_sharing(trace: &ReplayTrace, widths: &[usize]) -> Vec<VerifySharingRow> {
    session_verify_sharing(std::slice::from_ref(trace), widths)
}

/// [`verify_sharing`] pooled over a session. A window never spans two
/// captures: no verify block holds tokens of two requests.
pub fn session_verify_sharing(captures: &[ReplayTrace], widths: &[usize]) -> Vec<VerifySharingRow> {
    let mut per_layer_decode: BTreeMap<(usize, usize), Vec<&[usize]>> = BTreeMap::new();
    let mut per_layer_all: BTreeMap<(usize, usize), Vec<&[usize]>> = BTreeMap::new();
    for (c, trace) in captures.iter().enumerate() {
        for pass in trace.passes.iter().filter(|p| p.phase != Phase::Warmup) {
            for tok in &pass.tokens {
                let key = (c, pass.layer);
                per_layer_all.entry(key).or_default().push(tok);
                if pass.phase == Phase::Decode {
                    per_layer_decode.entry(key).or_default().push(tok);
                }
            }
        }
    }
    let top_k = captures.first().map_or(0, |t| t.top_k);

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
        let slots_per_window = width * top_k;
        let unique_mean = uniques.iter().sum::<usize>() as f64 / windows as f64;
        let unique_max = uniques.iter().copied().max().unwrap_or(0);
        uniques.sort_unstable();
        let unique_p90 = p90(&uniques) as f64;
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
/// `captures` replay back to back as one session.
pub fn run_replay(
    captures: &[ReplayTrace],
    budgets: &[usize],
    policies: &[CachePolicy],
    verify_widths: &[usize],
    expert_bytes_source: Option<&str>,
) -> Result<Value, String> {
    let trace = join_session(captures)?;
    let mut results = Vec::new();
    for &budget in budgets {
        for &policy in policies {
            results.push(replay_policy(&trace, policy, budget));
        }
    }
    let active = trace.active_layers();
    Ok(json!({
        "source": trace.source,
        "captures": captures.len(),
        "num_layers": trace.num_layers,
        "active_layers": active.len(),
        "num_experts": trace.num_experts,
        "top_k": trace.top_k,
        "expert_bytes": trace.expert_bytes,
        "expert_bytes_source": expert_bytes_source,
        "passes": trace.passes.len(),
        "results": results,
        "verify_sharing": session_verify_sharing(captures, verify_widths),
    }))
}

#[cfg(target_os = "macos")]
pub use cmd::moe_cache_replay_cmd;

#[cfg(target_os = "macos")]
mod cmd {
    use std::path::{Path, PathBuf};

    use serde_json::{json, Value};

    use super::{
        mark_warmup, parse_capture_json, run_replay, synthetic_trace, CachePolicy, ReplayTrace,
    };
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
            let planes = if matches!(
                arch.family,
                model_io::ModelFamily::MistralLarge5 | model_io::ModelFamily::NemotronH
            ) {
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

    fn load_capture(path: &Path) -> Result<ReplayTrace, String> {
        let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let text = std::fs::read_to_string(path).map_err(|e| at(&e))?;
        let v: Value = serde_json::from_str(&text).map_err(|e| at(&e))?;
        parse_capture_json(&v).map_err(|e| at(&e))
    }

    /// `--skip N` for every capture, or `--skip N,N,...` one per capture.
    fn parse_skips(s: Option<&str>, captures: usize) -> Result<Vec<usize>, String> {
        let skips = match s {
            None => vec![0],
            Some(s) => parse_csv_usize(s, "--skip")?,
        };
        match skips.len() {
            1 => Ok(vec![skips[0]; captures]),
            n if n == captures => Ok(skips),
            n => Err(format!("--skip names {n} values for {captures} captures")),
        }
    }

    /// `tslab moe-cache-replay`: offline replay of MoE cache policies,
    /// optimistic GPU-routing hit rates, and verify-block expert sharing.
    pub fn moe_cache_replay_cmd(mut args: Args) -> Result<CmdOutput, String> {
        let capture_args = args.take_all("--capture")?;
        let skip_arg = args.take("--skip")?;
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
        let sources = u8::from(!capture_args.is_empty())
            + u8::from(from_exp.is_some())
            + u8::from(model_arg.is_some());
        if sources != 1 {
            return Err(
                "give exactly one of --capture PATH (repeat it for a session), --from-experiment \
                 EXP, or --model M"
                    .into(),
            );
        }

        let lab = lab_dir();
        let mut expert_bytes = expert_bytes_flag;
        let mut expert_bytes_source = expert_bytes_flag.map(|_| "flag");

        let mut captures: Vec<ReplayTrace> = if !capture_args.is_empty() {
            let mut loaded = Vec::with_capacity(capture_args.len());
            for path in capture_args.iter().map(Path::new) {
                let mut t = load_capture(path)?;
                t.expert_bytes = expert_bytes;
                if let Some(name) = path.file_name() {
                    t.source = format!("{}:{}", t.source, name.to_string_lossy());
                }
                loaded.push(t);
            }
            loaded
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
            let mut t = load_capture(&path)?;
            t.expert_bytes = expert_bytes;
            t.source = format!("experiment:{exp}:{}", path.display());
            vec![t]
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
            vec![t]
        };
        let skips = parse_skips(skip_arg.as_deref(), captures.len())?;
        for (t, &skip) in captures.iter_mut().zip(&skips) {
            mark_warmup(t, skip).map_err(|e| format!("{}: {e}", t.source))?;
        }

        let active_layers = captures[0].active_layers().len().max(1);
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

        let mut payload = run_replay(
            &captures,
            &budgets,
            &policies,
            &verify_widths,
            expert_bytes_source,
        )?;
        payload["skipped_tokens"] = json!(skips);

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
            "  {:<22} {:>6} {:>7} {:>8} {:>8} {:>9} {:>9} {:>11} {:>9}",
            "policy",
            "slots",
            "budget",
            "prefill%",
            "decode%",
            "optLayer%",
            "optTok%",
            "missLyr/p90",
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
                "  {:<22} {:>6.1} {:>7} {:>7.1}% {:>7.1}% {:>8.1}% {:>8.1}% {:>8.1}/{:<2} {:>4}/{}",
                row["policy"].as_str().unwrap_or(""),
                row["slots_per_layer_equiv"].as_f64().unwrap_or(0.0),
                budget_str,
                100.0 * row["prefill"]["hit_rate"].as_f64().unwrap_or(0.0),
                100.0 * row["decode"]["hit_rate"].as_f64().unwrap_or(0.0),
                100.0 * row["optimistic_layer_hit_rate"].as_f64().unwrap_or(0.0),
                100.0 * row["optimistic_token_hit_rate"].as_f64().unwrap_or(0.0),
                row["missed_layers_mean"].as_f64().unwrap_or(0.0),
                row["missed_layers_p90"].as_u64().unwrap_or(0),
                row["layer_residency"]["min"],
                row["layer_residency"]["max"],
            );
            if let Some(why) = row["warning"].as_str() {
                crate::say!("    warning: {why}");
            }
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
