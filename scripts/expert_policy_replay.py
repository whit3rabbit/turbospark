#!/usr/bin/env python3
"""How much is expert-cache POLICY worth, before anyone builds one?

Replays one or more `TURBOSPARK_ROUTER_HIST` captures (taken with
`TURBOSPARK_ROUTER_TRACE=1`) through several slot-cache policies at the same
slot count, and through the offline optimum, so a proposed policy change is
priced against its ceiling the way `scripts/pilot_ceiling.py` prices a
prefetcher. Stdlib only, deterministic, no model access.

Usage:
    expert_policy_replay.py a.json [b.json ...] [--slots 16,32]
                            [--skip 21 | --skip 21,30] [--half-life 64,256]
                            [--arm admit:MARGIN[,bounce=N]] [--keep J[,R]]
                            [--felt-fraction F] [--layer-cost C[,C...]]
                            [--token-ms MS]

SEVERAL CAPTURES ARE REPLAYED BACK TO BACK THROUGH THE SAME CACHES. That is
the server's shape rather than the CLI's: `PreadExpertStreamer` is opened
once per runner and its `ExpertCache` is never reset, so a long-lived
process carries one request's routing statistics into the next. Every
published hit rate on this engine is one short process (one capture), which
cannot see that. Pass, say, a coding capture and then a general one to ask
what a domain change costs each policy.

Arms, all at the same slot count:

  lfu (engine)    `crates/streaming/src/expert_cache.rs`, through the SAME
                  port `pilot_ceiling.py` validated against the engine's own
                  recorded numbers. Its counts never age.
  lru             Least recently used, per layer.
  lfu-decay h=H   The engine's LFU with counts halving every H passes at that
                  layer (ds4's policy, which jitllm's ROADMAP item 12 also
                  lists unbuilt). Same tie-break and same count-before-
                  increment order as the engine.
  oracle          Belady's rule per layer: evict the resident expert whose
                  next request is farthest away, never one this pass needs.
                  No online policy at this slot count can miss less;
                  `test_expert_policy_replay.py` checks it against brute
                  force.
  pool lru,       ONE cache of slots x layers shared by every layer, the
  pool oracle     shape of jitllm's pager (`format/jlm/read.go` `evictOne`).
                  Same BYTES as the per-layer arms only when every layer's
                  expert stride is equal; a mixed-precision install is not.

Also printed: the compulsory floor (first touch of each (layer, expert) in
the whole replay), which no policy and no slot count avoids.

Extra arms:

  admit:M,bounce=N
                  Frequency-gated admission. N of the slots (default 2) are
                  a bounce ring: a miss is admitted only when its use count
                  (this use included) exceeds the least-used evictable
                  resident's by at least M, else it is read into a bounce
                  slot and forgotten. Every non-resident access is a read,
                  bounced or not, so residents are slots - N. When more
                  misses fail than the ring holds, the most used of them are
                  admitted anyway.
  --keep J[,R]    LOSSY, decode only (passes from --skip on; earlier ones
                  route in full). A pass always uses its J highest-ranked
                  experts; ranks past J only if already resident. With R,
                  ranks R..J (1-based) also need to be resident or announced
                  by the capture's `pred` rows (TURBOSPARK_PILOT_PROBE);
                  the first routed layer keeps the plain J rule. Reported:
                  reads avoided against `lfu (engine)`, dropped gate mass
                  (needs `gate_weights`, trace v2) and the share of tokens
                  that lose any expert. Dropped weights are not
                  renormalized. No quality claim comes out of a replay.
  --drop-cold F   LOSSY, decode only. BigMoeOnEdge's cache-aware dropping
                  (`--drop-cold-experts`): skip a routed expert when it is
                  not resident AND its share of the pass's gate weight is
                  under F / top_k. Rank 0 is always kept. Needs
                  `gate_weights`. Reported like `--keep`.
  --substitute L[:prob|:logit]
                  LOSSY, decode only. Cache-aware substitution (Skliar et
                  al., arXiv:2412.00099; BigMoeOnEdge `--expert-substitute`):
                  each resident expert's score gains L x (max - min) of the
                  pass's own scores and the top-k is taken again, so a
                  resident expert takes a slot only from one within that
                  margin. `prob` (default) ranges over softmax(all logits),
                  the scale llama.cpp sorts and BigMoeOnEdge's L=0.15 was
                  measured on; `logit` over raw logits, the scale this
                  engine sorts. Needs a capture with
                  TURBOSPARK_ROUTER_TRACE_TOPM=M (M >= 2 x top_k is ample).
                  Extra columns: slots substituted, passes with no scores
                  (routed in full), and passes where an expert past the
                  top-M could have won (the replay undercounts there).

Felt wait: a miss at routed layer i costs `--layer-cost[i]` (one value for
all, or one per routed layer, in ms) times `--felt-fraction`, the share not
hidden behind compute. The gate printed per arm is mean predicted felt-wait
gain over captures >= 10% with no capture worse than -3%, against
`lfu (engine)`; give one capture per workload category. `--token-ms` is the
measured baseline decode time per token and turns the saved wait into a
predicted throughput gain, which `tslab calibrate --predicted` can later be
read against the measured one. A replay is never a performance result.

Read the oracle row first. If it sits a point or two above `lfu (engine)`,
policy work is closed at that slot count and slots are the lever
(`docs/DECODE_BUDGET.md`). The rows between say which mechanism gets how
much of the gap.
"""

import argparse
import bisect
import json
import math
import struct
import sys

from pilot_ceiling import ExpertCache, passes


class EngineLfu:
    """`pilot_ceiling.ExpertCache` behind the replay's interface."""

    name = "lfu (engine)"

    def __init__(self, slots, num_experts):
        self.cache = ExpertCache(slots, num_experts)

    def plan(self, group, now):
        _, misses = self.cache.plan(group)
        return len(misses)


class KeyedCache:
    """A slot cache over arbitrary keys whose eviction is a sort key.

    Slot identity never changes a miss count, so slots are a dict here;
    free capacity is taken before anything is evicted, which is the
    engine's empty-slots-first arm. `victim_key(key, now)` sorts ascending
    and the smallest is evicted first.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.resident = set()

    def victim_key(self, key, now):
        raise NotImplementedError

    def touch(self, keys, now):
        """Bookkeeping for a committed request; called after eviction."""

    def plan(self, keys, now):
        if len(keys) > self.capacity:
            raise RuntimeError(f"{len(keys)} requested, {self.capacity} slots")
        wanted = set(keys)
        misses = [k for k in keys if k not in self.resident]
        need = len(self.resident) + len(misses) - self.capacity
        if need > 0:
            evictable = sorted(
                (k for k in self.resident if k not in wanted),
                key=lambda k: self.victim_key(k, now),
            )
            for k in evictable[:need]:
                self.resident.discard(k)
        self.resident.update(misses)
        self.touch(keys, now)
        return len(misses)


class Lru(KeyedCache):
    name = "lru"

    def __init__(self, capacity):
        super().__init__(capacity)
        self.last_use = {}

    def victim_key(self, key, now):
        return self.last_use[key]

    def touch(self, keys, now):
        for k in keys:
            self.last_use[k] = now


class DecayedLfu(KeyedCache):
    """LFU whose counts halve every `half_life` requests to this cache.

    Each request adds 2^(t/H) to its expert's stored value, which orders
    experts exactly as the decayed count sum 2^-((now-t)/H) does without
    touching every count per pass. The exponent is rebased before it can
    overflow a float.
    """

    REBASE_EXPONENT = 512

    def __init__(self, capacity, half_life):
        super().__init__(capacity)
        self.name = f"lfu-decay h={half_life}"
        self.half_life = half_life
        self.value = {}
        self.last_use = {}
        self.clock = 0
        self.base = 0

    def victim_key(self, key, now):
        return (self.value.get(key, 0.0), self.last_use.get(key, 0))

    def touch(self, keys, now):
        self.clock += 1
        exponent = (self.clock - self.base) / self.half_life
        if exponent > self.REBASE_EXPONENT:
            shift = math.ldexp(1.0, -self.REBASE_EXPONENT)
            self.value = {k: v * shift for k, v in self.value.items()}
            self.base += self.REBASE_EXPONENT * self.half_life
            exponent -= self.REBASE_EXPONENT
        weight = 2.0 ** exponent
        for k in keys:
            self.value[k] = self.value.get(k, 0.0) + weight
            self.last_use[k] = now


class ClassLru:
    """Upstream llama.cpp's ClassLRU, ported from upstream's own simulator.

    This is the policy of llama.cpp PR #31233 ("moe-cache : LRFU/MQ-like
    hybrid cache, ClassLRU"), which the MoE-cache CPU-share work of PR #30966
    builds on. It is a decaying-frequency score per expert, bucketed into
    frequency classes, one LRU list per class, and the victim chosen by the
    largest age/2^class.

    It differs from [`DecayedLfu`] in two ways that matter. The score
    DECAYS CONTINUOUSLY (a half-life in tokens, `crf * 2**(-elapsed/H)`)
    where `DecayedLfu` counts up and halves in steps, and it survives
    eviction: a frequently used expert keeps its score after it leaves the
    cache, so a stale hot set cannot hold the slots forever.

    The port is over upstream's Python model of its own C++
    (`llama.cpp` `scripts/moe-cache-tune.py`, `class ClassLRU`), not over
    the C++, and it is checked against upstream's file miss for miss by
    `test_expert_policy_replay.py`.

    `layers` is the set of layers sharing one slot pool and one class-LRU
    structure, which is upstream's "group". Upstream groups layers that
    share a device and an expert tensor layout; one layer is the degenerate
    group, and this engine's per-layer slot cache is the shape one group
    takes. `n_slots` is the pool size.
    """

    N_CLASS = 8
    CRF_HALF_LIFE = 128.0  # tokens

    def __init__(self, layers, n_expert, n_slots):
        self.layers = list(layers)
        self.n_expert = n_expert
        self.n_slots = n_slots
        self.slot_map = {il: [n_slots] * n_expert for il in self.layers}
        self.key_of = [-1] * n_slots
        self.prev = [s - 1 for s in range(n_slots)]
        self.next = [s + 1 if s + 1 < n_slots else -1 for s in range(n_slots)]
        self.head = [0] + [-1] * (self.N_CLASS - 1)
        self.tail = [n_slots - 1] + [-1] * (self.N_CLASS - 1)
        self.list_of = [0] * n_slots
        self.n_filled = 0
        self.crf = {}       # key -> CRF, 0 before the first use
        self.last_use = {}  # key -> layer clock at the last use
        self.clock = {il: 0 for il in self.layers}
        self.seen = [0] * n_expert
        self.seen_gen = 0

    def move(self, s, c):
        frm = self.list_of[s]
        if frm == c and s == self.tail[frm]:
            return
        prev, nxt, head, tail = self.prev, self.next, self.head, self.tail
        if prev[s] >= 0:
            nxt[prev[s]] = nxt[s]
        else:
            head[frm] = nxt[s]
        if nxt[s] >= 0:
            prev[nxt[s]] = prev[s]
        else:
            tail[frm] = prev[s]
        prev[s] = tail[c]
        nxt[s] = -1
        if tail[c] >= 0:
            nxt[tail[c]] = s
        else:
            head[c] = s
        tail[c] = s
        self.list_of[s] = c

    def class_of(self, key):
        return min(self.N_CLASS - 1, int(f32(math.log2(self.crf[key]))))

    def decayed_crf(self, il, key):
        crf = self.crf.get(key, 0.0)
        if crf == 0.0:
            return 0.0
        x = f32(f32(-(self.clock[il] - self.last_use[key])) / self.CRF_HALF_LIFE)
        return f32(crf * f32(2.0 ** x))

    def use(self, il, key):
        self.crf[key] = f32(self.decayed_crf(il, key) + 1.0)
        self.last_use[key] = self.clock[il]

    def is_selected(self, il, key):
        return (key >= 0 and key // self.n_expert == il
                and self.seen[key % self.n_expert] == self.seen_gen)

    def victim(self, il):
        res, res_score = -1, -1.0
        for c in range(self.N_CLASS):
            s = self.head[c]
            while s >= 0 and self.is_selected(il, self.key_of[s]):
                s = self.next[s]
            if s < 0:
                continue
            key = self.key_of[s]
            if key < 0:
                return s  # unused slot
            score = math.ldexp(
                float(self.clock[key // self.n_expert] - self.last_use[key]), -c)
            if score > res_score:
                res, res_score = s, score
        if res < 0:
            raise RuntimeError("no MoE cache victim")
        return res

    def plan(self, il, ids):
        """One plan for one layer. Returns the number of misses."""
        self.seen_gen += 1
        seen, gen = self.seen, self.seen_gen
        uniq = []
        for e in ids:
            if seen[e] != gen:
                seen[e] = gen
                uniq.append(e)
        if len(uniq) > self.n_slots:
            raise RuntimeError(
                f"layer {il}: {len(uniq)} experts for {self.n_slots} slots")

        slots = self.slot_map[il]
        n_slots = self.n_slots
        misses = []
        for e in uniq:
            key = il * self.n_expert + e
            self.use(il, key)
            if slots[e] < n_slots:
                self.move(slots[e], self.class_of(key))
            else:
                misses.append(e)

        misses.sort()
        for e in misses:
            s = self.victim(il)
            key = self.key_of[s]
            if key >= 0:
                self.slot_map[key // self.n_expert][key % self.n_expert] = n_slots
            else:
                self.n_filled += 1
            key = il * self.n_expert + e
            self.key_of[s] = key
            slots[e] = s
            self.move(s, self.class_of(key))
        self.clock[il] += 1  # one token per plan in a decode-step replay
        return len(misses)


class ClassLruPerLayer:
    """One [`ClassLru`] per layer, each with its own slots.

    This is the placement this engine's per-layer slot cache can express,
    and the shape the engine's own policy uses.
    """

    name = "classlru"

    def __init__(self, layer, slots, num_experts):
        self.layer = layer
        self.cache = ClassLru([layer], num_experts, slots)

    def plan(self, group, now):
        return self.cache.plan(self.layer, list(group))


class ClassLruPool:
    """One [`ClassLru`] shared by every layer, upstream's group semantics.

    The replay keys a pool by (layer, expert), so the layer index comes
    from the key rather than from `now`.
    """

    name = "pool classlru"

    def __init__(self, slots, num_experts, layer_count):
        self.cache = ClassLru(range(layer_count), num_experts, slots * layer_count)

    def plan(self, group, now):
        layer = group[0][0]
        return self.cache.plan(layer, [e for (_, e) in group])


class AdmitLfu:
    """Cumulative-count LFU that admits a miss only past a margin.

    See the module docstring's `admit:` entry. `resident` never holds more
    than `slots - bounce` keys.
    """

    def __init__(self, slots, margin, bounce):
        if not 0 <= bounce < slots:
            raise ValueError(f"bounce {bounce} must be in [0, {slots})")
        self.capacity = slots - bounce
        self.margin = margin
        self.bounce = bounce
        self.resident = set()
        self.count = {}
        self.last_use = {}

    def plan(self, keys, now):
        if len(keys) > self.capacity + self.bounce:
            raise RuntimeError(f"{len(keys)} requested, too few slots")
        wanted = set(keys)
        misses = [k for k in keys if k not in self.resident]
        for k in keys:
            self.count[k] = self.count.get(k, 0) + 1
        bounced = []
        # Most used first, so a free slot or a cheap victim goes to it.
        for k in sorted(misses, key=lambda k: -self.count[k]):
            if len(self.resident) < self.capacity:
                self.resident.add(k)
                continue
            victim = self._victim(wanted)
            if victim is not None and self.count[k] - self.count[victim] >= self.margin:
                self._swap(victim, k)
            else:
                bounced.append(k)
        # Every requested expert needs a slot somewhere for the dispatch.
        while len(bounced) > self.bounce:
            self._swap(self._victim(wanted), bounced.pop(0))
        for k in keys:
            self.last_use[k] = now
        return len(misses)

    def _victim(self, wanted):
        return min(
            (k for k in self.resident if k not in wanted),
            key=lambda k: (self.count[k], self.last_use.get(k, 0), k),
            default=None,
        )

    def _swap(self, victim, key):
        self.resident.remove(victim)
        self.resident.add(key)


def parse_admit(spec):
    """`admit:MARGIN[,bounce=N]` into `(margin, bounce)`."""
    if not spec.startswith("admit:"):
        raise ValueError(f"unknown arm {spec!r}: expected admit:MARGIN[,bounce=N]")
    margin, _, rest = spec[len("admit:"):].partition(",")
    bounce = 2
    if rest:
        key, _, value = rest.partition("=")
        if key != "bounce":
            raise ValueError(f"unknown option {rest!r} in {spec!r}")
        bounce = int(value)
    return float(margin), bounce


def parse_keep(spec, top_k):
    """`J[,R]` into `(j, r)`, `r` None when absent."""
    parts = [int(p) for p in spec.split(",")]
    if len(parts) not in (1, 2):
        raise ValueError(f"--keep takes J or J,R, got {spec!r}")
    j, r = parts[0], parts[1] if len(parts) == 2 else None
    if not 1 <= j <= top_k or (r is not None and not 1 <= r <= j):
        raise ValueError(f"--keep {spec}: need 1 <= R <= J <= top_k {top_k}")
    return j, r


def lossy_replay(captures, steps, slots, num_experts, skips, choose):
    """A lossy routing policy through the engine's LFU, beside full routing.

    `choose(c, p, layer, group, resident)` returns the experts a DECODE pass
    uses instead of `group` (the router's own top-k, rank order), given the
    set resident in the policy's own cache. Prefill passes (before the skip)
    route in full in both caches, as the engine's batched prefill would.
    The policy's cache evolves under its own choices, so a choice changes
    what later passes find resident. `dropped_mass` is the share of the
    router's own gate weight on experts the policy did not use.
    """
    full, lossy = {}, {}
    reads = full_reads = samples = 0
    dropped_mass = 0.0
    have_weights = all(cap.get("weights") for cap in captures)
    tokens, dropped_tokens = set(), set()
    for c, p, layer, group in steps:
        if layer not in full:
            full[layer] = ExpertCache(slots, num_experts)
            lossy[layer] = ExpertCache(slots, num_experts)
        decode = p >= skips[c]
        used = list(group)
        if decode:
            used = choose(c, p, layer, group, set(lossy[layer].slot_expert))
        misses = len(lossy[layer].plan(used)[1])
        base = len(full[layer].plan(group)[1])
        if not decode:
            continue
        reads += misses
        full_reads += base
        samples += 1
        tokens.add((c, p))
        if set(group) - set(used):
            dropped_tokens.add((c, p))
        if have_weights:
            weights = [abs(w) for w in captures[c]["weights"][layer][p]]
            total = sum(weights)
            if total > 0:
                dropped_mass += sum(
                    w for e, w in zip(group, weights) if e not in used) / total
    return {
        "reads": reads,
        "full_reads": full_reads,
        "reads_avoided": (full_reads - reads) / full_reads if full_reads else 0.0,
        "dropped_mass": dropped_mass / samples if have_weights and samples else None,
        "tokens_with_drop": len(dropped_tokens) / len(tokens) if tokens else 0.0,
    }


def keep_replay(captures, steps, slots, num_experts, j, r, skips):
    """Lossy keep-J[,R] through the engine's LFU, beside full routing."""
    first_layer = min(captures[0]["routed"])

    def choose(c, p, layer, group, resident):
        pred = captures[c].get("pred", {}).get(layer, [])
        announced = set(pred[p]) if p < len(pred) else set()
        used = []
        for rank, expert in enumerate(group):
            if rank < j:
                narrowed = (r is not None and rank >= r - 1
                            and layer != first_layer)
                keep = (not narrowed or expert in resident
                        or expert in announced)
            else:
                keep = expert in resident
            if keep:
                used.append(expert)
        return used

    return lossy_replay(captures, steps, slots, num_experts, skips, choose)


def drop_cold_replay(captures, steps, slots, num_experts, f, skips):
    """BigMoeOnEdge's `--drop-cold-experts F`, priced on a trace.

    A routed expert is skipped when it is NOT resident and its share of the
    pass's gate weight is below `F / top_k` (F of the uniform share). Rank 0
    is always kept: its share is at least uniform, so it only matters for
    F > 1, where a pass could otherwise route to nothing. Needs trace v2's
    `gate_weights`, since the threshold is a weight.
    """
    if not all(cap.get("weights") for cap in captures):
        raise ValueError("--drop-cold needs gate_weights (trace v2)")

    def choose(c, p, layer, group, resident):
        weights = [abs(w) for w in captures[c]["weights"][layer][p]]
        total = sum(weights)
        if total <= 0:
            return list(group)
        floor = f / len(group)
        return [e for rank, (e, w) in enumerate(zip(group, weights))
                if rank == 0 or e in resident or w / total >= floor]

    return lossy_replay(captures, steps, slots, num_experts, skips, choose)


def print_lossy(label, out, extra=""):
    mass = ("n/a (no gate_weights)" if out["dropped_mass"] is None
            else f"{100 * out['dropped_mass']:.2f}%")
    print(f"  {label:<16} LOSSY: reads {out['reads']} vs {out['full_reads']} "
          f"({100 * out['reads_avoided']:.1f}% avoided), dropped gate mass "
          f"{mass}, tokens with a drop {100 * out['tokens_with_drop']:.1f}%{extra}")


def parse_substitute(spec):
    """`L[:prob|:logit]` into `(l, scale)`."""
    value, _, scale = spec.partition(":")
    scale = scale or "prob"
    if scale not in ("prob", "logit"):
        raise ValueError(f"--substitute {spec}: scale must be prob or logit")
    lam = float(value)
    if not lam >= 0:
        raise ValueError(f"--substitute {spec}: L must be >= 0")
    return lam, scale


def substitute_choice(row, top_k, resident, lam, scale):
    """One pass's substituted selection, and whether it is truncated.

    `row` is (ids, logits, lse, min). Scores are the logits, or their
    softmax over every expert; resident experts gain `lam x range`. The
    top-k by (score desc, id asc) is the selection, the engine's tie rule.
    Truncated: an expert past the top-M scores at most the M-th, so if the
    M-th plus the bonus beats the k-th selected score, one could have won
    and the replay cannot tell. An exact tie is not flagged.
    """
    ids, logits, lse, lo = row
    if scale == "prob":
        scores = [math.exp(l - lse) for l in logits]
        spread = scores[0] - math.exp(lo - lse)
    else:
        scores = list(logits)
        spread = logits[0] - lo
    bonus = lam * spread
    ranked = sorted(
        ((sc + (bonus if e in resident else 0.0), e) for e, sc in zip(ids, scores)),
        key=lambda t: (-t[0], t[1]))
    chosen = ranked[:top_k]
    truncated = bonus > 0 and scores[-1] + bonus > chosen[-1][0]
    return [e for _, e in chosen], truncated


def substitute_replay(captures, steps, slots, num_experts, lam, scale, skips):
    """Cache-aware substitution, priced through the engine's LFU."""
    if not all(cap.get("topm") for cap in captures):
        raise ValueError("--substitute needs TURBOSPARK_ROUTER_TRACE_TOPM rows")
    top_k = captures[0]["top_k"]
    stats = {"substituted": 0, "slots": 0, "unscored": 0, "truncated": 0, "passes": 0}

    def choose(c, p, layer, group, resident):
        stats["passes"] += 1
        stats["slots"] += len(group)
        row = captures[c]["topm"][layer][p]
        if row is None:
            stats["unscored"] += 1
            return list(group)
        used, truncated = substitute_choice(row, top_k, resident, lam, scale)
        stats["truncated"] += truncated
        stats["substituted"] += len(set(used) - set(group))
        return used

    out = lossy_replay(captures, steps, slots, num_experts, skips, choose)
    passes_seen = stats["passes"] or 1
    out["substituted"] = stats["substituted"] / (stats["slots"] or 1)
    out["unscored"] = stats["unscored"] / passes_seen
    out["truncated"] = stats["truncated"] / passes_seen
    return out


def felt_wait(steps, rows, skips, layer_cost, felt_fraction):
    """Felt ms per counted token, per capture. `rows` is `replay`'s output
    for `steps`, in the same order."""
    ms, tokens = {}, {}
    for (c, p, layer, _), (_, _, _, missed) in zip(steps, rows):
        if p < skips[c]:
            continue
        ms[c] = ms.get(c, 0.0) + missed * layer_cost[layer] * felt_fraction
        tokens.setdefault(c, set()).add(p)
    return {c: ms[c] / len(tokens[c]) for c in ms}


def felt_verdict(base, arm, token_ms=None):
    """Per-capture felt gain, its mean and worst, the gate, and (with a
    measured baseline token time) the predicted throughput gain."""
    gains = [(base[c] - arm[c]) / base[c] if base[c] else 0.0 for c in sorted(base)]
    out = {
        "mean": sum(gains) / len(gains),
        "worst": min(gains),
        "gains": gains,
    }
    out["passes"] = out["mean"] >= 0.10 and out["worst"] >= -0.03
    if token_ms is not None:
        predicted = []
        for c in sorted(base):
            after = token_ms - (base[c] - arm[c])
            if after <= 0:
                raise ValueError(
                    f"--token-ms {token_ms} is below the felt wait saved; "
                    "the cost vector or the felt fraction is wrong")
            predicted.append(token_ms / after - 1.0)
        out["predicted_gain"] = sum(predicted) / len(predicted)
    return out


class Oracle(KeyedCache):
    """Belady: evict the key whose next request is farthest away."""

    name = "oracle"

    def __init__(self, capacity, uses):
        super().__init__(capacity)
        self.uses = uses

    def victim_key(self, key, now):
        times = self.uses[key]
        i = bisect.bisect_right(times, now)
        # Never requested again sorts first: that is the free eviction.
        return -(times[i] if i < len(times) else math.inf)


def load(path):
    with open(path, encoding="utf-8") as f:
        return from_capture(json.load(f), path)


def from_capture(capture, path):
    trace = capture.get("trace")
    if not trace:
        sys.exit(
            f"{path}: no `trace` block; re-run the capture with "
            "TURBOSPARK_ROUTER_TRACE=1 set alongside TURBOSPARK_ROUTER_HIST"
        )
    top_k, num_experts = capture["top_k"], capture["num_experts"]
    routed = {layer: passes(row, top_k) for layer, row in enumerate(trace) if row}
    if not routed:
        sys.exit(f"{path}: routes on no layer at all")
    # The histogram must be recomputable from the trace, as pilot_ceiling.py
    # requires; a capture whose halves disagree prices nothing.
    for layer, groups in routed.items():
        recomputed = [0] * num_experts
        for group in groups:
            if len(set(group)) != len(group):
                sys.exit(f"{path}: layer {layer} routes one expert twice in a pass")
            for expert in group:
                recomputed[expert] += 1
        if recomputed != capture["counts"][layer]:
            sys.exit(f"{path}: layer {layer}'s trace does not reproduce its counts")
    npass = min(len(g) for g in routed.values())
    out = {"path": path, "top_k": top_k, "num_experts": num_experts,
           "routed": routed, "npass": npass}
    # Trace v2 and the pilot probe. Both optional: an older capture has
    # neither and still replays every arm that does not need them.
    weights = capture.get("gate_weights")
    if weights:
        out["weights"] = {}
        for layer in routed:
            row = weights[layer]
            if len(row) != len(trace[layer]) or any(
                    type(w) not in (int, float) or not math.isfinite(w) for w in row):
                sys.exit(f"{path}: layer {layer}'s gate_weights do not match its trace")
            out["weights"][layer] = passes(row, top_k)
    if capture.get("pred"):
        out["pred"] = {layer: passes(capture["pred"][layer], top_k)
                       for layer in routed}
    if capture.get("topm"):
        out["topm"] = topm_rows(capture, routed, top_k, path)
    return out


def topm_rows(capture, routed, top_k, path):
    """`{layer: [row or None per pass]}`, row = (ids, logits, lse, min).

    A pass with no row (padded by the capture) is None. A row's first
    top_k ids must BE the trace's group, in order: the capture's own
    cross-check that the scores belong to the routing they sit beside.
    """
    m = capture["topm"]
    if type(m) is not int or m < top_k:
        sys.exit(f"{path}: topm {m!r} is below top_k {top_k}")
    out = {}
    for layer, groups in routed.items():
        ids = capture["topm_ids"][layer]
        logits = capture["topm_logits"][layer]
        lse = capture["topm_lse"][layer]
        lo = capture["topm_min"][layer]
        n = len(groups)
        if (len(ids), len(logits), len(lse), len(lo)) != (n * m, n * m, n, n):
            sys.exit(f"{path}: layer {layer}'s topm rows do not match its trace")
        rows = []
        for p, group in enumerate(groups):
            row_ids = ids[p * m:(p + 1) * m]
            row = logits[p * m:(p + 1) * m]
            if lse[p] is None:
                rows.append(None)
                continue
            if any(v is None for v in row) or lo[p] is None:
                sys.exit(f"{path}: layer {layer} pass {p} has a partial topm row")
            if list(row_ids[:top_k]) != list(group):
                sys.exit(f"{path}: layer {layer} pass {p}: topm does not lead with "
                         "the trace's selection")
            rows.append((row_ids, row, lse[p], lo[p]))
        out[layer] = rows
    return out


def schedule(captures):
    """The replay's request order: capture, then pass, then layer.

    Returns `(capture_index, pass_index, layer, group)` rows, one per layer
    step, in the order the engine issues them.
    """
    steps = []
    for c, cap in enumerate(captures):
        layers = sorted(cap["routed"])
        for p in range(cap["npass"]):
            for layer in layers:
                steps.append((c, p, layer, cap["routed"][layer][p]))
    return steps


def next_use_index(steps):
    uses = {}
    for t, (_, _, layer, group) in enumerate(steps):
        for expert in group:
            uses.setdefault((layer, expert), []).append(t)
    return uses


def replay(steps, per_layer_factory, pool=None):
    """Miss counts per capture for one arm.

    `per_layer_factory(layer)` builds one layer's cache; `pool`, when given,
    is a single cache every layer shares, keyed by (layer, expert).
    """
    caches = {}
    for t, (c, p, layer, group) in enumerate(steps):
        if pool is not None:
            cache, keys = pool, [(layer, e) for e in group]
        else:
            if layer not in caches:
                caches[layer] = per_layer_factory(layer)
            cache, keys = caches[layer], list(group)
        missed = cache.plan(keys, t)
        yield c, p, len(group), missed


def tally(rows, skips):
    """Sum requests and misses per capture over the passes not skipped."""
    out = {}
    for c, p, requested, missed in rows:
        if p < skips[c]:
            continue
        req, mis = out.get(c, (0, 0))
        out[c] = (req + requested, mis + missed)
    return out


def arms(steps, slots, num_experts, layer_count, half_lives, admits=()):
    uses = next_use_index(steps)
    per_layer_uses = {}
    for (layer, expert), times in uses.items():
        per_layer_uses.setdefault(layer, {})[expert] = times
    yield "lfu (engine)", replay(steps, lambda layer: EngineLfu(slots, num_experts))
    yield "lru", replay(steps, lambda layer: Lru(slots))
    for h in half_lives:
        yield f"lfu-decay h={h}", replay(steps, lambda layer, h=h: DecayedLfu(slots, h))
    yield "classlru", replay(steps, lambda layer: ClassLruPerLayer(layer, slots, num_experts))
    for margin, bounce in admits:
        yield (f"admit:{margin:g},bounce={bounce}",
               replay(steps, lambda layer, m=margin, b=bounce: AdmitLfu(slots, m, b)))
    yield "oracle", replay(steps, lambda layer: Oracle(slots, per_layer_uses[layer]))
    yield "pool lru", replay(steps, None, pool=Lru(slots * layer_count))
    yield "pool classlru", replay(steps, None, pool=ClassLruPool(slots, num_experts, layer_count))
    yield "pool oracle", replay(steps, None, pool=Oracle(slots * layer_count, uses))


def compulsory(steps, skips):
    seen = set()
    out = {}
    for c, p, layer, group in steps:
        for expert in group:
            key = (layer, expert)
            if key not in seen:
                seen.add(key)
                if p >= skips[c]:
                    out[c] = out.get(c, 0) + 1
    return out


def f32(x):
    """Round a float through float32, as upstream's simulator does.

    Upstream models its own C++ `float` scores, and the class boundaries
    are `floor(log2f(crf))`, so the float32 rounding is part of the
    policy's decisions rather than a detail of the port.
    """
    return struct.unpack("<f", struct.pack("<f", x))[0]


def parse_list(text, cast):
    return [cast(x) for x in text.split(",") if x.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("captures", nargs="+", help="JSON written by TURBOSPARK_ROUTER_HIST")
    ap.add_argument("--slots", default="16,32",
                    help="comma-separated slot counts per layer (default 16,32)")
    ap.add_argument("--skip", default="0",
                    help="leading passes per capture to leave out of the statistics "
                         "while still warming the caches (one value for all, or one "
                         "per capture); the prompt token count reads decode alone")
    ap.add_argument("--half-life", default="64,256",
                    help="decayed-LFU half-lives in passes (default 64,256)")
    ap.add_argument("--arm", action="append", default=[],
                    help="extra arm, admit:MARGIN[,bounce=N]; repeatable")
    ap.add_argument("--keep", action="append", default=[],
                    help="lossy J[,R] keep arm; repeatable")
    ap.add_argument("--drop-cold", action="append", default=[], type=float,
                    help="lossy cold-drop arm, F of the uniform share; repeatable")
    ap.add_argument("--substitute", action="append", default=[],
                    help="lossy substitution arm, L[:prob|:logit]; repeatable")
    ap.add_argument("--felt-fraction", type=float,
                    help="share of a miss's read time that decode waits for")
    ap.add_argument("--layer-cost",
                    help="ms per miss: one value, or one per routed layer")
    ap.add_argument("--token-ms", type=float,
                    help="measured baseline decode ms per token")
    args = ap.parse_args()
    try:
        admits = [parse_admit(a) for a in args.arm]
    except ValueError as error:
        ap.error(str(error))
    try:
        substitutes = [parse_substitute(x) for x in args.substitute]
    except ValueError as error:
        ap.error(str(error))
    if any(not f > 0 for f in args.drop_cold):
        ap.error("--drop-cold F must be positive")
    if args.felt_fraction is not None and not 0 < args.felt_fraction <= 1:
        ap.error("--felt-fraction must be in (0, 1]")
    if args.token_ms is not None and not args.layer_cost:
        ap.error("--token-ms needs --layer-cost in ms per miss")
    felt = args.felt_fraction is not None or args.layer_cost is not None

    captures = [load(p) for p in args.captures]
    first = captures[0]
    for cap in captures[1:]:
        if (cap["top_k"], cap["num_experts"], sorted(cap["routed"])) != (
                first["top_k"], first["num_experts"], sorted(first["routed"])):
            sys.exit(f"{cap['path']}: top_k, expert count or routed layers differ "
                     f"from {first['path']}; these are not one install")
    skips = parse_list(args.skip, int)
    if len(skips) == 1:
        skips = skips * len(captures)
    if len(skips) != len(captures):
        sys.exit(f"--skip names {len(skips)} values for {len(captures)} captures")
    for cap, skip in zip(captures, skips):
        if skip >= cap["npass"]:
            sys.exit(f"{cap['path']}: --skip {skip} leaves no passes of {cap['npass']}")

    if args.drop_cold and not all(cap.get("weights") for cap in captures):
        sys.exit("--drop-cold needs gate_weights: re-capture with trace v2")
    if substitutes and not all(cap.get("topm") for cap in captures):
        sys.exit("--substitute needs a capture taken with TURBOSPARK_ROUTER_TRACE_TOPM=M")
    steps = schedule(captures)
    layer_count = len(first["routed"])
    top_k = first["top_k"]
    print(f"routed layers {layer_count}, top_k {top_k}, experts {first['num_experts']}")
    for c, (cap, skip) in enumerate(zip(captures, skips)):
        print(f"  #{c + 1} {cap['path']}: {cap['npass']} passes, analysing from {skip}")
    floor = compulsory(steps, skips)
    routed_layers = sorted(first["routed"])
    try:
        keeps = [parse_keep(k, top_k) for k in args.keep]
    except ValueError as error:
        sys.exit(str(error))
    cost = parse_list(args.layer_cost or "1", float)
    if len(cost) == 1:
        cost = cost * layer_count
    if len(cost) != layer_count:
        sys.exit(f"--layer-cost names {len(cost)} values for {layer_count} routed layers")
    layer_cost = dict(zip(routed_layers, cost))
    felt_fraction = 1.0 if args.felt_fraction is None else args.felt_fraction

    labels = [f"#{c + 1}" for c in range(len(captures))]
    for slots in parse_list(args.slots, int):
        if slots < top_k:
            sys.exit(f"--slots {slots} is below top_k {top_k}; the engine refuses it")
        print()
        print(f"slots {slots} per layer (pool: {slots * layer_count} shared)")
        header = "  ".join(f"{l:>7}" for l in labels)
        print(f"  {'arm':<16} {header}  {'all':>7}  misses/layer/pass")
        results = {}
        waits = {}
        for _, bounce in admits:
            if bounce >= slots or top_k > slots:
                sys.exit(f"bounce={bounce} leaves no resident slot of {slots}")
        for name, rows in arms(steps, slots, first["num_experts"], layer_count,
                               parse_list(args.half_life, int), admits):
            rows = list(rows)
            if felt:
                waits[name] = felt_wait(steps, rows, skips, layer_cost, felt_fraction)
            per = tally(rows, skips)
            results[name] = per
            req = sum(r for r, _ in per.values())
            mis = sum(m for _, m in per.values())
            passes_counted = sum(cap["npass"] - s for cap, s in zip(captures, skips))
            cells = "  ".join(
                f"{100.0 * (per[c][0] - per[c][1]) / per[c][0]:6.1f}%"
                for c in range(len(captures)))
            print(f"  {name:<16} {cells}  {100.0 * (req - mis) / req:6.1f}%  "
                  f"{mis / (layer_count * passes_counted):.2f}")
        req_all = sum(r for r, _ in results["lru"].values())
        floor_all = sum(floor.values())
        print(f"  {'compulsory':<16} {'':>{9 * len(captures) - 2}}  "
              f"{100.0 * (req_all - floor_all) / req_all:6.1f}%  (no policy beats this)")

        for j, r in keeps:
            out = keep_replay(captures, steps, slots, first["num_experts"], j, r, skips)
            label = f"keep {j}" if r is None else f"keep {j},{r}"
            print_lossy(label, out)
            if r is not None and not all(cap.get("pred") for cap in captures):
                print("                   no `pred` rows: nothing counts as announced")
        for f in args.drop_cold:
            out = drop_cold_replay(captures, steps, slots, first["num_experts"], f, skips)
            print_lossy(f"drop-cold {f:g}", out)
        for lam, scale in substitutes:
            out = substitute_replay(captures, steps, slots, first["num_experts"],
                                    lam, scale, skips)
            print_lossy(f"substitute {lam:g}:{scale}", out,
                        f", slots substituted {100 * out['substituted']:.1f}%, "
                        f"unscored passes {100 * out['unscored']:.1f}%, "
                        f"truncated {100 * out['truncated']:.1f}%")
        if felt:
            print(f"  felt wait, ms/token per capture (felt fraction {felt_fraction:g}"
                  f"{'' if args.layer_cost else ', cost in misses, not ms'})")
            base = waits["lfu (engine)"]
            for name, arm in waits.items():
                try:
                    v = felt_verdict(base, arm, args.token_ms)
                except ValueError as error:
                    sys.exit(str(error))
                cells = "  ".join(f"{arm[c]:8.3f}" for c in sorted(arm))
                tail = ("" if args.token_ms is None
                        else f"  predicted_gain {v['predicted_gain']:+.4f}")
                print(f"  {name:<22} {cells}  gain mean {100 * v['mean']:+6.1f}% "
                      f"worst {100 * v['worst']:+6.1f}%  "
                      f"gate {'PASS' if v['passes'] else 'no'}{tail}")

        # The oracle's defining property. If any online arm misses less, the
        # replay is wrong and none of these rows should be read.
        def total(name):
            return sum(m for _, m in results[name].values())
        for name in results:
            bound = "pool oracle" if name.startswith("pool") else "oracle"
            if total(name) < total(bound):
                sys.exit(f"inconsistent replay: {name} missed {total(name)} < "
                         f"{bound} {total(bound)}")
            if total(name) < floor_all:
                sys.exit(f"inconsistent replay: {name} beat the compulsory floor")
    print()
    print("A replay is not a performance result: hit rate and predicted felt wait "
          "only decide what earns a live A/B.")
    print("Pool rows hold the same bytes as per-layer rows only if every layer's "
          "expert stride is equal.")


if __name__ == "__main__":
    main()
