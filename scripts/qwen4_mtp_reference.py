#!/usr/bin/env python3
"""Independent numpy oracle for the Qwen4-35B-A3B (llama.cpp arch qwen4exp) MTP head.

Written from llama.cpp at commit 321f8bba09dd4a305606f23f4f4318e45c57ebde and the
GGUF bytes only. It does not read the TurboSpark runtime. Line numbers below refer
to that commit.

Run (no global installs; -I keeps the interpreter from importing stray modules):

    uv run --with gguf --with numpy python -I scripts/qwen4_mtp_reference.py \
        --gguf ~/models/qwen4-mtp/mtp-Qwen4-35B-A3B-Q8_0.gguf --dir CASE_DIR \
        [--output-gguf PATH] [--dump-intermediates] [--f16-cache] \
        [--compute-dtype float64|float32]

CASE_DIR holds inputs.json {"positions": [...], "tokens": [...]}, h.f32 [N][8192]
and e.f32 [N][2048]. Outputs go to the same dir: out_res.f32 [N][8192],
out_norm.f32 [N][2048], logits_top.json (with --output-gguf), and
intermediates/ (with --dump-intermediates). --self-test runs the built-in checks.

Position convention (what positions[i] means)
---------------------------------------------
positions[i] is the position of the token whose embedding is e[i]. The head
layer's rope (q, k, indexer q) and its KV / indexer cell use exactly that
position. h[i] is the trunk residual at positions[i] - 1 (or, for a chained
step, the head's own out_res of the previous step).
  - src/models/qwen4exp.cpp:639 inp_pos = build_inp_pos() of the MTP ubatch,
    used by build_layer_attn at :658, rope at :1069-1070 and indexer q at :880.
  - common/speculative.cpp:1947 "pair (h_p, x_{p+1}) at MTP pos p+1".
    Catch-up: :2157 batch.add(t.id, t.pos[0], ...) pairs token k (own position)
    with target h row k - 1 (:2167), or pending_h for the first token.
  - Draft step 0: :2278 batch.add(dp.id_last, dp.pos0, ...) with pending_h, and
    tools/server/server-context.cpp:3893 sets pos0 = prompt.tokens.pos_next(),
    the position of the sampled token id_last.
  - Draft step i+1: :2382 batch.add(id, dp.pos0 + i + 1, ...) with h_row = the
    head's own h_nextn row (:2326), i.e. out_res here.
Text tokens get M-RoPE positions [p, p, p, 0] (src/llama-batch.cpp:211-214).
With rope.dimension_sections [11,11,10,0] and n_rot 64 every rotated pair takes
its angle from t, h or w (ggml-cpu/ops.cpp:6387-6396), all equal p, so IMROPE is
plain NEOX rope at p on the first 64 dims of each head. Pooled indexer keys are
rotated at the position of the block's first member: memory-hybrid-idx.cpp:858-862
writes [p, ext.y, ext.x, p], and ext.y = ext.x = p for text cells
(llama-kv-cache.cpp:1192-1194 with n_pos 4, so is_pos_2d()).
Cache semantics: a step at position p first drops cached cells with pos >= p
(the llama_memory_seq_rm(p, -1) the drivers issue before re-decoding a region),
then appends its own cell. Monotonic positions are a plain append.

Constants (GGUF metadata unless noted)
--------------------------------------
  rms eps 1e-6 (qwen4exp.attention.layer_norm_rms_epsilon, read via :29) for every
    RMSNorm: hnorm, enorm, hc grouped norms (:375), q/k norms (:1046, :1056),
    indexer q/k norms (:863, :879). RMS = x / sqrt(mean(x^2) + eps) (ops.cpp:4263-4270).
  hc = 4 (hyper_connection.count), hc low rank = 256 (:46). No sinkhorn in qwen4exp.
  hc mix down/inject scale 1/hc (:386, :391), combine weight 2*sigmoid(inject) (:439-440).
  n_head 16, n_head_kv 2 (GQA, q head h reads kv head h // 8), head_dim 256.
  kq_scale = 1/sqrt(256) since attention.scale is absent (:1076).
  rope: n_rot 64 (rope.dimension_count), freq_base 1e7, freq_scale 1, ext_factor 0,
    attn_factor 1 (no rope scaling keys; llama-context.cpp:264-278).
  indexer: 4 heads, key 128, top_k 2048, compress ratio (kpool) 4 (:56-79),
    head weight 1/sqrt(128) on relu(q.k) (:885, ops.cpp lightning_indexer).
  MoE: 256 experts, top 8, softmax gating, norm_w true (:1243-1254), sum clamped
    to >= 6.103515625e-5 (llama-graph.cpp, no expert_weights_norm_eps key),
    expert_weights_scale absent (0 -> not applied), no swiglu clamp, no groups.
  shared expert: SwiGLU, gated by sigmoid(ffn_gate_inp_shexp . x) (:1258-1278).

hc_mix (src/models/qwen4exp.cpp:361-428), x is [hc][2048]:
    xn[s]   = rms(x[s]) * w_norm[s]                 # grouped norm, one RMS per stream
    li      = (W_down_inject @ flat(xn)) / hc       # 260 rows: 256 down, then 4 inject
    lo, inj = li[:256], li[256:]
    gate    = W_up @ silu(lo)                       # [hc*2048]
    cur     = mean_s(xn[s] * sigmoid(gate[s]))      # [2048]
hc_combine (:430-458): res[s] += block_out * 2*sigmoid(inj[s])
The head mixer (:673-676) is hc_mix with W_down only (no inject).

QSA (:825-960, llama-memory-hybrid-idx.cpp:388-1003), "by order" mode:
cells are grouped into consecutive blocks of 4 in sequence order from the first
cached cell. A token at rank r sees the min(n_blocks, (r+1)//4) complete blocks
plus the (r+1) % 4 tail cells r, r-1, ... Each block key is
rope(rms(mean of the 4 raw indexer keys) * k_norm, pos of first member); the raw
key gets no norm and no rope. score = sum_h relu(q_h . key) / sqrt(128). The top
min(n_pool_padded, 2048/4) blocks by score are kept, n_pool_padded =
max(64, pad64(n_blocks + 1)) (kpool_pad). Attention runs over the kept blocks'
cells plus the tail; no separate causal mask (:896-897).
"""

import argparse
import json
import os
import sys

import numpy as np

try:
    from gguf import GGUFReader
    from gguf.quants import dequantize
except ImportError:  # pragma: no cover
    sys.exit("needs the gguf package: uv run --with gguf --with numpy python -I ...")

N_EMBD = 2048
HC = 4
HC_DIM = HC * N_EMBD
HC_LR = 256
N_HEAD = 16
N_HEAD_KV = 2
HEAD_DIM = 256
N_ROT = 64
ROPE_BASE = 1.0e7
IDX_HEADS = 4
IDX_DIM = 128
IDX_TOP_K = 2048
KPOOL = 4
N_EXPERT = 256
N_EXPERT_USED = 8
EPS = np.float32(1e-6)
MOE_SUM_CLAMP = 6.103515625e-5
BLK = "blk.40."


def meta(reader, key):
    f = reader.fields[key]
    v = f.contents()
    return v


def check_metadata(r):
    # fail loudly if the file disagrees with the constants this oracle hardcodes
    want = {
        "qwen4exp.embedding_length": N_EMBD,
        "qwen4exp.hyper_connection.count": HC,
        "qwen4exp.hyper_connection.low_rank": HC_LR,
        "qwen4exp.attention.head_count": N_HEAD,
        "qwen4exp.attention.head_count_kv": N_HEAD_KV,
        "qwen4exp.attention.key_length": HEAD_DIM,
        "qwen4exp.attention.value_length": HEAD_DIM,
        "qwen4exp.rope.dimension_count": N_ROT,
        "qwen4exp.attention.indexer.head_count": IDX_HEADS,
        "qwen4exp.attention.indexer.key_length": IDX_DIM,
        "qwen4exp.attention.indexer.top_k": IDX_TOP_K,
        "qwen4exp.expert_count": N_EXPERT,
        "qwen4exp.expert_used_count": N_EXPERT_USED,
        "qwen4exp.nextn_predict_layers": 1,
        "qwen4exp.block_count": 41,
    }
    for k, v in want.items():
        got = meta(r, k)
        if got != v:
            raise SystemExit("metadata %s = %r, oracle expects %r" % (k, got, v))
    if list(meta(r, "qwen4exp.rope.dimension_sections")) != [11, 11, 10, 0]:
        raise SystemExit("unexpected rope.dimension_sections")
    if float(meta(r, "qwen4exp.rope.freq_base")) != ROPE_BASE:
        raise SystemExit("unexpected rope.freq_base")
    if np.float32(meta(r, "qwen4exp.attention.layer_norm_rms_epsilon")) != EPS:
        raise SystemExit("unexpected rms eps")
    if int(meta(r, "qwen4exp.attention.compress_ratios")[40]) != KPOOL:
        raise SystemExit("unexpected compress ratio for the head layer")
    # keys that would change the math if present
    for k in ("qwen4exp.attention.scale", "qwen4exp.expert_weights_scale",
              "qwen4exp.expert_weights_norm", "qwen4exp.expert_group_count",
              "qwen4exp.rope.scaling.type", "qwen4exp.rope.scaling.factor",
              "qwen4exp.expert_gating_func"):
        if k in r.fields:
            raise SystemExit("unhandled metadata key present: %s" % k)


class Weights:
    def __init__(self, path, dtype):
        self.r = GGUFReader(path)
        self.t = {t.name: t for t in self.r.tensors}
        self.dtype = dtype
        self.cache = {}

    def raw(self, name):
        return self.t[name]

    def get(self, name, shape=None):
        if name not in self.cache:
            t = self.t[name]
            a = dequantize(t.data, t.tensor_type).astype(np.float32)
            if shape is not None:
                a = a.reshape(shape)
            self.cache[name] = a.astype(self.dtype)
        return self.cache[name]

    def expert(self, name, e):
        # dequantize one expert slice only: all 256 at f64 would be ~6 GB
        t = self.t[name]
        return dequantize(np.asarray(t.data[e]), t.tensor_type).astype(np.float32).astype(self.dtype)


def rms(x, w, axis=-1):
    # ggml_rms_norm: f64 sum of squares, then mean + eps in f32 (ops.cpp:4263-4270)
    x = np.asarray(x)
    ms = np.mean(x.astype(np.float64) ** 2, axis=axis, keepdims=True)
    scale = 1.0 / np.sqrt(ms + np.float64(EPS))
    y = (x * scale).astype(x.dtype)
    return y * w if w is not None else y


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def rope_neox(x, pos):
    """IMROPE with all sections at p == NEOX on the first N_ROT dims (see header)."""
    x = x.copy()
    half = N_ROT // 2
    # theta_i = p * base^(-2i/n_rot), theta_scale = base^(-2/n_dims) (ops.cpp:6501)
    inv = np.power(np.float64(ROPE_BASE), -2.0 * np.arange(half, dtype=np.float64) / N_ROT)
    ang = np.float64(pos) * inv
    c = np.cos(ang).astype(x.dtype)
    s = np.sin(ang).astype(x.dtype)
    x0 = x[..., :half].copy()
    x1 = x[..., half:N_ROT].copy()
    x[..., :half] = x0 * c - x1 * s
    x[..., half:N_ROT] = x0 * s + x1 * c
    return x


class HeadState:
    """The head layer's own KV and indexer caches, one cell per step."""

    def __init__(self):
        self.pos = []
        self.k = []      # [N_HEAD_KV][HEAD_DIM] after norm + rope
        self.v = []      # [N_HEAD_KV][HEAD_DIM]
        self.kraw = []   # [IDX_DIM] raw indexer key, no norm, no rope

    def truncate_from(self, p):
        keep = [i for i, q in enumerate(self.pos) if q < p]
        for name in ("pos", "k", "v", "kraw"):
            lst = getattr(self, name)
            setattr(self, name, [lst[i] for i in keep])

    def append(self, p, k, v, kraw):
        self.pos.append(p)
        self.k.append(k)
        self.v.append(v)
        self.kraw.append(kraw)
        order = np.argsort(np.asarray(self.pos), kind="stable")
        for name in ("pos", "k", "v", "kraw"):
            lst = getattr(self, name)
            setattr(self, name, [lst[i] for i in order])


class MtpHead:
    def __init__(self, w, f16_cache):
        self.w = w
        self.f16 = f16_cache
        dt = w.dtype
        g = w.get
        self.hnorm = g(BLK + "nextn.hnorm.weight")
        self.enorm = g(BLK + "nextn.enorm.weight")
        self.eh_proj = g(BLK + "nextn.eh_proj.weight")              # [2048][4096]
        self.mix = {}
        for kind in ("attn", "ffn"):
            self.mix[kind] = (
                g(BLK + "hc_%s_norm.weight" % kind, (HC, N_EMBD)),
                g(BLK + "hc_%s_down_inject.weight" % kind),           # [260][8192]
                g(BLK + "hc_%s_up.weight" % kind),                    # [8192][256]
            )
        self.head_mix = (
            g(BLK + "nextn.hc_head_norm.weight", (HC, N_EMBD)),
            g(BLK + "nextn.hc_head_down.weight"),                     # [256][8192]
            g(BLK + "nextn.hc_head_up.weight"),                       # [8192][256]
        )
        self.wq = g(BLK + "attn_q.weight")                            # [8192][2048]
        self.wk = g(BLK + "attn_k.weight")                            # [512][2048]
        self.wv = g(BLK + "attn_v.weight")
        self.wo = g(BLK + "attn_output.weight")                       # [2048][4096]
        self.q_norm = g(BLK + "attn_q_norm.weight")
        self.k_norm = g(BLK + "attn_k_norm.weight")
        self.iq = g(BLK + "indexer.q_proj.weight")                    # [512][2048]
        self.ik = g(BLK + "indexer.k_proj.weight")                    # [128][2048]
        self.iq_norm = g(BLK + "indexer.q_norm.weight")
        self.ik_norm = g(BLK + "indexer.k_norm.weight")
        self.router = g(BLK + "ffn_gate_inp.weight")                  # [256][2048]
        self.sh_gate_inp = g(BLK + "ffn_gate_inp_shexp.weight")       # [2048]
        self.sh_gate = g(BLK + "ffn_gate_shexp.weight")               # [512][2048]
        self.sh_up = g(BLK + "ffn_up_shexp.weight")
        self.sh_down = g(BLK + "ffn_down_shexp.weight")               # [2048][512]
        self.dt = dt
        self.state = HeadState()

    def cache_round(self, x):
        # llama.cpp's default cache type is F16 for K, V and the indexer rows
        return x.astype(np.float16).astype(self.dt) if self.f16 else x

    @staticmethod
    def hc_mix(x, w_norm, w_down, w_up, has_inject):
        xn = rms(x, w_norm)                                   # [HC][2048]
        li = (w_down @ xn.reshape(HC_DIM)) * (1.0 / HC)
        if has_inject:
            lo, inj = li[:HC_LR], li[HC_LR:HC_LR + HC]
        else:
            lo, inj = li, None
        gate = (w_up @ silu(lo)).reshape(HC, N_EMBD)
        cur = (xn * sigmoid(gate)).sum(axis=0) * (1.0 / HC)
        return cur, inj

    @staticmethod
    def hc_combine(res, block_out, inj):
        return res + block_out[None, :] * (2.0 * sigmoid(inj))[:, None]

    def qsa_select(self, rank, q_idx):
        """Cell indices (ranks) the token at `rank` attends to, and debug info."""
        st = self.state
        n_cells = rank + 1
        n_blocks_all = len(st.pos) // KPOOL
        nv = min(n_blocks_all, n_cells // KPOOL)
        n_tail = n_cells % KPOOL
        n_pool_padded = max(64, ((n_blocks_all + 1 + 63) // 64) * 64)
        n_top = min(n_pool_padded, IDX_TOP_K // KPOOL)
        scores = np.full(nv, -np.inf, dtype=np.float64)
        if nv > 0:
            raws = np.stack(st.kraw[: nv * KPOOL]).reshape(nv, KPOOL, IDX_DIM)
            # sum the members in order, then scale (qwen4exp.cpp:857-862)
            pooled = raws[:, 0]
            for i in range(1, KPOOL):
                pooled = pooled + raws[:, i]
            pooled = pooled * (1.0 / KPOOL)
            pooled = rms(pooled, self.ik_norm)
            keys = np.empty_like(pooled)
            for b in range(nv):
                keys[b] = rope_neox(pooled[b], st.pos[b * KPOOL])
            keys = self.cache_round(keys)
            qk = q_idx @ keys.T                                # [IDX_HEADS][nv]
            scores = (np.maximum(qk, 0.0) * (1.0 / np.sqrt(np.float64(IDX_DIM)))).sum(axis=0)
        if nv <= n_top:
            picked = np.arange(nv)
        else:
            # ggml_top_k returns an unordered set; ties are resolved by index here,
            # llama.cpp's tie order is not specified
            picked = np.sort(np.argsort(-scores, kind="stable")[:n_top])
        cells = []
        for b in picked:
            cells.extend(range(b * KPOOL, b * KPOOL + KPOOL))
        cells.extend(range(rank - n_tail + 1, rank + 1))
        info = {"n_blocks_visible": int(nv), "n_top_blocks": int(n_top), "n_tail": int(n_tail),
                "n_selected_cells": len(cells), "dense": bool(len(cells) == n_cells)}
        return np.asarray(sorted(cells), dtype=np.int64), info

    def attention(self, cur, pos, dump):
        st = self.state
        st.truncate_from(pos)
        qfull = (self.wq @ cur).reshape(N_HEAD, 2, HEAD_DIM)  # per head [q | gate]
        q = rms(qfull[:, 0], self.q_norm)
        gate = qfull[:, 1].reshape(N_HEAD * HEAD_DIM)
        k = rms((self.wk @ cur).reshape(N_HEAD_KV, HEAD_DIM), self.k_norm)
        v = (self.wv @ cur).reshape(N_HEAD_KV, HEAD_DIM)
        q = rope_neox(q, pos)
        k = rope_neox(k, pos)

        kraw = self.ik @ cur
        q_idx = rms((self.iq @ cur).reshape(IDX_HEADS, IDX_DIM), self.iq_norm)
        q_idx = rope_neox(q_idx, pos)

        st.append(pos, self.cache_round(k), self.cache_round(v), self.cache_round(kraw))
        rank = st.pos.index(pos)
        assert rank == len(st.pos) - 1
        sel, info = self.qsa_select(rank, q_idx)

        K = np.stack(st.k)[sel]                               # [n_sel][N_HEAD_KV][HEAD_DIM]
        V = np.stack(st.v)[sel]
        out = np.empty((N_HEAD, HEAD_DIM), dtype=self.dt)
        scale = 1.0 / np.sqrt(np.float64(HEAD_DIM))
        grp = N_HEAD // N_HEAD_KV
        for h in range(N_HEAD):
            kv = h // grp
            s = (K[:, kv] @ q[h]) * scale
            s = s - s.max()
            p = np.exp(s)
            p = p / p.sum()
            out[h] = p @ V[:, kv]
        pregate = out.reshape(N_HEAD * HEAD_DIM)
        attn = self.wo @ (pregate * sigmoid(gate))
        dump["attn_q_roped"] = q.reshape(-1)
        dump["attn_k_roped"] = k.reshape(-1)
        dump["attn_v"] = v.reshape(-1)
        dump["indexer_q_roped"] = q_idx.reshape(-1)
        dump["indexer_k_raw"] = kraw
        dump["attn_pregate"] = pregate
        dump["qsa"] = info
        return attn

    def ffn(self, x, dump):
        logits = self.router @ x
        l64 = logits.astype(np.float64)
        probs = np.exp(l64 - l64.max())
        probs = probs / probs.sum()
        ids = np.argsort(-probs, kind="stable")[:N_EXPERT_USED]
        wts = probs[ids]
        wsum = max(wts.sum(), MOE_SUM_CLAMP)
        wts_n = (wts / wsum).astype(self.dt)
        moe = np.zeros(N_EMBD, dtype=self.dt)
        for e, we in zip(ids, wts_n):
            gte = self.w.expert(BLK + "ffn_gate_exps.weight", int(e))   # [512][2048]
            upe = self.w.expert(BLK + "ffn_up_exps.weight", int(e))
            dne = self.w.expert(BLK + "ffn_down_exps.weight", int(e))   # [2048][512]
            moe = moe + (dne @ (silu(gte @ x) * (upe @ x))) * we
        sh = self.sh_down @ (silu(self.sh_gate @ x) * (self.sh_up @ x))
        sg = sigmoid(self.sh_gate_inp @ x)
        out = moe + sh * sg
        dump["router_logits"] = logits
        dump["router"] = {"ids": [int(i) for i in ids],
                          "probs": [float(p) for p in wts],
                          "weights": [float(p) for p in wts_n]}
        dump["moe_out"] = moe
        dump["shexp_gated"] = sh * sg
        dump["shexp_gate_sigmoid"] = np.asarray([sg], dtype=self.dt)
        return out

    def step(self, h, e, pos):
        dump = {}
        h = h.astype(self.dt)
        e = e.astype(self.dt)
        h_norm = rms(h, self.hnorm).reshape(HC, N_EMBD)       # one RMS over all 8192
        e_norm = rms(e, self.enorm)
        res = np.stack([self.eh_proj @ np.concatenate([e_norm, h_norm[s]]) for s in range(HC)])
        dump["mtp_hnorm"] = h_norm.reshape(-1)
        dump["mtp_enorm"] = e_norm
        dump["mtp_eh_proj"] = res.reshape(-1)

        cur, inj = self.hc_mix(res, *self.mix["attn"], has_inject=True)
        dump["attn_hc_mix_cur"] = cur
        dump["attn_hc_inject"] = inj
        attn = self.attention(cur, pos, dump)
        dump["attn_out"] = attn
        res = self.hc_combine(res, attn, inj)
        dump["res_after_attn"] = res.reshape(-1)

        cur, inj = self.hc_mix(res, *self.mix["ffn"], has_inject=True)
        dump["ffn_hc_mix_cur"] = cur
        dump["ffn_hc_inject"] = inj
        ffn = self.ffn(cur, dump)
        dump["ffn_out"] = ffn
        res = self.hc_combine(res, ffn, inj)

        out_norm, _ = self.hc_mix(res, *self.head_mix, has_inject=False)
        return res.reshape(HC_DIM), out_norm, dump


def top_logits(path, out_norm, k=20, chunk=16384):
    r = GGUFReader(path)
    t = next((t for t in r.tensors if t.name == "output.weight"), None)
    if t is None:
        raise SystemExit("no output.weight in %s" % path)
    n_vocab = int(t.shape[1])
    x = out_norm.astype(np.float32)
    best_v = np.full((x.shape[0], 0), -np.inf, dtype=np.float32)
    best_i = np.zeros((x.shape[0], 0), dtype=np.int64)
    for r0 in range(0, n_vocab, chunk):
        rows = dequantize(np.asarray(t.data[r0:r0 + chunk]), t.tensor_type).astype(np.float32)
        lg = (x.astype(np.float64) @ rows.astype(np.float64).T).astype(np.float32)
        best_v = np.concatenate([best_v, lg], axis=1)
        best_i = np.concatenate([best_i, np.broadcast_to(np.arange(r0, r0 + rows.shape[0]), lg.shape)], axis=1)
        o = np.argsort(-best_v, axis=1, kind="stable")[:, :k]
        best_v = np.take_along_axis(best_v, o, 1)
        best_i = np.take_along_axis(best_i, o, 1)
    return [{"ids": [int(i) for i in best_i[s]], "logits": [float(v) for v in best_v[s]]}
            for s in range(x.shape[0])]


def run(args):
    d = args.dir
    with open(os.path.join(d, "inputs.json")) as f:
        inp = json.load(f)
    positions = [int(p) for p in inp["positions"]]
    n = len(positions)
    h = np.fromfile(os.path.join(d, "h.f32"), dtype="<f4").reshape(n, HC_DIM)
    e = np.fromfile(os.path.join(d, "e.f32"), dtype="<f4").reshape(n, N_EMBD)
    dt = np.float64 if args.compute_dtype == "float64" else np.float32

    w = Weights(args.gguf, dt)
    check_metadata(w.r)
    head = MtpHead(w, args.f16_cache)

    out_res = np.zeros((n, HC_DIM), dtype=np.float32)
    out_norm = np.zeros((n, N_EMBD), dtype=np.float32)
    dumps = []
    for i in range(n):
        r, o, dump = head.step(h[i], e[i], positions[i])
        out_res[i] = r
        out_norm[i] = o
        dumps.append(dump)
    out_res.astype("<f4").tofile(os.path.join(d, "out_res.f32"))
    out_norm.astype("<f4").tofile(os.path.join(d, "out_norm.f32"))

    if args.dump_intermediates:
        idir = os.path.join(d, "intermediates")
        os.makedirs(idir, exist_ok=True)
        meta_out = {"positions": positions, "steps": []}
        for name in dumps[0]:
            if name in ("router", "qsa"):
                continue
            np.stack([np.asarray(x[name], dtype=np.float32).reshape(-1) for x in dumps]).astype("<f4").tofile(
                os.path.join(idir, name + ".f32"))
            meta_out.setdefault("arrays", {})[name] = [n, int(np.asarray(dumps[0][name]).size)]
        for x in dumps:
            meta_out["steps"].append({"router": x["router"], "qsa": x["qsa"]})
        with open(os.path.join(idir, "index.json"), "w") as f:
            json.dump(meta_out, f, indent=1)

    if args.output_gguf:
        top = top_logits(args.output_gguf, out_norm)
        with open(os.path.join(d, "logits_top.json"), "w") as f:
            json.dump({"positions": positions, "top": top}, f, indent=1)
    return out_res, out_norm


def self_test(args):
    import tempfile
    # (3) hand dequant of the first Q8_0 block: an f16 scale then 32 int8 quants
    r = GGUFReader(args.gguf)
    t = next(t for t in r.tensors if t.name == BLK + "attn_q.weight")
    blk = np.asarray(t.data).reshape(-1)[:34].tobytes()
    d = np.frombuffer(blk[:2], dtype="<f2")[0].astype(np.float32)
    qs = np.frombuffer(blk[2:34], dtype=np.int8).astype(np.float32)
    hand = d * qs
    lib = dequantize(np.asarray(t.data[0]), t.tensor_type).reshape(-1)[:32]
    ok3 = np.array_equal(hand, lib)
    print("check3 q8_0 first block: hand == gguf dequant:", ok3, "scale", float(d))

    rng = np.random.default_rng(1234)
    n = 8
    # realistic scale: trunk residual rows of RMS ~1-3, embedding rows of RMS ~0.02
    h = (rng.standard_normal((n, HC_DIM)) * 1.5).astype(np.float32)
    e = (rng.standard_normal((n, N_EMBD)) * 0.02).astype(np.float32)
    results = []
    for rep in range(2):
        with tempfile.TemporaryDirectory(dir=args.self_test_dir) as td:
            with open(os.path.join(td, "inputs.json"), "w") as f:
                json.dump({"positions": list(range(10, 10 + n)), "tokens": [0] * n}, f)
            h.astype("<f4").tofile(os.path.join(td, "h.f32"))
            e.astype("<f4").tofile(os.path.join(td, "e.f32"))
            a = argparse.Namespace(**vars(args))
            a.dir = td
            a.dump_intermediates = True
            res, nrm = run(a)
            with open(os.path.join(td, "intermediates", "index.json")) as f:
                idx = json.load(f)
            results.append((res, nrm, idx))
    res, nrm, idx = results[0]
    ok1 = bool(np.isfinite(res).all() and np.isfinite(nrm).all())
    print("check1 finite outputs:", ok1, "out_res rms", float(np.sqrt((res ** 2).mean())),
          "out_norm rms", float(np.sqrt((nrm ** 2).mean())))
    print("  qsa per step:", [s["qsa"]["dense"] for s in idx["steps"]],
          "router ids step0:", idx["steps"][0]["router"]["ids"])
    ok2 = bool(np.array_equal(results[0][0], results[1][0]) and np.array_equal(results[0][1], results[1][1]))
    print("check2 deterministic (bitwise):", ok2)
    if not (ok1 and ok2 and ok3):
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gguf", required=True, help="standalone MTP GGUF (blk.40.* tensors)")
    ap.add_argument("--dir", help="case dir with inputs.json, h.f32, e.f32")
    ap.add_argument("--output-gguf", help="GGUF holding output.weight, for logits_top.json")
    ap.add_argument("--dump-intermediates", action="store_true")
    ap.add_argument("--f16-cache", action="store_true",
                    help="round cached K, V and indexer keys through f16 like llama.cpp's default cache")
    ap.add_argument("--compute-dtype", choices=("float64", "float32"), default="float64")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--self-test-dir", default=None, help="scratch parent dir for --self-test")
    args = ap.parse_args()
    if args.self_test:
        self_test(args)
    elif args.dir:
        run(args)
    else:
        ap.error("--dir or --self-test is required")


if __name__ == "__main__":
    main()
