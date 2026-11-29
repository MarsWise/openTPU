"""Cactus Needle 3 (Cactus-Compute/needle3, Apache 2.0): the fp32 NumPy reference and the host's
weight folding for the device graph (needle3_graph.py). Ported from cactus/model/architecture.py
(github.com/cactus-compute/cactus; read, not run):

  x0 = E[ids] * sqrt(d); 4 mHC lanes; per layer l (20):
    nx = rms_unit(lanes as one row of 4d); h_pre = sigmoid(a_pre nx phi_pre + b_pre + pre_off)
    h_post = 2 sigmoid(a_post nx phi_post + b_post + post_off)
    h_res = sinkhorn(a_res nx phi_res + b_res)  (4 x 4, 20 iterations)
    u = sum_i h_pre_i lane_i; y = block(u) - u; lane_i = sum_j h_res_ij lane_j + h_post_i y
  block(u): engram at its sites (u += sigmoid(<rms_unit(u), rms_unit(ek)> / sqrt(d)) ev),
    x + attn_gate * post_attn_norm(gated GQA(zc_norm(x))), x + hadamard_mlp(pre_hada_norm(x))
  logits = zc_norm(mean of the lanes) E^T (tied).

Attention: 12 query heads on 2 KV heads, q / k 48, v 64, causal 3-tap convolutions on q / k / v,
ZC RMS norms on q / k, RoPE (theta 1e5) on q / k, the output times sigmoid(gate_proj(x)).
Hadamard MLP: three Kronecker stages of 32 x 32 factors with diagonal scales, two fixed
permutations and one SiLU, gained by c(x) = 1 + softmax(x V) U. Engram: hashed 2- / 3-gram
rows of 6 tables (3 hashes an order) at 5 layers, key / value projections, a 4-tap convolution of
the values at dilation 3. Weights: the checkpoint's fp16 (its quantization-aware training's).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ENGRAM_SEED = 0x9E3779B9
ENGRAM_PRIME = 0x01000193
ENGRAM_TAPS = 4
HADA_PERM_SEEDS = (11, 13)
EPS = 1e-6


class Spec:
    def __init__(self, c: dict):
        self.vocab, self.d = c["vocab_size"], c["d_model"]
        self.heads, self.kv_heads = c["num_heads"], c["num_kv_heads"]
        self.layers, self.qk, self.dv = c["num_layers"], c["qk_head_dim"], c["v_head_dim"]
        self.sites = tuple(c["engram_layers"])
        self.slots = c["engram_slots"]
        self.window, self.globals = c["sliding_window"], tuple(c["global_layers"])
        self.lanes, self.taps = c["mhc_lanes"], c["qkv_conv_taps"]
        self.theta = c.get("rope_theta", 100000.0)
        self.orders, self.ehash, self.sub = (2, 3), 3, 128
        self.out_vocab = c.get("out_vocab") or self.vocab

    @classmethod
    def from_safetensors(cls, path):
        from safetensors import safe_open
        with safe_open(str(path), "np") as f:
            return cls(json.loads(f.metadata()["config"]))


def load(path) -> tuple[Spec, dict]:
    """The checkpoint's tensors as fp32 (flax names: stack/layers/block/..., stacked by layer)."""
    from safetensors import safe_open
    p = Path(path)
    if p.is_dir():
        p = p / "checkpoints" / "needle3.safetensors"
    with safe_open(str(p), "np") as f:
        spec = Spec(json.loads(f.metadata()["config"]))
        W = {k: np.asarray(f.get_tensor(k), np.float32) for k in f.keys()}
    return spec, W


# ---------------------------------------------------------------- pieces (NumPy, exact ports)
def engram_indices(ids, orders=(2, 3), heads=3, slots=18432) -> np.ndarray:
    """[T, len(orders) * heads] table rows: the 32-bit FNV-style hash of each position's last
    `order` tokens (positions before the start read 0), as architecture.engram_indices."""
    u = np.asarray(ids, np.uint64)
    T = len(u)
    out = []
    for oi, order in enumerate(orders):
        for h in range(heads):
            seed = (ENGRAM_SEED * (oi * heads + h + 1)) & 0xFFFFFFFF
            acc = np.full(T, seed, np.uint64)
            for j in range(order):
                sh = np.concatenate([np.zeros(j, np.uint64), u[:T - j]]) if j else u
                acc = ((acc ^ sh) * ENGRAM_PRIME) & 0xFFFFFFFF
            acc = acc ^ (acc >> 15)
            out.append((acc % slots).astype(np.int64))
    return np.stack(out, -1)


def rms_unit(x):
    return x / np.sqrt((x.astype(np.float64) ** 2).mean(-1, keepdims=True) + EPS)


def zc_norm(x, scale):
    return (1 + scale) * rms_unit(x)


def silu(x):
    return x / (1 + np.exp(-x))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def shift(x, j):
    """Rows moved down by j (zeros above): architecture._shift_right on [T, C]."""
    if j == 0:
        return x
    if j >= len(x):
        return np.zeros_like(x)
    return np.concatenate([np.zeros((j,) + x.shape[1:], x.dtype), x[:-j]])


def rope_tables(T, dh, theta):
    freqs = 1.0 / (theta ** (np.arange(0, dh, 2, dtype=np.float32) / dh))
    ang = np.outer(np.arange(T, dtype=np.float32), freqs)
    return np.cos(ang), np.sin(ang)


def rope(x, cos, sin):
    """x [T, H, dh]: rotate-half (architecture.apply_rope)."""
    h = x.shape[-1] // 2
    c, s = cos[:, None, :], sin[:, None, :]
    return np.concatenate([x[..., :h] * c - x[..., h:] * s, x[..., h:] * c + x[..., :h] * s], -1)


def sinkhorn(logits, iters=20):
    """[..., n, n] -> exp of alternating row / column log-normalizations (_sinkhorn)."""
    k = logits.astype(np.float64)
    for _ in range(iters):
        k = k - np.log(np.exp(k).sum(-1, keepdims=True))
        k = k - np.log(np.exp(k).sum(-2, keepdims=True))
    return np.exp(k)


def walsh_perms(n=1024):
    return tuple(np.random.RandomState(s).permutation(n) for s in HADA_PERM_SEEDS)


def kron_matrix(a, b) -> np.ndarray:
    """The matrix of _kron_apply(z, a, b) on z's row-major 32 x 32 tile: out = M z,
    out[k * 32 + l] = sum_ij z[i * 32 + j] a[i, k] b[j, l], M = kron(a^T, b^T)."""
    return np.kron(np.asarray(a, np.float64).T, np.asarray(b, np.float64).T)


def hadamard_fold(W, l, d=768):
    """Layer l's Hadamard MLP as y = W_down silu(d2 c(x) (W_up x) + b2)... folded:
    up = (M1 diag d1)[p1, :d] (1024 x d), down = (diag d4 M3 diag d3)[:d] M2[p2] (d x 1024)
    (no nonlinearity between stages 2 and 3); returns (up * d2[:, None], b2, down, V, U)."""
    P = "stack/layers/block/hadamard_mlp/"
    g = lambda k: np.asarray(W[P + k][l], np.float64)
    p1, p2 = walsh_perms(1024)
    M1 = kron_matrix(g("w1a"), g("w1b")) * g("d1")[None, :]
    up = M1[p1][:, :d]
    M2 = kron_matrix(g("w2a"), g("w2b"))[p2]
    M3 = g("d4")[:, None] * kron_matrix(g("w3a"), g("w3b")) * g("d3")[None, :]
    down = M3[:d] @ M2
    return ((up * g("d2")[:, None]).astype(np.float32), g("b2").astype(np.float32),
            down.astype(np.float32), g("cond_v").astype(np.float32),
            g("cond_u").astype(np.float32))


def hadamard_mlp_ref(W, l, x, d=768):
    """The unfolded layer, as architecture.HadamardMLP (x [T, d])."""
    P = "stack/layers/block/hadamard_mlp/"
    g = lambda k: np.asarray(W[P + k][l], np.float64)
    p1, p2 = walsh_perms(1024)
    x = np.asarray(x, np.float64)

    def kron(z, a, b):
        T = z.shape[0]
        return np.einsum("tij,ik,jl->tkl", z.reshape(T, 32, 32), a, b).reshape(T, 1024)
    cv = x @ g("cond_v")
    cv = np.exp(cv - cv.max(-1, keepdims=True))
    cond = 1 + (cv / cv.sum(-1, keepdims=True)) @ g("cond_u")
    z = np.pad(x, ((0, 0), (0, 1024 - d)))
    z = kron(g("d1") * z, g("w1a"), g("w1b"))[:, p1]
    z = kron(silu(g("d2") * cond * z + g("b2")), g("w2a"), g("w2b"))[:, p2]
    z = kron(g("d3") * z, g("w3a"), g("w3b"))
    return (g("d4") * z)[:, :d]


# ---------------------------------------------------------------- the whole model
def lane_offsets(spec):
    L, n = spec.layers, spec.lanes
    lane = np.eye(n, dtype=np.float32)[np.arange(L) % n]
    return 8 * lane - 4, -4 * (1 - lane)


def engram_kv(spec, W, ids, s):
    """Site s: (ek, ev) [T, d] (the fetched rows zero where the n-gram crosses the start)."""
    P = f"engrams_{s}/"
    idx = engram_indices(ids, spec.orders, spec.ehash, spec.slots)
    T = len(ids)
    tables = W[P + "embedding"]
    parts = []
    for t_ in range(idx.shape[1]):
        order = spec.orders[t_ // spec.ehash]
        rows = tables[t_][idx[:, t_]].astype(np.float64)
        rows[: order - 1] = 0
        parts.append(rows)
    e = np.concatenate(parts, -1)
    k = e @ W[P + "key_proj/kernel"].astype(np.float64)
    v = e @ W[P + "value_proj/kernel"].astype(np.float64)
    taps = W[P + "taps"].astype(np.float64)
    dil = max(spec.orders)
    v = sum(taps[j] * shift(v, j * dil) for j in range(ENGRAM_TAPS))
    return k, v


def attention_ref(spec, W, l, x, cos, sin):
    """x [T, d] (normed) -> the gated attention's output [T, d], causal (T < window)."""
    P = "stack/layers/block/self_attn/"
    g = lambda k: np.asarray(W[P + k][l], np.float64)
    T, H, KV, qk, dv = x.shape[0], spec.heads, spec.kv_heads, spec.qk, spec.dv
    q, k, v = x @ g("q_proj/kernel"), x @ g("k_proj/kernel"), x @ g("v_proj/kernel")
    q = sum(g("q_taps")[j] * shift(q, j) for j in range(spec.taps))
    k = sum(g("k_taps")[j] * shift(k, j) for j in range(spec.taps))
    v = sum(g("v_taps")[j] * shift(v, j) for j in range(spec.taps))
    q = zc_norm(q.reshape(T, H, qk), g("q_norm/scale"))
    k = zc_norm(k.reshape(T, KV, qk), g("k_norm/scale"))
    q, k, v = rope(q, cos, sin), rope(k, cos, sin), v.reshape(T, KV, dv)
    rep = H // KV
    out = np.zeros((T, H, dv))
    mask = np.tril(np.ones((T, T), bool))
    for h in range(H):
        s = q[:, h] @ k[:, h // rep].T / math.sqrt(qk)
        s = np.where(mask, s, -np.inf)
        s = np.exp(s - s.max(-1, keepdims=True))
        out[:, h] = (s / s.sum(-1, keepdims=True)) @ v[:, h // rep]
    out = out.reshape(T, H * dv) * sigmoid(x @ g("gate_proj/kernel"))
    return out @ g("out_proj/kernel")


def block_ref(spec, W, l, x, cos, sin, ekv=None):
    B = "stack/layers/block/"
    g = lambda k: np.asarray(W[B + k][l], np.float64)
    d = spec.d
    if ekv is not None:
        ek, ev = ekv
        alpha = sigmoid((rms_unit(x) * rms_unit(ek)).sum(-1, keepdims=True) / math.sqrt(d))
        x = x + alpha * ev
    a = attention_ref(spec, W, l, zc_norm(x, g("ZCRMSNorm_0/scale")), cos, sin)
    x = x + sigmoid(g("attn_gate")) * zc_norm(a, g("post_attn_norm/scale"))
    return x + hadamard_mlp_ref(W, l, zc_norm(x, g("pre_hada_norm/scale")), d)


def forward(spec, W, ids) -> np.ndarray:
    """logits [T, out_vocab] (fp64 arithmetic) of a causal sequence shorter than the window."""
    ids = list(ids)
    T, d, n = len(ids), spec.d, spec.lanes
    if T > spec.window:
        raise ValueError("the reference covers sequences within the sliding window")
    E = W["embedding/embedding"].astype(np.float64)
    x = E[ids] * math.sqrt(d)
    cos, sin = rope_tables(T, spec.qk, spec.theta)
    ekv = {s: engram_kv(spec, W, ids, i) for i, s in enumerate(spec.sites)}
    pre_off, post_off = lane_offsets(spec)
    S = "stack/"
    stream = np.repeat(x[:, None, :], n, 1)                   # [T, n, d]
    for l in range(spec.layers):
        nx = rms_unit(stream.reshape(T, n * d))
        hpre = sigmoid(W[S + "mhc_a_pre"][l] * (nx @ W[S + "mhc_phi_pre"][l])
                       + W[S + "mhc_b_pre"][l] + pre_off[l])
        u = np.einsum("tn,tnc->tc", hpre, stream)
        y = block_ref(spec, W, l, u, cos, sin, ekv.get(l)) - u
        hpost = 2 * sigmoid(W[S + "mhc_a_post"][l] * (nx @ W[S + "mhc_phi_post"][l])
                            + W[S + "mhc_b_post"][l] + post_off[l])
        res = W[S + "mhc_a_res"][l] * (nx @ W[S + "mhc_phi_res"][l])
        hres = sinkhorn(res.reshape(T, n, n) + W[S + "mhc_b_res"][l])
        stream = np.einsum("tij,tjc->tic", hres, stream) + hpost[..., None] * y[:, None, :]
    x = zc_norm(stream.mean(1), W[S + "final_norm/scale"])
    return (x @ E[: spec.out_vocab].T).astype(np.float32)
