"""K channels scaled down, Q's scaled up: q.k unchanged, the int8 K cache's precision back.

Claude, 2026-12-03. Qwen2.5-Math-based models (Qwen2-Math, DeepSeek-R1-Distill-Qwen, DeepScaleR)
have k biases of 200-500 in a few channels (layer 0: 512, layer 16: 222) against a median |k| of
about 0.5; the KV cache's int8 K has one scale per token row of a head, set by that channel, so the
other channels keep a few levels. tools/quant_ablation.py on the host (2026-12-03): K's int8
alone takes the prompt logits' cosine to fp32 down to 0.955 (Qwen2-Math), the card's measured
0.953; Qwen2.5-Coder, the same architecture, loses nothing.

Scores are sum_c q_c k_c: with k_c / a_c and q_c * a_c they are unchanged in exact arithmetic,
for any a_c > 0. RoPE rotates channels c and c + rope_dim/2 together, so a pair shares its a.
a is taken from the weights (no data): m_k(c) = |b_k(c)| + ||W_k(c) * gamma||, m_q(c) the same
over the group's query heads, a = sqrt(m_k / m_q) (SmoothQuant's balance), only where K is the
larger (a >= 1), at most AMAX. The transform is folded into W_q, b_q, W_k, b_k; the fp32
reference keeps the checkpoint's own (the check is against the model, not the transform).
Models with a q/k RMSNorm are left alone (the norm would undo it)."""
from __future__ import annotations

import os

import numpy as np

AMAX = 64.0


def wanted(spec) -> bool:
    """On for the models with q/k/v biases (Qwen2) without a q/k norm; OTPU_QK_SMOOTH=0 turns it off,
    =1 on for any model without a q/k norm."""
    env = os.environ.get("OTPU_QK_SMOOTH", "")
    if env == "0" or getattr(spec, "qk_norm", False):
        return False
    return env == "1" or bool(getattr(spec, "qkv_bias", False))


def factors(spec, W, i: int) -> np.ndarray:
    """a [n_kv, d] of layer i (pairs of RoPE channels equal; 1 where no change)."""
    d, G, nkv = spec.head_dim, spec.n_q // spec.n_kv, spec.n_kv
    p = f"model.layers.{i}."
    g = np.abs(np.asarray(W[p + "input_layernorm.weight"], np.float64))
    wk = np.asarray(W[p + "self_attn.k_proj.weight"], np.float64) * g
    wq = np.asarray(W[p + "self_attn.q_proj.weight"], np.float64) * g
    bias = getattr(spec, "qkv_bias", False)
    bk = np.abs(np.asarray(W[p + "self_attn.k_proj.bias"], np.float64)) if bias else 0.0
    bq = np.abs(np.asarray(W[p + "self_attn.q_proj.bias"], np.float64)) if bias else 0.0
    mk = (np.linalg.norm(wk, axis=1) + bk).reshape(nkv, d)
    mq = (np.linalg.norm(wq, axis=1) + bq).reshape(nkv, G, d).max(1)
    rd = spec.rope_dim if i not in getattr(spec, "nope", ()) else 0
    h = rd // 2
    if h:                                           # a RoPE pair: the larger of each
        mk[:, :h] = mk[:, h:rd] = np.maximum(mk[:, :h], mk[:, h:rd])
        mq[:, :h] = mq[:, h:rd] = np.maximum(mq[:, :h], mq[:, h:rd])
    return np.clip(np.sqrt(mk / np.maximum(mq, 1e-12)), 1.0, AMAX)


class Smoothed:
    """W with layer i's q / k weights and biases scaled by factors(): everything else W's own."""

    def __init__(self, spec, W):
        self.spec, self.W, self._a = spec, W, {}
        for n in ("model_dir", "mtp_from"):
            if hasattr(W, n):
                setattr(self, n, getattr(W, n))

    def a(self, i: int) -> np.ndarray:
        if i not in self._a:
            self._a[i] = factors(self.spec, self.W, i)
        return self._a[i]

    def __getitem__(self, name):
        v = self.W[name]
        if not name.startswith("model.layers.") or ".self_attn." not in name:
            return v
        part = name.split(".self_attn.")[1]
        if part not in ("q_proj.weight", "q_proj.bias", "k_proj.weight", "k_proj.bias"):
            return v
        i = int(name.split(".")[2])
        a = self.a(i)
        if part.startswith("q"):
            a = np.repeat(a, self.spec.n_q // self.spec.n_kv, axis=0)
        a = a.reshape(-1)
        a = a if part.startswith("q") else 1.0 / a
        v = np.asarray(v, np.float32)
        return (v * a[:, None] if v.ndim == 2 else v * a).astype(np.float32)

    def __contains__(self, name):
        return name in self.W

    def __iter__(self):
        return iter(self.W)

    def __len__(self):
        return len(self.W)

    def __getattr__(self, n):                       # release(), source, ... of the wrapped W
        if n in ("spec", "W", "_a"):
            raise AttributeError(n)
        return getattr(self.W, n)

    def report(self) -> str:
        top = sorted(((float(self.a(i).max()), i) for i in range(self.spec.layers)), reverse=True)[:3]
        return "q/k smoothing (int8 K): largest factors " + ", ".join(f"layer {i} {m:.1f}" for m, i in top)


def wrap(spec, W):
    """Smoothed(spec, W) when wanted(spec), else W."""
    return Smoothed(spec, W) if wanted(spec) and not isinstance(W, Smoothed) else W
