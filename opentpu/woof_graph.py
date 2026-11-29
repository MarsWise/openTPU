"""Underdog Woof's speech transformer on the device (resident graph): the prefix pass.

Woof (non-commercial licence; the checkpoint and its numpy runtime are the user's local copy) is a
decoder-only transformer: L = 8 blocks, d = 448, 7 heads of 64, a gated MLP of 1216, RMSNorm without a
weight (eps = float32 eps), RoPE (rotate-half, base 10000) on q and k, no biases. This module lowers the
prefix pass (voice rows + text ids + BOS through all blocks, causal) -- the part of `Speech.generate`
that is one matrix pass. NOT lowered yet: the per-frame decode loop (one block step with a KV cache),
the one-step flow head (adaLN MLP blocks, hw = 320) and the audio decoder (8 transformer layers of 512 and
the SEANet transposed-convolution stack). Status: PLANNED beyond the prefix pass.

Reference: `underdog_woof.runtime.Speech._prefix_block` (numpy fp32). Weights are dequantized from the
checkpoint's int8 rows (q * s) and re-quantized by the graph's own linear (int8 per row): an expected small
difference, measured by the test.
"""
from __future__ import annotations

import numpy as np

from . import resident as RG

EPS = float(np.finfo(np.float32).eps)


def build(g: RG.Graph, layers, x: np.ndarray, H: int, ff: int, base: float = 10000.0):
    """layers: per block the dequantized (wqkv, wo, w1, w2) fp32 weights; x [n, d] the prefix rows.
    Returns (input DT, output DT); the caller puts x into the input tensor."""
    n, d = x.shape
    Dh = d // H
    xt = g.tensor(n, d)
    h = xt
    ones = np.ones(d, np.float32)
    groups = [(r, r + 1, r + 1) for r in range(n)]           # causal: row r sees keys 0..r
    for i, (wqkv, wo, w1, w2) in enumerate(layers):
        tag = f"woof{i}"
        xn = g.rms_norm(h, ones, EPS, name=tag + ".n1")
        q = g.linear(xn, wqkv[:d], None, name=tag + ".q")
        k = g.linear(xn, wqkv[d:2 * d], None, name=tag + ".k")
        v = g.linear(xn, wqkv[2 * d:], None, name=tag + ".v")
        g.rope(q, H, Dh, range(n), base=base, name=tag + ".qrope")
        g.rope(k, H, Dh, range(n), base=base, name=tag + ".krope")
        o = g.attention(q, k, v, H, H, Dh, groups, scale=Dh ** -0.5, name=tag + ".attn")
        a = g.linear(o, wo, None, name=tag + ".o")
        h = g.add(h, a, name=tag + ".res1")
        xn = g.rms_norm(h, ones, EPS, name=tag + ".n2")
        gate = g.linear(xn, w1[:ff], None, act="silu", name=tag + ".gate")
        up = g.linear(xn, w1[ff:], None, name=tag + ".up")
        g.mul(gate, up, y=gate, name=tag + ".gu")
        m = g.linear(gate, w2, None, name=tag + ".down")
        h = g.add(h, m, name=tag + ".res2")
    return xt, h


def load_layers(npz_path: str, underdog_dir: str):
    """(layers, cfg, the Speech object) from the local checkpoint, through its own runtime's loader."""
    import sys
    sys.path.insert(0, underdog_dir)
    from underdog_woof import runtime as R
    z = np.load(npz_path, allow_pickle=False)
    st = R.unflatten(z)["speech"]
    sp = R.Speech(st, max_len=64)
    layers = [tuple(w for w, _ in blk) for blk in sp.layers]
    return layers, st["cfg"], sp
