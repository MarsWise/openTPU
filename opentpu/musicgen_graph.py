"""MusicGen-small decoder layer on the device (resident graph) -- milestone M1 of the MusicGen port.

The decoder (24 layers, d = 1024, 16 heads of 64, ffn 4096, GELU, LayerNorm with bias, no linear biases) is a
standard pre-LN encoder-decoder layer: causal self-attention, cross-attention to the T5 encoder's states,
feed-forward. This module lowers ONE layer (any layer's weights) and is compared with transformers'
`MusicgenDecoderLayer` by tests/test_musicgen_graph.py. NOT done: the T5 text encoder (relative position bias),
the four codebook embeddings and heads with the delay pattern, classifier-free guidance, sampling (VRAND),
the sinusoidal position add, the EnCodec decoder (conv1d / LSTM / ConvTranspose1d), and the KV-cache decode
step. Status: PLANNED beyond the single layer. Licence of the checkpoint: CC-BY-NC 4.0 (not in this repository).
"""
from __future__ import annotations

import numpy as np

from . import resident as RG

EPS = 1e-5


def build(g: RG.Graph, w: dict, x: np.ndarray, enc: np.ndarray, H: int = 16, pre: str = ""):
    """w: the layer's weights by HF name (prefix `pre`); x [n, d] decoder rows; enc [m, d] encoder states
    (already projected to d). Returns (x DT, enc DT, out DT); the caller puts x and enc into their tensors."""
    n, d = x.shape
    m = enc.shape[0]
    dh = d // H
    f = lambda k: np.asarray(w[pre + k], np.float32)
    xt, et = g.tensor(n, d), g.tensor(m, d)
    h = g.layer_norm(xt, f("self_attn_layer_norm.weight"), f("self_attn_layer_norm.bias"), EPS, name="sa.ln")
    q = g.linear(h, f("self_attn.q_proj.weight"), None, name="sa.q")
    k = g.linear(h, f("self_attn.k_proj.weight"), None, name="sa.k")
    v = g.linear(h, f("self_attn.v_proj.weight"), None, name="sa.v")
    o = g.attention(q, k, v, H, H, dh, [(r, r + 1, r + 1) for r in range(n)], scale=dh ** -0.5, name="sa.attn")
    x1 = g.add(xt, g.linear(o, f("self_attn.out_proj.weight"), None, name="sa.o"), name="sa.res")
    h = g.layer_norm(x1, f("encoder_attn_layer_norm.weight"), f("encoder_attn_layer_norm.bias"), EPS, name="ca.ln")
    q = g.linear(h, f("encoder_attn.q_proj.weight"), None, name="ca.q")
    k = g.linear(et, f("encoder_attn.k_proj.weight"), None, name="ca.k")
    v = g.linear(et, f("encoder_attn.v_proj.weight"), None, name="ca.v")
    o = g.attention(q, k, v, H, H, dh, [(0, n, m)], scale=dh ** -0.5, name="ca.attn")
    x2 = g.add(x1, g.linear(o, f("encoder_attn.out_proj.weight"), None, name="ca.o"), name="ca.res")
    h = g.layer_norm(x2, f("final_layer_norm.weight"), f("final_layer_norm.bias"), EPS, name="ff.ln")
    u = g.linear(h, f("fc1.weight"), None, act="gelu", name="ff.fc1")
    out = g.add(x2, g.linear(u, f("fc2.weight"), None, name="ff.fc2"), name="ff.res")
    return xt, et, out
