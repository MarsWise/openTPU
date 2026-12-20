"""Whisper's encoder with its whole graph resident on the device (resident.Graph): the log-mel features written once,
one chained run, the encoder output read once.

tools/whisper_card.py runs the same encoder through torchdev, one kernel launch per PyTorch op with the host writing
every input and reading every output (large-v3-turbo: 171 s for ~1.16 TMAC on 61eee804, the card mostly idle). Here:
    conv1 (k3, pad 1) + GELU, conv2 (k3, stride 2, pad 1) + GELU, + the positional embedding;
    per layer: x += out_proj(attention(LN1(x))), x += fc2(GELU(fc1(LN2(x))));
    the final LayerNorm.
The attention is bidirectional over the 1500 frames (resident.Graph.attention: keys quantized once, flash blocks).
Activations live in a fixed set of buffers reused by every layer (the weights fill most of DRAM: large-v3-turbo's
encoder is ~635 M parameters, 1.3 GB as int8 hi + lo). wsplit: int8 hi + lo weights (~16 bits), the precision the
torchdev path needed for its encoder check (cos > 0.98 over the speech's rows).

State dict names: HF WhisperModel's ("model.encoder." prefix stripped by the caller or kept: `prefix`).
Evidence: ISA SIMULATED (tests/test_whisper_graph.py, a small random Whisper vs transformers) or, through
tools/whisper_card.py --graph, PHYSICAL FPGA VERIFIED.
"""
from __future__ import annotations

import numpy as np

from . import resident as RS


class Encoder:
    """The plan: g (resident.Graph), x the features' input tensor [T, n_mels] (pad 1), out [L, d]."""

    def __init__(self, cfg, sd: dict, prefix: str = "model.encoder.", heads: int | None = None,
                 wsplit: bool = True, frames: int = 3000, eps: float = 1e-5):
        def w(n):
            return np.asarray(sd[prefix + n], np.float32)

        def b(n):
            return np.asarray(sd[prefix + n], np.float32) if prefix + n in sd else None
        c1 = w("conv1.weight")
        d, n_mels, _ = c1.shape
        layers = 0
        while prefix + f"layers.{layers}.fc1.weight" in sd:
            layers += 1
        H = heads or d // 64
        dh = d // H
        g = RS.Graph(cfg)
        self.g, self.d, self.layers, self.H = g, d, layers, H
        x = g.tensor(frames, n_mels, 1)
        h1 = g.conv1d(x, c1, b("conv1.bias"), 1, 1, act="gelu", name="conv1", ypad=1, wsplit=wsplit)
        L = (frames + 2 - 3) // 2 + 1
        pos = w("embed_positions.weight")[:L]
        cur = g.conv1d(h1, w("conv2.weight"), b("conv2.bias"), 2, 1, act="gelu", name="conv2", ypad=0,
                       wsplit=wsplit)
        pt = g.tensor(L, d)
        g.consts.append((pt.addr, np.ascontiguousarray(pos)))
        g.add(cur, pt, y=cur, name="pos")
        hn = g.tensor(L, d)                         # the reused activations
        q, k, v, o = (g.tensor(L, d) for _ in range(4))
        f = g.tensor(L, w("layers.0.fc1.weight").shape[0])
        t = g.tensor(L, d)
        from .kernels.sdpa import kv_words
        kv = g.alloc(4 * kv_words(H, L, dh, cfg.D))  # one attention scratch for every layer
        for i in range(layers):
            p = f"layers.{i}."
            g.layer_norm(cur, w(p + "self_attn_layer_norm.weight"), w(p + "self_attn_layer_norm.bias"), eps,
                         y=hn, name=f"l{i}.ln1")
            for nm, dst in (("q", q), ("k", k), ("v", v)):
                g.linear(hn, w(p + f"self_attn.{nm}_proj.weight"), b(p + f"self_attn.{nm}_proj.bias"), y=dst,
                         name=f"l{i}.{nm}", wsplit=wsplit)
            g.attention(q, k, v, H=H, KVH=H, dh=dh, groups=[(0, L, L)], scale=dh ** -0.5, o=o,
                        name=f"l{i}.attn", kv_at=kv)
            g.linear(o, w(p + "self_attn.out_proj.weight"), b(p + "self_attn.out_proj.bias"), y=t,
                     name=f"l{i}.out", wsplit=wsplit)
            g.add(cur, t, y=cur, name=f"l{i}.res1")
            g.layer_norm(cur, w(p + "final_layer_norm.weight"), w(p + "final_layer_norm.bias"), eps, y=hn,
                         name=f"l{i}.ln2")
            g.linear(hn, w(p + "fc1.weight"), b(p + "fc1.bias"), y=f, act="gelu", name=f"l{i}.fc1",
                     wsplit=wsplit)
            g.linear(f, w(p + "fc2.weight"), b(p + "fc2.bias"), y=t, name=f"l{i}.fc2", wsplit=wsplit)
            g.add(cur, t, y=cur, name=f"l{i}.res2")
        self.out = g.layer_norm(cur, w("layer_norm.weight"), w("layer_norm.bias"), eps, y=hn, name="ln_post")
        F = w("layers.0.fc1.weight").shape[0]
        self.macs = int(frames * n_mels * 3 * d + L * d * 3 * d +
                        layers * (L * (4 * d * d + 2 * d * F) + 2 * L * L * d))
        self.x, self.L = x, L
        if g.top > cfg.DRAM_BYTES:
            raise MemoryError(f"Whisper encoder graph: {g.top / 2**20:.0f} MiB, DRAM {cfg.DRAM_BYTES / 2**20:.0f} MiB")

    def put(self, img: np.ndarray, feat: np.ndarray) -> None:
        """feat [n_mels, frames] (the feature extractor's [1, n_mels, frames] without the batch)."""
        self.g.put(img, self.x, np.ascontiguousarray(np.asarray(feat, np.float32).T))

    def read(self, img: np.ndarray) -> np.ndarray:
        return self.g.read(img, self.out)
