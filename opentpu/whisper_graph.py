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


class Decoder:
    """Whisper's decoder as resident graphs over the encoder graph's output (left in DRAM): one "prep" graph run once
    an utterance (every layer's cross-attention K / V from the encoder output, and their quantized keys), then a "step"
    graph a token (its embedding row + position row added on the device, 4 layers with the self-attention K / V
    cache in DRAM, the final norm, the logits [1, V] with the suppressed tokens masked, the argmax on the device).

    Every graph allocates the same buffers and weights in the same order (base: past the encoder's image), so the
    prep's K / V and the cache rows stay where the steps read them. sd: HF WhisperForConditionalGeneration names."""

    def __init__(self, cfg, sd: dict, enc_out, base: int, t: int, Tmax: int = 448, prefix: str = "model.decoder.",
                 suppress=(), begin_suppress=(), first: bool = False, wsplit: bool = True, eps: float = 1e-5,
                 mode: str = "step", bucket: int | None = None):
        def w(n):
            return np.asarray(sd[prefix + n], np.float32)

        def b(n):
            return np.asarray(sd[prefix + n], np.float32) if prefix + n in sd else None
        emb = w("embed_tokens.weight")
        V, d = emb.shape
        layers = 0
        while prefix + f"layers.{layers}.fc1.weight" in sd:
            layers += 1
        H = d // 64
        dh = d // H
        Lx = enc_out.L
        g = RS.Graph(cfg, base=base)
        self.g, self.V, self.d, self.layers, self.t, self.base = g, V, d, layers, t, base
        W = (lambda a: g.weight_split(a)) if wsplit else (lambda a: (g.weight(a),))
        P = {}
        for i in range(layers):
            p = f"layers.{i}."
            for nm in ("self_attn", "encoder_attn"):
                for pj in ("q", "k", "v", "out"):
                    P[i, nm, pj] = (W(w(p + f"{nm}.{pj}_proj.weight")), b(p + f"{nm}.{pj}_proj.bias"))
            P[i, "fc1"] = (W(w(p + "fc1.weight")), b(p + "fc1.bias"))
            P[i, "fc2"] = (W(w(p + "fc2.weight")), b(p + "fc2.bias"))
        P["head"] = (W(emb), None)
        self.Kx = [g.tensor(Lx, d) for _ in range(layers)]
        self.Vx = [g.tensor(Lx, d) for _ in range(layers)]
        self.Kc = [g.tensor(Tmax, d) for _ in range(layers)]
        self.Vc = [g.tensor(Tmax, d) for _ in range(layers)]
        from .kernels.sdpa import kv_words
        xkv = [g.alloc(4 * kv_words(H, Lx, dh, cfg.D)) for _ in range(layers)]
        skv = g.alloc(4 * kv_words(H, Tmax, dh, cfg.D))
        pos = g.tensor(Tmax, d)
        g.consts.append((pos.addr, np.ascontiguousarray(w("embed_positions.weight")[:Tmax])))
        tok = g.tensor(1, d)
        # bucket mode: a step's programs the same for every t of its bucket (the host writes the token's position row,
        # t as an fp32 word and the bucket's key mask; the cache rows by RLD): compiled once a bucket, not once a step
        posrow, tix, mrow = (g.tensor(1, d), g.tensor(1, 1), g.tensor(1, Tmax)) if bucket else (None, None, None)
        self.posrow, self.tix, self.mrow, self.bucket, self.Tmax = posrow, tix, mrow, bucket, Tmax
        x, h, q, o, t1, kt, vt = (g.tensor(1, d) for _ in range(7))
        f = g.tensor(1, w("layers.0.fc1.weight").shape[0])
        logits = g.tensor(1, V)
        m0, m1 = np.zeros((1, V), np.float32), np.zeros((1, V), np.float32)
        m0[0, list(suppress)] = -3.0e38
        m1[0, list(suppress)] = -3.0e38
        m1[0, list(begin_suppress)] = -3.0e38
        mk = [g.tensor(1, V), g.tensor(1, V)]
        g.consts += [(mk[0].addr, m0), (mk[1].addr, m1)]
        self.tok, self.logits = tok, logits

        def lin(xx, key, y, act="none", name=""):
            ws, bias = P[key]
            bv = g.vec(np.zeros(y.C, np.float32) if bias is None else bias)
            for r0 in range(0, xx.L, RS.LINEAR_ROWS):
                r1 = min(xx.L, r0 + RS.LINEAR_ROWS)
                g.op(f"{name}.{r0}", RS.dense_k, x=xx.rows(r0, r1), w=ws[0], b=bv, y=y.rows(r0, r1), M=r1 - r0,
                     K=xx.C, act=act, **({"wlo": ws[1]} if len(ws) > 1 else {}))
        lnw = {}
        for i in range(layers):
            for nm in ("self_attn_layer_norm", "encoder_attn_layer_norm", "final_layer_norm"):
                lnw[i, nm] = (w(f"layers.{i}.{nm}.weight"), w(f"layers.{i}.{nm}.bias"))
        lnw["post"] = (w("layer_norm.weight"), w("layer_norm.bias"))
        # ---- prep: cross K / V and their quantized keys (ops named "p..." and "x{i}.kv...")
        for i in range(layers):
            lin(enc_out, (i, "encoder_attn", "k"), self.Kx[i], name=f"p{i}.k")
            lin(enc_out, (i, "encoder_attn", "v"), self.Vx[i], name=f"p{i}.v")
        # ---- a step at position t (the token's embedding row written into tok by the host)
        g.add(tok, posrow if bucket else RS.DT(pos.addr + 4 * t * d, 1, d), y=x, name="s.pos")
        for i in range(layers):
            ln = lambda key, nm: g.layer_norm(x, *lnw[i, key], eps, y=h, name=f"s{i}.{nm}")
            ln("self_attn_layer_norm", "ln1")
            lin(h, (i, "self_attn", "q"), q, name=f"s{i}.q")
            # k / v into fixed rows, then copied into the cache's row t: the projections' programs are the same at
            # every step (compiled once), only the two small copies are a step's own
            lin(h, (i, "self_attn", "k"), kt, name=f"s{i}.k")
            lin(h, (i, "self_attn", "v"), vt, name=f"s{i}.v")
            if bucket:
                g.row_at(kt, self.Kc[i], tix, name=f"s{i}.kc")
                g.row_at(vt, self.Vc[i], tix, name=f"s{i}.vc")
                g.attention(q, RS.DT(self.Kc[i].addr, bucket, d), RS.DT(self.Vc[i].addr, bucket, d), H=H, KVH=H,
                            dh=dh, groups=[(0, 1, bucket)], scale=dh ** -0.5, o=o, name=f"s{i}.attn", kv_at=skv,
                            mask=mrow.rows(0, 1, 0, bucket))
            else:
                g.copy_view(kt.rows(), RS.DT(self.Kc[i].addr + 4 * t * d, 1, d).rows(), name=f"s{i}.kc")
                g.copy_view(vt.rows(), RS.DT(self.Vc[i].addr + 4 * t * d, 1, d).rows(), name=f"s{i}.vc")
                g.attention(q, RS.DT(self.Kc[i].addr, t + 1, d), RS.DT(self.Vc[i].addr, t + 1, d), H=H, KVH=H,
                            dh=dh, groups=[(0, 1, t + 1)], scale=dh ** -0.5, o=o, name=f"s{i}.attn", kv_at=skv)
            lin(o, (i, "self_attn", "out"), t1, name=f"s{i}.out")
            g.add(x, t1, y=x, name=f"s{i}.res1")
            ln("encoder_attn_layer_norm", "ln2")
            lin(h, (i, "encoder_attn", "q"), q, name=f"s{i}.xq")
            g.attention(q, self.Kx[i], self.Vx[i], H=H, KVH=H, dh=dh, groups=[(0, 1, Lx)], scale=dh ** -0.5, o=o,
                        name=f"x{i}", kv_at=xkv[i])
            lin(o, (i, "encoder_attn", "out"), t1, name=f"s{i}.xout")
            g.add(x, t1, y=x, name=f"s{i}.res2")
            ln("final_layer_norm", "ln3")
            lin(h, (i, "fc1"), f, act="gelu", name=f"s{i}.fc1")
            lin(f, (i, "fc2"), t1, name=f"s{i}.fc2")
            g.add(x, t1, y=x, name=f"s{i}.res3")
        g.layer_norm(x, *lnw["post"], eps, y=h, name="s.ln")
        lin(h, "head", logits, name="s.head")
        mkf = mk[1 if first else 0]                     # (first: the first generated token's mask)
        for c0 in range(0, V, 16384):                   # (a [1, 51866] row three times is more than TMEM)
            c1 = min(V, c0 + 16384)
            g.op(f"s.mask.{c0}", RS.binary_k, a=logits.rows(0, 1, c0, c1), b=mkf.rows(0, 1, c0, c1),
                 y=logits.rows(0, 1, c0, c1), op="add")
        self.am = g.argmax_rows(logits, name="s.argmax")
        prep = [op for op in g.ops if op[0].startswith("p") or (op[0].startswith("x") and ".kv" in op[0])]
        if mode == "prep":                  # (a short cross attention -- tests -- quantizes its keys in its query
            g.ops = prep                    # programs: those stay in the steps)
        else:
            ids = {id(op) for op in prep}
            g.ops = [op for op in g.ops if id(op) not in ids]
        if g.top > cfg.DRAM_BYTES:
            raise MemoryError(f"Whisper decoder graphs reach {g.top / 2**20:.0f} MiB, DRAM {cfg.DRAM_BYTES / 2**20:.0f} MiB")

    def step_inputs(self, t: int, pos_table: np.ndarray) -> list:
        """Bucket mode: what the host writes before step t's run, [(byte address, uint8 bytes)]: the position row
        (the table's row t), t as an fp32 word (the cache rows' RLD) and the key mask of the bucket (+inf to t)."""
        d = self.d
        m = np.where(np.arange(self.Tmax) <= t, np.inf, -np.inf).astype(np.float32)
        return [(self.posrow.addr, np.ascontiguousarray(pos_table[t], np.float32).view(np.uint8)),
                (self.tix.addr, np.array([t], np.float32).view(np.uint8)),
                (self.mrow.addr, m.view(np.uint8))]

    def image(self) -> np.ndarray:
        """The decoder's part of the DRAM image: bytes base .. top (the weights, positions, masks; zero buffers)."""
        full = np.zeros(-(-self.g.top // 4096) * 4096, np.uint8)
        for at, a in self.g.consts:
            v = np.ascontiguousarray(a).view(np.uint8).reshape(-1)
            full[at:at + v.size] = v
        return full[self.base:]
