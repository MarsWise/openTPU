"""Cactus Whistle (Cactus-Compute/whistle, Apache-2.0): speech recognition, 16 kHz audio -> text, in PyTorch for the
device (torchdev). Written from cactus/model/whistle.py and architecture.py (github.com/cactus-compute/cactus f16bf49d;
read, never imported or run), with the checkpoint's tensors (checkpoints/whistle.safetensors: flax names, stacked by
layer).

  features (host, numpy: the log-mel input, as Whisper's feature extractor): STFT (Hann 400, hop 160, nfft 512, zero
    boundary), power, the model's own mel bank (80), log(+2^-24), per-utterance mean / std over the valid frames
  stem: conv 3x3 /2 (1 -> 128), then twice SiLU, depthwise 3x3 /2, pointwise 128; SiLU; (C, F) flattened (1280) -> 512
  encoder: 8 blocks on 4 mHC lanes; a block: x + 0.5 HadaMLP; gated attention (8 q / 2 kv heads, qk 48, v 64, RoPE,
    ZC norms) with its post norm and sigmoid gate; a convolution module (pw 512 -> 1024, GLU, depthwise k 9 SAME, ZC
    norm, SiLU, pw 512); x + 0.5 HadaMLP; the lanes' mean and a ZC norm
  decoder (greedy, the prefix recomputed a token: no cache): tokens [bos, <en>, ...] embedded * sqrt(512); 8 blocks on 4
    lanes: engram (hashed 2- / 3-grams of the ids, 4 tables, layers 3 and 7), causal gated attention with 3-tap q / k / v
    convolutions, gated cross-attention to the encoder rows (+ sigmoid(pe_gate) sinusoids), HadaMLP; logits = the tied
    embedding; eos 1.
Device mapping (no new kernel): every projection an nn.Linear (the Hadamard MLP folded to two dense 512 x 512 matrices,
as needle3.hadamard_fold), the convolutions as torchdev's conv2d / depthwise conv2d and the 1-D ones as shifted rows
times taps (elementwise), the attention through a DeviceAttention-shaped function (q / k padded 48 -> 64, the scale
48^-1/2), the mHC Sinkhorn, softmaxes and norms as torch reductions (torchdev.device_ops). The engram hash (32-bit xor /
multiply) is integer arithmetic the VPU has not: the host computes the table rows' indices from the token ids (as
Needle 3)."""
from __future__ import annotations

import json
import math

import numpy as np

LANGUAGES = ("en", "de", "fr", "es", "it", "nl", "pl")
EPS = 1e-6
PERM_SEEDS = (11, 13)
ENGRAM_SEED, ENGRAM_PRIME, ENGRAM_TAPS = 0x9E3779B9, 0x01000193, 4


class Config:
    def __init__(self, c: dict):
        self.text, self.dim, self.kv_heads = c.get("text", 8192), c.get("dim", 512), c.get("kv_heads", 2)
        self.qk, self.dv = c.get("qk_dim", 48), c.get("v_dim", 64)
        self.enc_layers, self.dec_layers = c.get("enc_layers", 8), c.get("dec_layers", 8)
        self.conv_kernel, self.taps = c.get("conv_kernel", 9), c.get("taps", 3)
        self.lanes, self.enc_lanes = c.get("lanes", 4), c.get("enc_lanes", 4)
        self.sites, self.orders = tuple(c.get("sites", (3, 7))), tuple(c.get("orders", (2, 3)))
        self.slots, self.hashes = c.get("slots", 18432), c.get("hashes", 2)
        self.stem, self.stem_stages = c.get("stem", 128), c.get("stem_stages", 3)
        self.rope = float(c.get("rope", 100000.0))
        self.mels, self.rate, self.fft, self.win, self.hop = (c.get("mels", 80), c.get("rate", 16000), c.get("fft", 512),
                                                              c.get("win", 400), c.get("hop", 160))
        self.max_tokens, self.eos, self.bos = c.get("max_tokens", 320), c.get("eos", 1), c.get("bos", 2)
        self.languages = tuple(c.get("languages", LANGUAGES))
        self.heads = self.dim // self.dv
        self.vocab = self.text + len(self.languages)

    def tag(self, language: str) -> int:
        return self.text + self.languages.index(language)


def load(path):
    """(Config, {name: fp32 array}) from checkpoints/whistle.safetensors (its metadata's config)."""
    from safetensors import safe_open
    with safe_open(str(path), "np") as f:
        cfg = Config(json.loads((f.metadata() or {})["config"]))
        W = {k: np.asarray(f.get_tensor(k), np.float32) for k in f.keys()}
    return cfg, W


# ---------------------------------------------------------------- host: the input features, the engram indices
def mel_matrix(cfg) -> np.ndarray:
    def to_mel(f):
        return np.where(f < 1000.0, f * 3.0 / 200.0, 15.0 + np.log(np.maximum(f, 1e-9) / 1000.0) * 27.0 / np.log(6.4))

    def to_hz(m):
        return np.where(m < 15.0, m * 200.0 / 3.0, 1000.0 * np.exp((m - 15.0) * np.log(6.4) / 27.0))
    points = to_hz(np.linspace(0.0, to_mel(np.array(cfg.rate / 2.0)), cfg.mels + 2))
    freqs = np.linspace(0.0, cfg.rate / 2, cfg.fft // 2 + 1)[:, None]
    lo, mid, hi = points[:-2], points[1:-1], points[2:]
    bank = np.maximum(0.0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))
    return (bank * 2.0 / (hi - lo)).astype(np.float32)


def features(cfg, wav: np.ndarray) -> tuple[np.ndarray, int]:
    """wav [n] float -> (x [frames, 80] normalized log-mel, valid frames): whistle.features for one utterance
    (jax.scipy.signal.stft with boundary zeros, not padded: n // hop + 1 frames, the last one past the valid ones)."""
    w = np.asarray(wav, np.float64)
    win = np.hanning(cfg.win)
    a = np.concatenate([np.zeros(cfg.win // 2), w, np.zeros(cfg.win // 2)])
    nf = 1 + (len(a) - cfg.win) // cfg.hop
    idx = np.arange(cfg.win)[None, :] + cfg.hop * np.arange(nf)[:, None]
    fr = a[idx] * win
    z = np.fft.rfft(fr, n=cfg.fft, axis=-1)                # (scipy's / win.sum() undone by the model's * win.sum())
    power = np.abs(z) ** 2
    x = np.log(power @ mel_matrix(cfg).astype(np.float64) + 2.0 ** -24)
    n = len(w) // cfg.hop
    v = x[:max(n, 1)]
    mean = v.mean(0, keepdims=True)
    std = np.sqrt(((v - mean) ** 2).sum(0, keepdims=True) / max(n - 1, 1))
    out = (x - mean) / (std + 1e-5)
    out[n:] = 0.0
    return out.astype(np.float32), n


def engram_indices(ids, orders=(2, 3), heads=2, slots=18432) -> np.ndarray:
    """[T, len(orders) * heads] table rows (architecture.engram_indices, seed stride = heads)."""
    u = np.asarray(ids, np.uint64)
    T, out = len(u), []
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


def rope_tables(T, dh, theta):
    freqs = 1.0 / (theta ** (np.arange(0, dh, 2, dtype=np.float32) / dh))
    ang = np.outer(np.arange(T, dtype=np.float32), freqs)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def sinusoids(cfg, frames: int) -> np.ndarray:
    h = cfg.dim // 2
    ang = np.arange(frames)[:, None] * np.exp(-np.log(10000.0) / (h - 1) * np.arange(h))
    return np.concatenate([np.sin(ang), np.cos(ang)], -1).astype(np.float32)


def kron_matrix(a, b) -> np.ndarray:
    """The matrix of _kron_apply(z, a, b) on z's row-major (a rows x b rows) tile: kron(a^T, b^T)."""
    return np.kron(np.asarray(a, np.float64).T, np.asarray(b, np.float64).T)


def hada_fold(g, n: int):
    """One Hadamard MLP's tensors (g(name) -> array) -> (up [n, n] with d2 folded in, b2, down [n, n], cond_v, cond_u):
    y = down silu((up x) * (1 + softmax(x V) U) + b2)."""
    p1, p2 = (np.random.RandomState(s).permutation(n) for s in PERM_SEEDS)
    M1 = kron_matrix(g("w1a"), g("w1b")) * g("d1")[None, :]
    up = M1[p1] * g("d2")[:, None]
    M2 = kron_matrix(g("w2a"), g("w2b"))[p2]
    M3 = g("d4")[:, None] * kron_matrix(g("w3a"), g("w3b")) * g("d3")[None, :]
    return up, g("b2"), M3 @ M2, g("cond_v"), g("cond_u")


# ---------------------------------------------------------------- the PyTorch model
def build(cfg: Config, W: dict, attend=None, gates=None):
    """The model as torch modules with the checkpoint's tensors. attend(q [B, Lq, H, 64], k [B, Lk, KV, 64],
    v [B, Lk, KV, 64], mask bool [B, Lq, Lk], scale) -> [B, Lq, H * 64]: the attention (default torch's; torchdev's
    DeviceAttention on the device). gates(z [..., 2n + n*n]) -> (h_pre, h_post, h_res [..., n, n]): the mHC gates and
    Sinkhorn (default torch's; on the device one VPU kernel, needle3_graph.mhc_gates_xy)."""
    import torch
    import torch.nn as nn
    F = torch.nn.functional
    T = lambda a: torch.tensor(np.asarray(a, np.float32))      # noqa: E731

    def lin(w, b=None):                  # a flax kernel [in, out] -> nn.Linear
        m = nn.Linear(w.shape[0], w.shape[1], bias=b is not None)
        with torch.no_grad():
            m.weight.copy_(T(np.asarray(w).T))
            if b is not None:
                m.bias.copy_(T(b))
        return m

    def torch_attend(q, k, v, mask, scale):
        B, Lq, H, d = q.shape
        G = H // k.shape[2]
        kk, vv = k.repeat_interleave(G, 2), v.repeat_interleave(G, 2)
        s = torch.einsum("bqhd,bkhd->bhqk", q, kk) * scale
        s = s.masked_fill(~mask[:, None], float("-inf"))
        return torch.einsum("bhqk,bkhd->bqhd", torch.softmax(s, -1), vv).reshape(B, Lq, H * d)
    att = attend or torch_attend

    def zc(x, scale):
        return (1 + scale) * x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS)

    def rms_unit(x):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS)

    def shift(x, j):                     # rows moved down by j along dim 1 (zeros above): a layout copy
        if j == 0:
            return x
        z = torch.zeros_like(x)
        if j < x.shape[1]:
            z[:, j:] = x[:, :-j]
        return z

    def rope(x, cos, sin):               # x [B, L, H, d]
        h = x.shape[-1] // 2
        c, s = cos[None, :, None, :], sin[None, :, None, :]
        x1, x2 = x[..., :h], x[..., h:]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)

    def pad64(x):                        # a 48-wide head in 64 words (zeros): one head size for the device kernel
        return F.pad(x, (0, 64 - x.shape[-1])) if x.shape[-1] < 64 else x

    class Hada(nn.Module):
        def __init__(self, g):
            super().__init__()
            up, b2, down, cv, cu = hada_fold(g, cfg.dim)
            self.up, self.down = lin(up.T), lin(down.T)
            self.cv, self.cu = lin(cv), lin(cu)
            self.b2 = nn.Parameter(T(b2), requires_grad=False)

        def forward(self, x):
            cond = 1 + self.cu(torch.softmax(self.cv(x), -1))
            return self.down(F.silu(self.up(x) * cond + self.b2))

    class Attn(nn.Module):
        def __init__(self, g, taps: bool, kv: int):
            super().__init__()
            self.q, self.k, self.v = lin(g("q_proj/kernel")), lin(g("k_proj/kernel")), lin(g("v_proj/kernel"))
            self.gate, self.o = lin(g("gate_proj/kernel")), lin(g("out_proj/kernel"))
            self.qn, self.kn = T(g("q_norm/scale")), T(g("k_norm/scale"))
            self.taps = [T(g(f"{n}_taps")) for n in "qkv"] if taps else None
            self.kv = kv

        def forward(self, x, mem=None, mask=None, cos=None, sin=None):
            B, L, _ = x.shape
            src = x if mem is None else mem
            q, k, v = self.q(x), self.k(src), self.v(src)
            if self.taps is not None:            # causal 3-tap convolutions (shifted rows times taps)
                q, k, v = (sum(t[j] * shift(z, j) for j in range(t.shape[0])) for t, z in zip(self.taps, (q, k, v)))
            H, kv = cfg.heads, self.kv
            q = zc(q.reshape(B, L, H, cfg.qk), self.qn)
            k = zc(k.reshape(B, src.shape[1], kv, cfg.qk), self.kn)
            v = v.reshape(B, src.shape[1], kv, cfg.dv)
            if cos is not None:
                q, k = rope(q, cos, sin), rope(k, cos, sin)
            o = att(pad64(q), pad64(k), v, mask, 1.0 / math.sqrt(cfg.qk))
            return self.o(o * torch.sigmoid(self.gate(x)))

    class EncBlock(nn.Module):
        def __init__(self, l):
            super().__init__()
            g = lambda n: W["encoder/layers/block/" + n][l]                 # noqa: E731
            self.h0 = Hada(lambda n: W["encoder/layers/block/hadamard_mlp_0/" + n][l])
            self.h1 = Hada(lambda n: W["encoder/layers/block/hadamard_mlp/" + n][l])
            self.n = {k: T(g(k + "/scale")) for k in ("pre_hada_norm_0", "ZCRMSNorm_0", "post_attn_norm", "conv_norm",
                                                      "conv_out_norm", "pre_hada_norm")}
            self.attn = Attn(lambda n: g("self_attn/" + n), False, cfg.kv_heads)
            self.gate = float(1 / (1 + np.exp(-g("attn_gate"))))
            self.pw1, self.pw2 = lin(g("pw1/kernel")), lin(g("pw2/kernel"))
            self.dw = T(g("dw")[:, 0, :])                                  # [9, 512]

        def forward(self, x, mask, valid, cos, sin):
            x = x + 0.5 * self.h0(zc(x, self.n["pre_hada_norm_0"]))
            h = zc(self.attn(zc(x, self.n["ZCRMSNorm_0"]), mask=mask, cos=cos, sin=sin), self.n["post_attn_norm"])
            x = x + self.gate * h
            h = self.pw1(zc(x, self.n["conv_norm"]))
            h = h[..., :cfg.dim] * torch.sigmoid(h[..., cfg.dim:]) * valid
            K, p = self.dw.shape[0], self.dw.shape[0] // 2          # SAME, odd k: p a side
            hp = F.pad(h, (0, 0, p, p))
            h = sum(self.dw[j] * hp[:, j:j + h.shape[1]] for j in range(K))
            h = F.silu(zc(h, self.n["conv_out_norm"]))
            x = x + self.pw2(h)
            return x + 0.5 * self.h1(zc(x, self.n["pre_hada_norm"]))

    class DecBlock(nn.Module):
        def __init__(self, l):
            super().__init__()
            g = lambda n: W["stack/layers/block/" + n][l]                   # noqa: E731
            self.h = Hada(lambda n: W["stack/layers/block/hadamard_mlp/" + n][l])
            self.n = {k: T(g(k + "/scale")) for k in ("ZCRMSNorm_0", "post_attn_norm", "cross_norm", "post_cross_norm",
                                                      "pre_hada_norm")}
            self.attn = Attn(lambda n: g("self_attn/" + n), True, cfg.kv_heads)
            self.cross = Attn(lambda n: g("cross_attn/" + n), False, cfg.heads)
            self.ga = float(1 / (1 + np.exp(-g("attn_gate"))))
            self.gc = float(1 / (1 + np.exp(-g("cross_gate"))))

        def forward(self, x, mask, cos, sin, mem, mem_mask, ekv=None):
            if ekv is not None:
                ek, ev = ekv
                alpha = torch.sigmoid((rms_unit(x) * rms_unit(ek)).sum(-1, keepdim=True) / math.sqrt(cfg.dim))
                x = x + alpha * ev
            x = x + self.ga * zc(self.attn(zc(x, self.n["ZCRMSNorm_0"]), mask=mask, cos=cos, sin=sin),
                                 self.n["post_attn_norm"])
            x = x + self.gc * zc(self.cross(zc(x, self.n["cross_norm"]), mem=mem, mask=mem_mask),
                                 self.n["post_cross_norm"])
            return x + self.h(zc(x, self.n["pre_hada_norm"]))

    class Lanes(nn.Module):
        """LaneStack: n mHC lanes around the blocks."""

        def __init__(self, prefix, blocks, n):
            super().__init__()
            self.blocks, self.n = nn.ModuleList(blocks), n
            L = len(blocks)
            g = lambda k: W[prefix + k]                                     # noqa: E731
            lane = np.eye(n, dtype=np.float32)[np.arange(L) % n]
            pre_off, post_off = 8 * lane - 4, -4 * (1 - lane)
            # the three lane projections as one linear (scalars a folded in, offsets and b in the bias): nx -> 24
            self.proj = nn.ModuleList()
            self.bres = []
            for l in range(L):
                w = np.concatenate([g("mhc_a_pre")[l] * g("mhc_phi_pre")[l], g("mhc_a_post")[l] * g("mhc_phi_post")[l],
                                    g("mhc_a_res")[l] * g("mhc_phi_res")[l]], 1)
                b = np.concatenate([g("mhc_b_pre")[l] + pre_off[l], g("mhc_b_post")[l] + post_off[l],
                                    g("mhc_b_res")[l].reshape(-1)])
                self.proj.append(lin(w, b))
            self.final = T(g("final_norm/scale"))

        def forward(self, x, per_block):
            n = self.n
            B, L, C = x.shape
            s = x[:, :, None, :].expand(B, L, n, C).contiguous()          # [B, L, n, C]
            for i, blk in enumerate(self.blocks):
                nx = rms_unit(s.reshape(B, L, n * C))
                z = self.proj[i](nx)
                if gates is not None:
                    hpre, hpost, hres = gates(z)
                else:
                    hpre = torch.sigmoid(z[..., :n])
                    hpost = 2 * torch.sigmoid(z[..., n:2 * n])
                    lg = z[..., 2 * n:].reshape(B, L, n, n)
                    for _ in range(20):                                      # Sinkhorn, log domain
                        lg = lg - torch.logsumexp(lg, dim=-1, keepdim=True)
                        lg = lg - torch.logsumexp(lg, dim=-2, keepdim=True)
                    hres = torch.exp(lg)
                u = (hpre[..., None] * s).sum(dim=2)
                y = blk(u, **per_block(i)) - u
                s = (hres[..., None] * s[:, :, None, :, :]).sum(dim=3) + hpost[..., None] * y[:, :, None, :]
            return zc(s.mean(dim=2), self.final)

    class Stem(nn.Module):
        def __init__(self):
            super().__init__()
            c = cfg.stem

            def conv(w, groups):          # flax HWIO [3, 3, in/groups, out] -> torch OIHW
                m = nn.Conv2d(c if groups > 1 else 1, c, 3, stride=2, padding=1, groups=groups, bias=False)
                with torch.no_grad():
                    m.weight.copy_(T(np.transpose(w, (3, 2, 0, 1))))
                return m
            self.c0 = conv(W["stem/w"], 1)
            self.dws = nn.ModuleList(conv(W[f"stem/dw_{i}"], c) for i in range(1, cfg.stem_stages))
            self.pws = nn.ModuleList(lin(W[f"stem/pw_{i}/kernel"]) for i in range(1, cfg.stem_stages))
            self.out = lin(W["stem/out/kernel"])

        def forward(self, x, n):         # x [B, T, 80] -> ([B, T', 512], valid frames)
            h = x[:, None]                                                   # [B, 1, T, F]

            def masked(h, n):
                n = (n + 1) // 2
                keep = (torch.arange(h.shape[2]) < n).float()[None, None, :, None]
                return h * keep, n
            h, n = masked(self.c0(h), n)
            for dw, pw in zip(self.dws, self.pws):
                h, n = masked(dw(F.silu(h)), n)
                h = pw(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)            # pointwise on the channels
            h = F.silu(h).permute(0, 2, 1, 3)                                # [B, T', C, F']
            return self.out(h.reshape(h.shape[0], h.shape[1], -1)), n

    class Engram(nn.Module):
        def __init__(self, s):
            super().__init__()
            P = f"engrams_{s}/"
            self.tables = W[P + "embedding"]                                 # [4, slots, 128] (a host lookup)
            self.k, self.v = lin(W[P + "key_proj/kernel"]), lin(W[P + "value_proj/kernel"])
            self.taps = T(W[P + "taps"])

        def forward(self, ids):
            idx = engram_indices(ids, cfg.orders, cfg.hashes, cfg.slots)
            parts = []
            for t in range(idx.shape[1]):
                rows = self.tables[t][idx[:, t]].copy()
                rows[:cfg.orders[t // cfg.hashes] - 1] = 0.0                  # (n-grams that cross the start)
                parts.append(rows)
            e = torch.from_numpy(np.concatenate(parts, -1))[None]
            k, v = self.k(e), self.v(e)
            dil = max(cfg.orders)
            v = sum(self.taps[j] * shift(v, j * dil) for j in range(ENGRAM_TAPS))
            return k, v

    class Whistle(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = Stem()
            self.encoder = Lanes("encoder/", [EncBlock(l) for l in range(cfg.enc_layers)], cfg.enc_lanes)
            self.decoder = Lanes("stack/", [DecBlock(l) for l in range(cfg.dec_layers)], cfg.lanes)
            self.E = T(W["embedding/embedding"])
            self.head = nn.Linear(cfg.dim, cfg.vocab, bias=False)
            with torch.no_grad():
                self.head.weight.copy_(self.E)
            self.engrams = nn.ModuleList(Engram(s) for s in range(len(cfg.sites)))
            self.pe = float(1 / (1 + np.exp(-W["pe_gate"])))

        def encode(self, feats: np.ndarray, n: int):
            x, n = self.stem(torch.from_numpy(np.ascontiguousarray(feats))[None], n)
            if x.shape[1] % 2:
                x = F.pad(x, (0, 0, 0, 1))
            Tn = x.shape[1]
            seen = torch.arange(Tn) < n
            mask = seen[None, None, :].expand(1, Tn, Tn)                    # (no mask between frames: every valid key)
            cos, sin = (torch.from_numpy(a) for a in rope_tables(Tn, cfg.qk, cfg.rope))
            valid = seen.float()[None, :, None]
            return self.encoder(x, lambda i: dict(mask=mask, valid=valid, cos=cos, sin=sin)), n

        def logits(self, ids, enc, n):
            Tn, L = enc.shape[1], len(ids)
            mem = enc + self.pe * torch.from_numpy(sinusoids(cfg, Tn))[None]
            mem_mask = (torch.arange(Tn) < n)[None, None, :].expand(1, L, Tn)
            mask = torch.tril(torch.ones(L, L, dtype=torch.bool))[None]
            cos, sin = (torch.from_numpy(a) for a in rope_tables(L, cfg.qk, cfg.rope))
            x = torch.from_numpy(self.E.numpy()[np.asarray(ids)])[None] * math.sqrt(cfg.dim)    # (a lookup)
            ekv = {site: e(ids) for site, e in zip(cfg.sites, self.engrams)}
            x = self.decoder(x, lambda i: dict(mask=mask, cos=cos, sin=sin, mem=mem, mem_mask=mem_mask,
                                               ekv=ekv.get(i)))
            return self.head(x)[0]

        def transcribe(self, feats, n, language="en", max_tokens=None, pick=None):
            """Greedy: [bos, <language>] then the argmax token until eos. pick(logits row) -> id (default argmax)."""
            enc, m = self.encode(feats, n)
            ids = [cfg.bos, cfg.tag(language)]
            for _ in range(max_tokens or cfg.max_tokens):
                lg = self.logits(ids, enc, m)[-1]
                t = int(pick(lg)) if pick else int(torch.argmax(lg, dim=-1))
                if t == cfg.eos:
                    break
                ids.append(t)
            return ids[2:]
    return Whistle().eval()


def device_gates(runner, cov, n: int = 4, iters: int = 20):
    """The mHC gates on the device: z [..., 2n + n*n] -> (h_pre, h_post, h_res) by needle3_graph.mhc_gates_xy (sigmoids,
    the 20 log-domain Sinkhorn iterations and the exp in one VPU program a block of rows)."""
    import torch
    from ..needle3_graph import mhc_gates_xy

    def gates(z):
        N = z.shape[-1]
        x = z.detach().float().reshape(-1, N).contiguous().numpy()
        y = runner.rows(mhc_gates_xy, {"x": x}, N, n=n, iters=iters)
        cov.delems["mhc_gates"] += y.size
        y = torch.from_numpy(y).reshape(z.shape)
        return y[..., :n], y[..., n:2 * n], y[..., 2 * n:].reshape(*z.shape[:-1], n, n)
    return gates
