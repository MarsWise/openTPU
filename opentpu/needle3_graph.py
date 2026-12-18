"""Cactus Needle 3 on the device (resident graph, as kokoro_graph / sd_graph): a prompt's logits
[T, 8192] with every operation of the model on the device (MXU / VPU programs), against
llm/needle3.forward (itself equal to Cactus's Flax model: tests/test_needle3.py).

Mapping (no new RTL, no new MXU kernel):
- Hadamard MLP: folded on the host into two dense matrices (llm/needle3.hadamard_fold), so the
  device runs up (1024 x 768) -> silu(h c(x) + b2) -> down (768 x 1024); c(x) = 1 +
  softmax(x V) U: an 8-wide linear, a row softmax, an 8 -> 1024 linear.
- Attention: q / k heads of 48 laid out in 64 words as [24 | 0 x 8 | 24 | 0 x 8], so RoPE's
  pairs (i, i + 32) are the model's (i, i + 24) with its own 48-wide frequencies, the per-head
  ZC norm over 64 words is the 48's (gain x sqrt(48/64), eps x 48/64), and the GQA kernel takes
  one head size (64) for q / k / v with the score scale 48^-1/2 (Cactus's own flash path pads
  the same way). Causal: one key-prefix group a query row.
- mHC: one 3072 -> 24 linear for the three lane projections (scalars a folded in, offsets in the
  bias), then mhc_gates_k (sigmoid, 2 sigmoid, Sinkhorn 4 x 4 in the log domain, 20
  iterations) and the lane mixes mhc_in_k / mhc_out_k on the VPU.
- Engram: the 6 tables' rows copied by index (copies_k, like a token embedding), key / value
  projections, the values' 4-tap causal convolution at dilation 3 (taps_k), the gate
  engram_gate_k. The indices (a 32-bit hash of the input ids) are computed on the host with
  the token ids: integer XOR / multiply has no VPU op (reported, not hidden).
"""
from __future__ import annotations

import math

import numpy as np

from . import language as ol
from . import resident as RG
from .compiler import Tensor
from .kernels import lib
from .kernels.eltwise import rows_a_tile
from .llm import needle3 as N

DH = 64                      # the padded q / k head (and v's)


# ---------------------------------------------------------------- kernels
@ol.jit
def mhc_in_k(s, h, u, n: int, d: int, c0: int = 0, scale: float = 1.0, uniform: bool = False):
    """u [M, d] = scale * sum_i w_i s[:, i d:(i + 1) d], w_i = h[:, c0 + i] (or 1: uniform)."""
    M = s.shape[0]
    R = rows_a_tile(d, 3)
    tl, acc = ol.empty([R, d]), ol.empty([R, d])
    ht = None if uniform else ol.empty([R, h.shape[1]])
    for m0 in range(0, M, R):
        nr = min(R, M - m0)
        a = acc[0:nr, :]
        if ht is not None:
            ol.load(h[m0:m0 + nr, :], out=ht[0:nr, :])
        for i in range(n):
            v = tl[0:nr, :]
            ol.load(s[m0:m0 + nr, i * d:(i + 1) * d], out=v)
            if ht is not None:
                w = ol.sum(ht[0:nr, c0 + i:c0 + i + 1], axis=1)[:, None]
                v.set(v * w)
            if i == 0:
                a.set(v * scale if scale != 1.0 else v)
            else:
                a.set(a + (v * scale if scale != 1.0 else v))
        ol.store(u[m0:m0 + nr, :], a)


@ol.jit
def mhc_out_k(s, h, y, o, n: int, d: int, cpost: int = 4, cres: int = 8):
    """o lane i = sum_j h[:, cres + i n + j] s lane j + h[:, cpost + i] y."""
    M = s.shape[0]
    R = rows_a_tile(d, n + 2)
    lanes = [ol.empty([R, d]) for _ in range(n)]
    yt, acc = ol.empty([R, d]), ol.empty([R, d])
    ht = ol.empty([R, h.shape[1]])
    for m0 in range(0, M, R):
        nr = min(R, M - m0)
        ol.load(h[m0:m0 + nr, :], out=ht[0:nr, :])
        for j in range(n):
            ol.load(s[m0:m0 + nr, j * d:(j + 1) * d], out=lanes[j][0:nr, :])
        ol.load(y[m0:m0 + nr, :], out=yt[0:nr, :])
        for i in range(n):
            a = acc[0:nr, :]
            wp = ol.sum(ht[0:nr, cpost + i:cpost + i + 1], axis=1)[:, None]
            a.set(yt[0:nr, :] * wp)
            for j in range(n):
                w = ol.sum(ht[0:nr, cres + i * n + j:cres + i * n + j + 1], axis=1)[:, None]
                a.set(a + lanes[j][0:nr, :] * w)
            ol.store(o[m0:m0 + nr, i * d:(i + 1) * d], a)


def _mhc_gates_tile(v, n: int, iters: int) -> None:
    """mhc_gates_k's work on a loaded tile v [rows, 2n + n*n], in place."""
    r0 = 2 * n
    g = v[:, 0:2 * n]
    g.set(lib.sigmoid(g))
    hp = v[:, n:2 * n]
    hp.set(hp * 2.0)
    k = v[:, r0:r0 + n * n]
    k.set(k * ol.LOG2E)
    for _ in range(iters):
        for i in range(n):
            row = v[:, r0 + i * n:r0 + (i + 1) * n]
            mx = ol.max(row, axis=1)
            lse = ol.log2(ol.sum(ol.exp2(row - mx[:, None]), axis=1)) + mx
            row.set(row - lse[:, None])
            del mx, lse
        for j in range(n):
            cols = [v[:, r0 + i * n + j:r0 + i * n + j + 1] for i in range(n)]
            mx = cols[0] + 0.0
            for c in cols[1:]:
                mx.set(ol.maximum(mx, c))
            acc = ol.exp2(cols[0] - mx)
            for c in cols[1:]:
                acc.set(acc + ol.exp2(c - mx))
            lse = ol.log2(acc) + mx
            for c in cols:
                c.set(c - lse)
            del mx, acc, lse
    k.set(ol.exp2(k))


@ol.jit
def mhc_gates_k(z, n: int, iters: int = 20):
    """In place on z [M, 2n + n*n] (the lane projections' logits): columns 0..n-1 sigmoid
    (h_pre), n..2n-1 2 sigmoid (h_post), the rest Sinkhorn's doubly stochastic n x n, as
    architecture._sinkhorn: `iters` row / column log-normalizations (each a log-sum-exp after
    its maximum, in base 2), then exp. Needle 3's logits spread over up to ~230 within a matrix,
    past fp32's exp range: the linear-domain iteration underflows whole rows there."""
    M, C = z.shape
    R = max(1, min(M, ol.current().cfg.act_rows))
    t = ol.empty([R, C])
    for m0 in range(0, M, R):
        nr = min(R, M - m0)
        v = t[0:nr, :]
        ol.load(z[m0:m0 + nr, :], out=v)
        _mhc_gates_tile(v, n, iters)
        ol.store(z[m0:m0 + nr, :], v)


@ol.jit
def mhc_gates_xy(x, y, M: int, N: int, n: int, iters: int = 20):
    """mhc_gates_k from x [M, N] into y (torchdev's Runner.rows form: Whistle's lanes)."""
    R = max(1, min(M, ol.current().cfg.act_rows))
    t = ol.empty([R, N])
    for m0 in range(0, M, R):
        nr = min(R, M - m0)
        v = t[0:nr, :]
        ol.load(x[m0:m0 + nr, :], out=v)
        _mhc_gates_tile(v, n, iters)
        ol.store(y[m0:m0 + nr, :], v)


@ol.jit
def taps_k(x, taps, y, ntaps: int, dil: int, pad: int):
    """y[t] = sum_j taps[j] x[t - j dil] (a causal per-channel convolution): x [pad + M, C], its
    first `pad` rows zeros (the rows before the start), taps [ntaps * C] (tap-major), y [M, C]."""
    M, C = y.shape
    R = rows_a_tile(C, 3, reserve_vectors=ntaps + 2)
    tw = [ol.load(taps[j * C:(j + 1) * C])[None, :] for j in range(ntaps)]
    t, acc = ol.empty([R, C]), ol.empty([R, C])
    for m0 in range(0, M, R):
        nr = min(R, M - m0)
        a = acc[0:nr, :]
        for j in range(ntaps):
            v = t[0:nr, :]
            ol.load(x[pad + m0 - j * dil:pad + m0 - j * dil + nr, :], out=v)
            if j == 0:
                a.set(v * tw[0])
            else:
                a.set(a + v * tw[j])
        ol.store(y[m0:m0 + nr, :], a)


@ol.jit
def engram_gate_k(x, ek, ev, y, d: int, eps: float = 1e-6):
    """y = x + sigmoid(<rms_unit(x), rms_unit(ek)> / sqrt(d)) ev, per row."""
    M = x.shape[0]
    R = rows_a_tile(d, 3)
    tx, tk, tv = ol.empty([R, d]), ol.empty([R, d]), ol.empty([R, d])
    for m0 in range(0, M, R):
        nr = min(R, M - m0)
        vx, vk, vv = tx[0:nr, :], tk[0:nr, :], tv[0:nr, :]
        ol.load(x[m0:m0 + nr, :], out=vx)
        ol.load(ek[m0:m0 + nr, :], out=vk)
        ol.load(ev[m0:m0 + nr, :], out=vv)
        rx = ol.rsqrt(ol.sum(vx * vx, axis=1) * (1.0 / d) + eps)
        rk = ol.rsqrt(ol.sum(vk * vk, axis=1) * (1.0 / d) + eps)
        s = ol.sum(vx * vk, axis=1) * rx * rk * (1.0 / math.sqrt(d))
        alpha = ol.recip(ol.exp2(s * (-ol.LOG2E)) + 1.0)
        vx.set(vx + vv * alpha[:, None])
        ol.store(y[m0:m0 + nr, :], vx)


@ol.jit
def softmax_rows_k(x, y):
    """y = softmax(x) over each row (x [M, C], C small: the 8 gain logits)."""
    M, C = x.shape
    R = max(1, min(M, ol.current().cfg.act_rows))
    t = ol.empty([R, C])
    for m0 in range(0, M, R):
        nr = min(R, M - m0)
        v = t[0:nr, :]
        ol.load(x[m0:m0 + nr, :], out=v)
        mx = ol.max(v, axis=1)
        v.set(ol.exp2((v - mx[:, None]) * ol.LOG2E))
        v.set(v * ol.recip(ol.sum(v, axis=1))[:, None])
        ol.store(y[m0:m0 + nr, :], v)


@ol.jit
def hada_act_k(h, c, b, y):
    """y = silu(h c + b) (the Hadamard MLP's gained SiLU; b a row)."""
    M, C = h.shape
    R = rows_a_tile(C, 2)
    bv = ol.load(b)
    th, tc = ol.empty([R, C]), ol.empty([R, C])
    for m0 in range(0, M, R):
        nr = min(R, M - m0)
        vh, vc = th[0:nr, :], tc[0:nr, :]
        ol.load(h[m0:m0 + nr, :], out=vh)
        ol.load(c[m0:m0 + nr, :], out=vc)
        vh.set(lib.silu(vh * vc + bv[None, :]))
        ol.store(y[m0:m0 + nr, :], vh)


# ---------------------------------------------------------------- weights for the layout
def _qk_rows(n_heads, qk=48):
    """Each padded 64-row head's source row in the model's 48 (or -1: a zero row)."""
    half = qk // 2
    src = []
    for h in range(n_heads):
        for p in range(DH):
            src.append(h * qk + p if p < half else
                       h * qk + half + p - DH // 2 if DH // 2 <= p < DH // 2 + half else -1)
    return np.asarray(src)


def _pad_rows(w, src):
    """w [rows, ...] -> [len(src), ...] with zero rows where src < 0."""
    out = np.zeros((len(src),) + w.shape[1:], np.float32)
    ok = src >= 0
    out[ok] = w[src[ok]]
    return out


def _copy(g, name, x: RG.DT, dst) -> None:
    """x -> dst(r0, r1) in row blocks that fit TMEM (a whole [160, 768] is 122880 words)."""
    g._rowwise(name, RG.copy_k, x.L, x.C, lambda r0, r1: dict(x=x.rows(r0, r1), y=dst(r0, r1)))


def build(g: RG.Graph, spec: N.Spec, W: dict, ids, layers: int | None = None,
          dbg: dict | None = None, dbg_layer: int = 0) -> RG.DT:
    """The prompt's logits [T, out_vocab] (one causal pass; T <= the window). layers: the
    first ones only (a test's); dbg: filled with layer dbg_layer's intermediate tensors."""
    dbg = {} if dbg is None else dbg
    ids = [int(t) for t in ids]
    T, d, n, H, KV, qk = len(ids), spec.d, spec.lanes, spec.heads, spec.kv_heads, spec.qk
    if T > spec.window:
        raise ValueError("Needle 3 on the device: a prompt within the 1024-token window")
    f32 = lambda a: np.asarray(a, np.float32)
    B, S = "stack/layers/block/", "stack/"
    gw = lambda k, l: f32(W[B + k][l])

    # ---- embedding and the lanes
    E = f32(W["embedding/embedding"])
    table = g.const(E * np.float32(math.sqrt(d)))
    x0 = g.tensor(T, d)
    g.copy_rows(Tensor(table, (spec.vocab, d), (d, 1)), x0.rows(),
                [(t, r, 0) for r, t in enumerate(ids)], d, name="embed")
    s = g.tensor(T, n * d)
    for i in range(n):
        _copy(g, f"lanes.{i}", x0, lambda r0, r1, i=i: Tensor(s.addr + 4 * (r0 * n * d + i * d),
                                                             (r1 - r0, d), (n * d, 1)))

    # ---- engram: per site (ek, ev), its rows fetched by the host-computed indices
    idx = N.engram_indices(ids, spec.orders, spec.ehash, spec.slots)
    pad_e = (N.ENGRAM_TAPS - 1) * max(spec.orders)
    ekv = {}
    for si, layer in enumerate(spec.sites):
        P = f"engrams_{si}/"
        tabs = f32(W[P + "embedding"])                          # [6, slots, 128]
        e = g.tensor(T, tabs.shape[0] * spec.sub)
        for t_ in range(tabs.shape[0]):
            order = spec.orders[t_ // spec.ehash]
            tb = g.const(tabs[t_])
            g.copy_rows(Tensor(tb, (spec.slots, spec.sub), (spec.sub, 1)),
                        Tensor(e.addr, (T, e.C), (e.C, 1)),
                        [(int(idx[r, t_]), r, t_ * spec.sub) for r in range(order - 1, T)],
                        spec.sub, name=f"engram{si}.rows{t_}")
        ek = g.linear(e, f32(W[P + "key_proj/kernel"]).T, None, name=f"engram{si}.k")
        evp = g.tensor(T, d, pad=pad_e)
        g.linear(e, f32(W[P + "value_proj/kernel"]).T, None, y=RG.DT(evp.addr + 4 * pad_e * d, T, d),
                 name=f"engram{si}.v")
        ev = g.tensor(T, d)
        g.op(f"engram{si}.taps", taps_k, x=Tensor(evp.addr, (pad_e + T, d), (d, 1)),
             taps=g.vec(f32(W[P + "taps"])),
             y=ev.rows(), ntaps=N.ENGRAM_TAPS, dil=max(spec.orders), pad=pad_e)
        ekv[layer] = (ek, ev)

    # ---- RoPE tables of the padded heads: (i, i + 32) pairs, the model's 24 frequencies
    cos_m, sin_m = N.rope_tables(T, qk, spec.theta)               # [T, 24]
    cos = np.ones((T, DH // 2), np.float32)
    sin = np.zeros((T, DH // 2), np.float32)
    cos[:, :qk // 2], sin[:, :qk // 2] = cos_m, sin_m
    ct, st_ = g.tensor(T, DH // 2), g.tensor(T, DH // 2)
    g.consts.append((ct.addr, cos))
    g.consts.append((st_.addr, sin))
    qsrc, ksrc = _qk_rows(H, qk), _qk_rows(KV, qk)
    ntap = spec.taps
    groups = [(r, r + 1, r + 1) for r in range(T)]
    pre_off, post_off = N.lane_offsets(spec)
    shrink = math.sqrt(qk / DH)

    for l in range(spec.layers if layers is None else layers):
        tag = f"l{l}"
        # -- mHC gates
        nx = g.rms_norm(s, np.ones(n * d, np.float32), N.EPS, name=tag + ".nx")
        wcat = np.concatenate([
            f32(W[S + "mhc_a_pre"][l]) * f32(W[S + "mhc_phi_pre"][l]).T,
            f32(W[S + "mhc_a_post"][l]) * f32(W[S + "mhc_phi_post"][l]).T,
            f32(W[S + "mhc_a_res"][l]) * f32(W[S + "mhc_phi_res"][l]).T])
        bcat = np.concatenate([f32(W[S + "mhc_b_pre"][l]) + pre_off[l],
                               f32(W[S + "mhc_b_post"][l]) + post_off[l],
                               f32(W[S + "mhc_b_res"][l]).reshape(-1)])
        z = g.linear(nx, wcat, bcat, name=tag + ".mhc")
        rb = g.cfg.act_rows                 # (20 Sinkhorn iterations: ~1900 VOPs a row block,
        for i, r0 in enumerate(range(0, T, rb)):           # IMEM holds 4096 instructions)
            g.op(f"{tag}.gates.{i}", mhc_gates_k, z=z.rows(r0, min(T, r0 + rb)), n=n)
        u0 = g.tensor(T, d)
        g.op(tag + ".in", mhc_in_k, s=s.rows(), h=z.rows(), u=u0.rows(), n=n, d=d)

        # -- block
        x = u0
        if l in ekv:
            x = g.tensor(T, d)
            g.op(tag + ".engram", engram_gate_k, x=u0.rows(), ek=ekv[l][0].rows(),
                 ev=ekv[l][1].rows(), y=x.rows(), d=d)
        xn = g.rms_norm(x, 1 + gw("ZCRMSNorm_0/scale", l), N.EPS, name=tag + ".norm0")
        P = "self_attn/"
        wq = _pad_rows(gw(P + "q_proj/kernel", l).T, qsrc)
        wk = _pad_rows(gw(P + "k_proj/kernel", l).T, ksrc)
        wv = gw(P + "v_proj/kernel", l).T
        proj = {}
        for nm, w, src, heads in (("q", wq, qsrc, H), ("k", wk, ksrc, KV), ("v", wv, None, KV)):
            C = heads * DH
            raw = g.tensor(T, C, pad=ntap - 1)
            g.linear(xn, w, None, y=RG.DT(raw.addr + 4 * (ntap - 1) * C, T, C),
                     name=f"{tag}.{nm}")
            taps = gw(P + f"{nm}_taps", l)                        # [3, heads * width]
            if src is not None:
                taps = _pad_rows(taps.T, src).T
            out = g.tensor(T, C)
            g.op(f"{tag}.{nm}taps", taps_k, x=Tensor(raw.addr, (ntap - 1 + T, C), (C, 1)),
                 taps=g.vec(np.ascontiguousarray(taps)),
                 y=out.rows(), ntaps=ntap, dil=1, pad=ntap - 1)
            proj[nm] = out
        for nm, heads in (("q", H), ("k", KV)):
            gain = np.zeros(DH, np.float32)
            gsrc = _qk_rows(1, qk)
            gain[gsrc >= 0] = (1 + gw(P + f"{nm}_norm/scale", l))[gsrc[gsrc >= 0]] * shrink
            per = 480                       # (rows a program: IMEM's 4096 instructions)
            for i, r0 in enumerate(range(0, T * heads, per)):
                view = RG.DT(proj[nm].addr + 4 * r0 * DH, min(per, T * heads - r0), DH)
                g.rms_norm(view, gain, N.EPS * qk / DH, y=view, name=f"{tag}.{nm}norm.{i}")
            g.op(f"{tag}.{nm}rope", RG.rope_k, x=proj[nm].rows(), cos=ct.rows(), sin=st_.rows(),
                 y=proj[nm].rows(), H=heads, dh=DH)
        o = g.attention(proj["q"], proj["k"], proj["v"], H, KV, DH, groups,
                        scale=qk ** -0.5, name=tag + ".attn")
        gate = g.linear(xn, gw(P + "gate_proj/kernel", l).T, None, act="none", name=tag + ".gate")
        g.unary(gate, "sigmoid", y=gate, name=tag + ".gate_sig")
        g.mul(o, gate, y=o, name=tag + ".gated")
        a = g.linear(o, gw(P + "out_proj/kernel", l).T, None, name=tag + ".out")
        a2 = g.rms_norm(a, 1 + gw("post_attn_norm/scale", l), N.EPS, name=tag + ".postnorm")
        x1 = g.tensor(T, d)
        _copy(g, tag + ".x1", x, lambda r0, r1: x1.rows(r0, r1))
        g.axpy(x1, a2, float(N.sigmoid(np.float64(W[B + "attn_gate"][l]))), name=tag + ".res1")
        # -- Hadamard MLP (folded)
        up, b2, down, V, U = N.hadamard_fold(W, l, d)
        hn = g.rms_norm(x1, 1 + gw("pre_hada_norm/scale", l), N.EPS, name=tag + ".hnorm")
        cl = g.linear(hn, V.T, None, name=tag + ".cond_logits")
        cs = g.tensor(T, cl.C)
        g.op(tag + ".cond_softmax", softmax_rows_k, x=cl.rows(), y=cs.rows())
        cond = g.linear(cs, U.T, np.ones(U.shape[1], np.float32), name=tag + ".cond")
        hu = g.linear(hn, up, None, name=tag + ".up")
        ha = g.tensor(T, hu.C)
        g.op(tag + ".act", hada_act_k, h=hu.rows(), c=cond.rows(), b=g.vec(b2), y=ha.rows())
        m = g.linear(ha, down, None, name=tag + ".down")
        # y = block(u0) - u0 = x1 + m - u0
        y = g.tensor(T, d)
        _copy(g, tag + ".y", x1, lambda r0, r1: y.rows(r0, r1))
        g.axpy(y, m, 1.0, name=tag + ".ym")
        g.axpy(y, u0, -1.0, name=tag + ".yu")
        # -- the lanes' update
        s2 = g.tensor(T, n * d)
        g.op(tag + ".out_lanes", mhc_out_k, s=s.rows(), h=z.rows(), y=y.rows(), o=s2.rows(),
             n=n, d=d, cpost=n, cres=2 * n)
        if l == dbg_layer:
            if l in ekv:
                dbg.update(ek=ekv[l][0], ev=ekv[l][1])
            dbg.update(x0=x0, nx=nx, z=z, u0=u0, x=x, xn=xn, q=proj["q"], k=proj["k"],
                       v=proj["v"], o=o, a=a, x1=x1, cond=cond, ha=ha, m=m, y=y, s1=s2)
        s = s2

    dbg["s_last"] = s
    xm = g.tensor(T, d)
    g.op("lanes_mean", mhc_in_k, s=s.rows(), h=s.rows(), u=xm.rows(), n=n, d=d,
         scale=1.0 / n, uniform=True)
    xf = g.rms_norm(xm, 1 + f32(W[S + "final_norm/scale"]), N.EPS, name="final_norm")
    return g.linear(xf, E[: spec.out_vocab], None, name="head")
