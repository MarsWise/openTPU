"""Cactus Needle 3: the NumPy reference (llm/needle3.py) and the device graph (needle3_graph.py).

- the engram hash and the folded Hadamard MLP against their direct forms (always);
- the device kernels (mhc gates with Sinkhorn in the log domain, lane mixes, taps, the engram
  gate, the row softmax, the gained SiLU) on the ISA against NumPy (always);
- with the checkpoint (OTPU_NEEDLE3_DIR, default /home/claude/models/needle3): the reference
  against Cactus's own Flax model's logits recorded here (its argmax a row and logits there:
  tools of /tmp/cref_run/flax_ref.py, cactus 4.2.0 architecture.py), the whole 20-layer graph on
  the ISA against the reference, and tools/needle3_card.py's per-token copies (a row's embedding
  and engram rows written into the fixed-length graph's buffers give that row's logits)."""
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from opentpu import needle3_graph as G
from opentpu import resident as RG
from opentpu.isasim import lean_config
from opentpu.llm import needle3 as N

DIR = os.environ.get("OTPU_NEEDLE3_DIR", "/home/claude/models/needle3")
HAVE = os.path.exists(os.path.join(DIR, "checkpoints", "needle3.safetensors"))
IDS = [2, 345, 17, 999, 4000, 77, 8000, 12, 5, 600, 3001, 42]
# Cactus's Flax model (fp32) on IDS: each row's argmax and its logit
FLAX_ARGMAX = [4, 8105, 41, 8116, 4000, 999, 301, 12, 38, 285, 2437, 7063]
FLAX_TOP = [1.3878, -0.9461, 4.4577, 0.517, 1.1539, 1.0634, 1.6826, -3.964, -0.5235, 1.5097,
            2.4473, 3.2803]


def _cos(a, b):
    return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


def _cfg():
    return lean_config(DRAM_BYTES=1 << 30)


def test_engram_hash_is_fnv_32bit():
    """architecture.engram_indices' arithmetic: uint32 wrap of (acc ^ token) * prime."""
    ids = [2, 7, 8191, 4000]
    idx = N.engram_indices(ids)
    assert idx.shape == (4, 6) and idx.min() >= 0 and idx.max() < 18432
    seed = (N.ENGRAM_SEED * 1) & 0xFFFFFFFF            # order 2, hash 0, position 2
    acc = ((seed ^ ids[2]) * N.ENGRAM_PRIME) & 0xFFFFFFFF
    acc = ((acc ^ ids[1]) * N.ENGRAM_PRIME) & 0xFFFFFFFF
    assert idx[2, 0] == (acc ^ (acc >> 15)) % 18432


def test_sinkhorn_kernel_log_domain_wide_logits():
    """mhc_gates_k: sigmoid, 2 sigmoid and Sinkhorn on logits spread over ~230 (Needle 3's layer 7):
    the linear-domain iteration underflows there, the log-domain one matches NumPy."""
    rng = np.random.default_rng(1)
    M, n = 10, 4
    z0 = rng.normal(size=(M, 2 * n + n * n)).astype(np.float32) * 3
    z0[:, 2 * n:] *= np.linspace(1, 40, M)[:, None].astype(np.float32)
    g = RG.Graph(_cfg())
    z = g.tensor(M, z0.shape[1])
    g.op("gates", G.mhc_gates_k, z=z.rows(), n=n)
    img = g.image()
    g.put(img, z, z0)
    img, _ = RG.run_isa(g.cfg, g.compile(), img)
    out = g.read(img, z)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[:, :n], N.sigmoid(z0[:, :n]), atol=1e-5)
    np.testing.assert_allclose(out[:, n:2 * n], 2 * N.sigmoid(z0[:, n:2 * n]), atol=1e-5)
    want = N.sinkhorn(z0[:, 2 * n:].reshape(M, n, n)).reshape(M, -1)
    np.testing.assert_allclose(out[:, 2 * n:], want, atol=2e-4)


def test_lane_kernels_taps_gate_softmax_act():
    rng = np.random.default_rng(2)
    T, d, n = 9, 32, 4
    s0 = rng.normal(size=(T, n * d)).astype(np.float32)
    h0 = rng.uniform(0, 1, size=(T, 2 * n + n * n)).astype(np.float32)
    y0 = rng.normal(size=(T, d)).astype(np.float32)
    g = RG.Graph(_cfg())
    s, h, y = g.tensor(T, n * d), g.tensor(T, h0.shape[1]), g.tensor(T, d)
    u, o, um = g.tensor(T, d), g.tensor(T, n * d), g.tensor(T, d)
    g.op("in", G.mhc_in_k, s=s.rows(), h=h.rows(), u=u.rows(), n=n, d=d)
    g.op("out", G.mhc_out_k, s=s.rows(), h=h.rows(), y=y.rows(), o=o.rows(), n=n, d=d)
    g.op("mean", G.mhc_in_k, s=s.rows(), h=s.rows(), u=um.rows(), n=n, d=d, scale=0.25,
         uniform=True)
    # taps (causal, dilation 3, 4 taps)
    taps0 = rng.normal(size=(4, d)).astype(np.float32)
    xp = g.tensor(T, d, pad=9)
    ty = g.tensor(T, d)
    g.op("taps", G.taps_k, x=RG.Tensor(xp.addr, (9 + T, d), (d, 1)), taps=g.vec(taps0),
         y=ty.rows(), ntaps=4, dil=3, pad=9)
    ek, ev, gy = g.tensor(T, d), g.tensor(T, d), g.tensor(T, d)
    g.op("gate", G.engram_gate_k, x=y.rows(), ek=ek.rows(), ev=ev.rows(), y=gy.rows(), d=d)
    sm = g.tensor(T, 8)
    smy = g.tensor(T, 8)
    g.op("softmax", G.softmax_rows_k, x=sm.rows(), y=smy.rows())
    hc, ha = g.tensor(T, d), g.tensor(T, d)
    b2 = rng.normal(size=d).astype(np.float32)
    g.op("act", G.hada_act_k, h=y.rows(), c=hc.rows(), b=g.vec(b2), y=ha.rows())
    img = g.image()
    xv = rng.normal(size=(T, d)).astype(np.float32)
    ekv, evv = rng.normal(size=(T, d)).astype(np.float32), rng.normal(size=(T, d)).astype(np.float32)
    smv, hcv = rng.normal(size=(T, 8)).astype(np.float32) * 4, rng.normal(size=(T, d)).astype(np.float32)
    for t, v in ((s, s0), (h, h0), (y, y0), (xp, xv), (ek, ekv), (ev, evv), (sm, smv), (hc, hcv)):
        g.put(img, t, v)
    img, _ = RG.run_isa(g.cfg, g.compile(), img)
    L = s0.reshape(T, n, d)
    np.testing.assert_allclose(g.read(img, u), np.einsum("tn,tnc->tc", h0[:, :n], L), atol=1e-4)
    hres = h0[:, 2 * n:].reshape(T, n, n)
    want = np.einsum("tij,tjc->tic", hres, L) + h0[:, n:2 * n, None] * y0[:, None, :]
    np.testing.assert_allclose(g.read(img, o), want.reshape(T, -1), atol=1e-4)
    np.testing.assert_allclose(g.read(img, um), L.mean(1), atol=1e-5)
    np.testing.assert_allclose(g.read(img, ty), sum(taps0[j] * N.shift(xv, 3 * j) for j in range(4)),
                               atol=1e-4)
    al = N.sigmoid((N.rms_unit(y0) * N.rms_unit(ekv)).sum(-1, keepdims=True) / math.sqrt(d))
    np.testing.assert_allclose(g.read(img, gy), y0 + al * evv, atol=1e-4)
    e = np.exp(smv - smv.max(-1, keepdims=True))
    np.testing.assert_allclose(g.read(img, smy), e / e.sum(-1, keepdims=True), atol=1e-5)
    np.testing.assert_allclose(g.read(img, ha), N.silu(y0 * hcv + b2), atol=1e-4)


@pytest.mark.skipif(not HAVE, reason="no Needle 3 checkpoint")
def test_hadamard_fold_equals_the_kronecker_stages():
    spec, W = N.load(DIR)
    x = np.random.default_rng(0).normal(size=(5, spec.d))
    up, b2, down, V, U = N.hadamard_fold(W, 3)
    cv = x @ V
    cv = np.exp(cv - cv.max(-1, keepdims=True))
    cond = 1 + (cv / cv.sum(-1, keepdims=True)) @ U
    y = N.silu((x @ up.T) * cond + b2) @ down.T
    assert np.abs(y - N.hadamard_mlp_ref(W, 3, x)).max() < 1e-3


@pytest.mark.skipif(not HAVE, reason="no Needle 3 checkpoint")
def test_reference_matches_cactus_flax():
    """llm/needle3.forward against Cactus's Flax model run on IDS (fp32): cos 1.000000 every row,
    max |diff| 1.4e-4, argmax equal (measured 2026-11-29); the recorded argmax ids here."""
    spec, W = N.load(DIR)
    r = N.forward(spec, W, IDS)
    if FLAX_ARGMAX is not None:
        assert r.argmax(1).tolist() == FLAX_ARGMAX
        np.testing.assert_allclose(r[np.arange(len(IDS)), FLAX_ARGMAX], FLAX_TOP, atol=2e-3)


@pytest.mark.skipif(not HAVE, reason="no Needle 3 checkpoint")
def test_device_graph_and_token_copies_on_the_isa():
    """The 20-layer graph of 8 positions with only the first 5 ids written, then row 5's
    embedding and engram rows copied by tools/needle3_card.py's per-token program: rows 0..5's
    logits against the reference of the 6 ids (cosine > 0.999)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import needle3_card as NC
    spec, W = N.load(DIR)
    ids = IDS[:6]
    g = RG.Graph(_cfg())
    out = G.build(g, spec, W, ids[:5] + [0, 0, 0])
    gl = RG.Tensor(0, (g.cfg.DRAM_BYTES // 512, 128), (128, 1))
    addr = NC.token_addresses(g)
    g.op("tok", RG.copies_k, src=gl, dst=gl,
         moves=tuple(NC.token_moves(spec, addr, ids + [0, 0], [5])), width=128)
    ops = g.ops                                  # the card's order: the prompt's copies, the
    g.ops = ([op for op in ops[:-1] if NC.is_token_op(op[0])] + [ops[-1]]   # token's, the chain
             + [op for op in ops[:-1] if not NC.is_token_op(op[0])])
    img = g.image()
    img, _ = RG.run_isa(g.cfg, g.compile(), img)
    dev = g.read(img, out)[:6]
    ref = N.forward(spec, W, ids)
    cos = _cos(dev, ref)
    assert cos.min() > 0.999, cos
