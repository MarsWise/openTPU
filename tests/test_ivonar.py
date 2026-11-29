"""opentpu/ivonar.py: q2_g128 -> TMM GSC conversion (lossless), and the Mamba-3 one-token step against
the runtime's own PyTorch module (IVONAR_SRC = ivonar-inference/src, optional: it runs that
repository's code, so it is only set by someone who has read it)."""
import os
import sys

import numpy as np
import pytest

from opentpu import ivonar as V
from opentpu import quant as Q


def _q2g128(rng, n, k):
    """Random ternary codes and fp16 scales in their packing (code = value + 1, 4 a byte, LSB first)."""
    t = rng.integers(-1, 2, (n, k)).astype(np.int8)
    codes = (t + 1).astype(np.uint8)
    kb = -(-k // 4)
    packed = np.zeros((n, kb), np.uint8)
    for lane in range(4):
        part = codes[:, lane::4]
        packed[:, :part.shape[1]] |= part << (2 * lane)
    scales = (rng.random((n, -(-k // 128))) * 0.5 + 0.1).astype(np.float16)
    return t, packed, scales


@pytest.mark.parametrize("n,k", [(8, 256), (5, 768), (4, 192), (3, 4480)])
def test_q2g128_to_gsc_is_lossless(n, k):
    rng = np.random.default_rng(k)
    t, packed, scales = _q2g128(rng, n, k)
    w = V.unpack_q2g128(packed, scales, k)
    want = t.astype(np.float32) * np.repeat(scales.astype(np.float32), 128, axis=1)[:, :k]
    np.testing.assert_array_equal(w, want)
    payload, sc, kp = V.to_gsc(packed, scales, k)
    assert kp % 128 == 0 and kp >= k
    # the card's symbols (00 = 0, 01 = +1, 10 = -1) and fp32 group scales give the same weights
    wp = np.pad(want, ((0, 0), (0, kp - k)))
    sym = Q.pack_ternary_mxu(np.sign(wp).astype(np.int8), 128)
    np.testing.assert_array_equal(payload, sym)
    sc32 = sc.view("<f4").reshape(n, -1)
    for gi in range(sc32.shape[1]):
        blk = np.abs(wp[:, gi * 128:(gi + 1) * 128]).max(axis=1)
        np.testing.assert_array_equal(sc32[:, gi], blk)


def test_reserved_code_is_refused():
    packed = np.full((1, 32), 0xFF, np.uint8)
    with pytest.raises(ValueError):
        V.unpack_q2g128(packed, np.ones((1, 1), np.float16), 128)


SRC = os.environ.get("IVONAR_SRC")


@pytest.mark.skipif(not SRC, reason="IVONAR_SRC (ivonar-inference/src) is not set")
def test_mamba_step_matches_the_runtime():
    import types
    import torch
    # load only quantization.py and recurrent.py: the package __init__ pulls in the web server (fastapi)
    pkg = types.ModuleType("ivonar_inference")
    pkg.__path__ = [os.path.join(SRC, "ivonar_inference")]
    sys.modules.setdefault("ivonar_inference", pkg)
    from ivonar_inference.quantization import TernaryLinear
    from ivonar_inference.recurrent import RecurrentMixer
    rng = np.random.default_rng(3)
    H, heads, S, ck = 256, 4, 8, 4

    def lin(n, k):
        _, packed, scales = _q2g128(rng, n, k)
        return TernaryLinear(torch.from_numpy(packed), torch.from_numpy(scales), k), \
            V.unpack_q2g128(packed, scales, k)
    (tin, win), (tbc, wbc), (tout, wout) = lin(2 * H, H), lin(heads * 3 * S, H), lin(H, H)
    log_decay = rng.standard_normal((heads, S)).astype(np.float32)
    theta = rng.standard_normal((heads, S)).astype(np.float32)
    skip = rng.standard_normal((heads, H // heads)).astype(np.float32)
    cw = (rng.standard_normal((H, 1, ck)) * 0.5).astype(np.float32)
    cb = rng.standard_normal(H).astype(np.float32) * 0.1
    ref = RecurrentMixer(tin, tbc, tout, torch.from_numpy(log_decay), torch.from_numpy(theta),
                         torch.from_numpy(skip), torch.from_numpy(cw), torch.from_numpy(cb), heads, S)
    mine = V.Mamba(win, wbc, wout, log_decay, theta, skip, cw, cb, heads, S)
    st_ref, st = None, mine.initial_state()
    worst = 0.0
    for i in range(6):
        x = rng.standard_normal(H).astype(np.float32)
        with torch.no_grad():
            y_ref, st_ref = ref(torch.from_numpy(x)[None, None], st_ref)
        y, st = mine.step(x, st)
        worst = max(worst, float(np.linalg.norm(y - y_ref[0, 0].numpy()) / np.linalg.norm(y_ref)))
    assert worst < 2e-3, worst
