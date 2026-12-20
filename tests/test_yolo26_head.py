"""YOLO26's end-to-end head on the device (kernels/yolo26_head.py) against its numpy reference: decode, top-K with
ties (the lower index first), LDX row gather; ISA simulator."""
import numpy as np


def test_head_kernels_equal_reference():
    from opentpu.isasim import lean_config
    from opentpu.kernels import yolo26_head as YH
    from opentpu.runtime import Input, Output
    from opentpu.torchdev import Runner
    R = Runner("isa", cfg=lean_config(DRAM_BYTES=1 << 26))
    rng = np.random.default_rng(0)
    lv = [(rng.uniform(0, 5, (8, 8, 4)).astype("f"), rng.standard_normal((8, 8, 80)).astype("f"), 8.0),
          (rng.uniform(0, 5, (4, 4, 4)).astype("f"), rng.standard_normal((4, 4, 80)).astype("f"), 16.0),
          (rng.uniform(0, 5, (2, 2, 4)).astype("f"), rng.standard_normal((2, 2, 80)).astype("f"), 32.0)]
    lv[1][1][1, 2, 5] = 50.0
    lv[0][1][3, 3, 7] = 50.0                         # equal scores: the lower index first
    Ts, Ss = [], []
    for box, cls, s in lv:
        h, w, _ = box.shape
        n = h * w
        o = R.run(YH.decode_k, out="T", _also=("S",), box=Input(box.reshape(n, 4)), cls=Input(cls.reshape(n, 80)),
                  anc=Input(YH.anchors(h, w)), T=Output((n, YH.TC)), S=Output((n, 1)), n=n, ncls=80, stride=s,
                  size=64.0)
        Ts.append(o["T"])
        Ss.append(o["S"])
    T, S = np.concatenate(Ts), np.concatenate(Ss).reshape(1, -1)
    N, K = S.shape[1], 10
    idx = R.run(YH.topk_k, out="idx", x=Input(S), io=Input(np.arange(N, dtype="f")[None]), idx=Output((K,)),
                N=N, K=K)
    assert list(idx[:2].astype(int)) == [27, 70]
    O = R.run(YH.gather_k, out="O", T=Input(T), idx=Input(idx.astype("f")), O=Output((K, YH.TC)), K=K)
    wl, wb = YH.reference(lv, 64.0, K)
    assert np.array_equal(O[:, :80], wl)
    assert np.abs(O[:, 80:84] - wb).max() < 1e-5
