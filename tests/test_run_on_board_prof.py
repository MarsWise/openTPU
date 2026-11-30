"""torchdev.run_on_board records where the time of a card call goes (write / load / run / read)."""
import numpy as np

from opentpu import torchdev as T
from opentpu.isasim import lean_config
from opentpu.kernels import conv as C
from opentpu.runtime import Input, Output, Weight, compile_kernel


class FakeBoard:
    def __init__(self):
        self.calls = []

    def write(self, addr, data):
        self.calls.append(("write", addr, len(data)))

    def load(self, addr, prog):
        self.calls.append(("load", addr))

    def run(self, timeout=0):
        return {"cycles": 7}

    def read(self, addr, n):
        self.calls.append(("read", addr, n))
        return np.zeros(n, np.uint8)


def test_profile_counts_every_phase():
    cfg = lean_config()
    rng = np.random.default_rng(0)
    H = W = 8
    ci, co, k = 4, 8, 3
    x = rng.standard_normal((H, W, ci)).astype(np.float32)
    w = rng.standard_normal((co, ci, k, k)).astype(np.float32)
    OH, OW, *_ = C.geometry(H, W, ci, k, k, 1, 1, cfg.D)
    comp, imgs = compile_kernel(C.conv2d, cfg, x=Input(C.pad_input(x, k, k, 1, 1, cfg.D)),
                                w=Weight(C.pack_conv_weight(w, cfg.D), fmt="int8"),
                                b=Input(np.zeros(co, np.float32)), y=Output((OH * OW, co)), H=H, W=W,
                                Cin=ci, Cout=co, KH=k, KW=k, stride=1, pad=1, act="none")
    b = FakeBoard()
    out, st = T.run_on_board(b, comp, imgs[0], out="y")
    p = b.__dict__["_otpu_prof"]
    assert out.shape == (OH * OW, co) and st["cycles"] == 7
    assert p["n"] == 1 and p["write_b"] > 0 and p["read_b"] == 4 * OH * OW * co
    assert [c[0] for c in b.calls] == ["write", "load", "read"]
