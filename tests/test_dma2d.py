"""LD / ST 2-D (Config.DMA2D, docs/nextgen/DMA2D_DESIGN.md): the encoding, the ISA simulator's
semantics against row-by-row transfers, the wait footprints, and compiled kernels bit for bit
against the row-by-row lowering."""
import numpy as np
import pytest

from opentpu import isa as I
from opentpu import waits as W
from opentpu.isasim import Machine, lean_config


def test_encoding_and_refusals():
    a = I.ld(0x1000, 64, 16, rows=5, srs=256, drs=20)
    assert a.w[:6] == [0x1000, 64, 16, 5, 256, 20]
    assert I.ld(0x1000, 64, 16).w[3:] == [0, 0, 0, 0]          # 1-D: w4..w6 zero, as before
    assert I.st(0, 0, 8, rows=1).w[3:] == [0, 0, 0, 0]
    with pytest.raises(Exception):
        I.ld(0, 0, 8, rows=1, srs=64)                          # strides without rows
    with pytest.raises(Exception):
        I.st(0, 0, 8, rows=I.DMA2D_MAX_ROWS + 1, srs=64, drs=8)


def _run(prog, dram, tm, dma2d=True):
    cfg = lean_config(DRAM_BYTES=1 << 20, DMA2D=dma2d)
    m = Machine(cfg, [prog + [I.halt()]], [dram.copy()])
    s = m.slices[0]
    s.tmem[:tm.size] = tm
    m.run()
    return s


@pytest.mark.parametrize("op", ["ld", "st"])
def test_sim_2d_equals_rows(op):
    rng = np.random.default_rng(0)
    rows, n, srs, drs = 7, 13, 4 * 48, 21
    dram = rng.integers(0, 255, 1 << 20, dtype=np.uint8)
    tm = rng.standard_normal(4096).astype(np.float32)
    f = I.ld if op == "ld" else I.st
    s2 = _run([f(0x2000, 100, n, rows=rows, srs=srs, drs=drs)], dram, tm)
    s1 = _run([f(0x2000 + r * srs, 100 + r * drs, n) for r in range(rows)], dram, tm)
    assert np.array_equal(s1.tmem[:4096], s2.tmem[:4096])
    assert np.array_equal(s1.m32, s2.m32)


def test_sim_refuses_2d_without_the_cap():
    with pytest.raises(Exception):
        _run([I.ld(0, 0, 8, rows=2, srs=64, drs=8)], np.zeros(1 << 20, np.uint8),
             np.zeros(16, np.float32), dma2d=False)


def test_footprint_covers_the_rows():
    R = [(0, 0)] * 16
    fp = W.footprint(I.st(0x1000, 50, 16, rows=4, srs=1024, drs=16), R)
    fp1 = W.footprint(I.st(0x1000 + 3 * 1024, 50 + 48, 16), R)
    # the 2-D footprint holds the last row's (a conservative span over every row)
    assert W.conflict(fp, fp1)
    assert not W.conflict(fp, W.footprint(I.st(0x1000 + 4 * 1024, 2000, 16), R), dram_only=True)


def test_stem_graph_bit_exact_and_fewer_instructions(tmp_path):
    """A YOLO-style stem + concat graph compiled with DMA2D equals the row-by-row lowering bit for
    bit on the ISA simulator, with fewer instructions."""
    torch = pytest.importorskip("torch")
    from torch import nn
    from opentpu import onnx_cnn as O, onnx_graph as OG

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.SiLU())
            self.b = nn.Sequential(nn.Conv2d(16, 8, 1), nn.SiLU())
            self.c = nn.Sequential(nn.Conv2d(8, 8, 3, 1, 1), nn.SiLU())
            self.d = nn.Sequential(nn.Conv2d(32, 16, 1), nn.SiLU())

        def forward(self, x):
            a = self.a(x)
            b = self.b(a)
            return self.d(torch.cat([a, b, self.c(b)], 1))

    torch.manual_seed(0)
    p = tmp_path / "m.onnx"
    torch.onnx.export(M().eval(), torch.randn(1, 3, 32, 32), str(p), opset_version=18,
                      input_names=["x"], output_names=["y"], dynamo=False)
    g = O.load(str(p))
    x = np.random.default_rng(1).standard_normal((1, 3, 32, 32)).astype(np.float32)
    outs, counts = [], []
    for dma2d in (False, True):
        cfg = lean_config(DRAM_BYTES=1 << 26, DMA2D=dma2d)
        lo = OG.build(g, cfg)
        img = lo.plan.image(lo.plan.size, cfg.D)
        OG.put_input(lo, img, x)
        out = lo.plan.run_isa(cfg, img)
        outs.append(OG.read_output(lo.plan, out, lo.outputs["y"]))
        counts.append(sum(len(op.prog) for op in lo.plan.ops))
    assert np.array_equal(outs[0], outs[1])
    assert counts[1] < counts[0], counts
