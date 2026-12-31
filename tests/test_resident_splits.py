"""Graph.attention's key rows and Graph.layer_norm's rows in several programs when one does not
fit IMEM (SD 1.5 at 512 px: 4096 keys a head, 4096 rows of LayerNorm): bit for bit the results of
the whole programs (the same quantization, the same per-row arithmetic)."""
import dataclasses

import numpy as np

from opentpu import resident as RG
from opentpu.isasim import lean_config


def _run(cfg, L, C, H, attn: bool):
    rng = np.random.default_rng(7)
    g = RG.Graph(cfg)
    x = g.tensor(L, C)
    if attn:
        q, k, v = (g.tensor(L, C) for _ in range(3))
        o = g.attention(q, k, v, H, H, C // H, [(0, L, L)], name="a")
        ins = [q, k, v]
    else:
        o = g.layer_norm(x, rng.standard_normal(C).astype(np.float32),
                         rng.standard_normal(C).astype(np.float32), 1e-5, name="ln")
        ins = [x]
    names = [op[0] for op in g.ops]
    img = g.image()
    for t in ins:
        g.put(img, t, rng.standard_normal((L, C)).astype(np.float32))
    img, _ = RG.run_isa(cfg, g.compile(), img)
    return g.read(img, o), names


def test_attention_kv_rows_split_is_the_whole():
    big = lean_config(DRAM_BYTES=1 << 26)
    small = dataclasses.replace(big, IMEM_WORDS=4096)      # 512 instructions: the kv rows split
    a, na = _run(big, 256, 64, 2, True)
    b, nb = _run(small, 256, 64, 2, True)
    assert sum(".kv" in n for n in nb) > sum(".kv" in n for n in na)
    np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))


def test_layer_norm_rows_split_is_the_whole():
    big = lean_config(DRAM_BYTES=1 << 26)
    small = dataclasses.replace(big, IMEM_WORDS=4096)      # 512 instructions (dense elementwise tiles fit LN_ROWS+16 rows in 1024)
    L = RG.LN_ROWS + 16
    a, na = _run(big, L, 32, 1, False)
    b, nb = _run(small, L, 32, 1, False)
    assert na == ["ln"] and len(nb) > 1
    np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))
