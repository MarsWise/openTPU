"""Woof's prefix pass on the ISA against the checkpoint's own numpy runtime (WOOF_DIR = the folder with
woof_int8.npz and underdog_woof/; skipped when it is not there). The non-commercial licence applies to
the checkpoint: it is not in this repository."""
import os

import numpy as np
import pytest

WOOF = os.environ.get("WOOF_DIR")


@pytest.mark.skipif(not WOOF, reason="WOOF_DIR (the Woof checkpoint folder) is not set")
def test_prefix_pass_on_the_isa_matches_the_numpy_runtime():
    from opentpu import resident as RG
    from opentpu import woof_graph as WG
    from opentpu.isasim import lean_config
    layers, c, sp = WG.load_layers(os.path.join(WOOF, "woof_int8.npz"), WOOF)
    nl = int(os.environ.get("WOOF_LAYERS", "2"))
    n = 12
    rng = np.random.default_rng(5)
    x = (rng.standard_normal((n, c["d"])) * 0.5).astype(np.float32)
    ref = x.copy()
    for i in range(nl):
        ref = sp._prefix_block(i, ref, n)
    cfg = lean_config(DRAM_BYTES=1 << 28)
    g = RG.Graph(cfg)
    xt, out = WG.build(g, layers[:nl], x, c["H"], c["ff"])
    img = g.image()
    g.put(img, xt, x)
    img, _ = RG.run_isa(cfg, g.compile(), img)
    got = g.read(img, out)
    cos = float((got * ref).sum() / np.linalg.norm(got) / np.linalg.norm(ref))
    rel = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
    print(f"woof prefix {nl} blocks, {n} rows: cos {cos:.5f}, rel L2 {rel:.4f}, {len(g.ops)} ops")
    assert cos > 0.995
