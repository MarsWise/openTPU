"""An onnx_graph plan run on the card op by op against the ISA simulator from the same image: the first op whose
output differs bit for bit names a card / chain problem (debugging aid; tests/test_onnx_graph.py's PSA block or any
ONNX file).

    python tools/onnx_graph_card_check.py MODEL.onnx [--outputs name,...] [--chain] [--dev /dev/xdma0]

--chain: the whole plan as one chained run (resident.ChainPlan), then every op's output compared with the ISA's."""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--outputs", default="")
    ap.add_argument("--chain", action="store_true")
    ap.add_argument("--dev", default="/dev/xdma0")
    a = ap.parse_args()
    from opentpu import onnx_cnn as O, onnx_graph as OG, resident as RS
    from opentpu.host.board import Board, XdmaTransport, device_config
    from opentpu.isasim import Machine
    g = O.load(a.model)
    board = Board(XdmaTransport(a.dev), check=False)
    cfg = device_config(board.info())
    lo = OG.build(g, cfg, outputs=[o for o in a.outputs.split(",") if o] or None)
    pl = lo.plan
    shp = g.shapes[g.inputs[0]]
    x = np.random.default_rng(3).standard_normal(shp).astype(np.float32)
    img = pl.image(pl.size, cfg.D)
    OG.put_input(lo, img, x)
    c = dataclasses.replace(cfg, DRAM_BYTES=len(img))
    ref = img.copy()
    board.write(0, img)
    at = -(-(pl.size + (1 << 20)) // 4096) * 4096
    if a.chain:
        RS.ChainPlan(board, [(op.name, op.prog) for op in pl.ops], at).run(board)
    bad = 0
    if a.chain:                         # the final images compared, each output buffer once
        for op in pl.ops:
            ref = Machine(c, [op.prog], [ref]).run().slices[0].dram
        seen = set()
        for i, op in enumerate(pl.ops):
            b = op.out.buf
            if id(b) in seen:
                continue
            seen.add(id(b))
            got = board.read(b.addr, b.nbytes)
            n = int((got.view(np.uint32) != ref[b.addr:b.addr + b.nbytes].view(np.uint32)).sum())
            if n:
                bad += 1
                print(f"buffer of op {i} {op.kind} {op.name}: {n} of {b.nbytes // 4} words differ from the ISA", flush=True)
    for i, op in enumerate(pl.ops if not a.chain else ()):
        ref = Machine(c, [op.prog], [ref]).run().slices[0].dram
        board.load(at, op.prog)
        board.run(timeout=60.0)
        b = op.out.buf
        got = board.read(b.addr, b.nbytes)
        want = ref[b.addr:b.addr + b.nbytes]
        n = int((got.view(np.uint32) != want.view(np.uint32)).sum())
        if n:
            bad += 1
            print(f"op {i} {op.kind} {op.name}: {n} of {b.nbytes // 4} words differ from the ISA", flush=True)
            if bad >= 5:
                break
    print(f"{len(pl.ops)} ops, {'chained' if a.chain else 'one launch each'}: {'all equal to the ISA' if not bad else f'{bad} differ'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
