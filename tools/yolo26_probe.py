"""Per-convolution probe of the device path: every Conv that the device takes is also computed by the numpy
reference on the SAME input, and the first ones are compared (NaN count, cosine, relative L2), so a bad
layer is named instead of an end-to-end NaN.

    python tools/yolo26_probe.py MODEL.onnx [--image IMG.jpg] [--backend isa|board] [--limit 12] [--all]
        [--dev /dev/xdma0]

Stops after --limit device convolutions (default 12) unless --all. Backend isa: the ISA simulator (no card);
board: the card (ECC before and after). No bitstream load, no rescan.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Stop(Exception):
    pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--image")
    ap.add_argument("--backend", default="isa", choices=["isa", "board"])
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dev", default="/dev/xdma0")
    a = ap.parse_args()
    from opentpu import onnx_cnn as O
    from opentpu import onnx_device as OD
    g = O.load(a.model)
    if a.image:
        sys.path.insert(0, str(ROOT / "tools"))
        from yolo26_card import letterbox
        x, _ = letterbox(a.image)
    else:
        rng = np.random.default_rng(0)
        base = rng.random((1, 3, 40, 40)).astype(np.float32)
        x = np.kron(base, np.ones((1, 1, 16, 16), np.float32))          # a smooth 640 x 640 image
    board = ecc0 = None
    if a.backend == "isa":
        from opentpu.isasim import lean_config
        cfg = lean_config()
    else:
        from opentpu.host import memcal
        from opentpu.host.board import Board, XdmaTransport, device_config
        board = Board(XdmaTransport(a.dev), check=False)
        cfg = device_config(board.info())
        ecc0 = memcal.ecc(board.t)
        print("card ECC", ecc0, flush=True)
    dr = OD.DeviceRun(g, OD.Launcher(cfg, board))
    hooks = dr.hooks()
    base_conv = hooks["Conv"]
    seen = {"n": 0, "bad": 0}

    def conv(n, args):
        t = time.time()
        out = base_conv(n, args)
        if out is None:
            return None
        ref = O._conv(args[0], args[1], args[2] if len(args) > 2 else None, n.attrs)
        if n.outputs[0] in dr.fused:
            ref = ref / (1.0 + np.exp(-np.clip(ref, -60, 60)))
        nan = int(np.isnan(out).sum())
        den = float(np.linalg.norm(out) * np.linalg.norm(ref))
        cos = float((out * ref).sum() / den) if den > 0 and nan == 0 else float("nan")
        rel = float(np.linalg.norm(out - ref) / max(np.linalg.norm(ref), 1e-12)) if nan == 0 else float("nan")
        bad = nan > 0 or not cos > 0.98
        seen["n"] += 1
        seen["bad"] += bad
        print(f"{'BAD ' if bad else 'ok  '}{n.outputs[0][:42]:42s} {dr.kind(n)} in {tuple(args[0].shape)} "
              f"w {tuple(args[1].shape)} out |{np.abs(out).max():.3g}| nan {nan} zeros {float((out == 0).mean()):.2f} "
              f"cos {cos:.5f} rel {rel:.4f} {time.time() - t:.1f}s", flush=True)
        if seen["n"] >= a.limit and not a.all:
            raise Stop
        return out

    hooks["Conv"] = conv
    try:
        O.run(g, x, hooks=hooks)
    except Stop:
        pass
    print(f"RESULT probe: {seen['n']} device convolutions compared, {seen['bad']} bad")
    if board is not None:
        from opentpu.host import memcal
        print("ECC unchanged:", memcal.ecc(board.t) == ecc0)
    return 1 if seen["bad"] else 0


if __name__ == "__main__":
    sys.exit(main())
