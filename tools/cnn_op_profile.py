#!/usr/bin/env python3
"""Card cycles of every op of an ONNX CNN's resident plan (onnx_graph.build), one launch each, grouped
by kind / kernel / stride and channel counts, with each group's MACs and MXU efficiency (MACs a cycle
over cfg.D * cfg.MCOLS). Read-only to the card's configuration: writes the plan's image, runs its
programs (as the graph does), reads the cycle counter.

  python tools/cnn_op_profile.py ~/yolo26n/model.onnx [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def macs_of(op) -> int:
    from opentpu.kernels import conv as C
    if op.inp is None or op.out is None:
        return 0
    ib, ov = op.inp.buf, op.out
    if op.kind == "conv":
        K, s, pad = op.p["K"], op.p["stride"], op.p["pad"]
        OH = (ib.H + 2 * pad - K) // s + 1
        OW = (ib.W + 2 * pad - K) // s + 1
        return OH * OW * ov.C * op.inp.C * K * K
    if op.kind == "dw":
        K, s, pad = op.p["K"], op.p["stride"], op.p["pad"]
        OH, OW, *_ = C.dw_geometry(ib.H, ib.W, ib.C, K, s, pad)
        return OH * OW * ib.C * K * K
    return 0


def group_of(op) -> str:
    if op.inp is not None and op.kind in ("conv", "dw"):
        K, s = op.p["K"], op.p["stride"]
        cin = op.inp.C
        cb = "Cin<=32" if cin <= 32 else "Cin<=64" if cin <= 64 else "Cin<=128" if cin <= 128 else "Cin>128"
        return f"{op.kind} {K}x{K}/{s} {cb}"
    return op.kind


def traced(op, st, cfg) -> None:
    """The traced records of one op's run, summarized (opentpu.profile)."""
    from opentpu.host.hwlens import records_to_trace
    from opentpu.profile import parse
    t = st["trace"]
    progs = [op.prog]
    p = parse(records_to_trace(t["records"], progs), cfg, progs, op.name)
    n = len(p.recs)
    last = max((r.end for r in p.recs if r.end >= 0), default=0)
    print(f"TRACE {op.name}: {n} instructions traced over the first {last} cycles "
          f"(run {st['cycles']}; lost {t.get('lost')}, drop {t.get('drop')})")
    busy = p.unit_busy(0)
    print("  units busy (share of the traced span): " + "  ".join(
        f"{k} {100 * v / max(last, 1):.0f}%" for k, v in busy.items() if v))
    print(f"  {'class':22s} {'count':>6s} {'busy/ins':>9s} {'dep wait':>9s} {'unit wait':>9s}")
    for k, v in sorted(p.by_class(0).items(), key=lambda kv: -kv[1]["busy"]):
        c = max(v["count"], 1)
        print(f"  {k[:22]:22s} {v['count']:6d} {v['busy'] / c:9.1f} {v['wait_dep'] / c:9.1f} {v['wait_unit'] / c:9.1f}")
    g = p.mxu_gaps(0)
    tot = sum(g["blame"].values())
    print(f"  MXU idle between MMs: {tot} cycles in {len(g['gaps'])} gaps; blamed on:")
    for (name, pc), cyc in sorted(g["blame"].items(), key=lambda kv: -kv[1])[:6]:
        print(f"    {name} (pc {pc}): {cyc}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--json")
    ap.add_argument("--trace", action="append", default=[],
                    help="an op's name (substring): its run traced (the card's trace buffer, the first records) and "
                         "summarized: units' busy share, per instruction class the waits, the MXU's gaps by blame")
    a = ap.parse_args()
    from opentpu import onnx_cnn as O, onnx_graph as OG
    from opentpu.host import memcal
    from opentpu.host.board import Board, XdmaTransport, device_config
    g = O.load(a.model)
    board = Board(XdmaTransport(a.dev), check=False)
    info = board.info()
    cfg = device_config(info)
    ecc0 = memcal.ecc(board.t)
    print(f"card: build {info.get('build_id') or 0:08x}, ECC {ecc0}", flush=True)
    # YOLO26 / YOLOv8-style detect heads: the graph up to the head convolutions (as yolo26_card --graph)
    heads = [n.inputs[0] for n in g.nodes if n.op == "Reshape" and n.inputs[0].endswith("Conv_output_0")]
    lo = OG.build(g, cfg, outputs=heads or None)
    pl = lo.plan
    x = np.random.default_rng(3).standard_normal(g.shapes[g.inputs[0]]).astype(np.float32)
    img = pl.image(pl.size, cfg.D)
    OG.put_input(lo, img, x)
    board.write(0, img)
    at = -(-(pl.size + (1 << 20)) // 4096) * 4096
    peak = cfg.D * cfg.MCOLS
    rows, grp = [], defaultdict(lambda: [0, 0, 0])
    total = 0
    for op in pl.ops:
        board.load(at, op.prog)
        tr = any(t in op.name for t in a.trace)
        st = board.run(timeout=60.0, trace={"keep": "first"} if tr else None)
        c = int(st["cycles"])
        if tr:
            traced(op, st, cfg)
        m = macs_of(op)
        total += c
        k = group_of(op)
        grp[k][0] += 1
        grp[k][1] += c
        grp[k][2] += m
        rows.append({"name": op.name, "kind": op.kind, "group": k, "cin": op.inp.C if op.inp else 0,
                     "cout": op.out.C if op.out else 0,
                     "H": op.inp.buf.H if op.inp else 0, "W": op.inp.buf.W if op.inp else 0, "p": {kk: v for kk, v in op.p.items()
                                                                  if isinstance(v, (int, str))},
                     "instructions": len(op.prog), "cycles": c, "macs": m})
    khz = info.get("core_khz") or 133333
    print(f"{len(pl.ops)} ops, {total} cycles = {total / khz:.1f} ms at {khz / 1e3:.2f} MHz "
          f"(one launch each; the chained graph overlaps nothing across ops either)")
    print(f"{'group':28s} {'ops':>4s} {'cycles':>10s} {'share':>6s} {'MMAC':>8s} {'MAC/cyc':>8s} {'MXU eff':>7s}")
    for k, (n, c, m) in sorted(grp.items(), key=lambda kv: -kv[1][1]):
        print(f"{k:28s} {n:4d} {c:10d} {c / total:6.1%} {m / 1e6:8.1f} {m / c if c else 0:8.1f} "
              f"{(m / c / peak) if (c and m) else 0:7.1%}")
    worst = sorted(rows, key=lambda r: -r["cycles"])[:12]
    print("slowest ops:")
    for r in worst:
        print(f"  {r['name'][:40]:40s} {r['group']:24s} {r['H']}x{r['W']} {r['cin']}->{r['cout']} "
              f"{r['cycles']:9d} cyc {r['macs'] / max(r['cycles'], 1):7.1f} MAC/cyc, {r['instructions']} instr")
    e1 = memcal.ecc(board.t)
    ok = memcal.ecc_ok(ecc0, e1)
    print(f"CHECK {'PASS' if ok else 'FAIL'}: {memcal.ECC_CHECK} ({ecc0} -> {e1})")
    if a.json:
        Path(a.json).write_text(json.dumps({"cycles": total, "groups": grp, "ops": rows}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
