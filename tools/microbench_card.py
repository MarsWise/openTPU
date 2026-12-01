"""Microbenchmarks of the card's units, one launcher: PCIe (host <-> card DMA), DDR3 (a load + store
kernel's bytes per cycle), the MXU (int8 matrix products by shape) and the VPU (elementwise and row
kernels), with the clock, the counters and the wall time of every point.

    python tools/microbench_card.py [--backend isa|board] [--dev /dev/xdma0] [--mhz 133.33]
                                    [--units pcie,ddr,mxu,vpu] [--quick] [--json out.json]

backend board: the card (cycles are its counters, time the wall clock); no bitstream load, no reset, no rescan. The PCIe points
write a scratch region from 1 GiB up (writes before reads: the card's ECC DRAM hangs on a read of a
never-written beat) and check every read against what was written; the other units run programs
the models run (kernels/linear.py, eltwise.py). backend isa: the ISA simulator's cycle model, the same
points on small shapes (a check of the tool itself; its numbers are NOT card measurements and the
PCIe unit is skipped).

Every row says its evidence class: PHYSICAL FPGA VERIFIED (board) or ISA SIMULATED (isa). A cycle
count is divided by --mhz to give a rate; the board's measured clock is the build's 133.33 MHz.
The efficiency columns are against the unit's peak: MXU D * MCOLS MACs a cycle, DDR3-1066 x 2
channels x 64 bit (17.07 GB/s), PCIe Gen2 x8 (4 GB/s raw); a peak is a ceiling, not a measurement.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DDR_PEAK_GBS = 2 * 1066.67e6 * 8 / 1e9            # 2 channels x 64 bit x 1066.67 MT/s
PCIE_PEAK_GBS = 8 * 0.5                           # Gen2 x8, 5 GT/s, 8b/10b: 4 GB/s raw


def pcie(board, quick: bool) -> list:
    rows = []
    base = 1 << 30
    sizes = [1 << 12, 1 << 16, 1 << 20, 16 << 20] if quick else \
        [1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 20, 4 << 20, 16 << 20, 64 << 20, 256 << 20]
    rng = np.random.default_rng(0)
    for n in sizes:
        data = rng.integers(0, 256, n, dtype=np.uint8)
        reps = max(3, min(50, (64 << 20) // n))
        tw, tr, ok = [], [], True
        for _ in range(reps):
            t = time.perf_counter()
            board.write(base, data)
            tw.append(time.perf_counter() - t)
            t = time.perf_counter()
            back = board.read(base, n)
            tr.append(time.perf_counter() - t)
            ok &= bool(np.array_equal(np.asarray(back).reshape(-1)[:n], data))
        for kind, ts in (("host->card", tw), ("card->host", tr)):
            med = float(np.median(ts))
            rows.append({"unit": "pcie", "point": f"{kind} {n >> 10} KiB", "bytes": n, "median_s": med,
                         "p99_s": float(np.percentile(ts, 99)), "GBs": n / med / 1e9,
                         "peak_GBs": PCIE_PEAK_GBS, "eff": n / med / 1e9 / PCIE_PEAK_GBS, "data_ok": ok})
    return rows


def _run(R, kernel, **kw):
    c0, t0 = R.cycles, time.perf_counter()
    R.run(kernel, **kw)
    return R.cycles - c0, time.perf_counter() - t0


_CHUNK = {}


def _run_rows(R, kernel, M, N, ins, kw):
    """Row-chunked launch of an elementwise kernel (a program longer than IMEM, 4096 instructions, runs in chunks of
    rows that fit; the chunk found is remembered per kernel/shape). The cycles and seconds add up over the chunks."""
    from opentpu.runtime import Input, Output
    from opentpu.torchdev import ProgramTooLong
    key = (kernel.__name__, M, N, tuple(sorted(kw.items())))
    while True:
        step = _CHUNK.get(key, M)
        c0, t0 = R.cycles, time.perf_counter()
        try:
            for m0 in range(0, M, step):
                n = min(step, M - m0)
                args = {k: Input(np.ascontiguousarray(v[m0:m0 + n])) for k, v in ins.items()}
                R.run(kernel, y=Output((n, N)), M=n, N=N, out="y", **args, **kw)
            return R.cycles - c0, time.perf_counter() - t0
        except ProgramTooLong:
            if step <= 16:
                raise
            _CHUNK[key] = max(16, step // 2)


def mxu(R, cfg, mhz: float, quick: bool) -> list:
    from opentpu.kernels import linear as L
    from opentpu.runtime import Input, Output, Weight
    D = cfg.D
    peak = D * cfg.MCOLS
    shapes = [(1, 256, 256), (8, 256, 256), (1, 1024, 1024), (8, 1024, 1024)] if quick else \
        [(1, 1024, 1024), (4, 1024, 1024), (8, 1024, 1024), (8, 2048, 2048), (16, 1024, 1024),
         (8, 1024, 4096), (8, 4096, 1024), (1, 4096, 4096)]
    rng = np.random.default_rng(1)
    rows = []
    for M, K, N in shapes:
        w = Weight(L.pack_weight((rng.standard_normal((N, K)) * 0.05).astype(np.float32), D), fmt="int8")
        x = rng.standard_normal((M, K)).astype(np.float32)
        b = np.zeros(N, np.float32)
        args = dict(x=Input(L.pad_rows(x, D)), w=w, b=Input(b), y=Output((M, N)), M=M, K=K, N=N, out="y")
        _run(R, L.linear, **args)                                  # (traced and the weights placed)
        reps = 3
        cs, ts = [], []
        for _ in range(reps):
            c, t = _run(R, L.linear, **args)
            cs.append(c)
            ts.append(t)
        c, t = int(np.median(cs)), float(np.median(ts))
        macs = M * K * N
        rows.append({"unit": "mxu", "point": f"linear M{M} K{K} N{N} int8", "macs": macs, "cycles": c,
                     "wall_s": t, "MACs_per_cycle": macs / c if c else None,
                     "GMACs": macs / (c / (mhz * 1e6)) / 1e9 if c else None, "peak_MACs_per_cycle": peak,
                     "eff": macs / c / peak if c else None,
                     "weight_bytes": N * K, "weight_GBs_if_bound": N * K / (c / (mhz * 1e6)) / 1e9 if c else None})
    return rows


def vpu_ddr(R, cfg, mhz: float, quick: bool) -> list:
    from opentpu.kernels import eltwise as E
    from opentpu.runtime import Input, Output
    rng = np.random.default_rng(2)
    rows = []
    shapes = [(64, 256)] if quick else [(256, 1024), (1024, 1024), (4096, 1024)]
    for M, N in shapes:
        x = rng.standard_normal((M, N)).astype(np.float32)
        y = rng.standard_normal((M, N)).astype(np.float32)
        for name, kernel, kw, ins, n_in in (
                ("copy (x*1)", E.affine, dict(a=1.0, b=0.0), {"x": x}, 1),
                ("add", E.binary, dict(op="add"), {"a": x, "b": y}, 2),
                ("silu", E.unary, dict(fn="silu"), {"x": x}, 1),
                ("softmax", E.softmax, {}, {"x": x}, 1)):
            _run_rows(R, kernel, M, N, ins, kw)
            cs, ts = [], []
            for _ in range(3):
                c, t = _run_rows(R, kernel, M, N, ins, kw)
                cs.append(c)
                ts.append(t)
            c, t = int(np.median(cs)), float(np.median(ts))
            moved = 4 * M * N * (n_in + 1)                         # bytes the kernel loads and stores
            sec = c / (mhz * 1e6) if c else None
            rows.append({"unit": "vpu" if name != "copy (x*1)" else "ddr", "point": f"{name} [{M}x{N}] fp32",
                         "elements": M * N, "cycles": c, "wall_s": t,
                         "cycles_per_element": c / (M * N) if c else None,
                         "bytes_moved": moved, "GBs_load_store": moved / sec / 1e9 if sec else None,
                         "peak_GBs": DDR_PEAK_GBS if name == "copy (x*1)" else None,
                         "eff": moved / sec / 1e9 / DDR_PEAK_GBS if sec and name == "copy (x*1)" else None})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", default="isa", choices=("isa", "board"))
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--mhz", type=float, default=133.33)
    ap.add_argument("--units", default="pcie,ddr,mxu,vpu")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    units = set(a.units.split(","))
    from opentpu.torchdev import Runner
    board = None
    if a.backend == "isa":
        from opentpu.isasim import lean_config
        cfg, cls = lean_config(), "ISA SIMULATED"
        units.discard("pcie")
        a.quick = True
    else:
        from opentpu.host import memcal
        from opentpu.host.board import Board, XdmaTransport, device_config
        board = Board(XdmaTransport(a.dev), check=False)
        info = board.info()
        cfg, cls = device_config(info), "PHYSICAL FPGA VERIFIED"
        ecc0 = memcal.ecc(board.t)
        print(f"card: build {info.get('build_id') or 0:08x}, ECC {ecc0}", flush=True)
    R = Runner("isa" if board is None else "board", cfg=cfg, board=board, resident=True)
    rows = []
    if "pcie" in units:
        rows += pcie(board, a.quick)
    if "mxu" in units:
        rows += mxu(R, cfg, a.mhz, a.quick)
    if units & {"vpu", "ddr"}:
        rows += [r for r in vpu_ddr(R, cfg, a.mhz, a.quick) if r["unit"] in units]
    for r in rows:
        r["evidence"] = cls
        print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    ok = True
    if board is not None:
        e1 = memcal.ecc(board.t)
        ok = all(int(x) == 0 for ch in e1 for x in ch)
        print(f"CHECK {'PASS' if ok else 'FAIL'}: ECC counters unchanged/zero after the run ({ecc0} -> {e1})")
        ok = ok and all(r.get("data_ok", True) for r in rows)
        print(f"CHECK {'PASS' if all(r.get('data_ok', True) for r in rows) else 'FAIL'}: every PCIe read equal to what was written")
    if a.json:
        Path(a.json).write_text(json.dumps({"clock_MHz": a.mhz, "evidence": cls, "rows": rows}, indent=1))
    print(f"RESULT: {'PASS' if ok else 'FAIL'} ({len(rows)} points, {cls})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
