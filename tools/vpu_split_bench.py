#!/usr/bin/env python3
"""Where an elementwise kernel's time goes: DRAM loads, DRAM stores, the VPU on data already in
TMEM, the program's fixed cost, and whether loads overlap the VPU (ping-pong tiles).

Each point runs as one program and reads the card's cycle counter (torchdev.Runner.cycles);
cycles per element = cycles / (rows x cols) of the work the loop did. The VPU-only points load
their tiles once and repeat the operation `reps` times in a hardware loop (ol.range), then
store once; the same program with reps = 1 is subtracted, so the load, store and launch drop
out. Nothing here writes outside the kernel's own buffers.

  python tools/vpu_split_bench.py --backend isa              # ISA SIMULATED
  python tools/vpu_split_bench.py --backend board --json o   # on the card (read-only to its config)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opentpu import language as ol  # noqa: E402
from opentpu.kernels import lib  # noqa: E402

DDR_PEAK_B_PER_CYCLE = 128


@ol.jit
def k_empty(x, y, M: int, N: int):
    """Launch, one [1, N] load and store: the fixed cost of a program."""
    t = ol.empty([1, N])
    ol.load(x[0:1, :], out=t)
    ol.store(y[0:1, :], t)


@ol.jit
def k_load(x, y, M: int, N: int, R: int, dense: bool = False):
    """M rows loaded R at a time into one tile; one tile stored."""
    t = ol.empty([R, N], dense=dense)
    for i in ol.range(M // R):
        ol.load(x[i * R:i * R + R, :], out=t)
    ol.store(y[0:R, :], t)


@ol.jit
def k_store(x, y, M: int, N: int, R: int, dense: bool = False):
    """One tile loaded; M rows stored R at a time."""
    t = ol.empty([R, N], dense=dense)
    ol.load(x[0:R, :], out=t)
    for i in ol.range(M // R):
        ol.store(y[i * R:i * R + R, :], t)


@ol.jit
def k_copy(x, y, M: int, N: int, R: int, dense: bool = False):
    """Load then store each tile, in order (no overlap)."""
    t = ol.empty([R, N], dense=dense)
    for i in ol.range(M // R):
        ol.load(x[i * R:i * R + R, :], out=t)
        ol.store(y[i * R:i * R + R, :], t)


OPS = {
    "add": lambda a, b: a + b,
    "mul": lambda a, b: a * b,
    "fma": lambda a, b: a * b + a,
    "silu": lambda a, b: lib.silu(a),
    "exp2": lambda a, b: ol.exp2(a),
    "recip": lambda a, b: ol.recip(b),
    "rowsum": None,
    "softmax": None,
}


@ol.jit
def k_vpu(x, z, y, M: int, N: int, R: int, op: str, reps: int):
    """Two [R, N] tiles loaded once, `op` repeated reps times on them, one tile stored."""
    a = ol.empty([R, N])
    b = ol.empty([R, N])
    c = ol.empty([R, N])
    o = ol.empty([R, 1])
    ol.load(x[0:R, :], out=a)
    ol.load(z[0:R, :], out=b)
    for _ in ol.range(reps):
        if op == "rowsum":
            o.set(ol.sum(a, axis=1)[:, None])
        elif op == "softmax":
            mx = ol.max(a, axis=1)
            c.set(ol.exp2((a - mx[:, None]) * ol.LOG2E))
            c.set(c * ol.recip(ol.sum(c, axis=1))[:, None])
        else:
            c.set(OPS[op](a, b))
    if op == "rowsum":
        c[:, 0:1].set(o)
    ol.store(y[0:R, :], c)


@ol.jit
def k_add_serial(x, z, y, M: int, N: int, R: int, dense: bool = False):
    """y = x + z tile by tile: load both, add, store (eltwise.binary's order)."""
    a = ol.empty([R, N], dense=dense)
    b = ol.empty([R, N], dense=dense)
    for i in ol.range(M // R):
        ol.load(x[i * R:i * R + R, :], out=a)
        ol.load(z[i * R:i * R + R, :], out=b)
        a.set(a + b)
        ol.store(y[i * R:i * R + R, :], a)


@ol.jit
def k_add_pingpong(x, z, y, M: int, N: int, R: int, dense: bool = False):
    """y = x + z with two tile pairs alternating, so tile i+1's loads can run while tile i is
    added and stored (if the sequencer overlaps them)."""
    A = [ol.empty([R, N], dense=dense), ol.empty([R, N], dense=dense)]
    B = [ol.empty([R, N], dense=dense), ol.empty([R, N], dense=dense)]
    for j in ol.range(M // (2 * R)):
        for s in ol.static_range(2):
            r0 = (2 * j + s) * R
            ol.load(x[r0:r0 + R, :], out=A[s])
            ol.load(z[r0:r0 + R, :], out=B[s])
        for s in ol.static_range(2):
            r0 = (2 * j + s) * R
            A[s].set(A[s] + B[s])
            ol.store(y[r0:r0 + R, :], A[s])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backend", default="isa", choices=("isa", "board"))
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--mhz", type=float, default=133.33)
    ap.add_argument("--N", type=int, default=1024)
    ap.add_argument("--M", type=int, nargs="+", default=[1024, 4096])
    ap.add_argument("--reps", type=int, default=64)
    ap.add_argument("--json")
    a = ap.parse_args()
    from opentpu.runtime import Input, Output
    from opentpu.torchdev import Runner
    board = None
    if a.backend == "isa":
        from opentpu.isasim import lean_config
        cfg, cls = lean_config(), "ISA SIMULATED"
        a.M = [min(m, 256) for m in a.M]
        a.reps = min(a.reps, 8)
    else:
        from opentpu.host import memcal
        from opentpu.host.board import Board, XdmaTransport, device_config
        board = Board(XdmaTransport(a.dev), check=False)
        info = board.info()
        cfg, cls = device_config(info), "PHYSICAL FPGA VERIFIED"
        ecc0 = memcal.ecc(board.t)
        print(f"card: build {info.get('build_id') or 0:08x}, ECC {ecc0}", flush=True)
    Rn = Runner("isa" if board is None else "board", cfg=cfg, board=board, resident=True)
    R = cfg.act_rows
    N = a.N
    rng = np.random.default_rng(3)
    rows = []

    def run(kernel, _m, outshape, **kw):
        ins = {k: Input(v) for k, v in kw.items() if isinstance(v, np.ndarray)}
        rest = {k: v for k, v in kw.items() if not isinstance(v, np.ndarray)}
        best = None
        for _ in range(3):
            c0 = Rn.cycles
            out = Rn.run(kernel, y=Output(outshape), out="y", **ins, **rest)
            c = Rn.cycles - c0
            best = c if best is None else min(best, c)
        return best, out

    def emit(point, cycles, elems, bytes_ddr=None, **extra):
        r = {"point": point, "cycles": cycles, "elements": elems,
             "cycles_per_element": cycles / elems if elems else None,
             "elements_per_cycle": elems / cycles if (cycles and elems) else None}
        if bytes_ddr is not None and cycles:
            r["ddr_B_per_cycle"] = bytes_ddr / cycles
            r["ddr_eff"] = bytes_ddr / cycles / DDR_PEAK_B_PER_CYCLE
        r.update(extra)
        r["evidence"] = cls
        rows.append(r)
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)

    x1 = rng.standard_normal((1, N)).astype(np.float32)
    c, _ = run(k_empty, 1, (1, N), x=x1, M=1, N=N)
    emit("fixed cost (launch, 1-row load + store)", c, None)
    fixed = c

    for M, dense in [(m, d) for m in a.M for d in (False, True)]:
        tag = " dense" if dense else ""
        x = rng.standard_normal((M, N)).astype(np.float32)
        z = rng.standard_normal((M, N)).astype(np.float32)
        c, _ = run(k_load, M, (R, N), x=x, M=M, N=N, R=R, dense=dense)
        emit(f"DDR load only [{M}x{N}]{tag}", c - fixed, M * N, 4 * M * N, tile_rows=R)
        c, _ = run(k_store, M, (M, N), x=x, M=M, N=N, R=R, dense=dense)
        emit(f"DDR store only [{M}x{N}]{tag}", c - fixed, M * N, 4 * M * N, tile_rows=R)
        c, y = run(k_copy, M, (M, N), x=x, M=M, N=N, R=R, dense=dense)
        assert np.array_equal(y, x), "copy mismatch"
        emit(f"load+store serial [{M}x{N}]{tag}", c - fixed, M * N, 8 * M * N, tile_rows=R)
        c, y = run(k_add_serial, M, (M, N), x=x, z=z, M=M, N=N, R=R, dense=dense)
        assert np.allclose(y, x + z, rtol=1e-5, atol=1e-5), "serial add mismatch"
        emit(f"add serial (load a, load b, add, store) [{M}x{N}]{tag}", c - fixed, M * N, 12 * M * N, tile_rows=R)
        c, y = run(k_add_pingpong, M, (M, N), x=x, z=z, M=M, N=N, R=R, dense=dense)
        assert np.allclose(y, x + z, rtol=1e-5, atol=1e-5), "ping-pong add mismatch"
        emit(f"add ping-pong (2 tile pairs) [{M}x{N}]{tag}", c - fixed, M * N, 12 * M * N, tile_rows=R)

    x = rng.standard_normal((R, N)).astype(np.float32)
    z = (rng.random((R, N)).astype(np.float32) + 0.5)
    for op in OPS:
        c1, _ = run(k_vpu, R, (R, N), x=x, z=z, M=R, N=N, R=R, op=op, reps=1)
        cK, _ = run(k_vpu, R, (R, N), x=x, z=z, M=R, N=N, R=R, op=op, reps=1 + a.reps)
        emit(f"VPU only (TMEM): {op} [{R}x{N}]", cK - c1, a.reps * R * N, lanes=cfg.LANES)

    ok = True
    if board is not None:
        e1 = memcal.ecc(board.t)
        ok = memcal.ecc_ok(ecc0, e1)
        print(f"CHECK {'PASS' if ok else 'FAIL'}: {memcal.ECC_CHECK} ({ecc0} -> {e1})")
    if a.json:
        Path(a.json).write_text(json.dumps({"clock_MHz": a.mhz, "evidence": cls, "rows": rows}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
