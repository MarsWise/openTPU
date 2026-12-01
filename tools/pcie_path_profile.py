"""Where Board.write / Board.read spend the time between the raw XDMA rate and the microbenchmark's PCIe rows.

    python tools/pcie_path_profile.py [--dev /dev/xdma0] [--mb 16] [--reps 6] [--cpu-only]

Part A (no card): the host's de-interleave copy (64-byte beats of the logical bytes to the two channels' runs) into fresh heap
memory, fresh placed (mmap) memory and warm placed memory, as numpy rows and as one 64-byte element, single and threaded.
Part B (the card; DMA into the microbenchmark's scratch area at 1 GiB, like microbench_card.py, no run in flight, no
bitstream load / reset / rescan): cProfile of Board.write and Board.read of --mb MiB, the functions' own times sorted, so the
copies (numpy copyto / ascontiguousarray / staging) show up next to os.pwrite / os.preadv, and the wall rate of each.
Evidence: PHYSICAL FPGA VERIFIED only for part B's rates.
"""
from __future__ import annotations

import argparse
import cProfile
import io
import mmap
import os
import pstats
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def med(f, reps):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return sorted(ts)[len(ts) // 2]


def part_a(reps):
    gov = "?"
    try:
        gov = open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
    except OSError:
        pass
    print(f"A. de-interleave copy of 8 MiB (one channel's half of 16 MiB); governor {gov}, {os.cpu_count()} cpus")
    n = 16 << 20
    data = np.random.default_rng(0).integers(0, 256, n, dtype=np.uint8)
    v = data.reshape(-1, 2, 64)
    vv = data.view("V64").reshape(-1, 2)
    gb = (n // 2) / 1e9

    def heap():
        np.ascontiguousarray(v[:, 0, :])

    def fresh_placed():
        m = mmap.mmap(-1, n // 2 + 4096)
        b = np.frombuffer(m, np.uint8, n // 2, 2048)
        np.copyto(b.reshape(-1, 64), v[:, 0, :])

    warm = np.frombuffer(mmap.mmap(-1, n // 2 + 4096), np.uint8, n // 2, 2048)
    warm[:] = 0

    def warm_rows():
        np.copyto(warm.reshape(-1, 64), v[:, 0, :])

    wv = warm.view("V64")

    def warm_v64():
        np.copyto(wv, vv[:, 0])

    def threaded(k):
        def f():
            m = len(wv) // k
            ths = []
            for i in range(k):
                sl = slice(i * m, (i + 1) * m if i < k - 1 else len(wv))
                th = threading.Thread(target=lambda sl=sl: np.copyto(wv[sl], vv[sl, 0]))
                th.start()
                ths.append(th)
            for th in ths:
                th.join()
        return f

    for name, f in (("heap, ascontiguousarray (split's copy)", heap), ("fresh placed mmap (page faults)", fresh_placed),
                    ("warm placed, 64-byte rows", warm_rows), ("warm placed, V64 elements", warm_v64),
                    ("warm placed, V64, 2 threads", threaded(2)), ("warm placed, V64, 4 threads", threaded(4)),
                    ("warm placed, V64, 8 threads", threaded(8))):
        print(f"   {name:42s} {gb / med(f, reps):6.2f} GB/s")
    ws = np.frombuffer(mmap.mmap(-1, (8 << 20) + 8192), np.uint8)
    src = np.ascontiguousarray(v[:, 0, :]).reshape(-1)
    print(f"   {'staging copy (contiguous 8 MiB)':42s} {gb / med(lambda: ws[:8 << 20].__setitem__(slice(None), src), reps):6.2f} GB/s")


def part_b(dev, mb, reps):
    from opentpu.host import memcal
    from opentpu.host.board import Board, XdmaTransport
    board = Board(XdmaTransport(dev), check=False)
    ecc0 = memcal.ecc(board.t)
    print(f"B. card ECC {ecc0}; Board.write / read of {mb} MiB at 1 GiB, {reps} reps")
    n = mb << 20
    data = np.random.default_rng(1).integers(0, 256, n, dtype=np.uint8)
    base = 1 << 30
    board.write(base, data)
    board.read(base, n)
    for kind, fn in (("write", lambda: board.write(base, data)), ("read", lambda: board.read(base, n))):
        ts = []
        pr = cProfile.Profile()
        for _ in range(reps):
            t = time.perf_counter()
            pr.enable()
            fn()
            pr.disable()
            ts.append(time.perf_counter() - t)
        m = sorted(ts)[len(ts) // 2]
        print(f"   Board.{kind} {mb} MiB: median {m * 1e3:.2f} ms = {n / m / 1e9:.2f} GB/s")
        s = io.StringIO()
        pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(8)
        print("\n".join(l for l in s.getvalue().splitlines() if l.strip())[:1800])
    back = np.asarray(board.read(base, n)).reshape(-1)[:n]
    ok = np.array_equal(back, data)
    e1 = memcal.ecc(board.t)
    print(f"CHECK {'PASS' if ok else 'FAIL'}: read equals written")
    ok2 = all(int(x) == 0 for ch in e1 for x in ch)
    print(f"CHECK {'PASS' if ok2 else 'FAIL'}: ECC counters zero after the run ({ecc0} -> {e1})")
    return ok and ok2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--mb", type=int, default=16)
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--cpu-only", action="store_true")
    a = ap.parse_args()
    part_a(max(a.reps, 5))
    ok = True if a.cpu_only else part_b(a.dev, a.mb, a.reps)
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
