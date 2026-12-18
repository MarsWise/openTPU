"""A/B of loadcal's ECC refine (loadcal.refine) on the card: calibrations with and without it,
alternating, each followed by a Qwen3.5-2B greedy decode (ddr_cal_gate's check) and the ECC
counters. Claude, 2026-12-17.

  python tools/ddr_refine_check.py --rounds 4        # 4 calibrations with refine, 4 without

Per calibration: selfcal + loadcal (loadcal.calibrate_until; refine on or off), the narrow lanes'
refine log, zeros over DRAM, the decode, the ECC counters after it. A JSON line per calibration to
--out. Volatile only (no bitstream, no rescan, no mode registers); ends with ddr_cal_gate (the
card left calibrated as the runs expect)."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--model", default="qwen35-2b")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--out", default="/tmp/ddr_refine_check.jsonl")
    ap.add_argument("--env", default=None, help="the A/B switch's environment variable (default: OTPU_LOAD_REFINE)")
    a = ap.parse_args(argv)
    os.environ.setdefault("OTPU_LOAD_KIND", "ternary:4")
    from opentpu.host import loadcal, memcal
    from opentpu.host.board import Board, XdmaTransport
    from ddr_lane_sweep import decode
    f = open(a.out, "a", encoding="utf-8")
    summary = {True: [], False: []}
    env = a.env or loadcal.ENV_REFINE
    for i in range(2 * a.rounds):
        on = i % 2 == 0
        os.environ[env] = "1" if on else "0"
        b = Board(XdmaTransport(a.dev), check=False)
        out = loadcal.calibrate_until(b, 4, 5, log=lambda m: print("   " + m, flush=True))
        lanes = {ch: [(x["tap"], x["taps"], x.get("refined")) for x in out["channels"][ch]["lanes"]]
                 for ch in (0, 1)}
        b.scrub(force=True)
        b.close()
        t0 = time.time()
        ok, note = decode(a.model, a.tokens)
        b = Board(XdmaTransport(a.dev), check=False)
        ecc = memcal.ecc(b.t)
        b.scrub(force=True)
        b.close()
        clean = ok and ecc is not None and not any(any(e) for e in ecc)
        summary[on].append(clean)
        rec = {"i": i, "env": env, "refine": on, "ok": ok, "ecc": ecc, "clean": clean, "note": note,
               "seconds": round(time.time() - t0, 1),
               "taps": {ch: [x[0] for x in lanes[ch]] for ch in (0, 1)},
               "windows": {ch: [x[1] for x in lanes[ch]] for ch in (0, 1)},
               "refined": {ch: {m: x[2] for m, x in enumerate(lanes[ch]) if x[2]} for ch in (0, 1)}}
        f.write(json.dumps(rec) + "\n")
        f.flush()
        print(f"== {i}: {env} {'on ' if on else 'off'} ch0 taps {rec['taps'][0]} windows {rec['windows'][0]}; "
              f"ch1 taps {rec['taps'][1]} windows {rec['windows'][1]}; decode {'ok' if ok else 'FAILED'} "
              f"ECC {ecc} -> {'CLEAN' if clean else 'NOT CLEAN'}", flush=True)
    for on in (True, False):
        print(f"== {env} {'on' if on else 'off'}: {sum(summary[on])} of {len(summary[on])} calibrations "
              f"clean under the decode", flush=True)
    os.environ[env] = "0"
    print("== fresh calibration (ddr_cal_gate) to leave the card as the runs expect", flush=True)
    return subprocess.call([sys.executable, str(ROOT / "tools/ddr_cal_gate.py")], cwd=str(ROOT))


if __name__ == "__main__":
    sys.exit(main())
