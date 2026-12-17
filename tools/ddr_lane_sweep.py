"""One DDR3 read lane forced through a range of IDELAY taps after loadcal, a model decode at each, ECC
read after each: which tap of a lane's window under load reads clean under a real decode.
Claude, 2026-12-17. The question (docs DDR_CALGATE 2026-12-02): channel 0 lane 0 after loadcal reads
clean at a 3-tap window centred at 12 and corrected words at a 4-tap window whose left middle (11)
loadcal takes; is the even window's left middle the wrong choice for this lane, i.e. would its right
middle (or the tap next to the edge that is not marginal) read clean?

  python tools/ddr_lane_sweep.py --ch 0 --lane 0 --taps 10,11,12,13,14 --cals 3

Per calibration: selfcal + loadcal (loadcal.calibrate_until), the lane's window and its per-tap map
under the load (1 no wrong beat, x some, 0 over 1 %), then for each tap: the lane at that tap (every
other lane at loadcal's), zeros over DRAM (ECC cleared), a greedy decode (opentpu.host.chat, default
Qwen3.5-2B, 64 tokens: ddr_cal_gate's check), the ECC counters. Writes a JSON line per decode to
--out. Volatile only: no bitstream load, no rescan, no mode registers; ends with a fresh loadcal
(ddr_cal_gate's), so the card is left calibrated as before."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PROMPT = "Explain in three sentences how a DDR3 memory controller calibrates its read timing."


def decode(model: str, tokens: int, timeout: int = 900) -> tuple[bool, str]:
    py = os.environ.get("OTPU_CAL_VERIFY_PY") or str(Path.home() / "hfref/bin/python")
    if not Path(py).exists():
        py = sys.executable
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    home = Path.home() / "otpu-cache"
    env.setdefault("OTPU_PROG_CACHE", str(home / "prog"))
    env.setdefault("OTPU_IMG_CACHE", str(home / "img"))
    cmd = [py, "-m", "opentpu.host.chat", "--model", model, "--backend", "board", "--strict-fpga",
           "--cap", "2048", "--plain", "--greedy", "--max-new", str(tokens), "--prompt", PROMPT]
    try:
        r = subprocess.run(cmd, env=env, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    tail = [l for l in r.stdout.splitlines() if l.startswith("[TTFT")]
    note = (tail[-1] if tail else ((r.stderr or r.stdout).strip().splitlines() or [""])[-1])[:160]
    return r.returncode == 0, note


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ch", type=int, default=0)
    ap.add_argument("--lane", type=int, default=0)
    ap.add_argument("--taps", default="10,11,12,13,14")
    ap.add_argument("--cals", type=int, default=3, help="calibrations (each picks the eye afresh)")
    ap.add_argument("--model", default="qwen35-2b")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--out", default="/tmp/ddr_lane_sweep.jsonl")
    a = ap.parse_args(argv)
    os.environ.setdefault("OTPU_LOAD_KIND", "ternary:4")
    from opentpu.host import ddrcal, loadcal, memcal
    from opentpu.host.board import Board, XdmaTransport

    taps = [int(x) for x in a.taps.split(",")]
    f = open(a.out, "a", encoding="utf-8")
    for ci in range(1, a.cals + 1):
        b = Board(XdmaTransport(a.dev), check=False)
        out = loadcal.calibrate_until(b, 4, 5, log=lambda *x, **k: None)
        ls = out["channels"][a.ch]["lanes"]
        base = [x["tap"] for x in ls]
        lane = ls[a.lane]
        mp = out["channels"][a.ch]["map"][a.lane]
        print(f"== cal {ci}: ch{a.ch} taps {base} windows {[x['taps'] for x in ls]}; lane {a.lane}: "
              f"window start {lane['start']} taps {lane['taps']} chose {lane['tap']} map {mp}", flush=True)
        b.close()
        for t in taps:
            b = Board(XdmaTransport(a.dev), check=False)
            k = ddrcal.Chan(memcal.csr(b.t, memcal.DATA), a.ch)
            loadcal.set_taps(k, [t if m == a.lane else v for m, v in enumerate(base)])
            b.scrub(force=True)
            b.close()
            t0 = time.time()
            ok, note = decode(a.model, a.tokens)
            b = Board(XdmaTransport(a.dev), check=False)
            ecc = memcal.ecc(b.t)
            in_win = lane["start"] is not None and lane["start"] <= t < lane["start"] + lane["taps"]
            rec = {"cal": ci, "ch": a.ch, "lane": a.lane, "tap": t, "in_window": in_win,
                   "window_start": lane["start"], "window_taps": lane["taps"], "loadcal_tap": lane["tap"],
                   "map": mp, "ok": ok, "ecc": ecc, "seconds": round(time.time() - t0, 1),
                   "note": note, "base_taps": base}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"   tap {t:2d} {'in ' if in_win else 'out'} window: decode {'ok' if ok else 'FAILED'} "
                  f"ECC {ecc}  ({rec['seconds']} s)", flush=True)
            b.scrub(force=True)
            b.close()
    print("== fresh calibration (ddr_cal_gate) to leave the card as the runs expect", flush=True)
    return subprocess.call([sys.executable, str(ROOT / "tools/ddr_cal_gate.py")], cwd=str(ROOT))


if __name__ == "__main__":
    sys.exit(main())
