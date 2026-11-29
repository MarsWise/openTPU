"""DDR3 termination / drive sweep on the card (approved by the user, 2026-11-29): for each setting
of the DRAM's mode registers, MR1 output drive strength (RZQ/7 34 ohm or RZQ/6 40 ohm) and RTT_NOM,
MR2 RTT_WR, the host calibrates both channels with that init sequence (ddrcal, a copy of the build's
sdram_init.py with the MR1 / MR2 values replaced), zeros the DRAM, runs a load that found the
margin before (PaddleOCR-VL's vision tower, tools/paddleocr_card.py) and reads the ECC counters
before and after. At the end (and after any failure) the core's CPU calibrates both channels again
with the build's own values (memcal.selfcal_again) and the DRAM is zeroed: the mode registers are
volatile, a bitstream load also restores them. A step whose ECC counters move is NOT TRUSTED; the
setting with no corrected / uncorrectable error over its load and the widest read windows is the
candidate for the build's init sequence (a rebuild of the core's init, not done here).

    python tools/ddr_odt_sweep.py [--trials base,rtt120,...] [--load "cmd ..."] [--dev /dev/xdma0]

Build values (opentpu/host/litedram/sdram_init.py): MR1 = 0x006 (A1: RZQ/7 34 ohm, A2: RTT_NOM
RZQ/4 60 ohm), MR2 = 0x208 (A3: CWL 6, A9: RTT_WR RZQ/4 60 ohm). JEDEC: RTT_NOM 20 / 30 ohm are
not offered (not allowed with RTT_WR on during writes)."""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MR1_BASE, MR2_BASE = 0x006, 0x208
DIC = {"34": 0x002, "40": 0x000}                        # A5 A1: 01 RZQ/7, 00 RZQ/6
RTT_NOM = {"off": 0x000, "60": 0x004, "120": 0x040, "40": 0x044}   # A9 A6 A2
RTT_WR = {"off": 0x000, "60": 0x200, "120": 0x400}       # A10 A9
CWL6 = 0x008
TRIALS = {          # name: (drive, RTT_NOM, RTT_WR)
    "base": ("34", "60", "60"),
    "nom120": ("34", "120", "60"),
    "nom40": ("34", "40", "60"),
    "drv40": ("40", "60", "60"),
    "drv40_nom120": ("40", "120", "60"),
    "wr120": ("34", "60", "120"),
    "wr_off": ("34", "60", "off"),
    "drv40_wroff": ("40", "60", "off"),
    "drv40_nomoff": ("40", "off", "60"),
    "drv40_nom40": ("40", "40", "60"),
}


def registers(drive, nom, wr):
    return DIC[drive] | RTT_NOM[nom], CWL6 | RTT_WR[wr]


def init_file(src: Path, dst: Path, mr1: int, mr2: int) -> Path:
    """sdram_init.py with the MR1 / MR2 commands' addresses replaced (the rest as built)."""
    text = src.read_text()
    n1 = len(re.findall(r'\("Load Mode Register 1", \d+, 1,', text))
    n2 = len(re.findall(r'\("Load Mode Register 2[^"]*", \d+, 2,', text))
    if n1 != 1 or n2 != 1:
        raise SystemExit(f"{src}: expected one MR1 and one MR2 command ({n1}, {n2})")
    text = re.sub(r'(\("Load Mode Register 1", )\d+(, 1,)', rf"\g<1>{mr1}\g<2>", text)
    text = re.sub(r'(\("Load Mode Register 2[^"]*", )\d+(, 2,)', rf"\g<1>{mr2}\g<2>", text)
    text = re.sub(r"ddrx_mr1 = 0x[0-9a-fA-F]+", f"ddrx_mr1 = {mr1:#x}", text)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text)
    return dst


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trials", default=",".join(TRIALS))
    ap.add_argument("--load", help="the load command (default: PaddleOCR-VL, one rendered line)")
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--out", default="/tmp/ddr_odt_sweep.json")
    ap.add_argument("--loadcal", action="store_true",
                    help="centre the read taps under the core's load after each calibration (loadcal.center, "
                         "as the card's first scrub does after a bitstream load): the sweep of 2026-11-29 "
                         "measured at the idle calibration's taps")
    a = ap.parse_args()
    from opentpu.host import ddrcal, memcal, selfcal
    from opentpu.host.board import Board, XdmaTransport
    load = shlex.split(a.load) if a.load else None
    src = memcal.DATA / "sdram_init.py"
    results = []

    def board():
        return Board(XdmaTransport(a.dev), check=False)

    def restore(b):
        print("== restore: the core's CPU calibrates both channels with the build's values", flush=True)
        memcal.selfcal_again(b.t)
        b.scrub(force=True)
        print("   restored; ECC", memcal.ecc(b.t), flush=True)

    try:
        for name in a.trials.split(","):
            drive, nom, wr = TRIALS[name]
            mr1, mr2 = registers(drive, nom, wr)
            print(f"\n######## {time.strftime('%T')} {name}: drive {drive} ohm, RTT_NOM {nom}, RTT_WR {wr} "
                  f"(MR1 {mr1:#05x}, MR2 {mr2:#05x})", flush=True)
            cfg = init_file(src, Path(f"/tmp/odt_{name}/sdram_init.py"), mr1, mr2)
            b = board()
            c = memcal.csr(b.t)
            rec = {"trial": name, "drive": drive, "rtt_nom": nom, "rtt_wr": wr, "mr1": mr1, "mr2": mr2}
            try:
                if selfcal.present(c):
                    selfcal.hold(c)
                cal = {}
                for ch in (0, 1):
                    r = ddrcal.calibrate_channel(ddrcal.Chan(c, ch), cfg, log=lambda m: None)
                    cal[ch] = r
                    print("   " + memcal.describe(ch, r), flush=True)
                rec["calibration"] = {str(k): {kk: v for kk, v in r.items() if isinstance(v, (int, float, list, str))}
                                      for k, r in cal.items()}
            except ddrcal.CalError as e:
                print(f"   CALIBRATION FAILED: {e}", flush=True)
                rec["calibration_error"] = str(e)
                results.append(rec)
                restore(b)
                continue
            b.scrub(force=True)
            if a.loadcal:
                # the host's calibration where loadcal reads it (memcal.last: the CPU is held, so the
                # host's channels replace its mailbox result), then the taps centred under the load
                from opentpu.host import loadcal
                memcal._save(b.t, {"time": time.time(), "by": "host", "channels": cal})
                try:
                    lc = loadcal.center(b, log=lambda m: None)
                    w = [[x["taps"] for x in lc["channels"][ch]["lanes"]] for ch in (0, 1)]
                    rec["load_windows"] = w
                    print(f"   loadcal: windows under load ch0 {w[0]} ch1 {w[1]}", flush=True)
                except Exception as e:                  # (center puts the calibrated taps back)
                    rec["loadcal_error"] = str(e)
                    print(f"   loadcal FAILED: {e}", flush=True)
                b.scrub(force=True)                     # (zeros again: the BIST's region, check bits)
            e0 = memcal.ecc(b.t)
            b.close()
            cmd = load or [sys.executable, str(ROOT / "tools/paddleocr_card.py"),
                           str(ROOT / "models/PaddleOCR_VL_1.6"), "--backend", "board", "-n", "16",
                           "--text", "Invoice 4417: 23.50 EUR"]
            t0 = time.time()
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            tail = (p.stdout + p.stderr).strip().splitlines()[-6:]
            b = board()
            e1 = memcal.ecc(b.t)
            ded = bool(b.info()["status"] & (1 << 9))
            b.close()
            moved = e1 != e0 or ded
            rec.update(ecc_before=e0, ecc_after=e1, ded=ded, load_rc=p.returncode,
                       load_s=round(time.time() - t0, 1), trusted=not moved, tail=tail)
            print(f"   load rc {p.returncode} in {rec['load_s']} s; ECC {e0} -> {e1}, DED {ded}: "
                  f"{'clean' if not moved else 'NOT TRUSTED (errors)'}", flush=True)
            for ln in tail:
                print("   | " + ln, flush=True)
            results.append(rec)
    finally:
        restore(board())
        Path(a.out).write_text(json.dumps(results, indent=1, default=str))
    print("\n== summary (clean = no ECC event over the load)")
    for r in results:
        st = ("CAL FAILED" if "calibration_error" in r else
              "clean" if r.get("trusted") else f"ECC {r.get('ecc_before')} -> {r.get('ecc_after')}"
              + (" DED" if r.get("ded") else ""))
        print(f"   {r['trial']:14s} drive {r['drive']:>3s}  RTT_NOM {r['rtt_nom']:>4s}  RTT_WR {r['rtt_wr']:>4s}: {st}")
    print(f"   (json: {a.out})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
