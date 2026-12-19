"""DDR3 calibration with a check under a model's load, repeated until the check reads no ECC event.
Claude, 2026-12-02. r5x lean ed482f26: a loadcal can pass under its own load (ECC 0 / 0) and still
leave channel 0 reading corrected words under a model's decode (r8_mtp_order: two of eight
ternary:4 calibrations read 2-58 corrected words in every run that followed, the other six none;
the bad ones had channel 0 lane 0 at a 4-tap window, the good ones at 3). So after each
calibration a short greedy decode (default Qwen3.5-2B, 64 tokens: the most sensitive model on
2026-12-02) runs on the card; any ECC event, or the decode failing, calibrates again (at most
--tries times). Every try is printed with its per-lane taps and windows, so a run that needed a
second calibration says so.

  python tools/ddr_cal_gate.py                      # the core's selfcal + loadcal (OTPU_LOAD_KIND, default ternary:4)
  python tools/ddr_cal_gate.py --odt drv40_nom40    # the termination preset (tools/ddr_odt_apply.py) + loadcal

Exit 0: a calibration passed the check (its taps stay, DRAM zeroed, the ECC counters cleared).
Exit 4: none of the tries passed (the last try's taps stay; with --odt the build's values are put back).
Exit 1: an error. Volatile only: no bitstream load, no rescan."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

PROMPT = "Explain in three sentences how a DDR3 memory controller calibrates its read timing."


def clean(ecc) -> bool:
    """True when every channel's (corrected, uncorrectable) count is zero."""
    return ecc is not None and not any(any(x) for x in ecc)


def acceptable(ecc) -> bool:
    """memcal.acceptable: the run's ECC under OTPU_ECC_POLICY (default: no uncorrectable read)."""
    from opentpu.host import memcal
    return memcal.acceptable(ecc)


def gate(calibrate, verify, tries: int = 3, log=print) -> dict:
    """calibrate(i) -> description of the taps; verify() -> (ok, ecc, note). Calibrates, verifies, again until a
    verify is ok and clean, at most `tries` times. If none was clean: a pass when the last one is ok and its ECC
    acceptable (memcal.acceptable: under the default policy no uncorrectable read -- the card keeps the last
    calibration), else a fail. Returns {"pass", "tries", "log", "clean"}."""
    hist = []
    for i in range(1, tries + 1):
        desc = calibrate(i)
        ok, ecc, note = verify()
        good = ok and clean(ecc)
        last = i == tries
        fallback = last and ok and acceptable(ecc)
        hist.append({"try": i, "taps": desc, "ecc": ecc, "ok": ok, "pass": good or fallback})
        log(f"   CALGATE try {i}: check ECC {ecc}{'' if ok else ' (the check run failed: ' + note + ')'}"
            f" -> {'PASS' if good else 'PASS (corrected words only: accepted)' if fallback else 'again' if not last else 'FAIL'}")
        if good or fallback:
            return {"pass": True, "tries": i, "log": hist, "clean": good}
    return {"pass": False, "tries": tries, "log": hist, "clean": False}


def lanes(out: dict) -> str:
    """Per channel: the taps loadcal set and each lane's window under its load."""
    s = []
    for ch in (0, 1):
        ls = out["channels"][ch]["lanes"]
        s.append(f"ch{ch} taps {[x['tap'] for x in ls]} windows {[x['taps'] for x in ls]}")
    return "; ".join(s)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--odt", default="none", help="a ddr_odt_sweep preset, or none (the build's values)")
    ap.add_argument("--tries", type=int, default=int(os.environ.get("OTPU_CAL_TRIES", "3")))
    ap.add_argument("--model", default=os.environ.get("OTPU_CAL_VERIFY", "qwen35-2b"),
                    help="the check's model (opentpu.host.chat --model); 0 = no check")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--dev", default="/dev/xdma0")
    a = ap.parse_args(argv)
    from opentpu.host import loadcal, memcal
    from opentpu.host.board import Board, XdmaTransport

    if a.odt == "none":             # (the preset path keeps loadcal's own default load, as ddr_odt_apply had it)
        os.environ.setdefault("OTPU_LOAD_KIND", "ternary:4")
    kind = os.environ.get("OTPU_LOAD_KIND", "fp4")
    st = {"b": Board(XdmaTransport(a.dev), check=False)}

    def calibrate(i: int) -> str:
        b = st["b"]
        if a.odt == "none":
            out = loadcal.calibrate_until(b, 4, 5, log=lambda *x, **k: None)
            head = f"selfcal + loadcal {kind}"
        else:
            import ddr_odt_apply
            out = ddr_odt_apply.apply(b, a.odt, log=lambda *x, **k: None)
            head = f"ODT {a.odt} + loadcal {kind}"
        desc = lanes(out)
        print(f"   CALGATE try {i}: {head}; {desc}", flush=True)
        b.scrub(force=True)
        return desc

    def verify():
        if a.model in ("0", "", "none"):
            return True, memcal.ecc(st["b"].t), "no check"
        st["b"].close()                 # the check opens the card itself
        py = os.environ.get("OTPU_CAL_VERIFY_PY") or str(Path.home() / "hfref/bin/python")
        if not Path(py).exists():
            py = sys.executable
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        home = Path.home() / "otpu-cache"
        env.setdefault("OTPU_PROG_CACHE", str(home / "prog"))
        env.setdefault("OTPU_IMG_CACHE", str(home / "img"))
        cmd = [py, "-m", "opentpu.host.chat", "--model", a.model, "--backend", "board", "--strict-fpga",
               "--cap", "2048", "--plain", "--greedy", "--max-new", str(a.tokens), "--prompt", PROMPT]
        try:
            r = subprocess.run(cmd, env=env, cwd=str(ROOT), capture_output=True, text=True, timeout=900)
            ok, note = r.returncode == 0, (r.stderr or r.stdout).strip().splitlines()[-1:] or [""]
            tail = [l for l in r.stdout.splitlines() if l.startswith("[TTFT")]
            if tail:
                print("   CALGATE check " + a.model + ": " + tail[-1][:160], flush=True)
        except subprocess.TimeoutExpired:
            ok, note = False, ["timeout"]
        st["b"] = Board(XdmaTransport(a.dev), check=False)
        ecc = memcal.ecc(st["b"].t)
        st["b"].scrub(force=True)
        return ok, ecc, note[0][:160]

    try:
        r = gate(calibrate, verify, a.tries)
        if r["pass"]:
            print(f"   CALGATE PASS after {r['tries']} calibration(s); ECC {memcal.ecc(st['b'].t)}")
            return 0
        print(f"   CALGATE FAIL: {a.tries} calibrations, each read ECC events under {a.model}")
        if a.odt != "none":
            memcal.selfcal_again(st["b"].t, log=lambda *x, **k: None)
            st["b"].scrub(force=True)
            print("   (the build's ODT put back)")
        return 4
    except Exception as e:          # noqa: BLE001 - reported, the caller stops
        print(f"   CALGATE ERROR: {type(e).__name__}: {e}")
        return 1
    finally:
        try:
            st["b"].close()
        except Exception:           # noqa: BLE001
            pass


if __name__ == "__main__":
    sys.exit(main())
