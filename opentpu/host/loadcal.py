"""The DDR3 read taps centred under the core's load (docs/litedram.md section 10, "Read taps under
the core's load"; docs/timing_ffs.md section 8).

The calibration (the LiteDRAM core's CPU, or ddrcal from the host) puts each lane's read IDELAY
at the centre of the taps a burst reads right at with the core idle. With a core clock that is not
the controllers' sys clock (the m8 card at 150 MHz against 133.33), the core's switching sweeps
across the memory clocks' edges and moves the PHY's capture against the data by a different
amount on every read: under load (the MXU streaming weights, the DMA storing and loading) each
lane's window closes by 2-4 taps, mostly from the right, and at the idle centre a lane reads a
wrong beat now and then (r150fp 1da7d3b9 on the card: ECC errors under inference on four loads
of five; at 133.33 MHz the windows close by about 1 tap around the idle centre).

center() runs such a load on the core (one long hardware loop: prefill's MXU work, 16 rows of
activations against fp4 weights streamed from DRAM, beside 64 KiB DMA stores and loads), scans
every lane's read window meanwhile with LiteDRAM's BIST in the last quarter of each channel (all
lanes at each tap in turn), and leaves each lane at its window's centre under the load: the left
of the two middles of an even window, as the load closes the right edge. It is the MXU's
switching that closes them (r150fp, sums of the 18 lanes' windows, idle 138 taps: the TMEM / VPU
alone 135, the DMA alone 128, the MXU on one row 91, on 16 rows 85, with the DMA 76), and each
load's windows lie inside the lighter ones', so the heaviest one's centre is inside them all
(turnaround.py's single row, the first version's load, left phi4-mini's prefill reading ECC
errors). A lane whose window under load is
narrower than MIN_WINDOW keeps its calibrated tap (and says so).

The calibration picks each lane's eye with the core idle: the widest window over the read
bitslips, the first of equals. The same data reads right one bit time (about 12 taps) along the
IDELAY at the next bitslip, the two eyes about as wide idle, so which one a lane gets differs from
load to load, and under load they differ: the narrowest lanes have been far along the delay line
(r150o's window load: channel 1 lane 6 at tap 26, 2 taps under load, where the load before had it
at tap 13 with 4, then 21 corrected words in phi4-mini's xl qual; the narrowest lane of E3, r150m
and r150n under prefill each at tap 20-21). So the scan also runs with each lane's bitslip one and
two either side (SLIPS; OTPU_LOAD_SLIPS=0: the calibrated ones only) and each lane takes the widest
window under load, the lowest tap of equals. Two: a lane the calibration put two bit times along
the IDELAY has its widest eye two bitslips away (r8 + C2 c969ca4c, 2026-11-17: channel 1 lane 8
calibrated at tap 27 three times of five, the eye one bitslip down 1-2 taps wide under load and
kept at its calibrated tap; the run where it was calibrated at 15, one bitslip down gave 5 taps;
the narrow runs read uncorrectable words within minutes, the wide one read none in four passes). Board.scrub runs it once per configuration, between
two passes of zeros, when wanted_on(): the core clock is not the controllers' (OTPU_LOAD_CENTER=1
/ 0 forces it on / off). The BIST writes without ECC check bits
and the core's reads at the scan's far taps count ECC errors: the second pass of zeros and the
counters' clear after it (Board.scrub) leave neither behind.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import ddrcal

ENV = "OTPU_LOAD_CENTER"
ENV_SLIPS = "OTPU_LOAD_SLIPS"
ENV_KIND = "OTPU_LOAD_KIND"
MIN_WINDOW = 3              # taps under load for a lane to take its centre there
NTAPS = 32                  # IDELAYE2 taps
NSLIPS = 8                  # read bitslips
SLIPS = (0, -1, 1, -2, 2)   # the read bitslips scanned, against each lane's calibrated one
REPS, MIB = 10, 128         # per tap: REPS BIST reads of MIB MiB per channel (~12 s a scan)
SEED = 0x0F1E2D3C4B5A6978
LOAD_ITERS = 6_000_000      # the load's loop: minutes (five bitslip scans), ended by Board.stop after the scan

# the load: prefill's MXU work in one hardware loop (ROWS x H activations against R x H fp4
# weights on port A) beside 64 KiB DMA tiles stored and reloaded on port B
H, R, NS = 1024, 1024, 128
ROWS = 16                   # prefill's tokens per run
TILE = 4 * NS * NS


def wanted(core_khz, sys_hz: float, env: str | None = None, r8: bool = False) -> bool:
    """Centre the read taps under load: the core clock (CORE_KHZ) is not the controllers' sys
    clock, or the bitstream is an r8 one (`r8`: CAPS2 has r8's VCSWP). The r8 builds at 133.33 MHz
    read uncorrectable words under the core's load at the calibration's taps where r5 45b1c1d3 on
    the same card read none (2026-11-17: c969ca4c channel 1 34022 / 151 in 30 s of int8 load,
    2c800a8f 682 / 0, 1a77396a 36520 / 17; after loadcal with +-2 bitslips c969ca4c and 2c800a8f
    0 / 0). OTPU_LOAD_CENTER=1 / 0 (or `env`) forces it on / off."""
    v = os.environ.get(ENV, "") if env is None else env
    if v in ("0", "1"):
        return v == "1"
    return r8 or (bool(core_khz) and abs(core_khz * 1e3 - sys_hz) > 1e3)


def sys_hz(data: Path) -> float:
    """The controllers' sys clock (the build's sdram_init.py)."""
    ns = {}
    exec(Path(ddrcal.load_config(data)).read_text(), ns)
    return float(ns["phy"]["sys_hz"])


def wanted_on(b, data: Path | None = None) -> bool:
    """wanted() for the card behind Board b: a LiteDRAM bitstream with ECC (the board model has
    neither) whose core clock is not its controllers'."""
    from . import memcal
    if not getattr(b.t, "ecc", False) or not memcal.hostcal(b.t):
        return False
    i = b.info()
    return wanted(i.get("core_khz"), sys_hz(data or memcal.DATA),
                  r8=bool((i.get("caps2") or {}).get("vcswp")))


ENV_EVEN_RIGHT = "OTPU_EVEN_RIGHT"


def window(errs) -> tuple[int, int, int | None]:
    """(start, length, centre) of the longest run of taps with no wrong beat; an even run's
    centre is the left of its two middles, the right one with OTPU_EVEN_RIGHT=1 (ch0 lane 0 on the
    YPCB-00338, 2026-12-17: BIST window 10 .. 13 under the load, a Qwen3.5-2B decode clean at 12
    and 8 - 188 corrected words at 11 and 13, in three calibrations). Rejected as a default: on every lane
    it left ch0 with 30 - 43 corrected words in 4 of 4 calibrations (lane 1 at 14 of 11 .. 14), the left middle 0 in 3 of 3."""
    import os
    start, n = ddrcal.Dram.windows(errs)
    right = os.environ.get(ENV_EVEN_RIGHT, "0") == "1"
    return start, n, (start + (n - (0 if right else 1)) // 2 if n else None)


def set_taps(k, taps) -> None:
    """Each lane m of channel k (ddrcal.Chan, or the PHY model) at read tap taps[m]."""
    for m, v in enumerate(taps):
        k.w("ddrphy_dly_sel", 1 << m)
        k.w("ddrphy_rdly_dq_rst", 1)
        for _ in range(v):
            k.w("ddrphy_rdly_dq_inc", 1)
    k.w("ddrphy_dly_sel", 0)


def slips_ok(slip: int, offs, d: int) -> bool:
    """A lane at read bitslip slip, its bits offset by offs, can move by d (no bitslip wraps)."""
    return all(0 <= slip + d + o < NSLIPS for o in (0, *offs))


def set_slips(k, slips, offs) -> None:
    """Each lane m of channel k at read bitslip slips[m], its bit i at slips[m] + offs[m][i]
    (ddrphy_dly_sel_bits selects a bit alone; only written when some bit has an offset)."""
    for m, v in enumerate(slips):
        k.w("ddrphy_dly_sel", 1 << m)
        k.w("ddrphy_rdly_dq_bitslip_rst", 1)
        for _ in range(v):
            k.w("ddrphy_rdly_dq_bitslip", 1)
        for i, o in enumerate(offs[m]):
            if o:
                k.w("ddrphy_dly_sel_bits", 1 << i)
                k.w("ddrphy_rdly_dq_bitslip_rst", 1)
                for _ in range(v + o):
                    k.w("ddrphy_rdly_dq_bitslip", 1)
                k.w("ddrphy_dly_sel_bits", 0xFF)
    k.w("ddrphy_dly_sel", 0)


def _bist(k, base: int, beats: int, mode: int) -> None:
    k.w("bist_base", base)
    k.w("bist_length", beats)
    k.w("bist_mode", mode)
    k.w("bist_seed", SEED)
    k.w("bist_start", 1)


def bist_write(chans, base: int, beats: int, hz: float) -> None:
    """The BIST's data (SEED) at beats base .. base + beats of every channel."""
    for k in chans:
        _bist(k, base, beats, 0)
    for k in chans:
        ddrcal.bist_wait(k, beats, 0, hz, timeout=120)


def scan(chans, base: int, beats: int, hz: float, reps: int = REPS, nm: int = 9,
         ntaps: int = NTAPS) -> list:
    """err[ch][tap][lane]: every lane of every channel at each read tap in turn, `beats` beats
    from `base` (bist_write's) read back and checked, `reps` times over. Leaves the taps at
    ntaps - 1; the caller sets them."""
    err = [[[0] * nm for _ in range(ntaps)] for _ in chans]
    for _ in range(reps):
        for tap in range(ntaps):
            for k in chans:
                set_taps(k, [tap] * nm)
            for k in chans:
                _bist(k, base, beats, 1)
            for i, k in enumerate(chans):
                r = ddrcal.bist_wait(k, beats, 1, hz, timeout=120)
                err[i][tap] = [x + y for x, y in zip(err[i][tap], r["lanes"])]
    return err


def scan_slips(chans, cs, ds, base: int, beats: int, hz: float, reps: int = REPS,
               ntaps: int = NTAPS) -> tuple[list, list]:
    """scan() once per d in ds with each lane's read bitslip moved by d from the calibrated ones
    (cs: calibrated_slips(); None for ds == (0,), the bitslips as they are): errs[ch][d], and
    ok[ch][d][m], whether lane m could move (a lane that cannot stays at its own bitslip in that
    scan). Leaves the last d's bitslips; the caller sets them."""
    nm = [len(cs[0][i]) if cs else 9 for i in range(len(chans))]
    ok = [{d: [slips_ok(s, o, d) for s, o in zip(cs[0][i], cs[1][i])] if cs else [True] * nm[i]
           for d in ds} for i in range(len(chans))]
    errs = [{} for _ in chans]
    for d in ds:
        if cs:                      # d = 0 too: a loadcal before this one may have moved them
            for i, k in enumerate(chans):
                set_slips(k, [s + d if y else s for s, y in zip(cs[0][i], ok[i][d])], cs[1][i])
        err = scan(chans, base, beats, hz, reps, nm=nm[0], ntaps=ntaps)
        for i in range(len(chans)):
            errs[i][d] = err[i]
    return errs, ok


def choose(err_ch, cal: list, min_window: int = MIN_WINDOW) -> list[dict]:
    """Per lane of one channel's scan: its window under load, and the tap it takes (the window's
    centre, or the calibrated tap where the window is narrower than min_window)."""
    out = []
    for m, c in enumerate(cal):
        start, n, ctr = window([row[m] for row in err_ch])
        ok = n >= min_window
        out.append({"start": start, "taps": n, "centre": ctr, "calibrated": c,
                    "tap": ctr if ok else c, "narrow": not ok})
    return out


def choose_slips(errs: dict, cal: list, ok: dict, min_window: int = MIN_WINDOW) -> list[dict]:
    """choose() over scans at several bitslips (errs[d]: the channel's scan with each lane's
    bitslip moved by d; ok[d][m]: lane m could move by d): per lane the widest window under load,
    as choose() gives it plus "slip" (d); between equal windows the calibrated bitslip (d = 0),
    else the lowest centre; a lane narrow at every bitslip keeps its calibrated tap and bitslip.
    (The calibrated bitslip on a tie: r8 2c800a8f channel 0 lane 0, a 3-tap window at tap 12
    with d = 0 or at tap 1 with d = -1; the runs that took d = -1 read 7-35 of 64 rows runs
    wrong, those at d = 0 0-2 of 64 (one 11 of 96) (r8_ddr_split / r8_ddr_check 2026-11-17).)"""
    per = {d: choose(e, cal, min_window) for d, e in errs.items()}
    out = []
    for m in range(len(cal)):
        best = dict(per[0][m], slip=0)
        for d, ls in per.items():
            x = ls[m]
            if d == 0 or not ok[d][m] or x["narrow"]:
                continue
            if (best["narrow"] or x["taps"] > best["taps"]
                    or (x["taps"] == best["taps"] and best["slip"] != 0
                        and x["tap"] < best["tap"])):
                best = dict(x, slip=d)
        out.append(best)
    return out


def map_line(err_ch, m: int, total: int) -> str:
    """Lane m's scan, a character per tap: 1 no wrong beat, x some, 0 over 1%."""
    return "".join("1" if row[m] == 0 else "0" if row[m] > total // 100 else "x" for row in err_ch)


# ------------------------------------------------------------------------------ the load
def _kernel():
    from opentpu import language as ol

    @ol.jit
    def load(m, n_mm: int, n_dma: int, n_iter: int):
        xs = ol.quantize(ol.load(m.x))
        y = ol.empty([m.rows, R])
        t = ol.load(m.src)
        # the reload's tile: its own on the m8 card's 128K TMEM; on a 64K TMEM (m4) the source
        # tile itself (it reloads what was stored from it: the same words, after that store)
        u = t if m.reuse else ol.empty([NS * NS])
        per = -(-n_dma // n_mm)
        for _ in ol.range(n_iter):
            k = 0
            for i in range(n_mm):
                ol.dot(xs, m.w[i * R:(i + 1) * R, :], out=y)        # port A: the weights
                for _ in range(per):
                    if k < n_dma:
                        ol.store(m.dma[k, :], t)                    # port B: writes beside them,
                        if k:
                            ol.load(m.dma[k - 1, :], out=u)         # and reads of the previous tile
                        k += 1
                ol.store(m.out[i * m.rows:(i + 1) * m.rows, :], y)
    return load


def load_kind(env: str | None = None) -> tuple[str, int]:
    """The load's weights and rows (OTPU_LOAD_KIND): "fp4" (default: prefill's 16 rows against
    fp4 weights) or "ternary[:ROWS]" (TMM over ROWS rows, default 4: batched BitNet decode's
    steps, which on r5-m8 with PAIR fill all 8 columns and read ECC errors on channel 0 at the
    fp4 load's taps, bitnet_vllm run 2) or "int8[:ROWS]" (int8 weights over ROWS rows, default
    4: an int8 LM head's run_rows, r8_ddr_check 2026-11-10: its ECC errors at every other
    load's taps)."""
    v = (os.environ.get(ENV_KIND, "") if env is None else env).strip() or "fp4"
    kind, _, n = v.partition(":")
    if kind not in ("fp4", "ternary", "int8"):
        raise ValueError(f"{ENV_KIND}={v!r}: fp4, ternary[:ROWS] or int8[:ROWS]")
    return kind, int(n) if n else (ROWS if kind == "fp4" else 4)


def build(cfg, n_mm: int = 4, n_dma: int = 16, n_iter: int = LOAD_ITERS, seed: int = 0,
          rows: int = ROWS, kind: str = "fp4"):
    """The load's image, layout (byte offsets) and program; kind "ternary": the weights are
    TMM's packed ternary rows (one fp32 scale a row) and each MM a TMM over `rows` rows (PAIR /
    QUAD where the configuration has them, as the engine's)."""
    from opentpu import quant as Q
    from opentpu.llm.qwen3 import _qdesc, _tdesc
    D = cfg.D
    if kind == "ternary":
        rb, sb = Q.pack_ternary_mxu(np.zeros((1, H), np.int8), D).shape[1], 4
    else:
        fmt, blk = ("int8", D) if kind == "int8" else ("fp4", 128)
        rb, sb = Q.row_bytes(H, fmt, blk), Q.scale_bytes(H, fmt, blk)
    a = {"w": 0, "ws": n_mm * R * rb}
    a["x"] = a["ws"] + n_mm * R * sb
    a["src"] = (a["x"] + 4 * rows * H + (1 << 20) - 1) >> 20 << 20
    a["dma"] = a["src"] + TILE
    a["out"] = a["dma"] + n_dma * TILE
    a["prog"] = (a["out"] + 4 * n_mm * rows * R + 4095) // 4096 * 4096
    img = np.zeros(a["prog"], np.uint8)
    rng = np.random.default_rng(seed)
    if kind == "ternary":
        q = Q.pack_ternary_mxu(rng.choice(np.array([-1, 0, 1], np.int8), (R, H)), D)
        sc = rng.uniform(0.05, 0.2, R).astype(np.float32)
    else:
        q, sc = Q.quantize_mxu(rng.standard_normal((R, H)).astype(np.float32), fmt, blk)
    q = np.ascontiguousarray(q).view(np.uint8).ravel()
    sc = np.ascontiguousarray(sc).view(np.uint8).ravel()
    for i in range(n_mm):
        img[a["w"] + i * q.size:a["w"] + (i + 1) * q.size] = q
        img[a["ws"] + i * sc.size:a["ws"] + (i + 1) * sc.size] = sc
    img[a["x"]:a["x"] + 4 * rows * H] = rng.standard_normal(rows * H).astype(np.float32).view(np.uint8)
    img[a["src"]:a["src"] + TILE] = rng.integers(0, 1 << 32, NS * NS, np.uint32).view(np.uint8)
    w = (_qdesc(a["w"], a["ws"], n_mm * R, H, D, Q.TERNARY) if kind == "ternary"
         else _qdesc(a["w"], a["ws"], n_mm * R, H, blk, fmt))
    m = SimpleNamespace(w=w,
                        x=_tdesc(a["x"], (rows, H)), src=_tdesc(a["src"], (NS * NS,)),
                        dma=_tdesc(a["dma"], (n_dma, NS * NS)), out=_tdesc(a["out"], (n_mm * rows, R)),
                        rows=rows, reuse=cfg.TMEM_WORDS < 131072)
    prog = _kernel().trace(cfg, 0, {"m": m, "n_mm": n_mm, "n_dma": n_dma,
                                    "n_iter": n_iter}).finish()
    return img, a, prog


# ------------------------------------------------------------------------------ on the card
def _calibration(c, t, data: Path) -> dict:
    """{channel: the calibration's result}: the core's CPU's, or the host's last one. A host
    calibration after the CPU's (memcal cal --force: memcal.ensure holds the CPU and calibrates
    from the host) is the one the PHY has: its channels replace the CPU's mailbox result, which is
    then stale. (r4's run 4c started loadcal from the CPU's after a host calibration: channel 1
    lane 5's bit offsets differed by one bit, so that bit read wrong at every tap of the scan and
    after it -- ECC corrected ~6e8 words a COCO pass.)"""
    from . import memcal, selfcal
    host = {int(ch): r for ch, r in ((memcal.last(t) or {}).get("channels") or {}).items()}
    if selfcal.present(c):
        res = selfcal.result(c, data / "sdram_init.py")
        return {**res, **host} if selfcal.held(c) else res
    return host


def calibrated(c, t, data: Path) -> list[list[int]]:
    """Each channel's calibrated read taps: the core's CPU's result, or the host's last one."""
    res = _calibration(c, t, data)
    taps = [[x["tap"] for x in res.get(ch, {}).get("read", [])] for ch in (0, 1)]
    if any(len(x) != 9 for x in taps):
        raise RuntimeError(f"no calibrated read taps to start from ({taps})")
    return taps


def calibrated_slips(c, t, data: Path) -> tuple[list, list] | None:
    """Each channel's calibrated read bitslips and their bits' offsets, as calibrated() finds
    them; None when the result does not have them."""
    res = _calibration(c, t, data)
    slips, offs = [], []
    for ch in (0, 1):
        r = res.get(ch, {})
        s = [x.get("bitslip") for x in r.get("read", [])]
        o = r.get("bit_offsets") or [[0] * 8 for _ in s]
        if len(s) != 9 or None in s or len(o) != 9:
            return None
        slips.append(s)
        offs.append([list(x) for x in o])
    return slips, offs


def slips_wanted(env: str | None = None) -> bool:
    """The scan at the bitslips either side too (OTPU_LOAD_SLIPS=0: the calibrated ones only)."""
    return (os.environ.get(ENV_SLIPS, "") if env is None else env) != "0"


def _path(t) -> Path:
    from .runstate import run_dir
    return run_dir() / f"{getattr(t, 'devname', None) or 'card'}.loadcal.json"


def center(b, log=print, data: Path | None = None, reps: int = REPS, mib: int = MIB) -> dict:
    """Centre every lane's read tap under the load (module docstring) on the card behind Board b.
    Expects DRAM written (Board.scrub's first pass: the load's reads are of beats it wrote).
    Raises, with the calibrated taps put back, when the load or the scan fails."""
    from . import memcal
    from .board import CH_BYTES, device_config
    from .runstate import ensure_run_dir, write_shared
    data = data or memcal.DATA
    t = b.t
    c = memcal.csr(t, data)
    chans = [ddrcal.Chan(c, ch) for ch in (0, 1)]
    cal = calibrated(c, t, data)
    cs = calibrated_slips(c, t, data) if slips_wanted() else None
    ds = SLIPS if cs else (0,)
    hz = sys_hz(data)
    info = b.info()
    ch_beats = ((info.get("cfg") or {}).get("channel_bytes") or CH_BYTES) // 64
    base, region = ch_beats * 3 // 4, ch_beats // 4      # the last quarter of each channel
    beats = min(region, mib << 14)
    t0 = time.time()
    bist_write(chans, base, region, hz)
    cfg = device_config(info, DRAM_BYTES=1 << 30)
    kind, rows = load_kind()
    img, lay, prog = build(cfg, rows=rows, kind=kind)
    b.write(0, img)
    b.load(lay["prog"], prog)
    b.start()

    def back():                     # the calibration's bitslips and taps
        for i, k in enumerate(chans):
            if cs:
                set_slips(k, cs[0][i], cs[1][i])
            set_taps(k, cal[i])

    try:
        errs, ok = scan_slips(chans, cs, ds, base, beats, hz, reps)
    except BaseException:
        b.stop()
        back()
        raise
    if b.stop():                    # it halted by itself: the scan did not all run under load
        back()
        raise RuntimeError("loadcal: the load ended before the scan did; calibrated taps kept")
    lanes = [choose_slips(errs[ch], cal[ch], ok[ch]) for ch in (0, 1)]
    for i, (k, ls) in enumerate(zip(chans, lanes)):
        if cs:
            set_slips(k, [s + x["slip"] for s, x in zip(cs[0][i], ls)], cs[1][i])
        set_taps(k, [x["tap"] for x in ls])
    total = reps * beats
    out = {"time": time.time(), "seconds": round(time.time() - t0, 1), "load": [kind, rows],
           "core_khz": info.get("core_khz"), "sys_hz": hz, "reps": reps, "mib": mib,
           "slips": list(ds),
           "channels": {ch: {"lanes": lanes[ch],
                             "map": [map_line(errs[ch][x["slip"]], m, total)
                                     for m, x in enumerate(lanes[ch])]}
                        for ch in (0, 1)}}
    if cs:
        for ch in (0, 1):
            out["channels"][ch]["calibrated_bitslips"] = cs[0][ch]
            out["channels"][ch]["bitslips"] = [s + x["slip"] for s, x in zip(cs[0][ch], lanes[ch])]
    for ch in (0, 1):
        ls = lanes[ch]
        moved = ""
        for m, x in enumerate(ls):
            if x["slip"]:
                was = window([row[m] for row in errs[ch][0]])[1]
                moved += (f"; lane {m}: bitslip {cs[0][ch][m]} -> {cs[0][ch][m] + x['slip']}, "
                          f"window {was} -> {x['taps']} under load")
        log(f"DDR3 channel {ch}: read taps under the core's load ({kind}, {rows} rows) "
            f"{[x['tap'] for x in ls]} "
            f"(calibrated {cal[ch]}; windows {[x['taps'] for x in ls]} taps)"
            + "".join(f"; lane {m}: window {x['taps']} under load, kept its calibrated tap"
                      for m, x in enumerate(ls) if x["narrow"]) + moved)
    try:
        ensure_run_dir()
        write_shared(_path(t), json.dumps(out, indent=1))
    except (OSError, RuntimeError):
        pass                        # the result is also in the log
    return out


REFINE_MAX = 4              # lanes whose window under load is this narrow or narrower are refined
REFINE_SECONDS = 6.0        # the load's run per candidate tap (refine)
ENV_REFINE = "OTPU_LOAD_REFINE"


def refine_wanted(env: str | None = None) -> bool:
    """refine() after each center() (calibrate_until): OTPU_LOAD_REFINE=1."""
    v = os.environ.get(ENV_REFINE, "0") if env is None else env
    return v not in ("", "0", "off", "no")


def pick(errs: dict, centre: int) -> int:
    """The tap of the fewest ECC events under the load: uncorrectable first, then corrected,
    then the nearest to the BIST window's centre (a tie of clean taps keeps the centre)."""
    return min(errs, key=lambda t: (errs[t][1], errs[t][0], abs(t - centre), t))


def refine(b, out: dict, data: Path | None = None, seconds: float = REFINE_SECONDS,
           max_taps: int = REFINE_MAX, log=print) -> dict:
    """The narrow lanes' taps from the core's own reads (ECC) under the load, not the BIST's:
    on r5x lean ed482f26 (2026-12-17, tools/ddr_lane_sweep.py) channel 0 lane 0's BIST window
    under the load was 3 taps (11 .. 13) in two calibrations, centre 12; under a Qwen3.5-2B
    decode tap 12 read clean and both edges corrected words (11: 8-10, 13: 101-188 a
    decode), outside the window thousands and uncorrectable ones. Each lane of `out` (center's)
    whose window is max_taps or narrower runs the load at every tap of its window (the other
    lanes at center's taps), the ECC counters cleared before and read after, `seconds` a tap;
    the lane takes pick()'s tap. The window's own taps only (outside it the reads hang on
    uncorrectable words). Adds "refined" to those lanes; ends with the counters cleared.
    Expects center() to have run (its taps and DRAM)."""
    from . import memcal
    from .board import device_config
    data = data or memcal.DATA
    t = b.t
    c = memcal.csr(t, data)
    chans = [ddrcal.Chan(c, ch) for ch in (0, 1)]
    info = b.info()
    cfg = device_config(info, DRAM_BYTES=1 << 30)
    kind, rows = load_kind()
    img, lay, prog = build(cfg, rows=rows, kind=kind)
    b.write(0, img)
    b.load(lay["prog"], prog)
    taps = [[x["tap"] for x in out["channels"][ch]["lanes"]] for ch in (0, 1)]
    for ch in (0, 1):
        for m, x in enumerate(out["channels"][ch]["lanes"]):
            if x["narrow"] or x["start"] is None or x["taps"] > max_taps:
                continue
            errs = {}
            for tap in range(x["start"], x["start"] + x["taps"]):
                set_taps(chans[ch], [tap if j == m else v for j, v in enumerate(taps[ch])])
                memcal.ecc(t, clear=True, data=data)
                b.start()
                time.sleep(seconds)
                b.stop()
                e = memcal.ecc(t, data=data)
                errs[tap] = tuple(e[ch]) if e else (0, 0)
            best = pick(errs, x["tap"])
            taps[ch][m] = best
            set_taps(chans[ch], taps[ch])
            x["refined"] = {"errs": {str(k): list(v) for k, v in errs.items()}, "from": x["tap"],
                            "tap": best}
            x["tap"] = best
            log(f"DDR3 channel {ch} lane {m}: window {x['start']}..{x['start'] + x['taps'] - 1}, "
                f"ECC under the load a tap {errs}: tap {best}"
                + ("" if best == x["refined"]["from"] else f" (BIST centre {x['refined']['from']})"))
    memcal.ecc(t, clear=True, data=data)
    return out


ENV_DESKEW = "OTPU_BIT_DESKEW"


def deskew_wanted(env: str | None = None) -> bool:
    """deskew() after each center() (calibrate_until): OTPU_BIT_DESKEW=1, on a bitstream whose
    PHY moves one DQ bit's IDELAY on its own (litedram_rtw.tcl OTPU_LITEDRAM_BITDLY=1: the
    ddrphy_dly_sel_bits mask gates each IDELAYE2's CE and LD, not only the bitslips). On any
    other build the bit's moves move its whole lane: the scan finds nothing to centre."""
    v = os.environ.get(ENV_DESKEW, "0") if env is None else env
    return v not in ("", "0", "off", "no")


def set_bit_tap(k, m: int, i: int, v: int) -> None:
    """Bit i of lane m of channel k at read tap v (the PHY's per-bit IDELAY: dly_sel_bits masks
    the lane's rst / inc strobes); the mask back to every bit."""
    k.w("ddrphy_dly_sel", 1 << m)
    k.w("ddrphy_dly_sel_bits", 1 << i)
    k.w("ddrphy_rdly_dq_rst", 1)
    for _ in range(v):
        k.w("ddrphy_rdly_dq_inc", 1)
    k.w("ddrphy_dly_sel_bits", 0xFF)
    k.w("ddrphy_dly_sel", 0)


def bit_centres(errs: list, lane_tap: int, min_window: int = MIN_WINDOW) -> list:
    """Per bit (errs[i][tap]: the lane's wrong beats with bit i alone at `tap`, the others at the
    lane's tap): the centre of its window, or the lane's tap where the bit's window is narrower
    than min_window (or does not hold the lane's tap: a scan the other bits spoiled)."""
    out = []
    for e in errs:
        start, n, ctr = window(e)
        ok = n >= min_window and start <= lane_tap < start + n
        out.append(ctr if ok else lane_tap)
    return out


def deskew(b, out: dict, data: Path | None = None, reps: int = 4, mib: int = 32,
           max_taps: int = 32, log=print) -> dict:
    """Each DQ bit of the narrow lanes (window max_taps or narrower; all with the default) at the
    centre of its own eye under the load, where the PHY has per-bit IDELAYs (deskew_wanted): for
    bit i of every such lane at once, its tap scanned over the IDELAY's 32 with the lane's other
    bits at the lane's tap (the BIST's lane counts are then that bit's), its window's centre
    taken (bit_centres). The load runs through the scans (center's); adds "bits" (the eight
    taps) to the lanes it moved. Expects center()'s DRAM and taps."""
    from . import memcal
    from .board import CH_BYTES, device_config
    data = data or memcal.DATA
    t = b.t
    c = memcal.csr(t, data)
    chans = [ddrcal.Chan(c, ch) for ch in (0, 1)]
    hz = sys_hz(data)
    info = b.info()
    ch_beats = ((info.get("cfg") or {}).get("channel_bytes") or CH_BYTES) // 64
    base, region = ch_beats * 3 // 4, ch_beats // 4
    beats = min(region, mib << 14)
    sel = {ch: [m for m, x in enumerate(out["channels"][ch]["lanes"])
                if not x["narrow"] and x["start"] is not None and x["taps"] <= max_taps]
           for ch in (0, 1)}
    if not any(sel.values()):
        return out
    bist_write(chans, base, region, hz)
    cfg = device_config(info, DRAM_BYTES=1 << 30)
    kind, rows = load_kind()
    img, lay, prog = build(cfg, rows=rows, kind=kind)
    b.write(0, img)
    b.load(lay["prog"], prog)
    b.start()
    taps = {ch: [x["tap"] for x in out["channels"][ch]["lanes"]] for ch in (0, 1)}
    errs = {ch: {m: [[0] * NTAPS for _ in range(8)] for m in sel[ch]} for ch in (0, 1)}
    try:
        for i in range(8):
            for _ in range(reps):
                for tap in range(NTAPS):
                    for ch, k in enumerate(chans):
                        for m in sel[ch]:
                            set_bit_tap(k, m, i, tap)
                    for ch, k in enumerate(chans):
                        _bist(k, base, beats, 1)
                    for ch, k in enumerate(chans):
                        r = ddrcal.bist_wait(k, beats, 1, hz, timeout=120)
                        for m in sel[ch]:
                            errs[ch][m][i][tap] += r["lanes"][m]
            for ch, k in enumerate(chans):          # bit i back at its lane's tap
                for m in sel[ch]:
                    set_bit_tap(k, m, i, taps[ch][m])
    finally:
        b.stop()
    for ch, k in enumerate(chans):
        for m in sel[ch]:
            bits = bit_centres(errs[ch][m], taps[ch][m])
            for i, v in enumerate(bits):
                set_bit_tap(k, m, i, v)
            x = out["channels"][ch]["lanes"][m]
            x["bits"] = bits
            x["bit_windows"] = [window(e)[1] for e in errs[ch][m]]
            log(f"DDR3 channel {ch} lane {m}: bits' taps {bits} (lane {taps[ch][m]}), "
                f"their windows {x['bit_windows']}")
    memcal.ecc(t, clear=True, data=data)
    return out


def calibrate_until(b, min_window: int = 4, tries: int = 5, log=print) -> dict:
    """The core's calibration again (memcal.selfcal_again), zeros over DRAM, center() under the
    load, repeated until every lane's window under the load is min_window taps or more, at most
    `tries` times; the last try's taps stay. Each calibration picks a lane's eye afresh, and the
    narrow ones read wrong words (r5x c42beb65, 2026-11-22: channel 1 lane 7 at 1 tap after one
    calibration, an uncorrectable word in PaddleOCR-VL's first image; at 3 taps the 4 h soak's
    Qwen3.5 runs read corrected words, at 4 or more the other models none). Ends with zeros over
    DRAM (the ECC counters cleared). Returns center()'s result with "tries" and "min_window"."""
    from . import memcal
    out: dict = {}
    for i in range(1, tries + 1):
        memcal.selfcal_again(b.t, log=lambda *a, **k: None)
        b.scrub(force=True)
        out = center(b, log=lambda *a, **k: None)
        if deskew_wanted():
            deskew(b, out, log=log)
        if refine_wanted():
            refine(b, out, log=log)
        w = [[x["taps"] for x in out["channels"][ch]["lanes"]] for ch in (0, 1)]
        m = min(min(x) for x in w)
        out["tries"], out["min_window"] = i, m
        log(f"   loadcal try {i}: windows ch0 {w[0]} ch1 {w[1]}, narrowest {m}"
            + ("" if m >= min_window else f" (< {min_window}: again)" if i < tries
               else f" (< {min_window}: kept, the narrowest lanes may read wrong words)"))
        if m >= min_window:
            break
    b.scrub(force=True)
    return out


def main(argv: list[str] | None = None) -> int:
    """python -m opentpu.host.loadcal [--min-window 4] [--tries 5] [--dev /dev/xdma0]:
    calibrate_until on the card (OTPU_LOAD_KIND chooses the load). Exit 0 when the narrowest
    window reached --min-window, 3 when not (the taps stay), 1 on an error."""
    import argparse
    from . import memcal
    from .board import Board, XdmaTransport
    ap = argparse.ArgumentParser(description=main.__doc__.split("\n")[0])
    ap.add_argument("--min-window", type=int, default=4)
    ap.add_argument("--tries", type=int, default=5)
    ap.add_argument("--dev", default="/dev/xdma0")
    a = ap.parse_args(argv)
    b = Board(XdmaTransport(a.dev), check=False)
    try:
        r = calibrate_until(b, a.min_window, a.tries)
        print(f"   load {r['load']}; after calibration: ECC {memcal.ecc(b.t)}")
        return 0 if r["min_window"] >= a.min_window else 3
    finally:
        b.close()


if __name__ == "__main__":
    raise SystemExit(main())
