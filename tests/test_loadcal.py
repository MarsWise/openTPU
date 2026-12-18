"""opentpu.host.loadcal: the DDR3 read taps centred under the core's load. The window and its
centre, when it is wanted, the scan against ddrcal's PHY model, and the load on the ISA simulator."""
from pathlib import Path

import numpy as np
import pytest

from opentpu import Config
from opentpu.host import ddrcal as C
from opentpu.host import loadcal as L
from opentpu.isasim import Machine

DATA = Path(__file__).parent / "data" / "litedram"


def test_a_window_s_centre_is_the_left_middle_of_an_even_run():
    assert L.window([1, 0, 0, 0, 0, 0, 1]) == (1, 5, 3)
    assert L.window([1, 1, 0, 0, 0, 0, 1, 0]) == (2, 4, 3)      # 2..5: 3, not 4
    assert L.window([5, 5, 5]) == (0, 0, None)


def test_wanted_when_the_core_clock_is_not_the_controllers():
    assert L.wanted(150000, 133.333333e6, env="")
    assert L.wanted(100000, 133.333333e6, env="")
    assert not L.wanted(133333, 133.333333e6, env="")              # E3: the same clock
    assert not L.wanted(None, 133.333333e6, env="")                 # no CORE_KHZ: as before
    assert L.wanted(133333, 133.333333e6, env="1")
    assert not L.wanted(150000, 133.333333e6, env="0")
    # r8 bitstreams (CAPS2 VCSWP): on at the same clock, off when forced
    assert L.wanted(133333, 133.333333e6, env="", r8=True)
    assert not L.wanted(133333, 133.333333e6, env="0", r8=True)


def test_the_scan_finds_each_lane_s_window_and_takes_its_centre():
    fake = C.FakeCsr(DATA)
    C.calibrate_channel(fake, DATA, stride=4, log=lambda *_: None)
    cal = list(fake.rd)
    err = L.scan([fake], base=0, beats=1 << 10, hz=133.333e6, reps=1)
    lanes = L.choose(err[0], cal)
    for m, x in enumerate(lanes):
        assert (x["start"], x["taps"]) == (fake.LO[m], min(fake.HI[m], 31) - fake.LO[m] + 1)
        assert x["tap"] == fake.LO[m] + (min(fake.HI[m], 31) - fake.LO[m]) // 2
        assert not x["narrow"]
    L.set_taps(fake, [x["tap"] for x in lanes])
    assert fake.rd == [x["tap"] for x in lanes]
    assert all(fake.good(m) for m in range(fake.nm))


def test_a_lane_narrower_than_the_minimum_keeps_its_calibrated_tap():
    err = [[0 if t in (9, 10) else 5, 0 if 4 <= t <= 12 else 5] for t in range(32)]
    a, b = L.choose(err, [11, 7])
    assert (a["taps"], a["tap"], a["narrow"]) == (2, 11, True)
    assert (b["taps"], b["tap"], b["narrow"]) == (9, 8, False)


def test_a_lane_takes_the_widest_eye_under_load_over_its_bitslips():
    """Lane 0's calibrated eye narrows under load (taps 20-22) while the same data reads at the
    next bitslip a bit time earlier on the IDELAY (taps 8-14): the scan at the bitslips either
    side finds it, the lane moves there and reads right; lane 1's other eye is no wider (a tie:
    it keeps its calibrated bitslip, 2026-11-17); every other lane keeps its bitslip and centre."""
    fake = C.FakeCsr(DATA)
    fake.RB[0], fake.LO[0], fake.HI[0] = 3, 18, 24
    fake.RB[1], fake.LO[1], fake.HI[1] = 4, 16, 21
    res = C.calibrate_channel(fake, DATA, stride=4, log=lambda *_: None)
    cs = ([[x["bitslip"] for x in res["read"]]], [res["bit_offsets"]])
    cal = [x["tap"] for x in res["read"]]
    assert cs[0][0][:2] == [3, 4]
    fake.LO[0], fake.HI[0] = 20, 22                     # the load closes the calibrated eye
    fake.EYES[0] = [(4, 8, 14)]
    fake.EYES[1] = [(3, 4, 9)]                          # as wide as lane 1's own (16-21)
    errs, ok = L.scan_slips([fake], cs, L.SLIPS, base=0, beats=1 << 10, hz=133.333e6, reps=1)
    lanes = L.choose_slips(errs[0], cal, ok[0])
    assert (lanes[0]["slip"], lanes[0]["taps"], lanes[0]["tap"]) == (1, 7, 11)
    assert (lanes[1]["slip"], lanes[1]["taps"], lanes[1]["tap"]) == (0, 6, 18)
    for m in range(2, fake.nm):
        assert lanes[m]["slip"] == 0
        assert lanes[m]["tap"] == fake.LO[m] + (min(fake.HI[m], 31) - fake.LO[m]) // 2
    L.set_slips(fake, [s + x["slip"] for s, x in zip(cs[0][0], lanes)], cs[1][0])
    L.set_taps(fake, [x["tap"] for x in lanes])
    assert all(fake.good(m) for m in range(fake.nm))


def test_a_lane_at_the_bitslip_range_s_end_does_not_wrap():
    assert L.slips_ok(0, [0] * 8, 1) and not L.slips_ok(0, [0] * 8, -1)
    assert not L.slips_ok(7, [0] * 8, 1) and L.slips_ok(7, [0] * 8, -1)
    assert not L.slips_ok(5, [0, 2, 0, 0, 0, 0, 0, 0], 1)        # its bit 1 would be at 8
    assert L.slips_ok(5, [0, -2, 0, 0, 0, 0, 0, 0], 1)


def test_a_narrow_lane_keeps_its_calibrated_tap_and_bitslip():
    narrow = [[0 if t in (9, 10) else 5] for t in range(32)]
    wide = [[0 if 3 <= t <= 8 else 5] for t in range(32)]
    can = {0: [True], 1: [True], -1: [True]}
    lanes = L.choose_slips({0: narrow, 1: narrow, -1: narrow}, [11], can)
    assert (lanes[0]["slip"], lanes[0]["tap"], lanes[0]["narrow"]) == (0, 11, True)
    lanes = L.choose_slips({0: narrow, 1: wide, -1: narrow}, [11], {**can, 1: [False]})
    assert (lanes[0]["slip"], lanes[0]["narrow"]) == (0, True)            # it could not move by 1
    lanes = L.choose_slips({0: narrow, 1: wide, -1: narrow}, [11], can)
    assert (lanes[0]["slip"], lanes[0]["tap"], lanes[0]["narrow"]) == (1, 5, False)


def test_slips_off_scans_the_calibrated_bitslips_only():
    assert L.slips_wanted(env="") and L.slips_wanted(env="1") and not L.slips_wanted(env="0")


@pytest.mark.parametrize("tmem", [131072, 65536])
def test_the_load_runs_on_the_isa_simulator(tmem):
    """A few iterations of the load (the m8 card's TMEM, and the m4 card's 64K, where the reload
    goes into the source tile -- r4's run 4b found it did not fit): the DMA's tiles are the source
    tile (it stores them and reloads the one before), and every row of the MMs' results is
    written."""
    cfg = Config(S=1, DRAM_BYTES=1 << 25, TMEM_WORDS=tmem)
    img, a, prog = L.build(cfg, n_mm=2, n_dma=4, n_iter=3)
    dram = np.concatenate([img, np.zeros(cfg.DRAM_BYTES - len(img), np.uint8)])
    m = Machine(cfg, [prog], [dram]).run()
    got = np.asarray(m.slices[0].dram)
    src = img[a["src"]:a["src"] + L.TILE]
    for k in range(4):
        assert np.array_equal(got[a["dma"] + k * L.TILE:a["dma"] + (k + 1) * L.TILE], src)
    out = got[a["out"]:a["out"] + 4 * 2 * L.ROWS * L.R].view(np.float32).reshape(2 * L.ROWS, L.R)
    assert np.isfinite(out).all() and (np.abs(out).sum(1) > 0).all()


@pytest.mark.parametrize("rows,pair", [(4, True), (2, False)])
def test_the_ternary_load_runs_tmm_on_the_isa_simulator(rows, pair):
    """OTPU_LOAD_KIND=ternary[:rows]: each MM of the load is a TMM (PAIR on the m8 card's 8
    columns at 4 rows) over packed ternary rows, its results x W^T * scale."""
    from opentpu import isa as I
    from opentpu import quant as Q
    assert L.load_kind("") == ("fp4", L.ROWS) and L.load_kind("ternary") == ("ternary", 4)
    assert L.load_kind("ternary:2") == ("ternary", 2)
    assert L.load_kind("int8") == ("int8", 4) and L.load_kind("int8:8") == ("int8", 8)
    with pytest.raises(ValueError):
        L.load_kind("bf16")
    cfg = Config(S=1, DRAM_BYTES=1 << 25, TMEM_WORDS=131072, MCOLS=8, PAIR=pair, TPAIR=pair)
    img, a, prog = L.build(cfg, n_mm=2, n_dma=4, n_iter=2, rows=rows, kind="ternary")
    assert sum(ins.op == I.TMM for ins in prog) == 2, "the load's MMs are not TMMs"
    dram = np.concatenate([img, np.zeros(cfg.DRAM_BYTES - len(img), np.uint8)])
    got = np.asarray(Machine(cfg, [prog], [dram]).run().slices[0].dram)
    x = img[a["x"]:a["x"] + 4 * rows * L.H].view(np.float32).reshape(rows, L.H)
    rb = Q.pack_ternary_mxu(np.zeros((1, L.H), np.int8), cfg.D).shape[1]
    rng = np.random.default_rng(0)
    w = rng.choice(np.array([-1, 0, 1], np.int8), (L.R, L.H))
    sc = rng.uniform(0.05, 0.2, L.R).astype(np.float32)
    assert np.array_equal(img[a["w"]:a["w"] + L.R * rb].reshape(L.R, rb),
                          Q.pack_ternary_mxu(w, cfg.D))
    want = (x @ w.T.astype(np.float32)) * sc
    out = got[a["out"]:a["out"] + 4 * 2 * rows * L.R].view(np.float32).reshape(2 * rows, L.R)
    for i in range(2):
        y = out[i * rows:(i + 1) * rows]
        assert float(np.linalg.norm(y - want) / np.linalg.norm(want)) < 0.02


def test_a_host_calibration_after_the_cpu_s_is_the_one_loadcal_starts_from(monkeypatch):
    """memcal cal --force holds the core's CPU and calibrates from the host: loadcal then starts
    from the host's taps, bitslips and bit offsets, not the CPU's stale mailbox (run 4c)."""
    from opentpu.host import memcal, selfcal

    def res(tap, offs):
        return {"read": [{"tap": tap, "bitslip": 4}] * 9, "bit_offsets": [offs] * 9}
    cpu = {0: res(14, [0] * 8), 1: res(6, [0, 0, 0, 2, 2, 0, 2, 0])}
    host = {"by": "host", "channels": {"1": res(7, [2, 0, 0, 2, 2, 0, 2, 0])}}
    monkeypatch.setattr(selfcal, "present", lambda c: True)
    monkeypatch.setattr(selfcal, "result", lambda c, cfg: cpu)
    monkeypatch.setattr(memcal, "last", lambda t: host)
    for held, tap1, off1 in ((False, 6, 0), (True, 7, 2)):
        monkeypatch.setattr(selfcal, "held", lambda c, h=held: h)
        taps = L.calibrated(None, None, Path("."))
        slips, offs = L.calibrated_slips(None, None, Path("."))
        assert taps[0] == [14] * 9 and taps[1] == [tap1] * 9
        assert offs[1][0][0] == off1 and offs[1][0][3] == 2


def test_the_int8_load_runs_int8_mm_on_the_isa_simulator():
    """OTPU_LOAD_KIND=int8[:rows]: the load's MMs over int8 weight rows (an int8 LM head's
    run_rows), results x W^T within int8 quantization."""
    cfg = Config(S=1, DRAM_BYTES=1 << 25, TMEM_WORDS=131072, MCOLS=8)
    img, a, prog = L.build(cfg, n_mm=2, n_dma=4, n_iter=2, rows=4, kind="int8")
    dram = np.concatenate([img, np.zeros(cfg.DRAM_BYTES - len(img), np.uint8)])
    got = np.asarray(Machine(cfg, [prog], [dram]).run().slices[0].dram)
    x = img[a["x"]:a["x"] + 4 * 4 * L.H].view(np.float32).reshape(4, L.H)
    w = np.random.default_rng(0).standard_normal((L.R, L.H)).astype(np.float32)
    want = x @ w.T
    out = got[a["out"]:a["out"] + 4 * 2 * 4 * L.R].view(np.float32).reshape(2 * 4, L.R)
    for i in range(2):
        y = out[i * 4:(i + 1) * 4]
        assert float(np.linalg.norm(y - want) / np.linalg.norm(want)) < 0.03


def test_a_lane_two_bit_times_along_finds_its_eye_two_bitslips_away():
    """r8 + C2 (2026-11-17): channel 1 lane 8 calibrated at tap 27; under load its eye one bitslip
    down is 1-2 taps wide, the one two bitslips down 5. The scan at +-2 finds it."""
    narrow = [[0 if t in (14, 15) else 5] for t in range(32)]
    none = [[5] for t in range(32)]
    wide = [[0 if 0 <= t <= 4 else 5] for t in range(32)]
    lanes = L.choose_slips({0: none, -1: narrow, 1: none, -2: wide, 2: none}, [27],
                           {d: [True] for d in L.SLIPS})
    assert (lanes[0]["slip"], lanes[0]["taps"], lanes[0]["tap"], lanes[0]["narrow"]) == (-2, 5, 2, False)
    assert -2 in L.SLIPS and 2 in L.SLIPS and L.SLIPS[0] == 0
    # a lane whose bitslip cannot move by -2 (its range's end) stays where it can
    assert not L.slips_ok(1, [0] * 8, -2) and L.slips_ok(2, [0] * 8, -2)


def test_choose_slips_keeps_the_calibrated_bitslip_on_a_tie():
    """Equal windows at d = 0 and d = -1: the calibrated bitslip stays (r8 2c800a8f channel 0
    lane 0, 2026-11-17); a strictly wider one still moves it; between moved ones the lower tap."""
    def scan(lo, hi, n=32):          # one lane, a window of taps lo..hi-1
        return [[0 if lo <= t < hi else 9] for t in range(n)]
    can = {0: [True], -1: [True], 1: [True]}
    lanes = L.choose_slips({0: scan(11, 14), -1: scan(0, 3), 1: scan(20, 22)}, [13], can)
    assert lanes[0]["slip"] == 0 and lanes[0]["taps"] == 3
    lanes = L.choose_slips({0: scan(11, 14), -1: scan(0, 4), 1: scan(20, 22)}, [13], can)
    assert lanes[0]["slip"] == -1 and lanes[0]["taps"] == 4
    lanes = L.choose_slips({0: scan(11, 13), -1: scan(5, 9), 1: scan(1, 5)}, [12], can)
    assert lanes[0]["slip"] == 1                       # equal moved windows: the lower centre


def test_refine_picks_the_cleanest_tap_under_the_load():
    """refine's choice (pick): the fewest uncorrectable, then corrected words; between clean taps
    the BIST centre (the nearest to it); r5x ed482f26's channel 0 lane 0 (2026-12-17): edges of a
    3-tap window corrected words under a decode, the centre none."""
    from opentpu.host.loadcal import pick, refine_wanted
    assert pick({11: (10, 0), 12: (0, 0), 13: (188, 0)}, 12) == 12
    assert pick({11: (0, 0), 12: (3, 0), 13: (0, 0), 14: (9, 0)}, 12) == 11      # (tie: nearer, lower)
    assert pick({10: (0, 1), 11: (40, 0)}, 10) == 11                            # an uncorrectable loses
    assert pick({11: (0, 0), 12: (0, 0), 13: (0, 0)}, 12) == 12
    assert not refine_wanted("0") and refine_wanted("1")


def test_bit_centres_and_the_per_bit_tap_strobes():
    """deskew's choice per bit (bit_centres): its own window's centre, or the lane's tap where the
    bit's window is narrow or misses the lane's tap; set_bit_tap's CSR sequence (the bit's mask
    around the lane's rst / inc strobes, every bit selected again after)."""
    from opentpu.host.loadcal import bit_centres, set_bit_tap
    good = [5 if t < 9 or t > 16 else 0 for t in range(32)]          # 9 .. 16: centre 12
    late = [5 if t < 12 or t > 18 else 0 for t in range(32)]         # 12 .. 18: centre 15
    narrow = [5 if t not in (12, 13) else 0 for t in range(32)]
    away = [5 if t < 20 or t > 26 else 0 for t in range(32)]         # misses the lane's tap 12
    assert bit_centres([good, late, narrow, away], 12) == [12, 15, 12, 12]

    class K:
        def __init__(self):
            self.log = []

        def w(self, n, v):
            self.log.append((n, v))
    k = K()
    set_bit_tap(k, 3, 5, 2)
    assert k.log == [("ddrphy_dly_sel", 8), ("ddrphy_dly_sel_bits", 32), ("ddrphy_rdly_dq_rst", 1),
                     ("ddrphy_rdly_dq_inc", 1), ("ddrphy_rdly_dq_inc", 1),
                     ("ddrphy_dly_sel_bits", 0xFF), ("ddrphy_dly_sel", 0)]


def test_even_window_centre_left_by_default_right_on_request(monkeypatch):
    from opentpu.host import loadcal
    errs = [1] * 10 + [0] * 4 + [1] * 18
    monkeypatch.delenv(loadcal.ENV_EVEN_RIGHT, raising=False)
    assert loadcal.window(errs) == (10, 4, 11)
    monkeypatch.setenv(loadcal.ENV_EVEN_RIGHT, "1")
    assert loadcal.window(errs) == (10, 4, 12)
    assert loadcal.window([1] * 11 + [0] * 3 + [1] * 18) == (11, 3, 12)       # an odd run: its middle either way
