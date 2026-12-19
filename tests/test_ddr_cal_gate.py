"""tools/ddr_cal_gate.py: the calibration is repeated until the check under a decode reads no ECC event."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import ddr_cal_gate as G  # noqa: E402


def run(results, tries=3):
    cal, it = [], iter(results)
    r = G.gate(lambda i: cal.append(i) or f"try{i}", lambda: next(it), tries, log=lambda *a: None)
    return r, cal


def test_first_clean_calibration_stops():
    r, cal = run([(True, [(0, 0), (0, 0)], "")])
    assert r["pass"] and r["tries"] == 1 and cal == [1]


def test_corrected_words_on_channel_0_calibrate_again():
    r, cal = run([(True, [(7, 0), (0, 0)], ""), (True, [(0, 0), (0, 0)], "")])
    assert r["pass"] and r["tries"] == 2 and cal == [1, 2]
    assert r["log"][0]["pass"] is False and r["log"][0]["ecc"] == [(7, 0), (0, 0)]


def test_a_failed_check_run_is_not_a_pass_even_with_clean_counters(monkeypatch):
    monkeypatch.setenv("OTPU_ECC_POLICY", "strict")
    r, _ = run([(False, [(0, 0), (0, 0)], "Traceback"), (True, [(0, 0), (0, 1)], ""),
                (True, [(1, 0), (0, 0)], "")])
    assert not r["pass"] and r["tries"] == 3 and len(r["log"]) == 3


def test_unknown_counters_are_not_clean():
    assert not G.clean(None)
    assert G.clean([(0, 0), (0, 0)]) and not G.clean([(0, 0), (0, 1)])


def test_lanes_lists_taps_and_windows_per_channel():
    lane = lambda t, w: {"tap": t, "taps": w}
    out = {"channels": {0: {"lanes": [lane(13, 3), lane(14, 4)]}, 1: {"lanes": [lane(6, 6)]}}}
    assert G.lanes(out) == "ch0 taps [13, 14] windows [3, 4]; ch1 taps [6] windows [6]"


def test_corrected_words_only_pass_on_the_last_try_under_the_default_policy(monkeypatch):
    monkeypatch.delenv("OTPU_ECC_POLICY", raising=False)
    r, cal = run([(True, [(3, 0), (0, 0)], ""), (True, [(0, 0), (2, 0)], ""), (True, [(1, 0), (0, 0)], "")])
    assert r["pass"] and not r["clean"] and r["tries"] == 3 and cal == [1, 2, 3]
    r, _ = run([(True, [(3, 0), (0, 0)], ""), (True, [(0, 0), (2, 0)], ""), (True, [(0, 0), (0, 1)], "")])
    assert not r["pass"]
