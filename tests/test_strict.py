"""opentpu/strict.py: the placement record and the tools that use it."""
import subprocess
import sys
from pathlib import Path

import pytest

from opentpu import strict as ST

ROOT = Path(__file__).resolve().parents[1]


def test_strict_refuses_pick_and_compute_not_text():
    p = ST.Placement("t", "strict")
    p.host("tokenizer", "text")
    p.host("scalar", "control")
    with pytest.raises(ST.StrictFpgaError, match="argmax"):
        p.host("argmax over logits", "pick")
    with pytest.raises(ST.StrictFpgaError):
        p.host("resize", "compute")
    only = ST.Placement("t", "only")
    with pytest.raises(ST.StrictFpgaError):
        only.host("tokenizer", "text")
    off = ST.Placement("t", "")
    off.device("programs", 3)
    off.host("argmax", "pick")                 # reported, not refused
    assert "NOT fully FPGA-executed" in off.report()
    assert off.refused() == []


def test_guard_turns_a_refusal_into_exit_2(capsys):
    def main():
        ST.Placement("t", "strict").host("x", "compute", "why")
    assert ST.guard(main) == 2
    assert "STRICT-FPGA REFUSED" in capsys.readouterr().out


def test_every_model_run_tool_has_a_strict_option():
    r = subprocess.run([sys.executable, str(ROOT / "tools/host_audit.py"), "--fail-on-missing"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout


def test_audit_counts_operators_and_flags_a_host_fallback():
    from opentpu import strict as ST
    pl = ST.Placement("t", "")
    pl.device("conv programs", 102)
    pl.host("Reshape x12 -- host numpy", "control")
    pl.host("Softmax x2 -- host numpy", "compute")
    pl.host("TopK x1 -- host numpy", "pick")
    a = ST.audit(pl, "m", "16b4564a", "abc", cycles=5, ecc=[(0, 0), (0, 0)])
    assert a["FPGA COMPUTE OPERATORS"] == 102 and a["HOST COMPUTE OPERATORS"] == 3
    assert a["CPU FALLBACK"] == 3 and a["STRICT FPGA-ONLY"] == "FAIL" and a["RESULT"] == "NOT FPGA-NATIVE"
    assert a["HOST CONTROL/IO/TEXT STEPS (not compute)"] == 12      # movement is never compute
    assert a["FPGA COMPUTE COVERAGE"] == "97.1%"


def test_audit_native_needs_zero_host_compute_and_clean_ecc():
    from opentpu import strict as ST
    pl = ST.Placement("t", "only")
    pl.device("programs", 7)
    pl.host("weights file read", "io")
    assert ST.audit(pl, "m", ecc=[(0, 0)])["RESULT"] == "FPGA-NATIVE"
    assert ST.audit(pl, "m", ecc=[(0, 1)])["RESULT"] == "NOT TRUSTED"
    assert ST.audit(pl, "m", ecc=None)["RESULT"] == "NOT FPGA-NATIVE"     # unknown ECC is never trusted
    assert ST.audit(ST.Placement("t"), "m", ecc=[(0, 0)])["STRICT FPGA-ONLY"] == "FAIL"   # nothing ran
