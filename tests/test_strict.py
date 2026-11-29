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
