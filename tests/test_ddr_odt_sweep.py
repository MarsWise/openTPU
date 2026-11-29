"""tools/ddr_odt_sweep.py: the MR1 / MR2 values each trial writes into the init sequence."""
import importlib.util
from pathlib import Path

from opentpu.host import memcal

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ddr_odt_sweep", ROOT / "tools/ddr_odt_sweep.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)


def _mr(text, n):
    ns = {}
    exec(text, ns)
    return [x for x in ns["init_sequence"] if x[0].startswith(f"Load Mode Register {n}")][0][1]


def test_base_is_the_build():
    text = (memcal.DATA / "sdram_init.py").read_text()
    assert (_mr(text, 1), _mr(text, 2)) == S.registers(*S.TRIALS["base"]) == (S.MR1_BASE, S.MR2_BASE)


def test_trials_rewrite_only_mr1_mr2(tmp_path):
    src = memcal.DATA / "sdram_init.py"
    base = src.read_text().splitlines()
    want = {"nom120": (0x042, 0x208), "drv40": (0x004, 0x208), "wr_off": (0x006, 0x008), "wr120": (0x006, 0x408)}
    for name, (m1, m2) in want.items():
        assert S.registers(*S.TRIALS[name]) == (m1, m2)
        text = S.init_file(src, tmp_path / f"{name}.py", m1, m2).read_text()
        assert (_mr(text, 1), _mr(text, 2)) == (m1, m2)
        diff = [a for a, b in zip(base, text.splitlines()) if a != b]
        assert 1 <= len(diff) <= 3          # the two commands (and ddrx_mr1 if the file has it)
