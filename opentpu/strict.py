"""Strict FPGA execution for the model-run tools (tools/*_card.py): one placement record.

A tool declares every step it leaves to the host with `Placement.host(what, kind, why)` and counts
the device's programs with `Placement.device(what, n)`. Kinds:

  io       file / board transfers, PNG / WAV writing, argument parsing
  text     a tokenizer or phonemizer (strings to ids): no tensor arithmetic
  control  an integer decision between programs (a position, a hash index, a rounded duration,
           a seed): scalars, no tensor arithmetic
  pick     the next token picked on the host from the card's logits (argmax / sampling)
  compute  tensor arithmetic (image resize / interpolation, a softmax, a matrix product, ...)
  check    a reference or a metric that is not part of the run (the --ref comparison)

`--strict-fpga`: a `pick` or `compute` step is an error (StrictFpgaError), listed with its reason;
`text`, `control`, `io` and `check` are reported, never hidden. `--strict-fpga-only` also refuses
`text` and `control`. Without either flag the report is printed all the same: a run that places
anything on the host says so. Nothing here proves that the device programs compute what a model
needs (the numerical checks do): it says where each step ran and refuses to run what the flag
forbids.
"""
from __future__ import annotations

from dataclasses import dataclass, field

KINDS = ("io", "text", "control", "pick", "compute", "check")
REFUSED = {"strict": ("pick", "compute"), "only": ("pick", "compute", "text", "control")}


class StrictFpgaError(RuntimeError):
    pass


def add_args(ap) -> None:
    ap.add_argument("--strict-fpga", action="store_true",
                    help="refuse any step that picks a token or computes tensors on the host "
                         "(opentpu/strict.py); the placement report is printed either way")
    ap.add_argument("--strict-fpga-only", action="store_true",
                    help="--strict-fpga, and also refuse host text processing and scalar control")


@dataclass
class Placement:
    tool: str
    level: str = ""                       # "", "strict" or "only"
    devs: dict = field(default_factory=dict)
    hosts: list = field(default_factory=list)   # (what, kind, why)

    @classmethod
    def from_args(cls, tool: str, a) -> "Placement":
        lv = "only" if getattr(a, "strict_fpga_only", False) else \
            "strict" if getattr(a, "strict_fpga", False) else ""
        return cls(tool, lv)

    def device(self, what: str, n: int = 1) -> None:
        self.devs[what] = self.devs.get(what, 0) + int(n)

    def host(self, what: str, kind: str, why: str = "") -> None:
        if kind not in KINDS:
            raise ValueError(f"unknown host step kind {kind!r}")
        self.hosts.append((what, kind, why))
        if kind in REFUSED.get(self.level, ()):
            raise StrictFpgaError(
                f"--strict-fpga{'-only' if self.level == 'only' else ''}: {self.tool}: "
                f"{what} runs on the host ({kind}{': ' + why if why else ''})")

    def enforce(self) -> None:
        """Raise once for every refused host step recorded so far (a plan declared as a whole)."""
        bad = self.refused()
        if bad:
            lines = "; ".join(f"{w} [{k}]" for w, k, _ in bad[:12]) + (" ..." if len(bad) > 12 else "")
            raise StrictFpgaError(f"--strict-fpga{'-only' if self.level == 'only' else ''}: "
                                  f"{self.tool}: {len(bad)} host step(s): {lines}")

    def forbids(self, kind: str) -> bool:
        return kind in REFUSED.get(self.level, ())

    def refused(self) -> list:
        lv = REFUSED.get(self.level, ())
        return [h for h in self.hosts if h[1] in lv]

    def report(self) -> str:
        lines = [f"placement ({self.tool}; strict mode: {self.level or 'off'}):"]
        for k, n in self.devs.items():
            lines.append(f"  device  {k}: {n}")
        for what, kind, why in self.hosts:
            lines.append(f"  host    [{kind}] {what}" + (f" -- {why}" if why else ""))
        bad = [h for h in self.hosts if h[1] in ("pick", "compute")]
        if not self.devs:
            lines.append("  => no device programs in this run (a host reference)")
        else:
            lines.append(f"  => {len(bad)} host step(s) that pick or compute"
                         + (" (none: every tensor operation ran on the device)" if not bad else
                            ": NOT fully FPGA-executed"))
        return "\n".join(lines)


def _host_count(what: str) -> int:
    """'Reshape x12 -- ...' style steps count x12 operators; a plain step counts one."""
    import re
    m = re.search(r"\bx(\d+)\b", what)
    return int(m.group(1)) if m else 1


def audit(pl: "Placement", model: str, build: str = "", commit: str = "", transfers: str = "",
          cycles: int = 0, ecc=None, reference: str = "NOT RUN") -> dict:
    """The per-model audit block of the r8 master task (strict FPGA-only completion criteria).

    Counts are OPERATORS (device programs / host steps), not MACs. A model is FPGA-native only when
    HOST COMPUTE OPERATORS = 0, CPU FALLBACK = 0 and coverage = 100 %; data movement and control
    steps are listed apart and never counted as compute. ecc must be a list of (corrected, uncorrected)
    pairs; anything nonzero marks the result NOT TRUSTED.
    """
    dev = sum(pl.devs.values())
    hc = sum(_host_count(w) for w, k, _ in pl.hosts if k in ("compute", "pick"))
    ctl = sum(_host_count(w) for w, k, _ in pl.hosts if k in ("control", "text", "io"))
    chk = sum(_host_count(w) for w, k, _ in pl.hosts if k == "check")
    total = dev + hc
    cov = (100.0 * dev / total) if total else 0.0
    ecc_ok = ecc is not None and all(int(a) == 0 and int(b) == 0 for a, b in ecc)
    strict = "PASS" if (hc == 0 and dev > 0) else "FAIL"
    native = hc == 0 and dev > 0 and ecc_ok
    res = {"MODEL": model, "HARDWARE BUILD": build, "HOST COMMIT": commit,
           "TOTAL GRAPH OPERATORS": total, "FPGA COMPUTE OPERATORS": dev,
           "HOST COMPUTE OPERATORS": hc, "CPU FALLBACK": hc,
           "FPGA COMPUTE COVERAGE": f"{cov:.1f}%",
           "HOST CONTROL/IO/TEXT STEPS (not compute)": ctl, "CHECK STEPS (not in the run)": chk,
           "HOST-DEVICE TRANSFERS": transfers or "not recorded", "DEVICE CYCLES": int(cycles),
           "ECC": "unknown" if ecc is None else ("0/0" if ecc_ok else f"NONZERO {ecc}: NOT TRUSTED"),
           "STRICT FPGA-ONLY": strict, "REFERENCE VALIDATION": reference,
           "RESULT": "FPGA-NATIVE" if native else ("NOT TRUSTED" if ecc is not None and not ecc_ok else "NOT FPGA-NATIVE")}
    return res


CARD_BUILD: str | None = None               # set by Board.info(): "BUILD_ID 0x... CFG_HASH 0x... (read from the card)"


def audit_text(a: dict) -> str:
    return "\n".join(f"{k}: {v}" for k, v in a.items())


def audit_print(pl: "Placement", model: str, ecc=None, cycles: int = 0, reference: str = "NOT RUN",
                build: str | None = None, transfers: str = "") -> dict:
    """Print the audit block with the host commit read from git (a tool's last lines before RESULT)."""
    import subprocess
    from pathlib import Path
    try:
        commit = subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True,
                                cwd=str(Path(__file__).resolve().parents[1])).stdout.strip() or "unknown"
    except OSError:
        commit = "unknown"
    if ecc is None:                         # a tool that checked the counters left them on the record
        ecc = getattr(pl, "ecc", None)
    if build is None:                       # the card's own registers when this run read them
        build = CARD_BUILD or "NOT READ FROM A CARD (ISA / simulator run; reference build 16b4564a-lean, CFG 81dc3958)"
    a = audit(pl, model, build, commit, transfers, cycles, ecc, reference)
    print("=== FPGA-ONLY AUDIT (operator counts; see opentpu/strict.py audit)\n" + audit_text(a), flush=True)
    return a


def guard(main, *args) -> int:
    """Run a tool's main(); a refused host step exits 2 with the reason (never a silent fallback)."""
    try:
        return main(*args)
    except StrictFpgaError as e:
        print(f"STRICT-FPGA REFUSED: {e}", flush=True)
        print("RESULT: REFUSED (a host step the mode forbids; nothing was run past it)", flush=True)
        return 2
