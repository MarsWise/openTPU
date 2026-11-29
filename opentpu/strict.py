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


def guard(main, *args) -> int:
    """Run a tool's main(); a refused host step exits 2 with the reason (never a silent fallback)."""
    try:
        return main(*args)
    except StrictFpgaError as e:
        print(f"STRICT-FPGA REFUSED: {e}", flush=True)
        print("RESULT: REFUSED (a host step the mode forbids; nothing was run past it)", flush=True)
        return 2
