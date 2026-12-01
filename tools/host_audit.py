"""Which card entry points can prove "0 computation on the host": a static inventory.

For every tool that runs a model on the card (tools/*_card.py, yolox_graph.py, opentpu/host/chat.py,
the vLLM platform) it reports whether the tool has a strict-FPGA option (an argument or an
environment variable that makes a host operator a hard error) and a placement report (a printed
list of where the operators ran). It does NOT run anything and says nothing about what a given run
did: a tool with a strict option is only as strict as that option's checks (read them).

Usage: python tools/host_audit.py [--fail-on-missing]
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["tools/*_card.py", "tools/yolox_graph.py", "tools/diffusion_run.py", "tools/smolvla_split.py",
           "tools/r*_card_check.py", "opentpu/host/chat.py", "opentpu/vllm/worker.py"]
# a tool that is not a model run (a hardware check, the DDR/PCIe tests): no host-compute claim
EXEMPT = {"tools/r5_card_check.py", "tools/r8_card_check.py", "tools/host_path_card.py",
          "tools/microbench_card.py"}


def scan():
    rows = []
    for pat in TARGETS:
        for p in sorted(ROOT.glob(pat)):
            rel = str(p.relative_to(ROOT))
            if p.name == "__init__.py":
                continue
            t = p.read_text(errors="replace")
            strict = bool(re.search(r"strict[-_]fpga|FPGA_ONLY|strict_fpga|opentpu import strict", t, re.I))
            report = bool(re.search(r"placement|where every operator ran|host operations|P\.report\(\)", t, re.I))
            rows.append((rel, strict, report, rel in EXEMPT))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fail-on-missing", action="store_true",
                    help="exit 1 when a model-run tool has no strict option")
    a = ap.parse_args()
    rows = scan()
    print(f"{'tool':<38} {'strict option':<14} {'placement report':<17}")
    missing = 0
    for rel, strict, report, exempt in rows:
        tag = "n/a (check)" if exempt else ("yes" if strict else "NO")
        missing += (not strict) and not exempt
        print(f"{rel:<38} {tag:<14} {'yes' if report else 'no':<17}")
    print(f"{missing} model-run tools without a strict-FPGA option")
    sys.exit(1 if (a.fail_on_missing and missing) else 0)


if __name__ == "__main__":
    main()
