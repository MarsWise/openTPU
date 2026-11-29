"""Compare a card run's reply text with a reference's: the longest common prefix after the
reference's first characters are found in the log.

    python3 tools/ref_text_compare.py REF.json LOG [--min 0.5] [--key text]

REF.json: a tools/minicpmv_hf.py greedy output (its "text"); LOG: the run's printed output. The
reply is located in the log by the reference text's first 24 normalized characters; the match is
the number of leading normalized characters the two share. Greedy decoding of a quantized model
diverges from the fp32 reference at some token, so a shorter match is reported, not hidden: the
verdict only says whether at least --min of the reference's characters match (default 0.5).
Evidence class of a PASS: FRAMEWORK VERIFIED by reply text, not by logits.
"""
import argparse
import json
import re
import sys


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def common_prefix(ref: str, log: str, head: int = 24):
    r, g = norm(ref), norm(log)
    i = g.find(r[:head])
    if i < 0:
        return None, len(r), 0
    n = 0
    for a, b in zip(r, g[i:]):
        if a != b:
            break
        n += 1
    return i, len(r), n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("log")
    ap.add_argument("--min", type=float, default=0.5)
    ap.add_argument("--key", default="text")
    a = ap.parse_args()
    ref = json.load(open(a.ref))[a.key]
    log = open(a.log, errors="replace").read()
    i, total, n = common_prefix(ref, log)
    if i is None:
        print(f"CHECK FAIL: the reference's reply is not in the log (first 24 chars: {norm(ref)[:24]!r})")
        return 1
    ok = n >= a.min * total
    print(f"CHECK {'PASS' if ok else 'FAIL'}: the reply shares {n} of the reference's {total} "
          f"characters ({n / max(total, 1):.0%}) from its start (>= {a.min:.0%})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
