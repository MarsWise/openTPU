"""vllm-sr/d3-edge (Decision 3.0: Qwen3.5-0.8B backbone + 255-way code readout) on the device: typed decisions over text.

  python tools/d3_card.py D3_DIR [--backend isa|board] [--strict-fpga]

Reimplemented from reading the checkpoint's d3_format.py / d3_runtime.py (opentpu/d3.py; its code is never run). Each
question is one pass of the backbone over its prompt -- non-causal in the softmax-attention layers, as the checkpoint's
decision_config asks -- then the readout at the last position. On the device: every projection (DeviceLinear), the
softmax attention (DeviceAttention, one run a layer), the Gated DeltaNet layers (conv + SiLU, gates, L2 norms and the
recurrence: torchdev.DeviceGatedDeltaNet, kernels/deltanet.gated_deltanet_seq), the norms and elementwise ops
(device_ops), the readout. Host: the chat template and tokenizer, the embedding rows and the RoPE tables (input steps),
the softmax of <= 255 option logits into probabilities (control).
Checks: the device's option logits vs the same model in fp32 on the host (cosine > 0.99 a question), the same answer
for every question, ECC unchanged. Evidence: ISA SIMULATED or PHYSICAL FPGA VERIFIED."""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# the README's text example (vllm-sr/d3-edge) and two more
REQUESTS = [
    ("The order arrived damaged yesterday. The customer has a receipt and asks for a replacement today.", {
        "route": {"type": "choice", "instructions": "Which team should handle this request?",
                  "criteria": {"returns": "Refunds, replacements and damaged deliveries",
                               "billing": "Payments, invoices and charges",
                               "technical": "Product setup and faults"}},
        "receipt": {"type": "noul", "instructions": "Does the customer have a receipt?"},
        "urgency": {"type": "score", "instructions": "How urgent is this request?",
                    "criteria": ["Routine", "Soon", "Today"]}}),
    ("Write a Python function that merges two sorted lists.", {
        "domain": {"type": "choice", "criteria": {"code": "Writing or fixing code", "math": "Mathematics",
                                                  "chat": "Anything else"}}}),
]
EXPECT = {"route": "returns", "receipt": True, "urgency": 2, "domain": "code"}


class _Once:
    """One ExitStack entered by encode and again by the readout: held open across both, closed by the second exit."""

    def __init__(self, st):
        self.st, self.n = st, 0

    def __enter__(self):
        if self.n == 0:
            self.st.__enter__()
        self.n += 1
        return self

    def __exit__(self, *exc):
        if self.n == 2:
            self.st.__exit__(*exc)
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("d3")
    ap.add_argument("--backend", default="board", choices=("isa", "board"))
    ap.add_argument("--dev", default="/dev/xdma0")
    from opentpu import strict as ST
    ST.add_args(ap)
    a = ap.parse_args(argv)
    PL = ST.Placement.from_args("d3_card", a)
    import torch
    from opentpu import torchdev as TD
    from opentpu.d3 import D3, options
    from vit_card import placement_from
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"CHECK {'PASS' if ok else 'FAIL'}: {what}" + (f" ({detail})" if detail else ""), flush=True)
        fails += 0 if ok else 1
    PL.host("chat template, tokenizer, embedding rows, RoPE tables", "io", "input preparation")
    PL.host("softmax of <= 255 option logits into the answer's probabilities", "control", "answer")
    d = D3(a.d3)
    t0 = time.time()
    refs = {}
    for state, qs in REQUESTS:
        for qid, q in qs.items():
            ids = d.tokens(state, q)
            refs[qid] = (ids, d.logits(ids, len(options(q)[0])))
    ref_ans = {qid: d.answer(q, refs[qid][1]) for _, qs in REQUESTS for qid, q in qs.items()}
    print(f"reference (fp32, host) {time.time() - t0:.1f} s: {json.dumps(ref_ans)}", flush=True)
    board = ecc0 = None
    if a.backend == "isa":
        from opentpu.isasim import lean_config
        runner = TD.Runner("isa", cfg=lean_config(DRAM_BYTES=1 << 30))
    else:
        from opentpu.host import memcal
        from opentpu.host.board import Board, XdmaTransport, device_config
        board = Board(XdmaTransport(a.dev), check=False)
        info = board.info()
        ecc0 = memcal.ecc(board.t)
        print(f"card: build {info.get('build_id') or 0:08x}, ECC {ecc0}", flush=True)
        runner = TD.Runner("board", cfg=device_config(info), board=board)
    cov = TD.Coverage()
    d.to_device(runner, cov)
    print(f"{d.device_layers} Gated DeltaNet layers on the device", flush=True)
    ans = {}
    t0 = time.time()
    for state, qs in REQUESTS:
        for qid, q in qs.items():
            ids, zr = refs[qid]
            n = len(options(q)[0])
            t1 = time.time()
            ops = contextlib.ExitStack()        # (the counted region: the layers and the readout, not the input tables)
            ops.enter_context(TD.host_counter(cov))
            ops.enter_context(TD.device_ops(runner, cov, min_elems=1))
            z = d.logits(ids, n, _Once(ops))
            ans[qid] = d.answer(q, z)
            c = float(np.dot(z[:n].double(), zr[:n].double()) / (z[:n].double().norm() * zr[:n].double().norm()))
            check(c > 0.99, f"{qid}: option logits close to fp32", f"cos {c:.5f}; {len(ids)} tokens, {time.time() - t1:.1f} s")
            pick = lambda x: x.get("choice", x.get("score", x.get("noul", 0) > 0.5))
            check(pick(ans[qid]) == pick(ref_ans[qid]), f"{qid}: same answer as fp32", json.dumps(ans[qid]))
            if qid in EXPECT:
                print(f"   {qid}: {pick(ans[qid])} (the answer one would expect: {EXPECT[qid]})", flush=True)
    dt = time.time() - t0
    print(f"{len(ans)} questions in {dt:.1f} s", flush=True)
    print(cov.report(), flush=True)
    placement_from(cov, PL)
    if board is not None:
        e1 = memcal.ecc(board.t)
        PL.ecc = e1
        from opentpu.host.memcal import ECC_CHECK as _ECC_CHECK, ecc_ok as _ecc_ok
        check(_ecc_ok(ecc0, e1), _ECC_CHECK, f"{ecc0} -> {e1}")
    print(PL.report(), flush=True)
    ST.audit_print(PL, "d3-edge decisions (Qwen3.5-0.8B non-causal + code readout)", cycles=runner.cycles,
                   reference=f"fp32 host, {len(ans)} questions")
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    from opentpu import strict as _ST
    sys.exit(_ST.guard(main))
