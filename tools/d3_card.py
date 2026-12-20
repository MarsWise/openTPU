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


class GraphQuestions:
    """--graph: a question = its prompt's embedding rows written, one chained run of the resident graph
    (opentpu/qwen35_graph.py, rows = --graph-rows, the prompt's nk keys), its 255 code logits read."""

    def __init__(self, d, runner, board, rows, cov):
        from opentpu import resident as RS
        self.d, self.cfg, self.board, self.L, self.cov = d, runner.cfg, board, rows, cov
        self.cache, self.cycles, self.written = {}, 0, False
        m = d.model
        self.sd = {k: np.ascontiguousarray(v.detach().numpy(), np.float32) for k, v in m.state_dict().items()}
        RS.Graph.qcache = {}                    # the weights quantized once over the questions' graphs
        self.ro = d.readout.weight.detach().numpy()
        self.params = sum(v.size for k, v in self.sd.items() if k.endswith("weight") and "embed" not in k and v.ndim == 2)

    def logits(self, ids, n_options):
        import torch
        from opentpu import qwen35_graph as QG, resident as RS
        nk = len(ids)
        if nk > self.L:
            raise ValueError(f"a prompt of {nk} tokens: --graph-rows {self.L}")
        t0 = time.time()
        e = QG.Encoder(self.cfg, self.sd, self.d.model.config, self.L, nk, readout=self.ro, chunk=getattr(self, "chunk", None))
        self.chunk = e.chunk
        keys = [(id(k), repr(sorted(a.items(), key=lambda kv: kv[0]))) for _, k, a in e.g.ops]
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        if todo:
            ws = RS.compile_words(self.cfg, [e.g.ops[i] for i in todo])
            for i, w in zip(todo, ws):
                self.cache[keys[i]] = w
        words = [self.cache[k] for k in keys]
        t1 = time.time()
        with torch.no_grad():
            emb = self.d.model.embed_tokens(torch.tensor([ids]))[0].float().numpy()
        img = e.g.image() if not self.written else None
        if self.board is None:
            img = e.g.image()
            e.put(img, emb)
            out, _ = RS.run_isa(self.cfg, e.g.compile(), img)
            z = e.g.read(out, e.logits)[0]
            st = {"cycles": 0}
        else:
            if not self.written:
                e.put(img, emb)
                self.board.write(0, img)
                self.written = True
                self.at = -(-(len(img) + (1 << 20)) // 4096) * 4096
            else:
                self.board.write(e.x.addr, np.ascontiguousarray(emb, np.float32).view(np.uint8).reshape(-1))
            t2 = time.time()
            ch = RS.ChainPlan(self.board, None, self.at, words=words)
            t3 = time.time()
            st = ch.run(self.board)
            t4 = time.time()
            lo = e.logits
            buf = np.zeros(lo.addr + lo.nbytes, np.uint8)
            buf[lo.addr:] = self.board.read(lo.addr, lo.nbytes)
            z = e.g.read(buf, lo)[0]
            khz = self.board.info().get("core_khz") or 133333
            print(f"   graph: {len(words)} programs ({len(todo)} compiled now) in {t1 - t0:.1f} s, write {t2 - t1:.2f} s, "
                  f"chain {t3 - t2:.2f} s, run {t4 - t3:.2f} s (card busy {st['cycles'] / khz / 1e3:.2f} s)", flush=True)
        self.cycles += int(st.get("cycles") or 0)
        self.cov.add("device", "d3 backbone + readout (resident graph)", self.params * nk)
        zz = torch.from_numpy(np.asarray(z, np.float32).copy())
        zz[n_options:] = -torch.inf
        return zz


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("d3")
    ap.add_argument("--backend", default="board", choices=("isa", "board"))
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--graph", action="store_true",
                    help="the backbone and the readout as one resident graph a question (opentpu/qwen35_graph.py): the "
                         "weights written once, the programs compiled once (a question's own attention / readout ones "
                         "again), one chained run a question")
    ap.add_argument("--graph-rows", type=int, default=128, help="--graph: the graph's rows (prompts up to this long)")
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
    if a.graph:
        gq = GraphQuestions(d, runner, board, a.graph_rows, cov)
    else:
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
            if a.graph:
                z = gq.logits(ids, n)
            else:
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
    ST.audit_print(PL, "d3-edge decisions (Qwen3.5-0.8B non-causal + code readout)",
                   cycles=runner.cycles + (gq.cycles if a.graph else 0),
                   reference=f"fp32 host, {len(ans)} questions")
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    from opentpu import strict as _ST
    sys.exit(_ST.guard(main))
