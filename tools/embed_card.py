"""Qwen3-Embedding (Qwen/Qwen3-Embedding-0.6B) on the device: text -> L2-normalized embedding (last-token pooling).

  python tools/embed_card.py MODEL_DIR [--backend board|isa] [--strict-fpga]

Each text's tokens run through the resident qwen3 engine (Spec.hidden_out: the final-norm row of the last token read
back: the model's pooled output), then the L2 normalization on the device (torchdev.device_ops: sum of squares, rsqrt,
scale). The query carries the model card's instruction prompt. Checks against transformers' AutoModel in fp32 on the
host with the same token ids: each embedding's cosine, and the retrieval order (the query nearer the relevant passage);
ECC unchanged. Evidence: PHYSICAL FPGA VERIFIED (board) or ISA SIMULATED (isa)."""
from __future__ import annotations

import argparse
import contextlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

PROMPT = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
TEXTS = [
    ("query", "What is the capital of France?"),
    ("doc", "Paris is the capital and most populous city of France."),
    ("doc", "The mitochondrion is the powerhouse of the cell."),
    ("doc", "Berlin is the capital of Germany."),
]


def cosine(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("--backend", default="board", choices=("isa", "board"))
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--cap", type=int, default=128)
    from opentpu import strict as ST
    ST.add_args(ap)
    a = ap.parse_args(argv)
    PL = ST.Placement.from_args("embed_card", a)
    import torch
    from dataclasses import replace
    from transformers import AutoModel, AutoTokenizer
    from opentpu import torchdev as TD
    from opentpu import waits as WT
    from opentpu.llm import qwen3 as Q
    from opentpu.llm.qwen3 import Engine
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"CHECK {'PASS' if ok else 'FAIL'}: {what}" + (f" ({detail})" if detail else ""), flush=True)
        fails += 0 if ok else 1
    PL.host("tokenizer", "text")
    PL.host("fp32 reference model (a check)", "check", "not part of the run")
    tok = AutoTokenizer.from_pretrained(a.model)
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    seqs = []
    for kind, t in TEXTS:
        ids = tok((PROMPT + t) if kind == "query" else t, add_special_tokens=True)["input_ids"]
        if ids[-1] != eos:                                   # (Qwen3-Embedding pools the <|endoftext|> appended)
            ids = ids + [eos]
        seqs.append(ids)
    ref = AutoModel.from_pretrained(a.model, torch_dtype=torch.float32).eval()
    with torch.no_grad():
        want = [ref(torch.tensor([s])).last_hidden_state[0, -1].numpy() for s in seqs]
    want = [w / np.linalg.norm(w) for w in want]
    spec = replace(Q.Spec.from_hf(a.model), hidden_out=True)
    W = Q.load_weights(a.model)
    board = ecc0 = None
    if a.backend == "board":
        from opentpu.host import memcal
        from opentpu.host.board import Board, BoardBackend, XdmaTransport, device_config
        board = Board(XdmaTransport(a.dev), check=False)
        info = board.info()
        ecc0 = memcal.ecc(board.t)
        print(f"card: build {info.get('build_id') or 0:08x}, ECC {ecc0}", flush=True)
        cfgd = device_config(info)
        ekw = dict(cfg=cfgd, backend=lambda c, imgs: BoardBackend(c, imgs, transport=board.t, model="qwen3-embedding"))
    else:
        from opentpu.isasim import board_config
        cfgd = board_config(DRAM_BYTES=1 << 31)
        ekw = dict(cfg=cfgd)
    e = Engine(spec, W, cap=a.cap, rows=1, resident=True, **ekw)
    img = e.image.nbytes
    base = -(-(img + WT.area(cfgd.IMEM_WORDS, cfgd.SEQ_WC) + (16 << 20)) // (1 << 20)) * (1 << 20)
    runner = TD.Runner("board" if board is not None else "isa", cfg=cfgd, board=board, base=base)
    cov = TD.Coverage()
    got, t0 = [], time.time()
    for s in seqs:
        e.reset()
        for t in s:
            b = getattr(e, "backend", None)
            if b is not None and hasattr(b, "_resident"):
                b._resident = None                             # (a torchdev call may have used the IMEM)
            e.step(t)
        h = torch.from_numpy(e.hidden())[None]
        with contextlib.ExitStack() as st, torch.no_grad():
            st.enter_context(TD.host_counter(cov))
            st.enter_context(TD.device_ops(runner, cov, min_elems=1))
            v = h * torch.rsqrt((h * h).sum(-1, keepdim=True))  # L2 normalization on the VPU
        got.append(v[0].numpy())
    dt = time.time() - t0
    PL.device("Qwen3 engine steps with the final-norm row out", sum(len(s) for s in seqs))
    cs = [cosine(g, w) for g, w in zip(got, want)]
    check(min(cs) > 0.99, "each embedding on the device close to fp32's", " ".join(f"{c:.4f}" for c in cs) +
          f"; {sum(len(s) for s in seqs)} tokens in {dt:.1f} s")
    sim_d = [float(got[0] @ g) for g in got[1:]]
    sim_r = [float(want[0] @ w) for w in want[1:]]
    print(f"query vs passages: device {np.round(sim_d, 4).tolist()}  fp32 {np.round(sim_r, 4).tolist()}", flush=True)
    check(int(np.argmax(sim_d)) == int(np.argmax(sim_r)) == 0 and np.argsort(sim_d).tolist() == np.argsort(sim_r).tolist(),
          "the retrieval order equal to fp32's (the relevant passage first)")
    print(cov.report(), flush=True)
    from vit_card import placement_from
    placement_from(cov, PL)
    if board is not None:
        from opentpu.host import memcal
        e1 = memcal.ecc(board.t)
        PL.ecc = e1
        from opentpu.host.memcal import ECC_CHECK as _ECC_CHECK, ecc_ok as _ecc_ok
        check(_ecc_ok(ecc0, e1), _ECC_CHECK, f"{ecc0} -> {e1}")
    print(PL.report(), flush=True)
    ST.audit_print(PL, "Qwen3-Embedding-0.6B (text -> embedding)", cycles=runner.cycles,
                   reference=f"transformers fp32: cos min {min(cs):.4f}")
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    from opentpu import strict as _ST
    sys.exit(_ST.guard(main))
