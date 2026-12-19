"""Cactus Needle 3 (Cactus-Compute/needle3) on the card: a tool-calling prompt's logits with every
model operation on the device (opentpu/needle3_graph.py), against the fp32 reference
(llm/needle3.forward, itself equal to Cactus's Flax model), then greedy tokens.

    python tools/needle3_card.py --weights DIR [--query "..."] [--tools tools.json]
        [--new 48] [--tmax 0] [--isa] [--ref] [--dev /dev/xdma0]

The graph covers T_max positions (the prompt + --new, rounded up to 16) once: logits of row t
depend on rows <= t only (causal attention, causal taps, n-grams), so every step runs the same
chain; a new token changes only its rows of the embedding and the 30 engram tables, copied by one
small program. The token is the device's ARGMAX over the card's row of logits (said in the CHECK
line). The engram indices (a 32-bit hash of the ids) are computed on the host: integer XOR /
multiply has no VPU op. --isa: the prompt's logits on the ISA simulator, no generation."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BOS, EOS, IM_END = 2, 1, 5
TOOLS = [{"name": "get_weather", "description": "Get the current weather for a city",
          "parameters": {"type": "object", "properties": {
              "city": {"type": "string", "description": "the city"}}, "required": ["city"]}},
         {"name": "set_timer", "description": "Start a countdown timer",
          "parameters": {"type": "object", "properties": {
              "minutes": {"type": "integer", "description": "duration in minutes"}},
              "required": ["minutes"]}}]


def prompt_text(query, tools):
    """cactus/model/finetune.render_example's prompt (no system text)."""
    tj = json.dumps(tools, separators=(",", ":"), ensure_ascii=False)
    return ("<|im_start|>user\n<tools>" + tj + "</tools>\n" + query + "<|im_end|>\n"
            "<|im_start|>assistant\n")


def token_addresses(g) -> dict:
    """The tables and destinations of the graph's token-dependent copies (needle3_graph.build's
    "embed" and "engram<site>.rows<table>" ops), by name: the per-token program's addresses."""
    from opentpu.compiler import Affine
    at = lambda t: Affine.of(t.base).static()
    names = {}
    for name, _, args in g.ops:
        if name.startswith("embed"):
            names["table"], names["x0"] = at(args["src"]), at(args["dst"])
        elif name.startswith("engram") and ".rows" in name:
            si, t_ = name[len("engram"):].split(".rows")
            names[f"etab{si}.{t_.split('.')[0]}"] = at(args["src"])
            names[f"e{si}"] = at(args["dst"])
    return names


class Tokenizer:
    """sentencepiece's when installed, else decoding by tokenizer.vocab's pieces (no encoding:
    --ids then)."""

    def __init__(self, d):
        try:
            import sentencepiece as spm
            self.sp = spm.SentencePieceProcessor()
            self.sp.Load(str(Path(d) / "tokenizer.model"))
        except ImportError:
            self.sp = None
            self.pieces = [ln.split("\t")[0] for ln in
                           (Path(d) / "tokenizer.vocab").read_text(encoding="utf-8").splitlines()]

    def Encode(self, text, out_type=int):
        if self.sp is None:
            raise SystemExit("no sentencepiece here: pass the prompt's --ids")
        return self.sp.Encode(text, out_type=out_type)

    def Decode(self, ids):
        if self.sp is not None:
            return self.sp.Decode(list(ids))
        out = "".join(self.pieces[i] if 0 <= i < len(self.pieces) else "" for i in ids)
        import re
        out = re.sub(r"<0x([0-9A-Fa-f]{2})>", lambda m: chr(int(m.group(1), 16)), out)
        return out.replace("\u2581", " ")


def is_token_op(name: str) -> bool:
    """The graph's copies that depend on the ids (written once for the prompt, then per token)."""
    return name.startswith("embed") or (name.startswith("engram") and ".rows" in name)


def token_moves(spec, W_addr, ids, rows):
    """(source row, destination row, 0) moves of 128 words over the whole DRAM (row = byte
    address / 512) for the given positions: the embedding's 6 chunks, each engram table's row."""
    from opentpu.llm import needle3 as N
    idx = N.engram_indices(ids, spec.orders, spec.ehash, spec.slots)
    mv = []
    for r in rows:
        for c in range(spec.d // 128):
            mv.append(((W_addr["table"] + 4 * (ids[r] * spec.d + 128 * c)) // 512,
                       (W_addr["x0"] + 4 * (r * spec.d + 128 * c)) // 512, 0))
        for si in range(len(spec.sites)):
            for t_ in range(len(spec.orders) * spec.ehash):
                order = spec.orders[t_ // spec.ehash]
                if r < order - 1:
                    continue
                mv.append(((W_addr[f"etab{si}.{t_}"] + 4 * int(idx[r, t_]) * 128) // 512,
                           (W_addr[f"e{si}"] + 4 * (r * spec.d + 128 * t_)) // 512, 0))
    return mv


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", required=True, help="the needle3 folder (checkpoints/needle3.safetensors, tokenizer/)")
    ap.add_argument("--query", default="What's the weather like in Tbilisi right now?")
    ap.add_argument("--tools", help="a JSON file of tool definitions (default: weather + timer)")
    ap.add_argument("--new", type=int, default=48)
    ap.add_argument("--tmax", type=int, default=0)
    ap.add_argument("--isa", action="store_true")
    ap.add_argument("--ref", action="store_true")
    ap.add_argument("--cos", type=float, default=0.99)
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--ids", help="the prompt's ids, comma-separated (without sentencepiece)")
    from opentpu import strict as ST
    ST.add_args(ap)
    a = ap.parse_args()
    PL = ST.Placement.from_args("needle3_card", a)
    PL.host("SentencePiece tokenizer", "text")
    PL.host("engram table indices: 32-bit hash of the ids (integer xor / multiply, no VPU op)",
            "control", "scalar integer hashing per token")
    from opentpu import needle3_graph as G
    from opentpu import resident as RG
    from opentpu.compiler import Tensor
    from opentpu.llm import needle3 as N
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"CHECK {'PASS' if ok else 'FAIL'}: {what}" + (f" ({detail})" if detail else ""),
              flush=True)
        fails += 0 if ok else 1

    spec, W = N.load(a.weights)
    sp = Tokenizer(Path(a.weights) / "tokenizer")
    tools = json.loads(Path(a.tools).read_text()) if a.tools else TOOLS
    ids = [int(x) for x in a.ids.split(",")] if a.ids else \
        [BOS] + sp.Encode(prompt_text(a.query, tools), out_type=int)
    P = len(ids)
    new = 0 if a.isa else a.new
    T = a.tmax or -(-(P + max(new, 1)) // 16) * 16
    print(f"prompt {P} tokens, graph of {T} positions, {new} new tokens", flush=True)

    if a.isa:
        from opentpu.isasim import lean_config
        cfg, board = lean_config(DRAM_BYTES=1 << 30), None
    else:
        from opentpu.host import memcal
        from opentpu.host.board import Board, XdmaTransport, device_config
        board = Board(XdmaTransport(a.dev), check=False)
        info = board.info()
        e0 = memcal.ecc(board.t)
        print(f"card: build {info.get('build_id') or 0:08x}, ECC {e0}", flush=True)
        cfg = device_config(info)
    t0 = time.time()
    g = RG.Graph(cfg)
    padded = ids + [0] * (T - P)
    out = G.build(g, spec, W, padded)
    am = g.argmax_rows(out) if (new or a.isa) else None     # the greedy pick, on the device
    if am is not None:
        PL.device("greedy pick: ARGMAX of each logits row (programs of the chain)", len(g.ops))
    print(f"{len(g.ops)} ops, {g.top / 2**20:.0f} MiB, built in {time.time() - t0:.1f} s", flush=True)
    img = g.image()
    ref = N.forward(spec, W, ids) if (a.ref or a.isa) else None

    if a.isa:
        img, st = RG.run_isa(cfg, g.compile(), img)
        dev = g.read(img, out)[:P]
        pk = g.read(img, am)[:P]
        check(all(int(pk[r, 1]) == int(dev[r].argmax()) for r in range(P)),
              "the device's ARGMAX equals numpy's for every row of the prompt (ISA)")
    else:
        addr = token_addresses(g)
        t0 = time.time()
        tok_ops = [op for op in g.ops if is_token_op(op[0])]
        rest = [op for op in g.ops if not is_token_op(op[0])]
        words = RG.compile_words(cfg, rest)
        # the token programs' slots below the plan's: a plan's slots stay written after its first
        # run (written), so another plan at the same address would replace the pass's programs
        tok_at = -(-(g.top + (1 << 20)) // 4096) * 4096
        at = tok_at + (1 << 20)
        plan = RG.ChainPlan(board, None, at, words=words)
        print(f"{len(words)} programs compiled and planned in {time.time() - t0:.1f} s", flush=True)
        board.write(0, img)
        RG.ChainPlan(board, None, tok_at, words=RG.compile_words(cfg, tok_ops)).run(board)

        def logits_row(r):
            return board.read(out.addr + 4 * (out.pad + r) * out.rs, 4 * out.C).view(np.float32).copy()
        t0 = time.time()
        st = plan.run(board)
        dt0 = time.time() - t0
        def pick_row(r):                                  # (max, id) of the device's ARGMAX: two words
            return int(board.read(am.addr + 4 * (am.pad + r) * am.rs, 8).view(np.float32)[1])
        dev = np.stack([logits_row(r) for r in range(P)])
        print(f"prompt pass: {st.get('cycles', 0) / 1e6:.2f} Mcycles, {dt0:.2f} s", flush=True)

    if ref is not None:
        cos = (dev * ref).sum(1) / np.linalg.norm(dev, axis=1) / np.linalg.norm(ref, axis=1)
        check(float(cos.min()) > a.cos, f"prompt's {P} rows of logits, cosine to the fp32 reference > {a.cos}",
              f"min {cos.min():.5f}, mean {cos.mean():.5f}")
        want, got = int(ref[-1].argmax()), (pick_row(P - 1) if board is not None else int(dev[-1].argmax()))
        check(want == got, "the first new token is the reference's",
              f"{sp.Decode([got])!r}" + ("" if want == got else f", reference {sp.Decode([want])!r}"))

    if new and board is not None:
        gl = DRAM = Tensor(0, (cfg.DRAM_BYTES // 512, 128), (128, 1))
        cur = list(ids)
        nxt = pick_row(P - 1)
        toks, t0, cyc = [], time.time(), 0
        for step in range(new):
            toks.append(nxt)
            if nxt in (EOS, IM_END) or len(cur) >= T:
                break
            cur.append(nxt)
            tg = RG.Graph(cfg)
            tg.op("tok", RG.copies_k, src=gl, dst=DRAM,
                  moves=tuple(token_moves(spec, addr, cur + [0] * (T - len(cur)), [len(cur) - 1])),
                  width=128)
            RG.ChainPlan(board, None, tok_at, words=RG.compile_words(cfg, tg.ops)).run(board)
            st = plan.run(board)
            cyc += st.get("cycles", 0)
            nxt = pick_row(len(cur) - 1)
        dt = time.time() - t0
        text = sp.Decode([t for t in toks if t not in (EOS, IM_END)])
        check(len(toks) > 0, f"{len(toks)} greedy tokens (picked by the device's ARGMAX; the host reads one id)",
              f"{len(toks) / dt:.2f} tok/s wall, {cyc / max(1, len(toks)) / 1e6:.1f} Mcycles a token; "
              f"text {text!r}")
        if a.ref:
            rc, rt = list(ids), []
            for _ in range(min(len(toks), 16)):         # (the host's fp32 forward a token)
                t_ = int(N.forward(spec, W, rc)[-1].argmax())
                rt.append(t_)
                if t_ in (EOS, IM_END):
                    break
                rc.append(t_)
            same = sum(1 for x, y in zip(toks, rt) if x == y) if rt else 0
            first = next((i for i, (x, y) in enumerate(zip(toks, rt)) if x != y), len(rt))
            check(first >= min(len(rt), 8), "greedy tokens equal to the reference's (its first 16; 8 at least)",
                  f"equal up to {first} of {len(rt)}; reference {sp.Decode([t for t in rt if t not in (EOS, IM_END)])!r}")
        e1 = memcal.ecc(board.t)
        PL.ecc = e1
        from opentpu.host.memcal import ECC_CHECK as _ECC_CHECK, ecc_ok as _ecc_ok
        check(_ecc_ok(e0, e1), _ECC_CHECK, f"{e0} -> {e1}")
    PL.device("graph programs (the whole T_max chain)", 1)
    print(PL.report(), flush=True)
    ST.audit_print(PL, "Needle 3", reference="greedy tokens vs the reference (CHECK lines above)")
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    from opentpu import strict as _ST
    sys.exit(_ST.guard(main))
