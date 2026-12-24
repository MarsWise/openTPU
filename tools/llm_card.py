"""A real LLM checkpoint that so far ran on the ISA simulator only, on the card (qwen3.Engine's
device graph), against the fp32 reference of the same weights:

  1 "The capital of France is" token by token: every row's logits cosine to the reference
    (--cos, default 0.995) and the same next token
  2 --new N more tokens, greedy: the decode loop on the card when the engine is resident
    (generate_card: the token picked on the card and fed back), else one run a token with the
    host's argmax over the card's logits (said in the CHECK line); tokens per second
  3 the ECC counters before and after (a run that changes them is not trusted)

    python tools/llm_card.py lfm3 DIR          LFM3's text decoder, weights by row range
                                               (lfm3.PartWeights: index.json, *.bin, tokenizer.json)
    python tools/llm_card.py gguf FILE.gguf    a llama-architecture GGUF (MiniCPM5-2B, Granite 4.2)
    python tools/llm_card.py ouro DIR          Ouro-1.4B / 2.6B (looped, llm/ouro_dev.py)
    python tools/llm_card.py dory FILE.gguf    Dory 1.0 4B (looped nGPT, llm/dory.py)
    python tools/llm_card.py hf DIR            a Hugging Face folder otpu-chat takes (Qwen3 /
                                               ReasonLite, LFM2 / LFM2.5, Gemma 3 / FunctionGemma,
                                               Gemma 4, Qwen3.5, the Llama-likes): the reference
                                               is its family's fp32 reference_logits
    python tools/llm_card.py bonsai2 FILE.gguf  PrismML's Ternary Bonsai 2 GGUF (PTQ1_0 / PQ2_0 /
                                               Q2_0): --wformat ternary_gsc (lean: T5 off) or
                                               ternary_t5; the reference qwen35's fp32 of the
                                               same weights unfolded (bonsai2_gguf_check)
    python tools/llm_card.py maple FILE.gguf   Maple-Preview (TQ2_0 ternary MoE, llm/maple.py):
                                               --wformat tgsc, --experts slots a layer (the host
                                               streams the others), cap <= 512
        [--wformat int8|mix] [--formats gateup=nvfp4,down=fp4] [--cap 512] [--new 32]
        [--dev /dev/xdma0 | --isa]

--isa: the device side on the ISA simulator (no card). The reference runs on the host CPU (a
check, not part of the model's execution). Nothing is loaded into the FPGA; the card's DRAM is
written (the model's image), as any run's. Prints CHECK lines, exits 1 if any fails."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

PIECES = ["The", "Ġcapital", "Ġof", "ĠFrance", "Ġis"]
PROMPT = "The capital of France is"


def lfm3_model(path):
    """(spec for the engine, weights for the engine, ids, reference logits, decode(ids))."""
    from opentpu.llm import lfm3 as L3
    import tokenizers
    W = L3.PartWeights(path)
    spec = L3.truncated(L3.Spec.from_hf(path), W.layers())
    tok = tokenizers.Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
    ids = [spec.bos] + tok.encode(PROMPT, add_special_tokens=False).ids
    return (L3.device_spec(spec), L3.DeviceWeights(W, spec.prefix), ids,
            lambda: L3.reference_logits(spec, W, ids), tok.decode)


def gguf_model(path):
    from opentpu.llm import gguf_llama as GL
    from opentpu.llm import qwen3 as Q3
    import gguf_llama_check as C
    w = GL.GGUFLlama(path)
    spec = GL.spec_from_gguf(w)
    vocab = w.g.kv["tokenizer.ggml.tokens"]
    index = {p: i for i, p in enumerate(vocab)}
    ids = [spec.bos] + [index[p] for p in PIECES]
    return (spec, w, ids, lambda: Q3.reference_logits(spec, C._Lazy(w), ids),
            lambda t: "".join(vocab[i] for i in t).replace("Ġ", " ").replace("Ċ", "\n"))


def ouro_model(path):
    """Ouro-1.4B / 2.6B (HF folder: config.json, model.safetensors, tokenizer.json; the folder's
    .py files are not run): the layer stack run total_ut_steps times (ouro_dev)."""
    from opentpu.llm import ouro_dev as O
    from opentpu.llm.qwen3 import load_weights
    import tokenizers
    spec, W = O.Spec.from_hf(path), load_weights(path)
    tok = tokenizers.Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
    ids = tok.encode(PROMPT, add_special_tokens=False).ids
    return spec, W, ids, lambda: O.reference_logits(spec, W, ids), tok.decode


def dory_model(path):
    """NVIDIA Nemotron-Labs Dory 1.0 4B (GGUF architecture dory: looped nGPT, llm/dory.py)."""
    from opentpu.llm import dory as DY
    R = DY.Raw(path)
    spec = DY.spec_from_gguf(R.g)
    vocab = R.g.kv["tokenizer.ggml.tokens"]
    index = {p: i for i, p in enumerate(vocab)}
    ids = [index[p] for p in PIECES] if all(p in index for p in PIECES) else \
        [1784, 8961, 1307, 5498, 1395]          # (tests/test_dory.py's "The capital of France is")
    return (spec, DY.Weights(spec, R), ids, lambda: DY.reference_logits(spec, R, ids),
            lambda t: "".join(vocab[i] for i in t).replace("Ġ", " ").replace("Ċ", "\n"))


def hf_model(path):
    """A Hugging Face folder as otpu-chat loads it (llm.load_spec, qwen3.load_weights; the
    folder's .py files are not run), the prompt through its tokenizer.json (with the special
    tokens its post-processor adds: Gemma's BOS), the reference of the Spec's own module (Gemma's
    with its soft cap, as the engine's logits)."""
    import importlib
    import tokenizers
    from opentpu.llm import load_spec
    from opentpu.llm.qwen3 import load_weights
    spec, W = load_spec(path), load_weights(path)
    mod = importlib.import_module(type(spec).__module__)
    tok = tokenizers.Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
    tok.no_padding()                 # (HamAI-Science's tokenizer.json pads every text to 512 ids)
    tok.no_truncation()
    ids = tok.encode(PROMPT).ids

    def reference():
        r = mod.reference_logits(spec, W, ids)
        if mod.__name__.endswith(".gemma4"):     # (qwen3's `softcap` is the kernel's)
            return mod.softcap(spec, r)
        return r
    return spec, W, ids, reference, tok.decode


def bonsai2_model(path):
    import dataclasses
    import bonsai2_gguf_check as C
    from opentpu.llm import bonsai2 as B
    from opentpu.llm import qwen35 as Q
    values, spec = B.load_gguf(path)
    w = getattr(values, "source", values)
    vocab = w.g.kv["tokenizer.ggml.tokens"]
    index = {p: i for i, p in enumerate(vocab)}
    ids = [index[p] for p in PIECES]
    return (spec, values, ids,
            lambda: Q.reference_logits(dataclasses.replace(spec, native_bonsai=False),
                                       C._Effective(w, values=values), ids),
            lambda t: "".join(vocab[i] for i in t).replace("Ġ", " ").replace("Ċ", "\n"))


def maple_model(path):
    from opentpu.llm import maple as M
    W = M.GGUFWeights(path)
    spec = M.Spec.from_gguf(W.kv)
    vocab = W.kv["tokenizer.ggml.tokens"]
    index = {p: i for i, p in enumerate(vocab)}
    ids = [index[p] for p in PIECES]            # (add_bos_token false: no BOS)
    return (spec.device(), M.DeviceWeights(W, spec), ids,
            lambda: M.reference_logits(spec, W, ids),
            lambda t: "".join(vocab[i] for i in t).replace("Ġ", " ").replace("Ċ", "\n"))


def run(name, spec, W, ids, reference, decode, cfg, backend=None, ecc=None, cap=512, new=32,
        wformat="int8", cos_min=0.995, out=print, experts=None, head_format=None, row0_kl=0.1) -> int:
    """The checks of this file's head on one engine; the number that failed."""
    from opentpu.llm.qwen3 import Engine
    global _PL
    if _PL is None:                             # called as a library (the tests): a record of its own
        from opentpu import strict as _S
        _PL = _S.Placement("llm_card", "")
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        out(f"CHECK {'PASS' if ok else 'FAIL'}: {what}" + (f" ({detail})" if detail else ""))
        fails += 0 if ok else 1

    e0 = ecc(None) if ecc else None
    kw = dict(cap=cap, rows=1, cfg=cfg, wformat=wformat)
    if experts == 0 and getattr(spec, "moe", None) is not None:
        from opentpu.host.streamed import fit_experts, probe   # 0: the slots that fill the DRAM
        experts = fit_experts(spec, cfg, cap, probe(spec, cfg, cap, wformat=wformat,
                                                    head_format=head_format, lookup=True))
        out(f"   {experts} expert slots a MoE layer (of {spec.moe.E}) fill the DRAM; the host "
            f"packs and streams the others")
    if experts is not None:
        kw["experts"] = experts
    if head_format is not None:
        kw["head_format"] = head_format
    if backend is not None:
        kw["backend"] = backend
    t0 = time.time()
    try:
        eng = Engine(spec, W, resident=True, **kw)
    except (NotImplementedError, TypeError, ValueError) as e:
        out(f"   (no resident decode for this model: {str(e)[:100]})")
        eng = Engine(spec, W, **kw)
    resident = bool(getattr(eng, "resident", False))
    out(f"{name}: engine in {time.time() - t0:.1f} s, cap {cap}, {wformat}, "
        f"{'resident decode' if resident else 'a program per position'}")
    try:
        t0 = time.time()
        dev = np.stack([np.asarray(eng.step(t), np.float32).reshape(-1) for t in ids])
        dt = time.time() - t0
        ref = np.asarray(reference(), np.float32)
        cos = (dev * ref).sum(1) / np.linalg.norm(dev, axis=1) / np.linalg.norm(ref, axis=1)
        rows = " ".join(f"{c:.4f}" for c in cos) + f"; {len(ids) / dt:.2f} tok/s"
        if len(ids) > 1 and row0_kl is not None:
            # Row 0 (the prompt's first token, no context) is a flat distribution whose logits' cosine is dominated
            # by the int8 weights' accumulated error (Tacit-1.7B in emulation: weights exact 0.9997, activations
            # exact 0.986, 2026-12-20). It is checked by what decoding uses -- KL(fp32 || device) of the softmax
            # and the same top token -- and the rows after it by the cosine.
            def sm(z):
                z = z.astype(np.float64) - z.max()
                p = np.exp(z)
                return p / p.sum()
            p, q = sm(ref[0]), sm(dev[0])
            kl = float((p * (np.log(p + 1e-30) - np.log(q + 1e-30))).sum())
            check(float(cos[1:].min()) > cos_min,
                  f"{name}: {len(ids)} prompt tokens, logits' cosine to the fp32 reference > {cos_min} (rows 1 ..)",
                  "rows " + rows)
            check(kl < row0_kl and int(ref[0].argmax()) == int(dev[0].argmax()),
                  f"{name}: row 0 (no context): KL(fp32 || device) < {row0_kl} and the same top token",
                  f"KL {kl:.4f}, cos {cos[0]:.4f}, top {int(dev[0].argmax())} vs {int(ref[0].argmax())}")
        else:
            check(float(cos.min()) > cos_min,
                  f"{name}: {len(ids)} prompt tokens, logits' cosine to the fp32 reference > {cos_min}", "rows " + rows)
        want, got = int(ref[-1].argmax()), int(dev[-1].argmax())
        check(want == got, f"{name}: the next token is the reference's",
              f"{decode([got])!r}" + ("" if want == got else f", reference {decode([want])!r}"))
        if new:
            t0 = time.time()
            if resident:
                _PL.device("resident decode loop (token picked on the card)", new - 1)
                toks = [got] + list(eng.generate_card(got, new - 1, stop_ids=[]))
                how = "picked on the card (generate_card)"
            else:
                _PL.host("greedy pick: argmax over the card's logits, a run a token", "pick",
                         "this model has no resident decode loop with a device pick")
                toks, cur = [got], got
                for _ in range(new - 1):
                    cur = int(np.asarray(eng.step(cur)).reshape(-1).argmax())
                    toks.append(cur)
                how = "the host's argmax over the card's logits, a run a token"
            dt = time.time() - t0
            check(len(toks) == new, f"{name}: {new} greedy tokens, {how}",
                  f"{(new - 1) / dt:.2f} tok/s; text {decode(ids[1:] + toks)!r}")
        if ecc:
            e1 = ecc(eng)
            _PL.ecc = e1 if e1 else None
            from opentpu.host.memcal import ECC_CHECK as _ECC_CHECK, ecc_ok as _ecc_ok
            check(_ecc_ok(e0, e1), _ECC_CHECK,
                  f"{e0} -> {e1}")
    finally:
        close = getattr(getattr(eng, "backend", None), "close", None)
        if close is not None:
            close()
    return fails


_PL = None                                  # the strict-FPGA placement record (main sets it)


def main() -> int:
    global _PL
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=["lfm3", "gguf", "maple", "ouro", "dory", "hf", "bonsai2"])
    ap.add_argument("path")
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--isa", action="store_true")
    ap.add_argument("--wformat", default="int8")
    ap.add_argument("--formats", help="OTPU_FORMATS for wformat mix (gateup=nvfp4,down=fp4)")
    ap.add_argument("--cap", type=int, default=512)
    ap.add_argument("--new", type=int, default=32)
    ap.add_argument("--cos", type=float, default=0.995)
    ap.add_argument("--row0-kl", type=float, default=0.1,
                    help="row 0 (no context) checked by KL(fp32 || device) < this and the same top token, not by the "
                         "cosine (rows 1 .. keep --cos); a negative value: every row by the cosine")
    ap.add_argument("--experts", type=int, help="a MoE's expert slots a layer (default: all; "
                                                "0: as many as fill the DRAM)")
    ap.add_argument("--head-format", help="the LM head's format (default the image's)")
    from opentpu import strict as ST
    ST.add_args(ap)
    a = ap.parse_args()
    from opentpu import progcache as _pc
    _pc.default_on()               # (a model's programs compiled once: ~/otpu-cache)
    _PL = ST.Placement.from_args("llm_card", a)
    _PL.host("tokenizer / prompt ids", "text")
    _PL.host("fp32 reference logits (a check)", "check", "not part of the run")
    if a.formats:
        os.environ["OTPU_FORMATS"] = a.formats
    spec, W, ids, reference, decode = {"lfm3": lfm3_model, "gguf": gguf_model,
                                       "maple": maple_model, "ouro": ouro_model,
                                       "dory": dory_model, "hf": hf_model,
                                       "bonsai2": bonsai2_model}[a.kind](a.path)
    name = f"{a.kind} {Path(a.path).name}"
    if a.isa:
        from opentpu.isasim import board_config
        cfg, backend, ecc = board_config(DRAM_BYTES=1 << 32), None, None
    else:
        from opentpu.host import memcal
        from opentpu.host.board import Board, BoardBackend, XdmaTransport, device_config
        b = Board(XdmaTransport(a.dev), check=False)
        info, e0 = b.info(), memcal.ecc(b.t)
        print(f"card: build {info.get('build_id') or 0:08x}, ECC {e0}", flush=True)
        b.close()
        cfg = device_config(info)

        def backend(c, imgs):
            return BoardBackend(c, imgs, transport=XdmaTransport(a.dev), model=name)

        def ecc(eng):                           # before: the card's; after: through the engine's
            return e0 if eng is None else memcal.ecc(eng.backend.board.t)

    fails = run(name, spec, W, ids, reference, decode, cfg, backend, ecc, a.cap, a.new,
                a.wformat, a.cos, out=lambda s: print(s, flush=True), experts=a.experts,
                head_format=a.head_format, row0_kl=a.row0_kl if a.row0_kl >= 0 else None)
    print(_PL.report(), flush=True)
    ST.audit_print(_PL, name, reference="fp32 reference logits (check; see the CHECK lines above)")
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    from opentpu import strict as _ST
    sys.exit(_ST.guard(main))
