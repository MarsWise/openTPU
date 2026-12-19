"""Cactus Whistle speech recognition on the device: 16 kHz speech -> text (opentpu/llm/whistle.py under torchdev).

  python tools/whistle_card.py WHISTLE_DIR --audio speech.wav [--backend isa|board] [--max-tokens 80] [--strict-fpga]

WHISTLE_DIR: checkpoints' whistle.safetensors (Cactus-Compute/whistle, Apache-2.0) and the Needle 3 SentencePiece
tokenizer.model. On the device: the stem's convolutions, the 8 encoder and 8 decoder blocks on their mHC lanes
(projections, folded Hadamard MLPs, gated attention and cross-attention, the convolution module, norms, Sinkhorn),
the tied head and the greedy pick (VOP ARGMAX). Host: the log-mel features (as Whisper's feature extractor: input
preparation), the token / engram-table row lookups and the engram hash (integer xor / multiply), the token loop.
Checks against the same PyTorch model in fp32 on the host: the encoder rows' cosine, the first step's logits cosine,
the transcript's tokens; ECC unchanged. Evidence: ISA SIMULATED (isa) or PHYSICAL FPGA VERIFIED (board)."""
from __future__ import annotations

import argparse
import contextlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def cosine(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--seconds", type=float, default=0.0, help="the first seconds only (0: all, up to 30)")
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--language", default="en")
    ap.add_argument("--backend", default="board", choices=("isa", "board"))
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--wsplit", action="store_true")
    from opentpu import strict as ST
    ST.add_args(ap)
    a = ap.parse_args(argv)
    PL = ST.Placement.from_args("whistle_card", a)
    import torch
    import sentencepiece as spm
    from opentpu import torchdev as TD
    from opentpu.llm import whistle as WH
    from vit_card import placement_from
    from whisper_card import read_wav
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"CHECK {'PASS' if ok else 'FAIL'}: {what}" + (f" ({detail})" if detail else ""), flush=True)
        fails += 0 if ok else 1
    d = Path(a.model)
    ck = d / "whistle.safetensors" if (d / "whistle.safetensors").exists() else d / "checkpoints" / "whistle.safetensors"
    cfg, W = WH.load(ck)
    sp = spm.SentencePieceProcessor()
    sp.Load(str(d / "tokenizer.model"))
    PL.host("WAV read, log-mel features (STFT, mel bank, log, normalization)", "io", "input preparation")
    PL.host("token embedding rows, engram hash and table rows (integer xor / multiply: no VPU op)", "io", "lookups")
    PL.host("the greedy token loop (its argmax on the device)", "control")
    PL.host("SentencePiece decode; fp32 reference model (a check)", "check", "not part of the run")
    wav = read_wav(a.audio, cfg.rate)
    if a.seconds:
        wav = wav[:int(a.seconds * cfg.rate)]
    feats, n = WH.features(cfg, wav)
    print(f"audio {len(wav) / cfg.rate:.2f} s -> {feats.shape[0]} frames ({n} valid)", flush=True)
    ref = WH.build(cfg, W)
    t0 = time.time()
    with torch.no_grad():
        enc_ref, m_ref = ref.encode(feats, n)
        ids_ref = ref.transcribe(feats, n, a.language, a.max_tokens)
        lg_ref = ref.logits([cfg.bos, cfg.tag(a.language)] + ids_ref[:8], enc_ref, m_ref)
    text_ref = sp.decode([i for i in ids_ref if i < cfg.text])
    print(f"reference (fp32, host) {time.time() - t0:.1f} s: {text_ref!r}", flush=True)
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
    att = TD.DeviceAttention(runner, cov, cfg.heads, cfg.kv_heads)

    def attend(q, k, v, mask, scale):
        return att(mask, q.shape[0], q.shape[-1], q, k, v, heads=(q.shape[2], k.shape[2]), scale=scale)
    dev = WH.build(cfg, W, attend=attend, gates=WH.device_gates(runner, cov, cfg.lanes))
    moved = TD.to_device(dev, runner, cov, rows=True, wsplit=a.wsplit)
    print(f"{moved} modules on the device", flush=True)
    with contextlib.ExitStack() as st, torch.no_grad():
        st.enter_context(TD.host_counter(cov))
        st.enter_context(TD.device_ops(runner, cov, min_elems=1))
        t0 = time.time()
        enc, m = dev.encode(feats, n)
        t_enc = time.time() - t0
        lg = dev.logits([cfg.bos, cfg.tag(a.language)] + ids_ref[:8], enc, m)
        t0 = time.time()
        ids = dev.transcribe(feats, n, a.language, a.max_tokens)
        t_dec = time.time() - t0
    text = sp.decode([i for i in ids if i < cfg.text])
    c_enc = cosine(enc.numpy(), enc_ref.numpy())
    c_lg = min(cosine(x, y) for x, y in zip(lg.numpy(), lg_ref.numpy()))
    agree = next((i for i, (x, y) in enumerate(zip(ids, ids_ref)) if x != y), min(len(ids), len(ids_ref)))
    print(f"transcript (device): {text!r}\ntranscript (fp32):   {text_ref!r}", flush=True)
    check(c_enc > 0.98, "encoder rows on the device close to fp32", f"cos {c_enc:.5f}; {t_enc:.1f} s")
    check(c_lg > 0.98, "decoder logits on the device close to fp32 (teacher forced, 10 rows)", f"cos min {c_lg:.5f}")
    check(ids == ids_ref or agree >= min(len(ids_ref), 12), "the transcript's tokens equal fp32's (all, or 12 at least)",
          f"{agree} of {len(ids_ref)}; {len(ids)} tokens in {t_dec:.1f} s")
    print(cov.report(), flush=True)
    placement_from(cov, PL)
    if board is not None:
        from opentpu.host import memcal
        e1 = memcal.ecc(board.t)
        PL.ecc = e1
        from opentpu.host.memcal import ECC_CHECK as _ECC_CHECK, ecc_ok as _ecc_ok
        check(_ecc_ok(ecc0, e1), _ECC_CHECK, f"{ecc0} -> {e1}")
    print(PL.report(), flush=True)
    ST.audit_print(PL, "Cactus Whistle (speech -> text)", cycles=runner.cycles,
                   reference=f"own PyTorch model fp32: encoder cos {c_enc:.5f}, logits {c_lg:.5f}, tokens {agree}")
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    from opentpu import strict as _ST
    sys.exit(_ST.guard(main))
