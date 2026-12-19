"""Liquid Codec decoder (LFM3-Omni-2B's audio_tokenizer: the speech output side) on the device: codes -> 24 kHz audio.

  python tools/liquid_codec_card.py CODEC_DIR --audio speech.wav [--backend isa|board] [--seconds 2]

The codes come from the codec's encoder run on the host in fp32 on a real recording (an input of the check, like a
tokenizer). On the device (opentpu/liquid_codec.py under torchdev): FSQ projection, from_quantizer, the 8-layer Lfm3
decoder (short convs, sliding-window gated GQA attention, sandwich RMSNorms, SwiGLU), the spectrum head, polar
(exp / cos / sin) and the inverse DFT as a matmul (int8 hi + lo). Host: the FSQ index arithmetic (a table lookup), the x6
nearest repeat and the overlap-add (layout sums).
Checks: the device audio vs the same decode in fp32 on the host (waveform cosine > 0.99), the decode's log-mel vs the
recording's (> 0.95: the codec's own reconstruction), ECC unchanged. Evidence: ISA SIMULATED or PHYSICAL FPGA VERIFIED."""
from __future__ import annotations

import argparse
import contextlib
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def logmel(x):
    import torch
    S = torch.stft(x, 1024, 256, window=torch.hann_window(1024), return_complex=True).abs()
    fb = np.maximum(0, 1 - np.abs(np.linspace(0, 80, S.shape[0])[None, :] - np.arange(80)[:, None]))
    return torch.log(torch.from_numpy(fb.astype(np.float32)) @ S + 1e-5)


def cosine(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("codec")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--backend", default="board", choices=("isa", "board"))
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--out", default="liquid_codec.wav")
    from opentpu import strict as ST
    ST.add_args(ap)
    a = ap.parse_args(argv)
    PL = ST.Placement.from_args("liquid_codec_card", a)
    import torch
    from opentpu import torchdev as TD
    from opentpu.liquid_codec import LiquidCodec, to_device
    from vit_card import placement_from
    from whisper_card import read_wav
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"CHECK {'PASS' if ok else 'FAIL'}: {what}" + (f" ({detail})" if detail else ""), flush=True)
        fails += 0 if ok else 1
    PL.host("WAV read and the codec's encoder (fp32: the input codes)", "io", "input preparation")
    PL.host("FSQ index arithmetic (a table lookup), x6 nearest repeat, overlap-add", "io", "layout")
    codec = LiquidCodec(a.codec)
    audio = torch.from_numpy(read_wav(a.audio, 24000))[None, :int(a.seconds * 24000)]
    with torch.no_grad():
        codes = codec.encode(audio)
        ref = codec.decode(codes)
    print(f"audio {audio.shape[-1] / 24000:.2f} s -> codes {tuple(codes.shape)}", flush=True)
    board = ecc0 = None
    if a.backend == "isa":
        from opentpu.isasim import lean_config
        runner = TD.Runner("isa", cfg=lean_config(DRAM_BYTES=1 << 29))
    else:
        from opentpu.host import memcal
        from opentpu.host.board import Board, XdmaTransport, device_config
        board = Board(XdmaTransport(a.dev), check=False)
        info = board.info()
        ecc0 = memcal.ecc(board.t)
        print(f"card: build {info.get('build_id') or 0:08x}, ECC {ecc0}", flush=True)
        runner = TD.Runner("board", cfg=device_config(info), board=board)
    cov = TD.Coverage()
    print(f"{to_device(codec, runner, cov)} modules on the device", flush=True)
    restore = TD.patch_lfm_causal_conv(runner, cov)
    t0 = time.time()
    with contextlib.ExitStack() as st, torch.no_grad():
        st.enter_context(TD.host_counter(cov))
        st.enter_context(TD.device_ops(runner, cov, min_elems=1))
        y = codec.decode(codes)
    restore()
    dt = time.time() - t0
    n = min(y.shape[-1], audio.shape[-1])
    c1 = cosine(y.numpy(), ref.numpy())
    c2 = cosine(logmel(y[0, :n]).numpy(), logmel(audio[0, :n]).numpy())
    check(c1 > 0.99, "device decode close to the fp32 decode", f"waveform cos {c1:.5f}; {dt:.1f} s for {n / 24000:.2f} s audio")
    check(c2 > 0.95, "device decode's log-mel close to the recording's", f"cos {c2:.4f}")
    with wave.open(a.out, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(24000)
        f.writeframes((np.clip(y[0].numpy(), -1, 1) * 32767).astype("<i2").tobytes())
    print(cov.report(), flush=True)
    placement_from(cov, PL)
    if board is not None:
        e1 = memcal.ecc(board.t)
        PL.ecc = e1
        from opentpu.host.memcal import ECC_CHECK as _ECC_CHECK, ecc_ok as _ecc_ok
        check(_ecc_ok(ecc0, e1), _ECC_CHECK, f"{ecc0} -> {e1}")
    print(PL.report(), flush=True)
    ST.audit_print(PL, "Liquid Codec decoder (LFM3-Omni speech out)", cycles=runner.cycles,
                   reference=f"own fp32 decode cos {c1:.5f}; log-mel vs recording {c2:.4f}")
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    from opentpu import strict as _ST
    sys.exit(_ST.guard(main))
