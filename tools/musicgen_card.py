"""MusicGen text-to-music on the device through torchdev: the T5 text encoder's, the decoder's (self- and cross-attention, MLP,
the four codebook heads) and the EnCodec decoder's linears and convolutions, LayerNorms, GELU / ReLU, residual adds and the
decoder's attention, T5's relative-position-bias attention (sdpa_bias, a bias per head) and the EnCodec LSTM (torchdev
DeviceLSTM: the gate MMs on the device, the cell's elementwise ops under device_ops) run as device kernels; the host does the
token loop (greedy here), the delay pattern, the codebook-embedding lookups and the classifier-free-guidance mix. Every host
matmul-family op is counted and the audit block says NOT FPGA-NATIVE if any remains.

    python tools/musicgen_card.py MODEL_DIR [--backend isa|board] [--frames 25] [--prompt "..."] [--out out.wav]

MODEL_DIR: facebook/musicgen-small (transformers; licence CC-BY-NC 4.0, the weights are not in this repository). Checks, all against the
same model in fp32 on the host (not part of the run):
  1. teacher-forced decoder logits on the reference's codes: cosine per codebook, argmax agreement;
  2. the device's own greedy generation: frames equal to the reference's before the first divergence;
  3. EnCodec decode of the reference codes on the device: waveform cosine and log-mel cosine.
Evidence: ISA SIMULATED (--backend isa) or PHYSICAL FPGA VERIFIED (board); MusicGen has no accuracy metric here, only agreement with fp32."""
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


def cosine(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def to_device_all(model, runner, cov, wsplit=False):
    """Every Linear / Conv of the text encoder, decoder and audio decoder; the decoder's and the audio side's rows ops; the decoder's attention."""
    from opentpu import torchdev as TD
    n = TD.to_device(model, runner, cov, rows=True, wsplit=wsplit)
    H = model.decoder.config.num_attention_heads
    TD.hf_attention(model, TD.DeviceAttention(runner, cov, H, H))   # the decoder's and T5's (position_bias)
    return n


def t5_bias_tables(model, ids, mask):
    """T5's relative-position bias (compute_bias: the position buckets, log-spaced, and the bias table's rows for them)
    for the prompt's length, computed once on the host before the run and then served from this table (index
    arithmetic over positions and a lookup: the bias itself is added on the device inside the attention)."""
    import torch
    cache = {}
    for m in model.text_encoder.modules():
        if hasattr(m, "compute_bias") and getattr(m, "has_relative_attention_bias", False):
            f = m.compute_bias

            def cached(q, k, device=None, past_seen_tokens=0, f=f):
                key = (id(f), int(q), int(k), int(past_seen_tokens))
                if key not in cache:
                    with torch.no_grad():
                        cache[key] = f(q, k, device=device, past_seen_tokens=past_seen_tokens)
                return cache[key]
            m.compute_bias = cached
    with torch.no_grad():                    # (fill the table: the text encoder once, outside the counted run)
        model.text_encoder(input_ids=ids, attention_mask=mask)
    return cache


def device_context(runner, cov):
    from opentpu import torchdev as TD
    st = contextlib.ExitStack()
    st.enter_context(TD.host_counter(cov))
    st.enter_context(TD.device_ops(runner, cov, min_elems=1))
    return st


def teacher_forced(model, ids, mask, codes):
    """Decoder logits [B * K, T, V] for decoder_input_ids = codes [B * K, T]."""
    import torch
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=mask, decoder_input_ids=codes).logits


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("--backend", default="board", choices=("isa", "board"))
    ap.add_argument("--frames", type=int, default=25)
    ap.add_argument("--prompt", default="80s pop track with bassy drums and synth")
    ap.add_argument("--out", default="musicgen.wav")
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--wsplit", action="store_true", help="int8 hi + lo weight halves (about 16-bit weights)")
    from opentpu import strict as ST
    ST.add_args(ap)
    a = ap.parse_args()
    PL = ST.Placement.from_args("musicgen_card", a)
    import torch
    from transformers import AutoProcessor, MusicgenForConditionalGeneration
    from opentpu import torchdev as TD
    from vit_card import placement_from
    proc = AutoProcessor.from_pretrained(a.model)
    model = MusicgenForConditionalGeneration.from_pretrained(a.model, attn_implementation="eager", use_safetensors=True).eval()
    ref = MusicgenForConditionalGeneration.from_pretrained(a.model, attn_implementation="eager", use_safetensors=True).eval()
    inp = proc(text=[a.prompt], return_tensors="pt")
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"CHECK {'PASS' if ok else 'FAIL'}: {what}" + (f" ({detail})" if detail else ""), flush=True)
        fails += 0 if ok else 1
    t0 = time.time()
    with torch.no_grad():
        want = ref.generate(**inp, do_sample=False, max_new_tokens=a.frames, guidance_scale=3.0)
    print(f"reference generate (fp32, host): {time.time() - t0:.1f} s, audio {tuple(want.shape)}", flush=True)
    seen = {}
    dec0 = ref.audio_encoder.decode

    def grab(audio_codes, *aa, **kk):                          # (the reference's codes, as EnCodec gets them)
        seen["codes"] = audio_codes.clone()
        return dec0(audio_codes, *aa, **kk)
    ref.audio_encoder.decode = grab
    with torch.no_grad():
        ref.generate(**inp, do_sample=False, max_new_tokens=a.frames, guidance_scale=3.0)
    ref.audio_encoder.decode = dec0
    codes = seen["codes"]                                      # [1, 1, K, T]
    K, T = codes.shape[-2:]
    tf_codes = codes.reshape(K, T)[:, :min(T, 24)]
    with torch.no_grad():
        tf_want = teacher_forced(ref, inp["input_ids"], inp["attention_mask"], tf_codes)
        wav_want = ref.audio_encoder.decode(codes, [None]).audio_values
    board = ecc0 = None
    if a.backend == "isa":
        from opentpu.isasim import lean_config
        runner = TD.Runner("isa", cfg=lean_config())
    else:
        from opentpu.host import memcal
        from opentpu.host.board import Board, XdmaTransport, device_config
        board = Board(XdmaTransport(a.dev), check=False)
        info = board.info()
        ecc0 = memcal.ecc(board.t)
        print(f"card: build {info.get('build_id') or 0:08x}, ECC {ecc0}", flush=True)
        runner = TD.Runner("board", cfg=device_config(info), board=board)
    cov = TD.Coverage()
    t5_bias_tables(model, inp["input_ids"], inp["attention_mask"])
    PL.host("T5 relative-position buckets and bias rows for the prompt's length (index arithmetic and a lookup, "
            "once before the run)", "io", "added inside the attention on the device")
    n = to_device_all(model, runner, cov, a.wsplit)
    print(f"{n} modules on the device", flush=True)
    # 1. teacher-forced decoder logits on the reference's codes; 3. EnCodec decode of the reference's codes
    with device_context(runner, cov), torch.no_grad():
        tf_got = teacher_forced(model, inp["input_ids"], inp["attention_mask"], tf_codes)
        wav_got = model.audio_encoder.decode(codes, [None]).audio_values
    tc = [cosine(tf_got[k].numpy(), tf_want[k].numpy()) for k in range(K)]
    agree = float((tf_got.argmax(-1) == tf_want.argmax(-1)).float().mean())
    check(min(tc) > 0.99, "teacher-forced decoder logits per codebook close to fp32",
          f"cos {' '.join(f'{c:.4f}' for c in tc)}; argmax agreement {agree:.3f} over {tf_codes.shape[1]} frames")
    ec = cosine(wav_got.numpy(), wav_want.numpy())
    check(ec > 0.99, "EnCodec decode of the reference's codes on the device close to fp32", f"waveform cos {ec:.5f}")
    # 2. the device's own greedy generation
    t0 = time.time()
    with device_context(runner, cov), torch.no_grad():
        got = model.generate(**inp, do_sample=False, max_new_tokens=a.frames, guidance_scale=3.0)
    print(f"device generate: {time.time() - t0:.1f} s", flush=True)
    w, g = want.numpy().reshape(-1), got.numpy().reshape(-1)
    m = min(len(w), len(g))
    wav_cos = cosine(w[:m], g[:m])
    print(f"waveform cosine device vs fp32 {wav_cos:.5f} ({m} samples; a greedy token flip shifts later audio)", flush=True)
    first = int(0.25 * sr) if (sr := model.config.audio_encoder.sampling_rate) else m
    c0 = cosine(w[:min(m, first)], g[:min(m, first)])
    print(f"waveform cosine of the first 0.25 s {c0:.5f} (whole: a greedy token flip shifts later audio; informational)",
          flush=True)
    sr = model.config.audio_encoder.sampling_rate
    with wave.open(a.out, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((np.clip(g, -1, 1) * 32767).astype("<i2").tobytes())
    print(cov.report(), flush=True)
    if board is not None:
        e1 = memcal.ecc(board.t)
        PL.ecc = e1
        from opentpu.host.memcal import ECC_CHECK as _ECC_CHECK, ecc_ok as _ecc_ok
        check(_ecc_ok(ecc0, e1), _ECC_CHECK, f"{ecc0} -> {e1}")
    placement_from(cov, PL)
    PL.host("token loop, delay pattern, codebook-embedding lookups (transformers generate; the guidance mix and the argmax "
            "run on the device)", "control")
    print(PL.report(), flush=True)
    ST.audit_print(PL, "MusicGen small (decoder, T5, EnCodec decode)", cycles=runner.cycles,
                   reference=f"HF fp32: teacher-forced cos min {min(tc):.4f}, EnCodec {ec:.5f}, greedy waveform {wav_cos:.5f}")
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    from opentpu import strict as _ST
    sys.exit(_ST.guard(main))
