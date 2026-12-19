"""LFM3-Omni-2B text-to-speech end to end: text prompt -> speech frames -> 24 kHz audio, the networks on the device.

  python tools/lfm3_omni_speech.py MODEL_DIR [--text "..."] [--frames 40] [--backend board] [--whisper DIR]

The generation loop is LiquidAI's Lfm3OmniForConditionalGeneration._generate in its audio mode (modeling_lfm3_omni.py,
read, never imported or run: no trust_remote_code), written here for one prompt:
  the prompt (chat template, system "Perform TTS in American English using a female voice.") ends with <|audio_start|>;
  each step: the backbone's final-norm row h -> sample_audio_frame: the 12 codebooks revealed in 3 passes of 4 (a
  random order, torch.randperm, seeded the same on both sides), each pass the depth decoder's logits for the hidden
  codebooks, a pick per codebook (repetition penalty 1.2 over the last 64 frames of that codebook, then greedy: the
  README's audio_temperature 0.4 samples; greedy keeps the two sides comparable); a frame with the end code (2016)
  ends the speech; else the frame's input row = the sum of its 12 codebook embeddings -> the backbone's next step.
  The frames -> Liquid Codec (opentpu/liquid_codec.py) -> audio.
On the device: the 1.73B LFM3 backbone (resident Engine, Spec.hidden_out: the final-norm row read back each step), the
depth decoder (torchdev: depth_linear, the 3-layer bidirectional trunk, the 12 tied heads, the code embeddings as
one-hot MXU products), the repetition penalty's arithmetic and the greedy pick (VOP ARGMAX), the codec decoder
(torchdev). Host: tokenizer and chat template, the frame's codebook-embedding rows summed (a lookup), the MaskGIT order
and the penalty's factor rows (index data).
Checks against the same loop in fp32 on the host (transformers' native Lfm3Model / Lfm3 depth trunk with the
checkpoint's tensors), teacher forced on the reference's frames: per step the backbone row's cosine and the depth
decoder's pick agreement; free-running, the frames equal to the reference's before the first divergence; the
device audio transcribed by Whisper (host fp32, --whisper) against the prompt's words; ECC unchanged.
Evidence: PHYSICAL FPGA VERIFIED (board) or ISA SIMULATED (isa: slow for 1.73B)."""
from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
import time
import wave
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SYSTEM = "Perform TTS in American English using a female voice."


def cosine(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def prompt_ids(model_dir: str, text: str, start_id: int) -> list:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    tmpl = (Path(model_dir) / "chat_template.jinja").read_text()
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]
    s = tok.apply_chat_template(msgs, chat_template=tmpl, add_generation_prompt=True, tokenize=False)
    ids = tok(s, add_special_tokens=False)["input_ids"]
    return ids if ids[-1] == start_id else ids + [start_id]        # (generation_mode="audio")


def penalty_rows(hist, picks, V: int, p: float):
    """transformers' RepetitionPenaltyLogitsProcessor as two factor rows a codebook: the codes seen in its history get
    x / p where x > 0 and x * p where x < 0, i.e. relu(x) * A + (x - relu(x)) * B; A, B built on the host from the
    history's codes (index data, like a lookup), the arithmetic is torch's (on the device under torchdev.device_ops)."""
    import torch
    A, B = torch.ones((len(picks), V)), torch.ones((len(picks), V))
    for r, i in enumerate(picks):
        seen = sorted({int(c[i]) for c in hist})
        if seen:
            A[r, seen], B[r, seen] = 1.0 / p, p
    return A, B


class Recorder:
    """A depth decoder that keeps each call's inputs and logits (the device's, to score them against fp32 after)."""

    def __init__(self, depth):
        self.depth, self.calls = depth, []

    def __call__(self, h, codes, masked):
        y = self.depth(h, codes, masked)
        self.calls.append((h.clone(), codes.clone(), masked.clone(), y.detach().float().clone()))
        return y


def sample_frame(depth, h, order, hist, cfg, penalty: float) -> np.ndarray:
    """sample_audio_frame (greedy after the penalty): h [hidden] -> the 12 codes; depth(h [1, H], codes [1, 12] long,
    masked [1, 12] bool) -> logits [1, 12, V]. The penalty and the argmax are torch ops (the device's under
    device_ops: VOP ARGMAX)."""
    import torch
    nb, V = cfg["num_codebooks"], cfg["codebook_size"]
    codes = torch.zeros((1, nb), dtype=torch.long)
    revealed = torch.zeros((1, nb), dtype=torch.bool)
    hh = torch.from_numpy(np.ascontiguousarray(h, np.float32))[None]     # (from_numpy: no torch op, a view)
    start = 0
    for n in cfg["maskgit_schedule"]:
        pick = order[start:start + n]
        start += n
        with torch.no_grad():
            lg = depth(hh, codes, ~revealed)[0].float()[pick].contiguous()        # [n, V]
            A, B = penalty_rows(hist, pick, V, penalty)
            pos = torch.relu(lg)
            sc = pos * A + (lg - pos) * B
            got = torch.argmax(sc, dim=-1)
        for j, i in enumerate(pick):
            codes[0, i] = int(got[j])
        revealed[0, list(pick)] = True
    return codes[0].numpy()


class RefBackbone:
    """The fp32 backbone on the host: transformers' native Lfm3Model with the checkpoint's language model tensors and
    a DynamicCache; step(token or row) -> the final-norm row."""

    def __init__(self, model_dir: str, cfg: dict):
        import torch
        from transformers.cache_utils import DynamicCache
        from transformers.models.lfm3 import configuration_lfm3 as C3
        from transformers.models.lfm3 import modeling_lfm3 as M3
        from lfm3_omni_card import _cfg_dict, _load
        tc = dict(_cfg_dict(cfg["text_config"]))
        tc.setdefault("use_attention_gate", True)
        self.m = M3.Lfm3Model(C3.Lfm3Config(**tc)).float().eval()
        _load(model_dir, "model.", {"language_model.": self.m})
        self.cache = DynamicCache(config=self.m.config)
        self.pos = 0
        self.torch = torch

    def run(self, embeds):
        t = self.torch
        n = embeds.shape[0]
        with t.no_grad():
            out = self.m(inputs_embeds=embeds[None], past_key_values=self.cache, use_cache=True,
                         position_ids=t.arange(self.pos, self.pos + n)[None])
        self.pos += n
        return out.last_hidden_state[0, -1].float().numpy()

    def tokens(self, ids):
        with self.torch.no_grad():
            return self.run(self.m.embed_tokens(self.torch.tensor(ids)))

    def row(self, x):
        return self.run(self.torch.as_tensor(np.asarray(x, np.float32))[None])


def loop(first_h, step_row, depth, cb, cfg, frames: int, seed: int, penalty: float, window: int, forced=None):
    """The audio-mode loop from the prompt's last row: (codes [n, 12], rows h per step). forced: the frames to feed
    (teacher forcing: the picks are still made and returned, the inputs are forced's)."""
    import torch
    g = torch.Generator().manual_seed(seed)
    nb, V, eos = cfg["num_codebooks"], cfg["codebook_size"], cfg["audio_eos_code"]
    offs = np.arange(nb) * V
    hist, out, hs = deque(maxlen=window), [], [np.asarray(first_h)]
    h = first_h
    for t in range(frames):
        order = torch.randperm(nb, generator=g).tolist()
        c = sample_frame(depth, h, order, list(hist), cfg, penalty)
        out.append(c)
        feed = c if forced is None else forced[t]
        if forced is None and (c == eos).any():
            break
        if forced is not None and t + 1 >= len(forced):
            break
        hist.append(feed)
        h = step_row(cb[feed + offs].sum(0))
        hs.append(np.asarray(h))
    return np.stack(out), hs


def transcribe(whisper_dir: str, audio24: np.ndarray) -> str:
    import torch
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer
    a = np.interp(np.arange(int(len(audio24) * 16000 / 24000)) * 1.5, np.arange(len(audio24)), audio24).astype(np.float32)
    fe, tok = WhisperFeatureExtractor.from_pretrained(whisper_dir), WhisperTokenizer.from_pretrained(whisper_dir)
    m = WhisperForConditionalGeneration.from_pretrained(whisper_dir, torch_dtype=torch.float32).eval()
    f = fe(a, sampling_rate=16000, return_tensors="pt").input_features
    with torch.no_grad():
        ids = m.generate(f, max_new_tokens=96, language="en", task="transcribe")[0]
    return tok.decode(ids, skip_special_tokens=True).strip()


def words(s: str) -> list:
    return re.findall(r"[a-z']+", s.lower())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("--text", default="The quick brown fox jumps over the lazy dog.")
    ap.add_argument("--frames", type=int, default=60, help="speech frames at most (12.5 a second)")
    ap.add_argument("--tf-frames", type=int, default=12, help="teacher-forced frames compared step by step")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cap", type=int, default=256, help="the backbone's KV positions (prompt + frames)")
    ap.add_argument("--backend", default="board", choices=("isa", "board"))
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--whisper", default=None, help="Whisper model dir: transcribe the device's audio (host fp32, a check)")
    ap.add_argument("--out", default="omni_tts.wav")
    ap.add_argument("--reference-only", action="store_true", help="the host fp32 loop and its audio only (no card)")
    from opentpu import strict as ST
    ST.add_args(ap)
    a = ap.parse_args(argv)
    PL = ST.Placement.from_args("lfm3_omni_speech", a)
    import torch
    from opentpu import torchdev as TD
    from opentpu.liquid_codec import LiquidCodec, to_device as codec_to_device
    from lfm3_omni_card import build_depth
    from vit_card import placement_from
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"CHECK {'PASS' if ok else 'FAIL'}: {what}" + (f" ({detail})" if detail else ""), flush=True)
        fails += 0 if ok else 1
    cfg = json.loads((Path(a.model) / "config.json").read_text())
    gen = json.loads((Path(a.model) / "generation_config.json").read_text())
    penalty, window = float(gen.get("audio_repetition_penalty", 1.2)), int(gen.get("audio_repetition_window", 64))
    PL.host("tokenizer and chat template", "text")
    PL.host("MaskGIT order (seeded randperm) and the repetition penalty's factor rows from the codes seen", "io",
            "index data; the penalty's arithmetic and the argmax run on the device")
    PL.host("a frame's 12 codebook-embedding rows summed (a table lookup)", "io", "the next step's input row")
    PL.host("fp32 reference loop, codec and Whisper (checks)", "check", "not part of the run")
    ids = prompt_ids(a.model, a.text, cfg["audio_start_token_id"])
    print(f"prompt {len(ids)} tokens; text {a.text!r}", flush=True)
    from safetensors import safe_open
    with safe_open(str(Path(a.model) / "model.safetensors"), "pt") as f:
        cb = f.get_tensor("model.codebook_embedding.weight").float().numpy()
    depth_ref = build_depth(a.model, cfg)
    codec = LiquidCodec(str(Path(a.model) / "audio_tokenizer"))
    # ---- the reference: fp32 on the host
    t0 = time.time()
    ref = RefBackbone(a.model, cfg)
    h0 = ref.tokens(ids)
    codes_ref, hs_ref = loop(h0, ref.row, depth_ref, cb, cfg, a.frames, a.seed, penalty, window)
    n_ref = len(codes_ref) - int((codes_ref[-1] == cfg["audio_eos_code"]).any())
    with torch.no_grad():
        wav_ref = codec.decode(torch.as_tensor(codes_ref[:n_ref].T[None])).numpy()[0] if n_ref else np.zeros(0, np.float32)
    print(f"reference (fp32, host) {time.time() - t0:.1f} s: {n_ref} frames ({n_ref / 12.5:.2f} s)"
          f"{', ended' if n_ref < len(codes_ref) else ', no end code'}", flush=True)
    said = transcribe(a.whisper, wav_ref) if (a.whisper and n_ref) else None
    if said is not None:
        print(f"reference audio, Whisper: {said!r}", flush=True)
    if a.reference_only:
        with wave.open(a.out, "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(24000)
            w.writeframes((np.clip(wav_ref, -1, 1) * 32767).astype("<i2").tobytes())
        return 0
    del ref
    # ---- the device
    from opentpu.llm import lfm3 as L3
    from opentpu.llm.qwen3 import Engine
    from lfm3_vl_card import STWeights
    spec = L3.Spec.from_hf(a.model)
    W = STWeights(Path(a.model) / "model.safetensors")
    board = ecc0 = None
    if a.backend == "board":
        from opentpu.host import memcal
        from opentpu.host.board import Board, BoardBackend, XdmaTransport, device_config
        board = Board(XdmaTransport(a.dev), check=False)
        info = board.info()
        ecc0 = memcal.ecc(board.t)
        print(f"card: build {info.get('build_id') or 0:08x}, ECC {ecc0}", flush=True)
        cfgd = device_config(info)

        def backend(c, imgs):
            return BoardBackend(c, imgs, transport=board.t, model="lfm3-omni-2b")   # (one transport: one device lock)
        ekw = dict(cfg=cfgd, backend=backend)
    else:
        from opentpu.isasim import board_config
        cfgd = board_config(DRAM_BYTES=1 << 32)
        ekw = dict(cfg=cfgd)
    from opentpu import waits as WT

    def engine():
        return Engine(L3.device_spec(spec, hidden_out=True), L3.DeviceWeights(W, spec.prefix), resident=True,
                      cap=a.cap, rows=1, **ekw)
    t0 = time.time()
    e = engine()
    # the torchdev calls (depth decoder, codec) above the engine's image and program area: one card, two users
    img = e.image.nbytes if hasattr(e.image, "nbytes") else 0
    base = -(-(img + WT.area(cfgd.IMEM_WORDS, cfgd.SEQ_WC) + (16 << 20)) // (1 << 20)) * (1 << 20)
    print(f"backbone engine {time.time() - t0:.1f} s: image {img / 2**20:.0f} MiB; torchdev calls from "
          f"{base / 2**20:.0f} MiB", flush=True)
    runner = TD.Runner("board" if board is not None else "isa", cfg=cfgd, board=board, base=base)
    cov = TD.Coverage()
    depth_dev = build_depth(a.model, cfg)
    TD.to_device(depth_dev, runner, cov, rows=True, embeds=True)
    TD.hf_attention(depth_dev, TD.DeviceAttention(runner, cov, 1, 1))
    codec_to_device(codec, runner, cov)
    restore = TD.patch_lfm_causal_conv(runner, cov)

    def fresh(e):                       # the engine's program is no longer in IMEM after a torchdev call
        b = getattr(e, "backend", None)
        if b is not None and hasattr(b, "_resident"):
            b._resident = None

    def dev_step(e):
        def f(x):
            fresh(e)
            e.step(0, x=x)
            return e.hidden()
        return f
    with contextlib.ExitStack() as st, torch.no_grad():
        st.enter_context(TD.host_counter(cov))
        st.enter_context(TD.device_ops(runner, cov, min_elems=1))
        # 1. teacher forced on the reference's frames
        for t in ids:
            e.step(t)
        h = e.hidden()
        tf = codes_ref[:max(1, min(a.tf_frames, n_ref))]
        t0 = time.time()
        rec = Recorder(depth_dev)
        codes_tf, hs_tf = loop(h, dev_step(e), rec, cb, cfg, len(tf), a.seed, penalty, window, forced=tf)
        dt_tf = time.time() - t0
        hc = [cosine(x, y) for x, y in zip(hs_tf, hs_ref)]
        agree = float((codes_tf == codes_ref[:len(codes_tf)]).mean())
        check(min(hc) > 0.99, "backbone final-norm rows on the device close to fp32 (teacher forced)",
              f"cos min {min(hc):.4f} mean {np.mean(hc):.4f} over {len(hc)} rows")
        tf_calls = rec.calls
        # 2. free running: the same engine from position 0 again
        e = engine()
        for t in ids:
            e.step(t)
        t0 = time.time()
        codes_dev, _ = loop(e.hidden(), dev_step(e), depth_dev, cb, cfg, a.frames, a.seed, penalty, window)
        dt = time.time() - t0
        n_dev = len(codes_dev) - int((codes_dev[-1] == cfg["audio_eos_code"]).any())
        same = next((i for i in range(min(len(codes_dev), len(codes_ref)))
                     if not np.array_equal(codes_dev[i], codes_ref[i])), min(len(codes_dev), len(codes_ref)))
        wav = codec.decode(torch.from_numpy(np.ascontiguousarray(codes_dev[:n_dev].T[None]))).numpy()[0] if n_dev else np.zeros(0, np.float32)
    restore()
    with torch.no_grad():                     # the depth decoder alone: fp32 on the device's own inputs of each call
        dc = [cosine(y.numpy(), depth_ref(hh, cc, mm).float().numpy()) for hh, cc, mm, y in tf_calls]
    check(min(dc) > 0.99, "depth decoder logits on the device close to fp32 on the same inputs (teacher forced)",
          f"cos min {min(dc):.4f} mean {np.mean(dc):.4f} over {len(dc)} passes; picks equal to the fp32 loop's "
          f"{agree:.3f} of {codes_tf.size} (greedy over 2017 codes: near ties flip); {dt_tf / len(codes_tf):.2f} s a frame")
    print(f"device: {n_dev} frames ({n_dev / 12.5:.2f} s of speech) in {dt:.1f} s; frames equal to fp32's before the "
          f"first difference {same}", flush=True)
    check(n_dev > 0 and n_dev < a.frames, "the device's speech ends with the end code", f"{n_dev} frames")
    with wave.open(a.out, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(24000)
        w.writeframes((np.clip(wav, -1, 1) * 32767).astype("<i2").tobytes())
    if a.whisper and n_dev:
        heard = transcribe(a.whisper, wav)
        want, got = words(a.text), words(heard)
        hit = sum(1 for x in want if x in got) / max(len(want), 1)
        print(f"device audio, Whisper: {heard!r}", flush=True)
        check(hit >= 0.8, "Whisper hears the prompt's words in the device's speech", f"{hit:.2f} of {len(want)} words")
    print(cov.report(), flush=True)
    placement_from(cov, PL)
    PL.device("LFM3 backbone (resident engine, final-norm row out)", len(ids) + n_dev)
    if board is not None:
        from opentpu.host import memcal
        e1 = memcal.ecc(board.t)
        PL.ecc = e1
        from opentpu.host.memcal import ECC_CHECK as _ECC_CHECK, ecc_ok as _ecc_ok
        check(_ecc_ok(ecc0, e1), _ECC_CHECK, f"{ecc0} -> {e1}")
    print(PL.report(), flush=True)
    ST.audit_print(PL, "LFM3-Omni-2B TTS (text -> speech)", cycles=runner.cycles,
                   reference=f"own fp32 loop: rows cos min {min(hc):.4f}, picks {agree:.3f}, free-run equal frames {same}")
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    from opentpu import strict as _ST
    sys.exit(_ST.guard(main))
