"""Whisper (openai/whisper-large-v3-turbo: 32 encoder layers, 4 decoder layers, 1280 wide) on the device through
torchdev: speech in, its transcript out, the encoder and the decoder's every step on the device.

  python tools/whisper_card.py MODEL_DIR --audio speech.wav [--backend isa|board] [--new 64]

Where the work runs:
  host    the WAV read and its resampling to 16 kHz, the log-mel features (WhisperFeatureExtractor, numpy:
          an STFT and a mel filter bank), the tokenizer, the greedy loop's bookkeeping (transformers' generate)
  device  the two Conv1d + GELU of the encoder stem, the encoder's 32 layers (LayerNorm, attention, GELU MLP),
          the decoder's embeddings, self- and cross-attention, MLPs and LM head at every step (torchdev:
          nn.Linear / Conv1d / Embedding / LayerNorm / activations / attention as device kernels)
Checks against transformers' native WhisperForConditionalGeneration in fp32 on the host (the same checkpoint):
the encoder output's cosine, the transcript's tokens (how many agree from the start), and ECC unchanged
(else NOT TRUSTED). Evidence: ISA SIMULATED (--backend isa) or PHYSICAL FPGA VERIFIED (board)."""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def read_wav(path, rate: int = 16000) -> np.ndarray:
    """A PCM WAV (8 / 16 / 32-bit, any channels) as float32 mono at `rate` (linear resampling)."""
    with wave.open(str(path)) as w:
        n, ch, sw, sr = w.getnframes(), w.getnchannels(), w.getsampwidth(), w.getframerate()
        raw = w.readframes(n)
    dt = {1: np.uint8, 2: np.int16, 4: np.int32}[sw]
    a = np.frombuffer(raw, dt).astype(np.float32)
    a = (a - 128) / 128 if sw == 1 else a / float(np.iinfo(dt).max)
    a = a.reshape(-1, ch).mean(1)
    if sr != rate:
        t = np.arange(int(len(a) * rate / sr)) * (sr / rate)
        a = np.interp(t, np.arange(len(a)), a).astype(np.float32)
    return a


def cosine(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def encoder_graph(a, m, feat, runner, board, cov):
    """The encoder as one resident graph: built, compiled, its image written, one chained run, the output read."""
    import torch
    from opentpu import resident as RS
    from opentpu.whisper_graph import Encoder
    t0 = time.time()
    sd = {k: v.detach().numpy() for k, v in m.state_dict().items() if k.startswith("model.encoder.")}
    e = Encoder(runner.cfg, sd, wsplit=a.wsplit, frames=int(feat.shape[2]))
    words = RS.compile_words(runner.cfg, e.g.ops)
    img = e.g.image()
    e.put(img, feat[0].numpy())
    t1 = time.time()
    print(f"encoder graph: {len(e.g.ops)} programs, {sum(len(w) for w in words) // 8} instructions, image "
          f"{len(img) / 2**20:.0f} MiB (weights {'int8 hi + lo' if a.wsplit else 'int8'}); built and compiled in "
          f"{t1 - t0:.1f} s", flush=True)
    if board is None:
        out, n = RS.run_isa(runner.cfg, e.g.compile(), img)
        y = e.read(out)
    else:
        board.write(0, img)
        at = -(-(len(img) + (1 << 20)) // 4096) * 4096
        if a.profile_encoder:
            from opentpu.profile import profile_graph
            profile_graph(e.g, board, at, trace=a.trace_op or (), limit=a.profile_encoder)
            raise SystemExit(0)
        ch = RS.ChainPlan(board, None, at, words=words)
        t2 = time.time()
        st = ch.run(board, timeout=1200.0)
        t3 = time.time()
        khz = board.info().get("core_khz") or 133333
        o = e.out
        buf = np.zeros(o.addr + o.nbytes, np.uint8)
        buf[o.addr:] = board.read(o.addr, o.nbytes)
        y = e.g.read(buf, o)
        print(f"TIMING encoder graph: image write {t2 - t1:.1f} s, chained run {t3 - t2:.1f} s ({ch.stats['runs']} "
              f"segment(s)), card busy {st['cycles'] / khz / 1e3:.1f} s = {100 * st['cycles'] / khz / 1e3 / max(t3 - t2, 1e-9):.0f} % "
              f"of the run, {e.macs / 1e12:.2f} TMAC = {e.macs / (st['cycles'] / khz / 1e3) / 1e9:.0f} GMAC/s", flush=True)
    cov.add("device", "encoder graph (resident: convs, layer norms, attention, MLPs)", e.macs)
    encoder_graph.last = e
    return torch.from_numpy(np.ascontiguousarray(y, np.float32))[None]


def decoder_graph(a, m, e, runner, board, cov, prompt, max_new):
    """Greedy decoding with the decoder as resident graphs on the card: the prep (cross K / V) once, then a step
    graph a token (only its own attention programs compiled again), the token's embedding row written by the host,
    the argmax read back. Returns the ids (prompt included, the end token if reached)."""
    from opentpu import resident as RS
    from opentpu.whisper_graph import Decoder
    cfg = runner.cfg
    sd = {k: np.ascontiguousarray(v.detach().numpy(), np.float32) for k, v in m.state_dict().items()
          if k.startswith("model.decoder.")}
    gc = m.generation_config
    sup, bsup = list(gc.suppress_tokens or []), list(gc.begin_suppress_tokens or [])
    eos = gc.eos_token_id if isinstance(gc.eos_token_id, int) else gc.eos_token_id[0]
    base = -(-e.g.top // 4096) * 4096
    RS.Graph.qcache = {}
    cache = {}

    def words_of(g):
        keys = [(id(k), repr(sorted(x.items(), key=lambda kv: kv[0]))) for _, k, x in g.ops]
        todo = [i for i, k in enumerate(keys) if k not in cache]
        if todo:
            for i, w in zip(todo, RS.compile_words(cfg, [g.ops[i] for i in todo])):
                cache[keys[i]] = w
        return [cache[k] for k in keys]
    t0 = time.time()
    kw = dict(suppress=sup, begin_suppress=bsup, wsplit=a.wsplit,
              bucket=a.decode_bucket or None)   # (the prep's allocation as the steps': any bucket allocates the same)
    dp = Decoder(cfg, sd, e.out, base, 0, mode="prep", **kw)
    board.write(base, dp.image())
    at = -(-(dp.g.top + (1 << 20)) // 4096) * 4096
    st = RS.ChainPlan(board, None, at, words=words_of(dp.g)).run(board)
    cyc = st["cycles"]
    t1 = time.time()
    emb = sd["model.decoder.embed_tokens.weight"]
    ids, t = list(prompt), 0
    split = {"graph": 0.0, "compile": 0.0, "chain": 0.0, "run": 0.0}
    plans, last = {}, None                  # bucket mode: (bucket, first) -> (graph, chain plan), built once
    pos_tab = sd["model.decoder.embed_positions.weight"]
    B = a.decode_bucket
    while t < len(ids) and t < 448:
        s0 = time.time()
        first = t == len(prompt) - 1
        if B:
            key = (min(448, (t // B + 1) * B), first)
            if key not in plans:
                ds = Decoder(cfg, sd, e.out, base, t, first=first, **{**kw, "bucket": key[0]})
                s1 = time.time()
                wd = words_of(ds.g)
                s2 = time.time()
                plans[key] = (ds, RS.ChainPlan(board, None, at, words=wd))
                s3 = time.time()
            else:
                s1 = s2 = s3 = time.time()
            ds, cp = plans[key]
            board.write(ds.tok.addr, np.ascontiguousarray(emb[ids[t]], np.float32).view(np.uint8))
            for adr, b in ds.step_inputs(t, pos_tab):
                board.write(adr, b)
            if cp is not last:              # (the plans share the chain area: another's slots written there)
                cp.written = False
                last = cp
        else:
            ds = Decoder(cfg, sd, e.out, base, t, first=first, **kw)
            board.write(ds.tok.addr, np.ascontiguousarray(emb[ids[t]], np.float32).view(np.uint8))
            s1 = time.time()
            wd = words_of(ds.g)
            s2 = time.time()
            cp = RS.ChainPlan(board, None, at, words=wd)
            s3 = time.time()
        st = cp.run(board)
        s4 = time.time()
        for k, v in zip(split, (s1 - s0, s2 - s1, s3 - s2, s4 - s3)):
            split[k] += v
        cyc += st["cycles"]
        if t >= len(prompt) - 1:
            nxt = int(board.read(ds.am.addr, 8).view(np.float32)[1])
            ids.append(nxt)
            if nxt == eos or len(ids) - len(prompt) >= max_new:
                break
        t += 1
    t2 = time.time()
    khz = board.info().get("core_khz") or 133333
    n = len(ids) - len(prompt)
    print(f"TIMING decoder graphs: prep {t1 - t0:.1f} s; {t + 1} steps in {t2 - t1:.1f} s ({(t2 - t1) / max(t + 1, 1) * 1e3:.0f} ms a step), "
          f"card busy {cyc / khz / 1e3:.1f} s; {n} tokens generated; a step's host time: "
          + ", ".join(f"{k} {v / max(t + 1, 1) * 1e3:.0f} ms" for k, v in split.items()), flush=True)
    V, d = emb.shape
    cov.add("device", "decoder graphs (resident: cross K / V, self / cross attention, MLPs, logits, argmax)",
            int((t + 1) * (dp.layers * (8 * d * d + 2 * d * 5120) + V * d)))
    return ids


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--backend", default="board", choices=("isa", "board"))
    ap.add_argument("--new", type=int, default=64, help="the transcript's tokens at most")
    ap.add_argument("--language", default="en")
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--wsplit", action="store_true", help="int8 hi + lo weight halves (about 16-bit weights)")
    ap.add_argument("--graph-decoder", action="store_true",
                    help="with --graph (board): the decoder as resident graphs too (opentpu/whisper_graph.Decoder: the "
                         "cross K / V once, a step graph a token, the argmax on the device); not transformers' generate")
    ap.add_argument("--profile-encoder", type=int, default=0, metavar="N",
                    help="--graph on the card: the encoder graph's first N programs launched one by one, cycles by "
                         "op kind (resident.Graph.profile), then stop")
    ap.add_argument("--trace-op", action="append", help="with --profile-encoder: trace the ops whose name holds this")
    ap.add_argument("--decode-bucket", type=int, default=64,
                    help="--graph-decoder: one step graph for every position of a bucket of this many (compiled once a "
                         "bucket; the cache row by RLD, the keys past t masked); 0: a graph each step")
    ap.add_argument("--graph", action="store_true",
                    help="the encoder as one resident graph (opentpu/whisper_graph.py: one chained run), the decoder "
                         "through torchdev as before")
    ap.add_argument("--profile-layers", type=int, default=0,
                    help="timing only: the encoder's first N layers on the device under cProfile, the Runner's "
                         "compile / device / bytes split and the top host functions; no checks")
    ap.add_argument("--error-layers", type=int, default=0,
                    help="accuracy only: every encoder layer up to N fed the fp32 model's own input, the device's "
                         "output and its parts (norms, attention, MLP) against an fp32 copy; no checks")
    from opentpu import strict as ST
    ST.add_args(ap)
    a = ap.parse_args(argv)
    if a.backend == "board":
        from opentpu import progcache as _pc
        _pc.default_on()           # (a model's programs compiled once: ~/otpu-cache)
    PL = ST.Placement.from_args("whisper_card", a)
    import torch
    from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer
    from opentpu import torchdev as TD
    from vit_card import placement_from
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"CHECK {'PASS' if ok else 'FAIL'}: {what}" + (f" ({detail})" if detail else ""), flush=True)
        fails += 0 if ok else 1

    PL.host("WAV read, resampling to 16 kHz, log-mel features (WhisperFeatureExtractor)", "io",
            "input preparation before the encoder")
    PL.host("tokenizer", "text")
    PL.host("the greedy loop's bookkeeping (transformers generate; its argmax runs on the device: VOP ARGMAX)", "control")
    PL.host("fp32 reference model (a check)", "check", "not part of the run")
    fe = WhisperFeatureExtractor.from_pretrained(a.model)
    tok = WhisperTokenizer.from_pretrained(a.model)
    audio = read_wav(a.audio)
    feat = fe(audio, sampling_rate=16000, return_tensors="pt").input_features.float()
    print(f"audio {len(audio) / 16000:.2f} s -> features {tuple(feat.shape)}", flush=True)
    m = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float32).eval()
    gen = dict(max_new_tokens=a.new, do_sample=False, num_beams=1, language=a.language, task="transcribe")
    t0 = time.time()
    with torch.no_grad():
        enc_ref = m.model.encoder(feat).last_hidden_state.clone()
        ids_ref = m.generate(feat, **gen)[0].tolist()
    print(f"reference (fp32, host) {time.time() - t0:.1f} s: {tok.decode(ids_ref, skip_special_tokens=True)!r}",
          flush=True)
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
    moved = TD.to_device(m, runner, cov, rows=True, wsplit=a.wsplit, embeds=True)
    TD.hf_attention(m, TD.DeviceAttention(runner, cov, 1, 1))
    tl = [time.time()]

    def progress(mod, inp, out, i=[0]):                 # (one line a layer: where a slow run is)
        i[0] += 1
        print(f"   encoder layer {i[0]}: {time.time() - tl[0]:.1f} s", flush=True)
        tl[0] = time.time()
    for layer in m.model.encoder.layers:
        layer.register_forward_hook(progress)
    print(f"{moved} modules on the device (weights {'int8 hi + lo' if a.wsplit else 'int8'})", flush=True)
    if a.error_layers:
        mref = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float32).eval()
        parts = ("self_attn_layer_norm", "self_attn", "final_layer_norm", "fc1", "fc2")
        got, want = {}, {}

        def keep(store, name):
            def hook(mod, inp, out):
                store[name] = (out[0] if isinstance(out, tuple) else out).detach().float().clone()
            return hook
        for i in range(a.error_layers):
            for pn in parts:
                getattr(m.model.encoder.layers[i], pn).register_forward_hook(keep(got, (i, pn)))
                getattr(mref.model.encoder.layers[i], pn).register_forward_hook(keep(want, (i, pn)))
        er = mref.model.encoder
        with torch.no_grad():
            x = torch.nn.functional.gelu(er.conv2(torch.nn.functional.gelu(er.conv1(feat)))).permute(0, 2, 1) \
                + er.embed_positions.weight[:1500]
        for i in range(a.error_layers):
            with torch.no_grad():
                yr = er.layers[i](x, None)
                yr = yr[0] if isinstance(yr, tuple) else yr
            with contextlib.ExitStack() as st, torch.no_grad():
                st.enter_context(TD.host_counter(cov))
                st.enter_context(TD.device_ops(runner, cov, min_elems=1))
                yd = m.model.encoder.layers[i](x, None)
                yd = yd[0] if isinstance(yd, tuple) else yd
            line = " ".join(f"{pn} {cosine(got[i, pn].numpy(), want[i, pn].numpy()):.5f}" for pn in parts)
            print(f"layer {i}: out {cosine(yd.numpy(), yr.numpy()):.5f} (|x| max {float(x.abs().max()):.0f}); {line}",
                  flush=True)
            x = yr
        with contextlib.ExitStack() as st, torch.no_grad():         # the stem and the final LayerNorm, each fed fp32's input
            st.enter_context(TD.host_counter(cov))
            st.enter_context(TD.device_ops(runner, cov, min_elems=1))
            ed = m.model.encoder
            sd = torch.nn.functional.gelu(ed.conv2(torch.nn.functional.gelu(ed.conv1(feat)))).permute(0, 2, 1)
            nd = ed.layer_norm(x)
        with torch.no_grad():
            sr = torch.nn.functional.gelu(er.conv2(torch.nn.functional.gelu(er.conv1(feat)))).permute(0, 2, 1)
            nr = er.layer_norm(x)
        print(f"stem (conv1, conv2, GELU) {cosine(sd.numpy(), sr.numpy()):.5f}; final layer_norm {cosine(nd.numpy(), nr.numpy()):.5f}"
              f" (its input |x| max {float(x.abs().max()):.0f})", flush=True)
        return 0
    if a.profile_layers:
        import cProfile
        import pstats
        enc_m = m.model.encoder
        x = torch.nn.functional.gelu(enc_m.conv1(feat))
        x = torch.nn.functional.gelu(enc_m.conv2(x)).permute(0, 2, 1) + enc_m.embed_positions.weight[:1500]
        pr = cProfile.Profile()
        with contextlib.ExitStack() as st, torch.no_grad():
            st.enter_context(TD.host_counter(cov))
            st.enter_context(TD.device_ops(runner, cov, min_elems=1))
            for i, layer in enumerate(enc_m.layers[:a.profile_layers]):
                t0 = time.time()
                pr.enable()
                y = layer(x, None)
                x = y[0] if isinstance(y, tuple) else y
                pr.disable()
                print(f"layer {i}: {time.time() - t0:.1f} s", flush=True)
        print(f"runner: compile {runner.compile_s:.1f} s, device (incl. transfers) {runner.device_s:.1f} s, "
              f"{runner.call_bytes / 1e9:.2f} GB in calls, {dict(runner.stats)}", flush=True)
        pstats.Stats(pr).sort_stats("cumulative").print_stats(30)
        pstats.Stats(pr).sort_stats("tottime").print_stats(20)
        return 0
    with contextlib.ExitStack() as st, torch.no_grad():
        st.enter_context(TD.host_counter(cov))
        st.enter_context(TD.device_ops(runner, cov, min_elems=1))
        t0 = tl[0] = time.time()
        if a.graph:
            enc = encoder_graph(a, m, feat, runner, board, cov)
        else:
            enc = m.model.encoder(feat).last_hidden_state
        t_enc = time.time() - t0
        t0 = time.time()
        from transformers.modeling_outputs import BaseModelOutput
        if a.graph_decoder:
            if board is None or not a.graph:
                raise SystemExit("--graph-decoder: with --graph on the card")
            tok.set_prefix_tokens(language=a.language, task="transcribe", predict_timestamps=False)
            prompt = list(tok.prefix_tokens)          # <|startoftranscript|><|en|><|transcribe|><|notimestamps|>
            ids = decoder_graph(a, m, encoder_graph.last, runner, board, cov, prompt, a.new)
            if ids_ref[:len(prompt)] != prompt:       # (transformers 5's generate returns the ids after the prompt)
                ids = ids[len(prompt):]
            print(f"prompt {prompt}; device ids {ids}; fp32 ids {ids_ref}", flush=True)
        else:
            ids = m.generate(encoder_outputs=BaseModelOutput(last_hidden_state=enc), **gen)[0].tolist()   # (the device's encoder output, once)
        t_gen = time.time() - t0
    # The 30 s window past the speech is padding whose encoder rows drift even between fp32 and bf16 on the host
    # (large-v3-turbo, a 4.7 s phrase: bf16 vs fp32 cos 0.968 over the window): the check is over the speech's rows
    # (50 a second), the whole window printed.
    n = min(enc.shape[1], int(np.ceil(len(audio) / 16000 * 50)) + 1)
    c, cw = cosine(enc[:, :n], enc_ref[:, :n]), cosine(enc, enc_ref)
    with torch.no_grad():
        bref = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16).eval()
        eb = bref.model.encoder(feat.bfloat16()).last_hidden_state.float()
        del bref
    cb, cbw = cosine(eb[:, :n], enc_ref[:, :n]), cosine(eb, enc_ref)
    check(c > 0.98, "encoder output on the device close to fp32 over the speech's rows",
          f"cos {c:.5f} over {n} rows (bf16 on the host: {cb:.5f}); whole window {cw:.5f} (bf16 {cbw:.5f}); {t_enc:.1f} s")
    text, text_ref = tok.decode(ids, skip_special_tokens=True), tok.decode(ids_ref, skip_special_tokens=True)
    agree = next((i for i, (x, y) in enumerate(zip(ids, ids_ref)) if x != y), min(len(ids), len(ids_ref)))
    print(f"transcript (device): {text!r}\ntranscript (fp32):   {text_ref!r}", flush=True)
    check(ids == ids_ref or agree >= min(len(ids_ref), 12),
          "the transcript's tokens agree with the fp32 model's (all, or the first 12 at least)",
          f"{agree} of {len(ids_ref)} agree; generate {t_gen:.1f} s")
    print(cov.report(), flush=True)
    placement_from(cov, PL)
    if board is not None:
        from opentpu.host import memcal
        e1 = memcal.ecc(board.t)
        PL.ecc = e1
        from opentpu.host.memcal import ECC_CHECK as _ECC_CHECK, ecc_ok as _ecc_ok
        check(_ecc_ok(ecc0, e1), _ECC_CHECK, f"{ecc0} -> {e1}")
    print(PL.report(), flush=True)
    ST.audit_print(PL, f"Whisper {Path(a.model).name} (speech -> transcript)", cycles=runner.cycles,
                   reference="transformers native WhisperForConditionalGeneration, fp32")
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    from opentpu import strict as _ST
    sys.exit(_ST.guard(main))
