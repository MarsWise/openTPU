"""Kokoro-82M v1.0 text to speech with every model operation on the device (opentpu/kokoro_graph.py):
graph A (PL-BERT, the duration and text encoders, the durations), then graph B (alignment,
F0 / N, decoder, SineGen with VOP RAND noise, STFT, generator, iSTFT) -> a 24 kHz WAV.

    python tools/kokoro_card.py --weights models/kokoro --config config.json [--isa]
        [--phonemes "həlˈO wˈɜɹld"] [--voice af_heart] [--seed 1234] [--out kokoro.wav] [--ref]

The host: phonemes -> ids, the voice row, the durations read and rounded (graph B's shape),
the seed. --ref: the float reference (tools/kokoro/ref, hexgrad's modules, on the host CPU: a
check, not part of the run) given the device's noise: the stages' cosines, the waveform's and
the log-mel spectrogram's (the waveform's phase follows F0 closely: a few Hz apart shift it,
so the log-mel is the audio's measure). Nothing is loaded into the FPGA. Prints CHECK lines."""
from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def logmel(a, n_fft=1024, hop=256, n_mels=80, sr=24000):
    a = np.asarray(a, np.float64)
    w = np.hanning(n_fft + 1)[:-1]
    fr = np.stack([a[i:i + n_fft] * w for i in range(0, len(a) - n_fft, hop)])
    S = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    mel = lambda h: 2595 * np.log10(1 + h / 700)                 # noqa: E731
    pts = 700 * (10 ** (np.linspace(mel(0), mel(sr / 2), n_mels + 2) / 2595) - 1)
    fb = np.zeros((n_mels, len(f)))
    for k in range(n_mels):
        lo, c, hi = pts[k], pts[k + 1], pts[k + 2]
        fb[k] = np.clip(np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c)), 0, None)
    return np.log(S @ fb.T + 1e-5)


def cos(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def write_wav(path, x, sr=24000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(np.asarray(x), -1, 1) * 32767).astype("<i2").tobytes())


class IsaRunner:
    def __init__(self, cfg):
        self.cfg, self.img = cfg, None

    def write(self, img):
        self.img = img

    def write_at(self, at, a):
        v = np.ascontiguousarray(a).view(np.uint8).reshape(-1)
        if at + v.size > len(self.img):
            self.img = np.concatenate([self.img, np.zeros(at + v.size - len(self.img), np.uint8)])
        self.img[at:at + v.size] = v

    def run(self, progs, top):
        from opentpu import resident as RG
        if len(self.img) < top:
            self.img = np.concatenate([self.img, np.zeros(top - len(self.img), np.uint8)])
        t0 = time.time()
        self.img, n = RG.run_isa(self.cfg, progs, self.img)
        return {"instructions": n, "run_s": round(time.time() - t0, 1)}

    def read(self, g, t):
        return g.read(self.img, t)


class BoardRunner:
    def __init__(self, board):
        self.b = board

    def write(self, img):
        self.b.write(0, img)

    def write_at(self, at, a):
        self.b.write(at, np.ascontiguousarray(a).view(np.uint8).reshape(-1))

    profile = False

    @staticmethod
    def at(top):
        return -(-(top + (1 << 20)) // 4096) * 4096

    def plan(self, cfg, ops, top):
        """The ops compiled on every core and prepared as one chained run (ChainPlan)."""
        from opentpu import resident as RG
        return RG.ChainPlan(self.b, None, self.at(top), words=RG.compile_words(cfg, ops))

    def run_plan(self, plan):
        return {**plan.stats, **plan.run(self.b)}

    def run(self, progs, top):
        from opentpu import resident as RG
        at = self.at(top)
        if self.profile:                       # each program on its own: its cycles
            rows = RG.profile_board(self.b, progs, at)
            print(RG.profile_table(rows), flush=True)
            print(RG.profile_fit(progs, rows), flush=True)
            return {"programs": len(rows), "cycles": sum(c for _, c in rows), "profiled": True}
        return RG.run_board_chained(self.b, progs, at)

    def read(self, g, t):
        n = t.nbytes
        raw = self.b.read(t.addr, n).view(np.float32)
        rs = t.rs
        return np.stack([raw[(t.pad + r) * rs:(t.pad + r) * rs + t.C] for r in range(t.L)])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", default=str(ROOT / "models/kokoro"),
                    help="tools/kokoro/convert.py's output: kokoro-v1_0.safetensors, <voice>.safetensors")
    ap.add_argument("--config", required=True, help="the checkpoint's config.json (the vocabulary)")
    ap.add_argument("--phonemes", default="həlˈO wˈɜɹld")
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="kokoro.wav")
    ap.add_argument("--isa", action="store_true")
    ap.add_argument("--profile", action="store_true",
                    help="on the card: each program run on its own, cycles by op family")
    ap.add_argument("--compile-only", action="store_true",
                    help="graph A run (its durations shape B), graph B compiled, not run")
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--ref", action="store_true", help="compare with the float reference")
    ap.add_argument("--no-cache", action="store_true",
                    help="build and compile anew, keep nothing (else: resident.PlanCache)")
    from opentpu import strict as ST
    ST.add_args(ap)
    a = ap.parse_args()
    PL = ST.Placement.from_args("kokoro_card", a)
    PL.host("phonemes to ids (the phoneme table), the voice row", "text")
    PL.host("graph A's durations rounded to integer frames (KG.round_durations)", "control",
            "integer rounding of ~N scalars between the two graphs")
    PL.host("seed value", "control")
    if a.ref:
        PL.host("float reference (--ref)", "check", "not part of the run")
    from safetensors.numpy import load_file
    from opentpu import kokoro_graph as KG
    from opentpu import resident as RG
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"CHECK {'PASS' if ok else 'FAIL'}: {what}" + (f" ({detail})" if detail else ""),
              flush=True)
        fails += 0 if ok else 1

    cfgj = json.loads(Path(a.config).read_text(encoding="utf-8"))
    W = load_file(str(Path(a.weights) / "kokoro-v1_0.safetensors"))
    pack = load_file(str(Path(a.weights) / f"{a.voice}.safetensors"))[a.voice]
    ids = KG.ids_of(cfgj["vocab"], a.phonemes)
    style = pack[len(ids) - 3].reshape(-1)              # KPipeline: the row for the phonemes
    ecc0 = None
    if a.isa:
        from opentpu.isasim import lean_config          # the card's configuration
        cfg = lean_config(DRAM_BYTES=1 << 31)
        run = IsaRunner(cfg)
    else:
        from opentpu.host import memcal
        from opentpu.host.board import Board, XdmaTransport, device_config
        board = Board(XdmaTransport(a.dev), check=False)
        info = board.info()
        cfg = device_config(info)
        for need in ("TFN", "VCMP", "VRAND"):
            if not getattr(cfg, need, False):
                raise SystemExit(f"the bitstream has no {need}")
        ecc0 = memcal.ecc(board.t)
        print(f"card: build {info.get('build_id') or 0:08x}, ECC {ecc0}", flush=True)
        run = BoardRunner(board)
        run.profile = a.profile
    cached = isinstance(run, BoardRunner) and not a.profile and not a.compile_only \
        and not a.no_cache
    if cached:
        from opentpu.target import arch_hash
        cache = RG.PlanCache("kokoro")
        key_a = cache.key("A", 1, arch_hash(cfg), info.get("build_id"), cfg.DRAM_BYTES,
                          tuple(int(i) for i in ids), a.voice, style.tobytes(),
                          RG.files_id(Path(a.weights) / "kokoro-v1_0.safetensors",
                                      Path(a.weights) / f"{a.voice}.safetensors"),
                          RG.source_hash(__file__))
    g = kk = None

    def build_a(compile_: bool):
        nonlocal g, kk
        g = RG.Graph(cfg)
        kk = KG.Kokoro(W, cfgj)
        d = kk.build_a(g, ids, style)
        return d

    t0 = time.time()
    hit_a = cache.load(key_a) if cached else None
    if hit_a is not None:
        img, dur, na_top = RG.dense_image(hit_a["img"]), hit_a["dur"], hit_a["top"]
        plan_a = RG.ChainPlan.from_parts(hit_a["parts"], hit_a["at"], hit_a["stats"])
        print(f"graph A: plan cache hit ({len(ids)} ids) in {time.time() - t0:.1f} s", flush=True)
    else:
        dur = build_a(True)
        na = len(g.ops)
        img = g.image(-(-g.top // 4096) * 4096)
        g.put(img, kk.ref_s, style)
        na_top = g.top
        if cached:
            plan_a = run.plan(cfg, g.ops, g.top)
            cache.save(key_a, {"img": RG.sparse_image(img), "dur": dur, "top": na_top,
                               "parts": plan_a.parts, "at": plan_a.at, "stats": plan_a.stats})
        else:
            pa = g.compile()
        print(f"graph A: {len(ids)} ids, {na} programs, compiled in {time.time() - t0:.1f} s",
              flush=True)
    t_all = time.time()
    run.write(img)
    sa = run.run_plan(plan_a) if cached else run.run(pa, na_top)
    frames = KG.round_durations(run.read(g, dur))
    print(f"graph A ran: {sa}; frames {int(frames.sum())} ({frames.tolist()})", flush=True)
    t0 = time.time()
    a_top = -(-na_top // 4096) * 4096
    hit_b = None
    if cached:
        key_b = cache.key("B", key_a, tuple(int(f) for f in frames))
        hit_b = cache.load(key_b)
    if hit_b is not None:
        consts_b, top_b, seed_t, audio_t = hit_b["consts"], hit_b["top"], hit_b["seed"], \
            hit_b["audio"]
        t_b = hit_b["t"]
        plan_b = RG.ChainPlan.from_parts(hit_b["parts"], hit_b["at"], hit_b["stats"])
        print(f"graph B: plan cache hit in {time.time() - t0:.1f} s", flush=True)
    else:
        if g is None:                   # (A from the cache: its graph again, not compiled)
            build_a(False)
        na = len(g.ops)
        na_consts = len(g.consts)
        audio_t = kk.build_b(g, frames)
        consts_b, top_b, seed_t = g.consts[na_consts:], g.top, kk.seed
        t_b = {k: kk.t[k] for k in ("noise", "F0", "N")}
        if cached:
            plan_b = run.plan(cfg, g.ops[na:], g.top)
            cache.save(key_b, {"consts": consts_b, "top": top_b, "seed": seed_t, "t": t_b,
                               "audio": audio_t, "parts": plan_b.parts, "at": plan_b.at,
                               "stats": plan_b.stats})
            nb = len(g.ops) - na
        else:
            pb = g.compile(g.ops[na:])
            nb = len(pb)
        print(f"graph B: {nb} programs, compiled in {time.time() - t0:.1f} s, DRAM top "
              f"{top_b / 2**20:.0f} MiB", flush=True)
        if a.compile_only:
            print("RESULT: PASS (compiled; not run)", flush=True)
            return 0
    # graph B's arena zero (its tensors' pad rows are read as zeros), then its constants
    run.write_at(a_top, np.zeros(-(-top_b // 4096) * 4096 - a_top, np.uint8))
    for at, arr in consts_b:
        run.write_at(at, arr)
    run.write_at(seed_t.addr + 4 * seed_t.pad, np.array([a.seed], np.uint32))
    sb = run.run_plan(plan_b) if cached else run.run(pb, top_b)
    audio = run.read(g, audio_t).reshape(-1)
    wall = time.time() - t_all
    write_wav(a.out, audio)
    secs = len(audio) / 24000
    print(f"graph B ran: {sb}", flush=True)
    # the two graphs' programs are device compute: the audit counts them (it read 0 operators and failed before)
    PL.device("graph A programs (kokoro_graph)", int(sa.get("programs", 0)))
    PL.device("graph B programs (kokoro_graph)", int(sb.get("programs", 0)))
    check(bool(np.isfinite(audio).all()) and float(np.abs(audio).max()) > 1e-3,
          f"{secs:.2f} s of audio, finite and not silent", f"peak {float(np.abs(audio).max()):.3f}; "
          f"{a.out}; wall {wall:.1f} s with the host's writes, real-time factor "
          f"{wall / secs:.2f}")
    if a.ref:
        import torch
        from kokoro.ref import KRef
        m = KRef.load(Path(a.weights) / "kokoro-v1_0.safetensors", a.config)
        noise = run.read(g, t_b["noise"])
        out = m.forward_parts(ids, torch.as_tensor(style),
                              noise={"sine": noise, "rand_ini": np.zeros(9, np.float32)})
        check(out["pred_dur"].tolist() == frames.tolist(), "durations are the reference's",
              f"{frames.tolist()}")
        for k, lim in (("F0", 0.999), ("N", 0.999)):
            c = cos(run.read(g, t_b[k]), out[k].numpy())
            check(c > lim, f"{k} curve cosine to the reference > {lim}", f"{c:.5f}")
        b = out["audio"].numpy()
        L = min(len(b), len(audio))
        A, B = logmel(audio[:L]), logmel(b[:L])
        c = cos(A - A.mean(), B - B.mean())
        check(c > 0.98, "log-mel spectrogram cosine to the reference > 0.98",
              f"{c:.4f}; mean |d log mel| {np.abs(A - B).mean():.3f}; waveform cosine "
              f"{cos(audio[:L], b[:L]):.3f} (phase: F0 a few Hz apart)")
        write_wav(Path(a.out).with_suffix(".ref.wav"), b)
    if ecc0 is not None:
        from opentpu.host import memcal
        e1 = memcal.ecc(board.t)
        from opentpu.host.memcal import ECC_CHECK as _ECC_CHECK, ecc_ok as _ecc_ok
        check(_ecc_ok(ecc0, e1), _ECC_CHECK, f"{ecc0} -> {e1}")
    print(PL.report(), flush=True)
    ST.audit_print(PL, "Kokoro 82M", ecc=(e1 if ecc0 is not None else None),
                   cycles=int(sa.get("cycles", 0)) + int(sb.get("cycles", 0)),
                   reference="float reference (--ref): durations, F0, N, log-mel" if a.ref else "NOT RUN")
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    from opentpu import strict as _ST
    sys.exit(_ST.guard(main))
