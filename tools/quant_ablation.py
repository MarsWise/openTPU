"""Where a model loses accuracy to openTPU's int8 quantization, on the host's CPU (no card).

Claude, 2026-12-02. Qwen2-Math-1.5B and DeepSeek-R1-Distill-Qwen-1.5B ran on the card with the
prompt's logits at cosine 0.95-0.998 to fp32 (Qwen2.5-Coder-1.5B, the same architecture: >= 0.999).
This runs, for the same prompt:
  device   qwen3.emulated_logits: every quantization point the device has (its rounding aside);
           close to the card's numbers = the loss is quantization, not a kernel bug
  simple   the same points in a plain model of them (int8 per row: weights, K and V per token;
           the MM inputs as the device's QACT), then with each one turned off alone and each one alone,
so the point that costs the accuracy shows. Also each layer's largest |k| and |k bias|.
  python tools/quant_ablation.py MODEL_DIR [--prompt TEXT]"""
import argparse
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
PROMPT = "The capital of France is"
POINTS = ("w", "act", "k", "v")


def q8(x, axis=-1):
    """Symmetric int8 per row (the last axis), dequantized."""
    a = np.abs(x).max(axis=axis, keepdims=True)
    s = np.where(a == 0, 1, a / 127)
    return np.clip(np.rint(x / s), -127, 127) * s


def simple(spec, W, tokens, on: set, stats=None):
    """The fp32 reference (qwen3.reference_logits) with int8 at the points in `on`."""
    from opentpu.llm.qwen3 import rope_tables
    tokens = list(tokens)
    T, d, G = len(tokens), spec.head_dim, spec.n_q // spec.n_kv
    cache = {}

    def w(n):
        if "w" not in on:
            return W[n]
        if n not in cache:
            cache.clear()                   # (one matrix at a time: the host's memory)
            cache[n] = q8(np.asarray(W[n], np.float32)).astype(np.float32)
        return cache[n]

    from opentpu import quant as QU     # the device's MM-input quantizer (QACT: a row scale and
    act = ((lambda v: np.asarray(QU.fake_act(np.asarray(v, np.float64), 128)).view(np.ndarray)  # offsets per D/4)
            .astype(np.float32)) if "act" in on else (lambda v: v))
    x = W["model.embed_tokens.weight"][tokens].astype(np.float32)

    def norm(v, g):
        return (v / np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + spec.eps)) * g
    cs = [rope_tables(spec, p) for p in range(T)]
    cos = np.stack([c for c, _ in cs])[:, None, :]
    sin = np.stack([s for _, s in cs])[:, None, :]

    def rot(v):
        h, rd = spec.rope_dim // 2, spec.rope_dim
        v1, v2 = v[..., :h], v[..., h:rd]
        return np.concatenate([v1 * cos - v2 * sin, v2 * cos + v1 * sin, v[..., rd:]], axis=-1)
    mask = np.triu(np.full((T, T), -np.inf, np.float32), 1)
    bias_on = getattr(spec, "qkv_bias", False)
    for i in range(spec.layers):
        p = f"model.layers.{i}."
        h = act(norm(x, W[p + "input_layernorm.weight"]))
        b = (lambda n: W[p + f"self_attn.{n}_proj.bias"]) if bias_on else (lambda n: 0)
        q = (h @ w(p + "self_attn.q_proj.weight").T + b("q")).reshape(T, spec.n_q, d)
        k = (h @ w(p + "self_attn.k_proj.weight").T + b("k")).reshape(T, spec.n_kv, d)
        v = (h @ w(p + "self_attn.v_proj.weight").T + b("v")).reshape(T, spec.n_kv, d)
        if spec.qk_norm:
            q = norm(q, W[p + "self_attn.q_norm.weight"])
            k = norm(k, W[p + "self_attn.k_norm.weight"])
        if i not in spec.nope:
            q, k = rot(q), rot(k)
        if stats is not None:
            stats.append((i, float(np.abs(k).max()), float(np.median(np.abs(k))),
                          float(np.abs(b("k")).max()) if bias_on else 0.0, float(np.abs(x).max())))
        if "k" in on:
            k = q8(k)
        if "v" in on:
            v = q8(v)
        if "act" in on:
            q = q8(q)
        o = np.zeros((T, spec.n_q, d), np.float32)
        for hq in range(spec.n_q):
            s = q[:, hq] @ k[:, hq // G].T / math.sqrt(d) + mask
            s = np.exp(s - s.max(axis=1, keepdims=True))
            o[:, hq] = (s / s.sum(axis=1, keepdims=True)) @ v[:, hq // G]
        x = x + act(o.reshape(T, -1)) @ w(p + "self_attn.o_proj.weight").T
        h = act(norm(x, W[p + "post_attention_layernorm.weight"]))
        g = h @ w(p + "mlp.gate_proj.weight").T
        u = h @ w(p + "mlp.up_proj.weight").T
        with np.errstate(over="ignore"):
            x = x + act((g / (1 + np.exp(-g))) * u) @ w(p + "mlp.down_proj.weight").T
    x = act(norm(x, W["model.norm.weight"]))
    return x @ w("model.embed_tokens.weight" if spec.tied else "lm_head.weight").T


def cos_rows(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return [float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30)) for x, y in zip(a, b)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--device", action="store_true",
                    help="also qwen3.emulated_logits (float64 copies of every weight: ~8 bytes a parameter of memory)")
    a = ap.parse_args(argv)
    import tokenizers
    from opentpu.llm import load_spec
    from opentpu.llm import qwen3 as Q3
    spec, W = load_spec(a.model), Q3.load_weights(a.model)
    tok = tokenizers.Tokenizer.from_file(os.path.join(a.model, "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    ids = tok.encode(a.prompt).ids
    print(f"{a.model}: {type(spec).__name__}, {spec.layers} layers, d {spec.head_dim}, "
          f"q/kv {spec.n_q}/{spec.n_kv}, biases {getattr(spec, 'qkv_bias', False)}; {len(ids)} tokens")
    ref = Q3.reference_logits(spec, W, ids)

    def show(name, lg):
        c = cos_rows(ref, lg)
        same = int(np.argmax(lg[-1]) == np.argmax(ref[-1]))
        print(f"  {name:28s} cosine min {min(c):.5f}  rows {' '.join(f'{x:.4f}' for x in c)}  next token same: {same}",
              flush=True)
    from opentpu.llm import smoothqk
    S = smoothqk.Smoothed(spec, W)
    if a.device:
        show("device (emulated_logits)", Q3.emulated_logits(spec, W, ids))
        show("device, q/k smoothed", Q3.emulated_logits(spec, S, ids))
    show("simple: all int8, q/k smoothed", simple(spec, S, ids, set(POINTS)))
    show("simple: k only, q/k smoothed", simple(spec, S, ids, {"k"}))
    print("  " + S.report())
    st = []
    show("simple: all int8", simple(spec, W, ids, set(POINTS), st))
    for p in POINTS:
        show(f"simple: all but {p}", simple(spec, W, ids, set(POINTS) - {p}))
    for p in POINTS:
        show(f"simple: {p} only", simple(spec, W, ids, {p}))
    print("  per layer: max |k| (after RoPE), median |k|, max |k bias|, max |x|")
    for i, km, kmed, kb, xm in st:
        print(f"    layer {i:2d}: {km:9.2f} {kmed:7.3f} {kb:9.2f} {xm:10.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
