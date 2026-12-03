"""opentpu/llm/smoothqk.py: q/k channel scaling leaves the model's scores unchanged and gives the
int8 K cache its precision back on a Qwen2-like layer with a 500 k bias in one channel pair."""
import numpy as np
import pytest

from opentpu.llm import qwen3 as Q3
from opentpu.llm import smoothqk as SQ


def _model(outlier=500.0, seed=0):
    rng = np.random.default_rng(seed)
    H, nq, nkv, d, F, V, L = 256, 4, 2, 128, 512, 300, 2
    spec = Q3.Spec(vocab=V, hidden=H, layers=L, n_q=nq, n_kv=nkv, head_dim=d, ffn=F,
                   theta=1e6, eps=1e-6, tied=True, qk_norm=False, qkv_bias=True)
    W = {"model.embed_tokens.weight": rng.standard_normal((V, H)).astype(np.float32),
         "model.norm.weight": np.ones(H, np.float32)}
    for i in range(L):
        p = f"model.layers.{i}."
        W[p + "input_layernorm.weight"] = np.ones(H, np.float32)
        W[p + "post_attention_layernorm.weight"] = np.ones(H, np.float32)
        for n, (o, k) in {"q": (nq * d, H), "k": (nkv * d, H), "v": (nkv * d, H)}.items():
            W[p + f"self_attn.{n}_proj.weight"] = (rng.standard_normal((o, k)) / np.sqrt(k)).astype(np.float32)
            W[p + f"self_attn.{n}_proj.bias"] = (0.3 * rng.standard_normal(o)).astype(np.float32)
        W[p + "self_attn.k_proj.bias"][[5, 5 + 64]] = outlier    # one RoPE pair of kv head 0
        W[p + "self_attn.o_proj.weight"] = (rng.standard_normal((H, nq * d)) / np.sqrt(nq * d)).astype(np.float32)
        W[p + "mlp.gate_proj.weight"] = (rng.standard_normal((F, H)) / np.sqrt(H)).astype(np.float32)
        W[p + "mlp.up_proj.weight"] = (rng.standard_normal((F, H)) / np.sqrt(H)).astype(np.float32)
        W[p + "mlp.down_proj.weight"] = (rng.standard_normal((H, F)) / np.sqrt(F)).astype(np.float32)
    return spec, W


def _cos(a, b):
    return min(float(x @ y / np.linalg.norm(x) / np.linalg.norm(y)) for x, y in zip(a, b))


def test_wanted_only_for_biased_models_without_qk_norm(monkeypatch):
    spec, _ = _model()
    monkeypatch.delenv("OTPU_QK_SMOOTH", raising=False)
    assert SQ.wanted(spec)
    monkeypatch.setenv("OTPU_QK_SMOOTH", "0")
    assert not SQ.wanted(spec)
    monkeypatch.delenv("OTPU_QK_SMOOTH")
    import dataclasses
    assert not SQ.wanted(dataclasses.replace(spec, qkv_bias=False))
    assert not SQ.wanted(dataclasses.replace(spec, qk_norm=True))


def test_factors_pair_rope_channels_and_target_the_outlier():
    spec, W = _model()
    a = SQ.factors(spec, W, 0)
    assert a.shape == (2, 128) and (a >= 1).all() and (a <= SQ.AMAX).all()
    assert np.array_equal(a[:, :64], a[:, 64:])
    assert a[0, 5] > 8 and a[0, 5] == a.max()


def test_scores_and_logits_unchanged_in_fp32():
    spec, W = _model()
    ids = [3, 17, 42, 9, 100, 7]
    ref = Q3.reference_logits(spec, W, ids)
    sm = Q3.reference_logits(spec, SQ.Smoothed(spec, W), ids)
    assert np.allclose(ref, sm, rtol=1e-4, atol=1e-4 * np.abs(ref).max())


def test_int8_k_cache_precision_back():
    spec, W = _model()
    ids = [3, 17, 42, 9, 100, 7, 55, 1]
    ref = Q3.reference_logits(spec, W, ids)
    plain = _cos(ref, Q3.emulated_logits(spec, W, ids))
    smooth = _cos(ref, Q3.emulated_logits(spec, SQ.Smoothed(spec, W), ids))
    assert plain < 0.95 and smooth > 0.997, (plain, smooth)   # (no outlier: 0.9998)
