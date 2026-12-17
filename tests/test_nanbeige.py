"""Nanbeige 4.3 (model_type "nanbeige") on Ouro's looped stack (ouro_dev.Spec.from_nanbeige): plain Llama
layers run num_loops times, each loop its own KV cache, model.norm after every loop. transformers has no
native Nanbeige: the check is a torch forward written here from modeling_nanbeige.py (read, revision
2840e39d), against ouro_dev.reference_logits, and the device (ISA) against that."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from opentpu.isasim import Config  # noqa: E402
from opentpu.llm import load_spec  # noqa: E402
from opentpu.llm import ouro_dev as O  # noqa: E402
from opentpu.llm.qwen3 import Engine  # noqa: E402

CFG = dict(model_type="nanbeige", hidden_size=256, intermediate_size=512, num_hidden_layers=2,
           num_attention_heads=4, num_key_value_heads=1, head_dim=64, vocab_size=512, num_loops=2,
           rope_theta=1.2e8, rms_norm_eps=1e-5, tie_word_embeddings=False, attention_bias=False,
           hidden_act="silu", skip_loop_final_norm=False, loop_loss_weights=[], bos_token_id=1,
           eos_token_id=2, rope_scaling=None)


def _weights(seed=0):
    rng = np.random.default_rng(seed)
    c = CFG
    H, d, F = c["hidden_size"], c["head_dim"], c["intermediate_size"]
    nq, nkv = c["num_attention_heads"], c["num_key_value_heads"]
    W = {"model.embed_tokens.weight": rng.normal(0, 1, (c["vocab_size"], H)).astype(np.float32),
         "lm_head.weight": rng.normal(0, .05, (c["vocab_size"], H)).astype(np.float32),
         "model.norm.weight": rng.uniform(.8, 1.2, H).astype(np.float32)}
    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}."
        for n in ("input_layernorm", "post_attention_layernorm"):
            W[p + n + ".weight"] = rng.uniform(.5, 1.5, H).astype(np.float32)
        for n, shape in (("self_attn.q_proj", (nq * d, H)), ("self_attn.k_proj", (nkv * d, H)),
                         ("self_attn.v_proj", (nkv * d, H)), ("self_attn.o_proj", (H, nq * d)),
                         ("mlp.gate_proj", (F, H)), ("mlp.up_proj", (F, H)), ("mlp.down_proj", (H, F))):
            W[p + n + ".weight"] = rng.normal(0, 1 / np.sqrt(shape[1]), shape).astype(np.float32)
    return W


def _nanbeige_torch(W, toks):
    """modeling_nanbeige.py's forward (eager attention, the loops' own caches: a full causal
    forward per loop), fp32."""
    c = CFG
    t = {k: torch.tensor(v) for k, v in W.items()}
    H, d, nq, nkv, eps = c["hidden_size"], c["head_dim"], c["num_attention_heads"], \
        c["num_key_value_heads"], c["rms_norm_eps"]
    T = len(toks)

    def rms(x, w):
        return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))

    def rotate_half(x):
        return torch.cat([-x[..., d // 2:], x[..., :d // 2]], -1)
    inv = 1.0 / (c["rope_theta"] ** (torch.arange(0, d, 2).float() / d))
    fr = torch.outer(torch.arange(T).float(), inv)
    emb = torch.cat([fr, fr], -1)
    cos, sin = emb.cos()[:, None], emb.sin()[:, None]
    mask = torch.full((T, T), float("-inf")).triu(1)
    x = t["model.embed_tokens.weight"][toks]
    for _ in range(c["num_loops"]):
        for i in range(c["num_hidden_layers"]):
            p = f"model.layers.{i}."
            h = rms(x, t[p + "input_layernorm.weight"])
            q = (h @ t[p + "self_attn.q_proj.weight"].T).view(T, nq, d)
            k = (h @ t[p + "self_attn.k_proj.weight"].T).view(T, nkv, d)
            v = (h @ t[p + "self_attn.v_proj.weight"].T).view(T, nkv, d)
            q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
            k, v = k.repeat_interleave(nq // nkv, 1), v.repeat_interleave(nq // nkv, 1)
            a = (torch.einsum("qhd,khd->hqk", q, k) * d ** -0.5 + mask).softmax(-1)
            x = x + torch.einsum("hqk,khd->qhd", a, v).reshape(T, nq * d) @ t[p + "self_attn.o_proj.weight"].T
            h = rms(x, t[p + "post_attention_layernorm.weight"])
            x = x + (torch.nn.functional.silu(h @ t[p + "mlp.gate_proj.weight"].T)
                     * (h @ t[p + "mlp.up_proj.weight"].T)) @ t[p + "mlp.down_proj.weight"].T
        x = rms(x, t["model.norm.weight"])
    return (x @ t["lm_head.weight"].T).numpy()


def test_spec_and_reference(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps(CFG))
    spec = load_spec(tmp_path)
    assert isinstance(spec, O.Spec) and spec.steps == 2 and not spec.sandwich and not spec.qk_norm
    W = _weights()
    toks = [1, 7, 33, 100, 5, 9]
    want = _nanbeige_torch(W, toks)
    got = O.reference_logits(spec, W, toks)
    assert np.abs(got - want).max() < 1e-4 * np.abs(want).max() + 1e-5
    (tmp_path / "config.json").write_text(json.dumps(dict(CFG, skip_loop_final_norm=True)))
    with pytest.raises(ValueError):
        load_spec(tmp_path)


@pytest.mark.parametrize("resident", [False, True])
def test_device_follows_the_reference(tmp_path, monkeypatch, resident):
    for key in ("OTPU_IMG_CACHE", "OTPU_IMAGE_CACHE", "OTPU_PROG_CACHE"):
        monkeypatch.setenv(key, "0")
    (tmp_path / "config.json").write_text(json.dumps(CFG))
    spec = load_spec(tmp_path)
    W = _weights(1)
    toks = [1, 7, 33, 100, 5]
    ref = _nanbeige_torch(W, toks)
    eng = Engine(spec, W, cap=256, cfg=Config(D=128, MCOLS=4, ACT_ROWS=8, DRAM_BYTES=32 << 20),
                 resident=resident, pipeline=False, rows=1)
    dev = np.stack([np.asarray(eng.step(t)).reshape(-1) for t in toks])
    cos = (dev * ref).sum(1) / np.linalg.norm(dev, axis=1) / np.linalg.norm(ref, axis=1)
    assert cos.min() > 0.99, cos
