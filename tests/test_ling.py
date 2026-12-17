"""Ling 2.0 (opentpu/llm/ling.py) on LFM2's MoE engine. transformers has no native Ling, so the check is a
torch forward written here from the checkpoint's modeling_bailing_moe_v2.py (read, revision a810f641):
fused query_key_value, q / k RMSNorm before RoPE, RoPE on the first half of each head with that width's
frequencies, a sigmoid router + expert_bias limited to the best groups (the others -inf), the k best
renormalized (+1e-20) times routed_scaling_factor, an ungated shared expert, a dense first layer, an
untied head; against it lfm2.reference_logits on ling.Names, and the device against the emulation."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from opentpu.llm import ling as LG  # noqa: E402
from opentpu.llm.lfm2 import emulated_logits, reference_logits  # noqa: E402

CFG = dict(model_type="bailing_moe", hidden_size=256, intermediate_size=512, num_hidden_layers=3,
           num_attention_heads=8, num_key_value_heads=2, head_dim=64, vocab_size=1000, num_experts=16,
           num_experts_per_tok=4, moe_intermediate_size=128, num_shared_experts=1, n_group=4, topk_group=2,
           routed_scaling_factor=2.5, first_k_dense_replace=1, rope_theta=6e5, partial_rotary_factor=0.5,
           use_qk_norm=True, use_bias=False, use_qkv_bias=False, norm_topk_prob=True, score_function="sigmoid",
           moe_router_enable_expert_bias=True, tie_word_embeddings=False, rms_norm_eps=1e-6,
           num_nextn_predict_layers=0, bos_token_id=0, eos_token_id=1)


def _weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    c, W = CFG, {}
    H, d, nq, nkv = c["hidden_size"], c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
    E, F = c["num_experts"], c["moe_intermediate_size"]

    def r(*s, sc=0.06):
        return (sc * torch.randn(*s, generator=g)).numpy()

    def n(k):
        return (1 + 0.1 * torch.randn(k, generator=g)).numpy()
    W["model.word_embeddings.weight"] = r(c["vocab_size"], H, sc=0.5)
    W["lm_head.weight"] = r(c["vocab_size"], H)
    W["model.norm.weight"] = n(H)
    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}."
        W[p + "input_layernorm.weight"], W[p + "post_attention_layernorm.weight"] = n(H), n(H)
        W[p + "attention.query_key_value.weight"] = r((nq + 2 * nkv) * d, H)
        W[p + "attention.query_layernorm.weight"], W[p + "attention.key_layernorm.weight"] = n(d), n(d)
        W[p + "attention.dense.weight"] = r(H, nq * d)
        if i < c["first_k_dense_replace"]:
            I_ = c["intermediate_size"]
            W[p + "mlp.gate_proj.weight"], W[p + "mlp.up_proj.weight"] = r(I_, H), r(I_, H)
            W[p + "mlp.down_proj.weight"] = r(H, I_)
            continue
        W[p + "mlp.gate.weight"] = r(E, H, sc=0.1)
        W[p + "mlp.gate.expert_bias"] = r(E, sc=0.05)
        for e in range(E):
            q = f"{p}mlp.experts.{e}."
            W[q + "gate_proj.weight"], W[q + "up_proj.weight"], W[q + "down_proj.weight"] = \
                r(F, H), r(F, H), r(H, F)
        s = p + "mlp.shared_experts."
        W[s + "gate_proj.weight"], W[s + "up_proj.weight"], W[s + "down_proj.weight"] = r(F, H), r(F, H), r(H, F)
    return W


def _ling_torch(W, toks):
    """Ling 2.0's forward, as its modeling code computes it (fp32, causal, one sequence)."""
    c = CFG
    t = {k: torch.tensor(v) for k, v in W.items()}
    H, d, nq, nkv, eps = c["hidden_size"], c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"], \
        c["rms_norm_eps"]
    T = len(toks)

    def rms(x, w):
        return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))

    def rotate_half(x):
        a, b = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat([-b, a], -1)
    rd = int(d * c["partial_rotary_factor"])
    inv = 1.0 / (c["rope_theta"] ** (torch.arange(0, rd, 2).float() / rd))
    fr = torch.outer(torch.arange(T).float(), inv)
    emb = torch.cat([fr, fr], -1)
    cos, sin = emb.cos()[:, None], emb.sin()[:, None]

    def silu_mlp(x, p):
        return (torch.nn.functional.silu(x @ t[p + "gate_proj.weight"].T) * (x @ t[p + "up_proj.weight"].T)) \
            @ t[p + "down_proj.weight"].T
    x = t["model.word_embeddings.weight"][toks]
    mask = torch.full((T, T), float("-inf")).triu(1)
    for i in range(c["num_hidden_layers"]):
        p = f"model.layers.{i}."
        h = rms(x, t[p + "input_layernorm.weight"])
        qkv = (h @ t[p + "attention.query_key_value.weight"].T).view(T, nq + 2 * nkv, d)
        q, k, v = qkv.split([nq, nkv, nkv], dim=1)
        q, k = rms(q, t[p + "attention.query_layernorm.weight"]), rms(k, t[p + "attention.key_layernorm.weight"])
        q = torch.cat([q[..., :rd] * cos + rotate_half(q[..., :rd]) * sin, q[..., rd:]], -1)
        k = torch.cat([k[..., :rd] * cos + rotate_half(k[..., :rd]) * sin, k[..., rd:]], -1)
        k, v = k.repeat_interleave(nq // nkv, 1), v.repeat_interleave(nq // nkv, 1)
        a = torch.einsum("qhd,khd->hqk", q, k) / d ** 0.5 + mask
        o = torch.einsum("hqk,khd->qhd", a.softmax(-1), v).reshape(T, nq * d)
        x = x + o @ t[p + "attention.dense.weight"].T
        h = rms(x, t[p + "post_attention_layernorm.weight"])
        if i < c["first_k_dense_replace"]:
            x = x + silu_mlp(h, p + "mlp.")
            continue
        logits = h @ t[p + "mlp.gate.weight"].T
        scores = logits.sigmoid()
        sr = scores + t[p + "mlp.gate.expert_bias"]
        gs = sr.view(T, c["n_group"], -1).topk(2, dim=-1)[0].sum(-1)
        gi = gs.topk(c["topk_group"], dim=-1, sorted=False)[1]
        gm = torch.zeros_like(gs).scatter_(1, gi, 1)
        sm = gm.unsqueeze(-1).expand(T, c["n_group"], c["num_experts"] // c["n_group"]).reshape(T, -1)
        idx = sr.masked_fill(~sm.bool(), float("-inf")).topk(c["num_experts_per_tok"], dim=-1)[1]
        w = scores.gather(1, idx)
        w = w / (w.sum(-1, keepdim=True) + 1e-20) * c["routed_scaling_factor"]
        y = torch.zeros_like(h)
        for tt in range(T):
            for e, we in zip(idx[tt].tolist(), w[tt]):
                y[tt] += we * silu_mlp(h[tt], f"{p}mlp.experts.{e}.")
        x = x + y + silu_mlp(h, p + "mlp.shared_experts.")
    return (rms(x, t["model.norm.weight"]) @ t["lm_head.weight"].T).numpy()


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("ling")
    (d / "config.json").write_text(json.dumps(CFG))
    spec = LG.spec_from_hf(d)
    W = _weights()
    return W, LG.Names(W, spec), spec, d


def test_spec(tiny):
    _, _, spec, d = tiny
    assert spec.rope_dim == 32 and spec.qk_norm and not spec.gated and not spec.tied
    mo = spec.moe
    assert (mo.E, mo.k, mo.first, mo.shared, mo.shared_gate, mo.groups, mo.group_fill, mo.scale) == \
        (16, 4, 1, 128, False, (4, 2), -1.0, 2.5)
    from opentpu.llm import load_spec
    assert load_spec(d) == spec
    bad = dict(CFG, num_nextn_predict_layers=1)
    (d / "config.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        LG.spec_from_hf(d)
    (d / "config.json").write_text(json.dumps(CFG))


def test_reference_matches_the_modeling_code(tiny):
    W, N, spec, _ = tiny
    toks = [int(t) for t in np.random.default_rng(0).integers(2, 1000, 16)]
    want = _ling_torch(W, toks)
    got = reference_logits(spec, N, toks)
    assert np.abs(got - want).max() < 1e-4 * np.abs(want).max() + 1e-5


def test_device_follows_the_emulation(tiny):
    from opentpu.llm.qwen3 import Engine, device_config
    W, N, spec, _ = tiny
    toks = [int(t) for t in np.random.default_rng(1).integers(2, 1000, 12)]
    eng = Engine(spec, N, cap=256, cfg=device_config(spec, 256, S=1))
    dev = np.array([eng.step(t) for t in toks])
    emu = emulated_logits(spec, N, toks)
    ref = _ling_torch(W, toks)
    c = (dev * emu).sum(-1) / np.linalg.norm(dev, axis=-1) / np.linalg.norm(emu, axis=-1)
    c2 = (dev * ref).sum(-1) / np.linalg.norm(dev, axis=-1) / np.linalg.norm(ref, axis=-1)
    assert np.median(c) > 0.999 and c.min() > 0.99
    assert np.median(c2) > 0.995
