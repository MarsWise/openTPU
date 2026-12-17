"""DeepSeek-V3's group-limited routing (MoESpec.groups; MiniCPM5-MoE, Ling 2.0): moe.route against
transformers' own router, and the card's choice (moe.limit_groups in moe_ffn) against the route
on a tiny LFM2-MoE with grouped experts."""
import dataclasses

import numpy as np
import pytest

from opentpu.llm import moe as MO

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def test_route_matches_transformers_router():
    R = pytest.importorskip("transformers.models.minicpm5_moe.modeling_minicpm5_moe")
    C = pytest.importorskip("transformers.models.minicpm5_moe.configuration_minicpm5_moe")
    torch.manual_seed(0)
    cfg = C.MiniCPM5MoeConfig(hidden_size=64, n_routed_experts=32, num_experts_per_tok=6,
                              n_group=8, topk_group=3, norm_topk_prob=True, routed_scaling_factor=2.5)
    r = R.MiniCPM5MoeTopkRouter(cfg).float().eval()
    with torch.no_grad():
        r.weight.normal_(0, 0.3)
        r.e_score_correction_bias.normal_(0, 0.05)
    mo = MO.MoESpec(E=32, k=6, ffn=64, groups=(8, 3), scale=2.5)
    x = torch.randn(64, 64)
    with torch.no_grad():
        lg, w, idx = r(x)
    bias = r.e_score_correction_bias.numpy().astype(np.float64)
    for t in range(64):
        ids, wt = MO.route(lg[t].numpy(), bias, mo)
        order = {int(i): float(v) for i, v in zip(idx[t], w[t])}
        assert set(ids) == set(order)
        assert np.allclose([order[i] for i in ids], wt, rtol=1e-4)
    # without the group limit the choice differs on some tokens (the limit is in effect)
    free = dataclasses.replace(mo, groups=())
    assert any(set(MO.route(lg[t].numpy(), bias, free)[0]) != set(idx[t].tolist()) for t in range(64))


def test_groups_validated():
    with pytest.raises(ValueError):
        MO.MoESpec(E=32, k=6, ffn=64, groups=(8, 3), rule="softmax")
    with pytest.raises(ValueError):
        MO.MoESpec(E=30, k=2, ffn=64, groups=(8, 3))
    with pytest.raises(ValueError):
        MO.MoESpec(E=32, k=16, ffn=64, groups=(8, 3))       # 3 groups of 4 hold 12 < 16


def test_card_routes_by_groups():
    """A tiny LFM2-MoE (16 experts in 4 groups of 4, the 2 best groups, k 4): the card's choices
    in the first MoE layer are the route's (emulated) where the scores are apart, and the logits
    follow the quantized emulation."""
    from opentpu.llm.lfm2 import Spec, emulated_logits
    from opentpu.llm.qwen3 import Engine, device_config
    KINDS = ("conv", "attn", "conv", "attn")
    E, K, F = 16, 4, 128
    torch.manual_seed(1)
    hc = transformers.Lfm2MoeConfig(
        hidden_size=256, num_hidden_layers=len(KINDS), num_attention_heads=4, num_key_value_heads=2,
        intermediate_size=512, moe_intermediate_size=F, num_experts=E, num_experts_per_tok=K,
        num_dense_layers=1, vocab_size=1000, norm_eps=1e-5,
        layer_types=["full_attention" if k == "attn" else "conv" for k in KINDS], conv_L_cache=3,
        conv_bias=False, tie_word_embeddings=True, max_position_embeddings=4096,
        rope_parameters={"rope_type": "default", "rope_theta": 1e6})
    m = transformers.Lfm2MoeForCausalLM(hc).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n:
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif "experts" in n or "gate" in n:
                p.copy_(0.08 * torch.randn_like(p))
        for mod in m.modules():
            if hasattr(mod, "expert_bias"):
                mod.expert_bias.copy_(0.05 * torch.randn_like(mod.expert_bias))
    W = {}
    for k, v in m.state_dict().items():
        v = v.float().numpy()
        if k.endswith("experts.gate_up_proj"):
            p = k[:-len("gate_up_proj")]
            for e in range(E):
                W[f"{p}{e}.w1.weight"], W[f"{p}{e}.w3.weight"] = v[e, :F], v[e, F:]
        elif k.endswith("experts.down_proj"):
            p = k[:-len("down_proj")]
            for e in range(E):
                W[f"{p}{e}.w2.weight"] = v[e]
        else:
            W[k] = v
    spec = Spec(256, KINDS, 4, 2, 64, 512, 1000,
                moe=MO.MoESpec(E=E, k=K, ffn=F, first=1, groups=(4, 2), scale=2.0))
    toks = [int(t) for t in np.random.default_rng(2).integers(0, 1000, 12)]
    cfg = device_config(spec, 256, S=1)
    eng = Engine(spec, W, cap=256, cfg=cfg)
    eng.server.history = []
    dev = np.array([eng.step(t) for t in toks])
    routes = []
    emu = emulated_logits(spec, W, toks, routes=routes)
    c = (dev * emu).sum(-1) / np.linalg.norm(dev, axis=-1) / np.linalg.norm(emu, axis=-1)
    assert np.median(c) > 0.999
    moe_layers = len(KINDS) - 1
    card, checked = eng.server.history, 0
    for t, layer, ids, margin in routes:
        if layer == 1 and margin > 1e-3 and t * moe_layers < len(card):
            assert sorted(card[t * moe_layers]) == sorted(ids), (t, card[t * moe_layers], ids, margin)
            checked += 1
    assert checked >= len(toks) - 3
    # the groups are in effect: a route without them differs somewhere
    free = dataclasses.replace(spec, moe=dataclasses.replace(spec.moe, groups=()))
    routes2 = []
    emulated_logits(free, W, toks, routes=routes2)
    assert any(sorted(a[2]) != sorted(b[2]) for a, b in zip(routes, routes2))
