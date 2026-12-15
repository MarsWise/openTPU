"""Qwen3-MoE (Qwen3-Coder-30B-A3B's architecture) on the LFM2 MoE engine (opentpu/llm/qwen3moe.py):
a tiny random Qwen3MoeForCausalLM of transformers, written as the real checkpoint names it
(model.layers.<i>.mlp.experts.<e>.gate_proj.weight ...), read by load_spec / load_weights; the
float reference against transformers, the device graph on the ISA simulator against both, with
every expert resident and with a small expert cache (the host streaming the others)."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
save_file = pytest.importorskip("safetensors.numpy").save_file

E, K, F, L = 8, 2, 256, 3


def _cos(a, b):
    return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch.manual_seed(0)
    hc = transformers.Qwen3MoeConfig(
        hidden_size=256, num_hidden_layers=L, num_attention_heads=4, num_key_value_heads=2,
        head_dim=128, intermediate_size=512, moe_intermediate_size=F, num_experts=E,
        num_experts_per_tok=K, norm_topk_prob=True, vocab_size=1000, rms_norm_eps=1e-6,
        tie_word_embeddings=False, max_position_embeddings=4096, decoder_sparse_step=1,
        mlp_only_layers=[], rope_parameters={"rope_type": "default", "rope_theta": 1e6})
    m = transformers.Qwen3MoeForCausalLM(hc).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n:
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif "experts" in n or "gate" in n:
                p.copy_(0.05 * torch.randn_like(p))
    d = tmp_path_factory.mktemp("qwen3moe")
    W = {}
    for k, v in m.state_dict().items():
        v = v.float().numpy()
        if k.endswith("experts.gate_up_proj"):          # the checkpoint's per-expert names
            p = k[:-len("gate_up_proj")]
            for e in range(E):
                W[f"{p}{e}.gate_proj.weight"] = np.ascontiguousarray(v[e, :F])
                W[f"{p}{e}.up_proj.weight"] = np.ascontiguousarray(v[e, F:])
        elif k.endswith("experts.down_proj"):
            p = k[:-len("down_proj")]
            for e in range(E):
                W[f"{p}{e}.down_proj.weight"] = np.ascontiguousarray(v[e])
        else:
            W[k] = np.ascontiguousarray(v)
    assert any(".mlp.experts.0.gate_proj.weight" in k for k in W)
    save_file(W, str(d / "model.safetensors"))
    c = json.loads(hc.to_json_string())
    c["model_type"] = "qwen3_moe"
    (d / "config.json").write_text(json.dumps(c))
    return m, d


def _hf(m, toks):
    with torch.no_grad():
        return m(torch.tensor([toks])).logits[0].numpy()


def test_spec_and_names(tiny):
    from opentpu.llm import load_spec
    from opentpu.llm import lfm2 as LF
    from opentpu.llm.qwen3 import load_weights
    _, d = tiny
    spec = load_spec(d)
    assert isinstance(spec, LF.Spec) and spec.kinds == (LF.ATTN,) * L
    assert spec.moe.rule == "softmax" and spec.moe.first == 0 and spec.moe.k == K
    assert not spec.tied and spec.embed == "int8"
    W = load_weights(d)
    assert np.array_equal(W["model.layers.1.feed_forward.experts.3.w3.weight"],
                          W.W["model.layers.1.mlp.experts.3.up_proj.weight"])
    assert not W["model.layers.0.feed_forward.expert_bias"].any()
    assert "model.layers.2.feed_forward.expert_bias" in W
    assert "model.embedding_norm.weight" in set(W)


def test_reference_matches_transformers(tiny):
    from opentpu.llm import load_spec
    from opentpu.llm.lfm2 import reference_logits
    from opentpu.llm.qwen3 import load_weights
    m, d = tiny
    toks = [int(t) for t in np.random.default_rng(0).integers(0, 1000, 20)]
    ref = reference_logits(load_spec(d), load_weights(d), toks)
    assert np.abs(ref - _hf(m, toks)).max() < 1e-4


@pytest.mark.parametrize("experts", [None, 3])
def test_device_follows_transformers(tiny, experts):
    """The card's graph (ISA): every expert resident, or 3 slots a layer of 8 with the host
    streaming the missing ones. A routing near-tie may change a token's experts against fp32
    (the router is int8; here token 4, gaps 0.02-0.03 between the 2nd and 3rd logits in layers
    1-2), so most rows, not all, must be close to transformers; every row must be the
    quantization's own (lfm2.emulated_logits: the same int8 points in float64)."""
    from opentpu.llm import load_spec
    from opentpu.llm.qwen3 import Engine, design_config, load_weights
    m, d = tiny
    spec, W = load_spec(d), load_weights(d)
    toks = [int(t) for t in np.random.default_rng(1).integers(0, 1000, 10)]
    hf = _hf(m, toks)
    cfg = design_config(DRAM_BYTES=1 << 26, S=1)
    eng = Engine(spec, W, cap=256, cfg=cfg, experts=experts, rows=1, resident=True)
    dev = np.array([np.asarray(eng.step(t)).reshape(-1) for t in toks])
    c = _cos(dev, hf)
    assert np.median(c) > 0.997 and (c > 0.99).mean() >= 0.8, c
    assert (dev.argmax(1) == hf.argmax(1)).mean() >= 0.8
    from opentpu.llm.lfm2 import emulated_logits
    assert _cos(dev, emulated_logits(spec, W, toks)).min() > 0.999


def test_refusals(tmp_path):
    from opentpu.llm.qwen3moe import spec_from_hf
    base = dict(model_type="qwen3_moe", hidden_size=256, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=128, vocab_size=1000,
                moe_intermediate_size=256, num_experts=8, num_experts_per_tok=2,
                norm_topk_prob=True, rope_theta=1e6)
    for bad in (dict(norm_topk_prob=False), dict(mlp_only_layers=[0]),
                dict(decoder_sparse_step=2), dict(use_sliding_window=True),
                dict(attention_bias=True)):
        (tmp_path / "config.json").write_text(json.dumps(dict(base, **bad)))
        with pytest.raises(ValueError):
            spec_from_hf(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(base))
    assert spec_from_hf(tmp_path).moe.E == 8


def test_streamed_engine_as_otpu_chat_runs_it(tiny):
    """otpu-chat's MoE path (host.streamed.engine: LazyWeights under lfm2's names, the experts
    packed as first asked for, 3 slots a layer): the same logits as the in-memory engine's."""
    from opentpu.host import streamed as ST
    from opentpu.llm import load_spec
    from opentpu.llm.lfm2 import emulated_logits
    from opentpu.llm.qwen3 import design_config, load_weights
    _, d = tiny
    cfg = design_config(DRAM_BYTES=1 << 26, S=1)
    eng = ST.engine(str(d), cfg, "isa", cap=256, pool=None, experts=3, wformat="int8",
                    head_format="int8", vision_warm=False)
    toks = [int(t) for t in np.random.default_rng(2).integers(0, 1000, 6)]
    dev = np.array([np.asarray(eng.step(t)).reshape(-1) for t in toks])
    em = emulated_logits(load_spec(d), load_weights(d), toks)
    assert _cos(dev, em).min() > 0.999
