"""MiniCPM5-MoE (opentpu/llm/minicpm5.py) on LFM2's MoE engine: a tiny random model of transformers'
native MiniCPM5MoeForCausalLM, written under the checkpoint's names. Gated attention (the gate half
of q_proj), no q / k norm, a query group of 16 on an 8-column MXU (attended in parts), the
DeepSeek-V3 router with groups, an ungated shared expert, an untied head."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
M = pytest.importorskip("transformers.models.minicpm5_moe.modeling_minicpm5_moe")
C = pytest.importorskip("transformers.models.minicpm5_moe.configuration_minicpm5_moe")

from opentpu.llm import minicpm5 as M5  # noqa: E402
from opentpu.llm.lfm2 import emulated_logits, reference_logits  # noqa: E402

E, K, F = 16, 4, 128


def _cos(a, b):
    return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch.manual_seed(0)
    cfg = dict(model_type="minicpm5_moe", hidden_size=256, intermediate_size=512, num_hidden_layers=3,
               num_attention_heads=16, num_key_value_heads=1, head_dim=64, vocab_size=1000,
               n_routed_experts=E, num_experts_per_tok=K, moe_intermediate_size=F, n_shared_experts=1,
               n_group=4, topk_group=2, routed_scaling_factor=2.5, first_k_dense_replace=1,
               rope_theta=5e6, tie_word_embeddings=False, bos_token_id=0, eos_token_id=1,
               pad_token_id=1, rms_norm_eps=1e-6, use_gated_attention=True)
    c = C.MiniCPM5MoeConfig(**cfg)
    m = M.MiniCPM5MoeForCausalLM(c).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n:
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif "experts" in n or "gate" in n or "proj" in n:
                p.copy_(0.06 * torch.randn_like(p))
            else:
                p.copy_(0.5 * torch.randn_like(p))
        for mod in m.modules():
            if hasattr(mod, "e_score_correction_bias"):
                mod.e_score_correction_bias.copy_(0.05 * torch.randn_like(mod.e_score_correction_bias))
    W = {}
    for k, v in m.state_dict().items():
        v = v.float().numpy()
        k = k.replace("self_attn.q_gate_proj.", "self_attn.q_proj.")     # the checkpoint's name
        if k.endswith("experts.gate_up_proj"):
            p = k[:-len("gate_up_proj")]
            for e in range(E):
                W[f"{p}{e}.gate_proj.weight"], W[f"{p}{e}.up_proj.weight"] = v[e, :F], v[e, F:]
        elif k.endswith("experts.down_proj"):
            p = k[:-len("down_proj")]
            for e in range(E):
                W[f"{p}{e}.down_proj.weight"] = v[e]
        else:
            W[k] = v
    d = tmp_path_factory.mktemp("mc5")
    (d / "config.json").write_text(json.dumps(cfg))
    spec = M5.spec_from_hf(d)
    return m, M5.Names(W, spec), spec, d


def test_spec(tiny):
    _, _, spec, d = tiny
    assert spec.gated and not spec.qk_norm and not spec.tied
    mo = spec.moe
    assert (mo.E, mo.k, mo.ffn, mo.first, mo.shared, mo.shared_gate, mo.groups, mo.scale) == \
        (E, K, F, 1, F, False, (4, 2), 2.5)
    from opentpu.llm import load_spec
    assert load_spec(d) == spec


def test_reference_matches_transformers(tiny):
    m, W, spec, _ = tiny
    toks = [int(t) for t in np.random.default_rng(0).integers(2, 1000, 20)]
    with torch.no_grad():
        hf = m(torch.tensor([toks])).logits[0].numpy()
    ref = reference_logits(spec, W, toks)
    assert np.abs(ref - hf).max() < 1e-4 * np.abs(hf).max() + 1e-5


def test_device_follows_the_emulation_and_transformers(tiny):
    from opentpu.llm.qwen3 import Engine, device_config
    m, W, spec, _ = tiny
    toks = [int(t) for t in np.random.default_rng(1).integers(2, 1000, 12)]
    cfg = device_config(spec, 256, S=1)
    assert spec.n_q // spec.n_kv > cfg.MCOLS              # (the query group in parts)
    eng = Engine(spec, W, cap=256, cfg=cfg)
    dev = np.array([eng.step(t) for t in toks])
    emu = emulated_logits(spec, W, toks)
    with torch.no_grad():
        hf = m(torch.tensor([toks])).logits[0].numpy()
    assert np.median(_cos(dev, emu)) > 0.999 and _cos(dev, emu).min() > 0.99
    assert np.median(_cos(dev, hf)) > 0.995
    assert eng.server.misses == 0
