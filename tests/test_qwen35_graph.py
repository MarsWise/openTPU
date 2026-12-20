"""Qwen3.5's text layers as one resident graph (opentpu/qwen35_graph.py) against transformers' Qwen3_5TextModel in
fp32, run as opentpu/d3.py's encoder runs it (softmax attention not causal, the scans causal): a small random model
(4 layers: 2 Gated DeltaNet, 2 attention) on the ISA simulator, the prompt shorter than the graph."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")


def _reference(m, emb, nk):
    x = torch.from_numpy(emb[:nk])[None]
    ramp = torch.arange(nk).view(1, 1, -1).expand(4, 1, -1)
    pos, mrope = ramp[0], ramp[1:]
    rope = tuple(t.contiguous() for t in m.rotary_emb(x, mrope))
    keys = torch.ones(1, 1, 1, nk, dtype=torch.bool)
    h = x
    with torch.no_grad():
        for layer, kind in zip(m.layers, m.config.layer_types):
            h = layer(h, position_embeddings=rope, attention_mask=keys if kind == "full_attention" else None,
                      position_ids=pos, past_key_values=None, use_cache=False)
        return m.norm(h)[0].numpy()


def test_qwen35_graph_matches_transformers():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    from opentpu import resident as RS
    from opentpu.isasim import lean_config
    from opentpu.qwen35_graph import Encoder
    torch.manual_seed(0)
    tc = Qwen3_5TextConfig(hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                           layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
                           num_attention_heads=2, num_key_value_heads=1, head_dim=64, linear_num_key_heads=2,
                           linear_num_value_heads=2, linear_key_head_dim=32, linear_value_head_dim=32,
                           linear_conv_kernel_dim=4, vocab_size=64,
                           rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                                            "partial_rotary_factor": 0.25, "mrope_section": [2, 1, 1],
                                            "mrope_interleaved": True})
    tc._attn_implementation = "sdpa"
    m = Qwen3_5TextModel(tc).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n:
                p.uniform_(-0.2, 0.2)
    sd = {k: v.detach().numpy() for k, v in m.state_dict().items()}
    L, nk = 24, 19
    emb = np.random.default_rng(1).standard_normal((L, 128)).astype(np.float32)
    want = _reference(m, emb, nk)
    ro = np.random.default_rng(2).standard_normal((7, 128)).astype(np.float32)
    cfg = lean_config(DRAM_BYTES=1 << 26)
    e = Encoder(cfg, sd, tc, L, nk, readout=ro, chunk=8)
    img = e.g.image()
    e.put(img, emb[:nk])
    out, _ = RS.run_isa(cfg, e.g.compile(), img)
    got = e.read(out)[:nk]
    cos = [float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)) for a, b in zip(got, want)]
    lg = e.g.read(out, e.logits)[0]
    lw = ro @ want[nk - 1]
    print("rows cos min", min(cos), "readout cos", float(lg @ lw / np.linalg.norm(lg) / np.linalg.norm(lw)))
    assert min(cos) > 0.995, cos
    assert float(lg @ lw / np.linalg.norm(lg) / np.linalg.norm(lw)) > 0.995
