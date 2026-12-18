"""LFM3-VL (tools/lfm3_vl_card.py): image rows in place of their tokens' embeddings.

1. The fp32 decoder fed rows (lfm3.reference_logits(embeds=...)) against transformers' native
   Lfm3VlForConditionalGeneration on a tiny random model written under the checkpoint's names: the
   splice (masked_scatter of the projector's rows at the image tokens), 1-D positions, the renames.
2. Engine.step(x=...) on the ISA simulator: host-given input rows at some positions, tokens at the
   others, against that reference (the device graph fed the rows, not the tokens' embeddings)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from opentpu.llm import lfm3 as L3

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


def _cos_rows(a, b):
    return (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)


def _tiny_vl(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    C = pytest.importorskip("transformers.models.lfm3_vl.configuration_lfm3_vl")
    M = pytest.importorskip("transformers.models.lfm3_vl.modeling_lfm3_vl")
    from safetensors.torch import save_file
    import lfm3_vl_card as V
    from lfm3_omni_card import KEY_RENAME
    torch.manual_seed(0)
    text = dict(model_type="lfm3", hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                layer_types=["conv", "full_attention", "conv", "sliding_attention"],
                num_attention_heads=4, num_key_value_heads=2, head_dim=32, vocab_size=320,
                conv_L_cache=7, sliding_window=256, tie_word_embeddings=True,
                pad_token_id=0, bos_token_id=1, eos_token_id=2,
                rope_parameters={"full_attention": {"rope_type": "default", "rope_theta": 1e6,
                                                    "partial_rotary_factor": 0.5},
                                 "sliding_attention": {"rope_type": "default", "rope_theta": 1e4}})
    vision = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  layer_types=["conv", "full_attention"], num_attention_heads=2,
                  num_key_value_heads=2, patch_size=16, temporal_patch_size=2, in_channels=3)
    cfg = dict(model_type="lfm3_vl", text_config=text, vision_config=vision, projector_hidden_size=96,
               downsample_factor=2, image_token_id=300, tie_word_embeddings=True)
    c = C.Lfm3VlConfig(**cfg)
    m = M.Lfm3VlForConditionalGeneration(c).float().eval()
    for p in m.parameters():                # (a random model with outputs that are not near-uniform)
        with torch.no_grad():
            p.add_(0.05 * torch.randn_like(p))
    sd = {}
    for k, v in m.state_dict().items():
        if k == "lm_head.weight":
            continue
        n = k
        if k.startswith("model.vision_tower."):
            for a, b in KEY_RENAME:
                n = n.replace(b, a)
        for a, b in V.TEXT_RENAME:
            n = n.replace(b, a)
        sd[n] = v.contiguous()
    save_file(sd, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return m, c, V


def _inputs(c, torch):
    g = torch.tensor([[1, 4, 4]])
    px = torch.randn(16, 3 * 2 * 16 * 16)
    n = 16 // 4
    ids = [5, 6, 7] + [300] * n + [8, 9, 10, 11]
    return px, g, ids, [3 + i for i in range(n)]


def test_reference_with_rows_matches_native(tmp_path):
    import torch
    m, c, V = _tiny_vl(tmp_path)
    px, g, ids, pos = _inputs(c, torch)
    with torch.no_grad():
        feats = torch.cat(list(m.model.get_image_features(pixel_values=px, image_grid_thw=g).pooler_output))
        want = m(input_ids=torch.tensor([ids]), pixel_values=px, image_grid_thw=g).logits[0].numpy()
    spec = L3.Spec.from_hf(tmp_path)
    assert spec.prefix == "model.language_model."
    W = V.STWeights(tmp_path / "model.safetensors")
    got = L3.reference_logits(spec, W, ids, embeds={p: feats[j].numpy() for j, p in enumerate(pos)})
    assert np.abs(got - want).max() < 2e-3 * np.abs(want).max()
    plain = L3.reference_logits(spec, W, ids)            # (the rows matter: the tokens' own rows differ)
    assert _cos_rows(plain[pos[-1] + 1:], want[pos[-1] + 1:]).min() < 0.999


def test_engine_rows_on_isa(tmp_path):
    import torch
    from opentpu.isasim import board_config
    from opentpu.llm.qwen3 import Engine
    m, c, V = _tiny_vl(tmp_path)
    px, g, ids, pos = _inputs(c, torch)
    with torch.no_grad():
        feats = torch.cat(list(m.model.get_image_features(pixel_values=px, image_grid_thw=g).pooler_output)).numpy()
    spec = L3.Spec.from_hf(tmp_path)
    W = V.STWeights(tmp_path / "model.safetensors")
    rows = {p: feats[j] for j, p in enumerate(pos)}
    eng = Engine(L3.device_spec(spec), L3.DeviceWeights(W, spec.prefix), cap=256, rows=1,
                 cfg=board_config(DRAM_BYTES=1 << 26), resident=True)
    dev = np.stack([np.asarray(eng.step(t, x=rows.get(i))).reshape(-1) for i, t in enumerate(ids)])
    ref = L3.reference_logits(spec, W, ids, embeds=rows)
    assert _cos_rows(dev, ref).min() > 0.99
    with pytest.raises(ValueError):
        eng.step(5, x=np.zeros(7, np.float32))


def test_engine_hidden_out_is_the_final_norm_row(tmp_path):
    """lfm2.Spec.hidden_out: the step's final-norm row (Engine.hidden: LFM3-Omni's depth decoder input) against
    transformers' native LFM3 text model's last_hidden_state; the logits as without it."""
    import torch
    from opentpu.isasim import board_config
    from opentpu.llm.qwen3 import Engine
    m, c, V = _tiny_vl(tmp_path)
    spec = L3.Spec.from_hf(tmp_path)
    W = V.STWeights(tmp_path / "model.safetensors")
    ids = [5, 6, 7, 8, 9, 10]
    with torch.no_grad():
        want = m.model.language_model(input_ids=torch.tensor([ids])).last_hidden_state[0].numpy()
    mk = lambda h: Engine(L3.device_spec(spec, hidden_out=h), L3.DeviceWeights(W, spec.prefix), cap=256,   # noqa: E731
                          rows=1, cfg=board_config(DRAM_BYTES=1 << 26), resident=True)
    e1, e0 = mk(True), mk(False)
    hid, lg1, lg0 = [], [], []
    for t in ids:
        lg1.append(np.asarray(e1.step(t)).reshape(-1))
        hid.append(e1.hidden())
        lg0.append(np.asarray(e0.step(t)).reshape(-1))
    assert _cos_rows(np.stack(hid), want).min() > 0.99
    assert np.array_equal(np.stack(lg1), np.stack(lg0))
    with pytest.raises(ValueError):
        e0.hidden()
