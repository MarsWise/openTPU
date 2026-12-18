"""IBM Granite 3 as a Llama with its multipliers folded into the weights (llama.GraniteWeights): the qwen3 reference
and the ISA engine on a tiny random GraniteForCausalLM against transformers."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def _cos(a, b):
    return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


def test_granite_folding_matches_transformers(tmp_path):
    from safetensors.torch import save_file
    from opentpu.llm import load_spec
    from opentpu.llm.qwen3 import Engine, load_weights, reference_logits
    cfg = transformers.GraniteConfig(vocab_size=301, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                                     num_attention_heads=4, num_key_value_heads=2, embedding_multiplier=12.0,
                                     attention_multiplier=0.015625, residual_multiplier=0.22, logits_scaling=8.0,
                                     tie_word_embeddings=True, rope_theta=5e6, bos_token_id=0, eos_token_id=0,
                                     pad_token_id=0)
    torch.manual_seed(0)
    m = transformers.GraniteForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.03 * torch.randn_like(p))
    sd = {k: v.contiguous() for k, v in m.state_dict().items() if k != "lm_head.weight"}
    save_file(sd, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps(cfg.to_dict()))
    spec = load_spec(tmp_path)
    W = load_weights(tmp_path)
    ids = [5, 17, 42, 9, 100, 3, 77]
    with torch.no_grad():
        want = m(torch.tensor([ids])).logits[0].numpy()
    ref = reference_logits(spec, W, ids)
    assert np.abs(ref - want).max() < 1e-3 * np.abs(want).max()
    from opentpu.isasim import board_config
    eng = Engine(spec, W, cap=128, cfg=board_config(DRAM_BYTES=1 << 26))
    dev = np.stack([np.asarray(eng.step(t)).reshape(-1) for t in ids])
    assert _cos(dev, want).min() > 0.99
