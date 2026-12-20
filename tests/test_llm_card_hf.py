"""tools/llm_card.py hf DIR: a Hugging Face folder (Qwen3, Gemma 3, LFM2) through otpu-chat's
loaders, the prompt through its tokenizer.json, the family's fp32 reference: every check passes
on the ISA simulator with tiny random models saved by Hugging Face."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import llm_card as LC                       # noqa: E402


def _tokenizer(d, bos=None):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    words = ["<unk>", "<bos>"] + LC.PROMPT.split() + [f"w{i}" for i in range(50)]
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    if bos:
        t.post_processor = processors.TemplateProcessing(single="<bos> $A", special_tokens=[
            ("<bos>", 1)])
    t.save(str(d / "tokenizer.json"))


def _qwen3(d):
    c = transformers.Qwen3Config(hidden_size=128, num_hidden_layers=2, num_attention_heads=4,
                                 num_key_value_heads=2, head_dim=32, intermediate_size=256,
                                 vocab_size=256, max_position_embeddings=512, tie_word_embeddings=True)
    return transformers.Qwen3ForCausalLM(c), None


def _gemma3(d):
    c = transformers.Gemma3TextConfig(
        hidden_size=256, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=1,
        head_dim=256, intermediate_size=512, vocab_size=256,
        layer_types=["sliding_attention", "full_attention"], sliding_window=512,
        query_pre_attn_scalar=256, rope_theta=1e6, rope_local_base_freq=1e4,
        max_position_embeddings=4096, final_logit_softcapping=None, attn_logit_softcapping=None)
    c._attn_implementation = "eager"
    return transformers.Gemma3ForCausalLM(c), "<bos>"


def _lfm2(d):
    c = transformers.Lfm2Config(hidden_size=128, num_hidden_layers=2, num_attention_heads=4,
                                num_key_value_heads=2, intermediate_size=256, vocab_size=256,
                                max_position_embeddings=512, layer_types=["conv", "full_attention"],
                                block_auto_adjust_ff_dim=False)
    return transformers.Lfm2ForCausalLM(c), None


@pytest.mark.parametrize("make", [_qwen3, _gemma3, _lfm2], ids=["qwen3", "gemma3", "lfm2"])
def test_llm_card_hf_on_the_isa(tmp_path, make):
    from opentpu.isasim import board_config
    torch.manual_seed(0)
    m, bos = make(tmp_path)
    m = m.float().eval()
    m.save_pretrained(tmp_path)
    _tokenizer(tmp_path, bos)
    assert json.loads((tmp_path / "config.json").read_text())["model_type"]
    spec, W, ids, ref, dec = LC.hf_model(str(tmp_path))
    if bos:
        assert ids[0] == 1
    lines = []
    fails = LC.run("hf tiny", spec, W, ids, ref, dec, board_config(DRAM_BYTES=1 << 28), cap=256,
                   new=4, out=lines.append)
    assert fails == 0, "\n".join(lines)
    # rows 1 .. by the cosine, row 0 by KL + top token, the next token, the greedy tokens
    assert sum(1 for x in lines if x.startswith("CHECK PASS")) == 4, lines
    assert any("row 0 (no context): KL" in x for x in lines), lines
