"""PrismML's Bonsai 1-bit (MLX affine, 1 bit, groups of 128: every group's bias is -scale / 2, so
each weight is +-scale / 2) on the device graph without TMM BIN: the decoded weights are exactly
ternary per group of 128 (no zeros), TMM GSC's own values (wformat tgsc), so the 1-bit model
runs on firmware without BIN. Against qwen3's fp32 reference of the same weights, "The capital of
France is", the head and table cut to the first VOCAB ids (this container's memory). Skipped
without the folder (OTPU_BONSAI1_DIR, default /home/claude/models/bonsai-1.7b-1bit)."""
import dataclasses
import os
from collections.abc import Mapping

import numpy as np
import pytest

DIR = os.environ.get("OTPU_BONSAI1_DIR", "/home/claude/models/bonsai-1.7b-1bit")
VOCAB = 16384


class _Cut(Mapping):
    def __init__(self, W, n):
        self.W, self.n = W, n

    def __getitem__(self, k):
        v = self.W[k]
        return v[:self.n] if k in ("model.embed_tokens.weight", "lm_head.weight") else v

    def __iter__(self):
        return iter(self.W)

    def __len__(self):
        return len(self.W)


def test_mlx_1bit_groups_are_tgsc_values():
    from opentpu.llm.mlx_weights import unpack_u1
    from opentpu import quant as Q
    rng = np.random.default_rng(0)
    w = rng.integers(0, 2**32, (8, 8), dtype=np.uint64).astype(np.uint32)   # 8 x 256
    s = rng.uniform(0.01, 0.1, (8, 2)).astype(np.float16).astype(np.float32)
    W = unpack_u1(w, s, -s / 2)
    q, sc = Q.quantize_mxu(W, Q.TGSC)                                         # lossless or raises
    assert np.allclose(np.abs(W).reshape(8, 2, 128).max(-1), s / 2)
    with pytest.raises(ValueError):                                           # an asymmetric group
        Q.quantize_mxu(unpack_u1(w, s, -s / 3), Q.TGSC)


def test_bonsai_1bit_real_weights_tgsc():
    if not os.path.exists(os.path.join(DIR, "model.safetensors")):
        pytest.skip(f"no Bonsai 1-bit in {DIR}")
    import tokenizers
    from opentpu.isasim import lean_config
    from opentpu.llm import qwen3 as Q3
    from opentpu.llm.mlx_weights import MLXWeights
    W = MLXWeights(DIR)
    spec = Q3.Spec.from_hf(DIR)
    tok = tokenizers.Tokenizer.from_file(os.path.join(DIR, "tokenizer.json"))
    ids = tok.encode("The capital of France is").ids
    assert max(ids) < VOCAB
    ref = Q3.reference_logits(spec, W, ids)[:, :VOCAB]
    cut = dataclasses.replace(spec, vocab=VOCAB)
    eng = Q3.Engine(cut, _Cut(W, VOCAB), cfg=lean_config(DRAM_BYTES=1 << 31), cap=256,
                    resident=True, rows=1, wformat="tgsc", head_format="tgsc")
    dev = np.stack([np.asarray(eng.step(t)).reshape(-1) for t in ids])
    cos = (dev * ref).sum(1) / np.linalg.norm(dev, axis=1) / np.linalg.norm(ref, axis=1)
    print("cos", cos, "next", tok.decode([int(dev[-1].argmax())]), tok.decode([int(ref[-1].argmax())]))
    assert cos.min() > 0.99, cos
    assert int(dev[-1].argmax()) == int(ref[-1].argmax())
