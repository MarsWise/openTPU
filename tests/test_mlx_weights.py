"""Independent bit vectors and real-container checks for the MLX affine checkpoint loader."""
import json
from pathlib import Path

import numpy as np
import pytest

save_file = pytest.importorskip("safetensors.numpy").save_file

from opentpu.llm.mlx_weights import MLXWeights, unpack_u1
from opentpu.llm.qwen3 import Spec, load_weights, rope_tables
from opentpu.llm.yarn import parameters


def test_u1_low_bit_first_and_group_scales():
    w = np.array([[1, 0x80000000, 0x55555555, 0xAAAAAAAA, 0xFFFFFFFF, 0, 1, 2]], np.uint32)
    s = np.array([[2, 6]], np.float16)
    b = np.array([[-1, -3]], np.float16)
    got = unpack_u1(w, s, b)
    # Independent scalar extraction, including the first/last bit of each word and group.
    expected = [(2 if i < 128 else 6) * ((int(w[0, i // 32]) // 2 ** (i % 32)) % 2)
                + (-1 if i < 128 else -3) for i in range(256)]
    np.testing.assert_array_equal(got[0], expected)
    assert got.dtype == np.float32


@pytest.mark.parametrize('change', ['dtype', 'width', 'shape', 'nan', 'group'])
def test_u1_invalid_inputs_are_rejected(change):
    w, s, b = np.ones((2, 4), np.uint32), np.ones((2, 1)), np.zeros((2, 1))
    group = 128
    if change == 'dtype': w = w.astype(np.int32)
    if change == 'width': w = w[:, :3]
    if change == 'shape': s = s[:, :0]
    if change == 'nan': b[0, 0] = np.nan
    if change == 'group': group = 64
    with pytest.raises(ValueError):
        unpack_u1(w, s, b, group)


def checkpoint(path, *, omit=None, bits=1):
    (path / 'config.json').write_text(json.dumps(dict(model_type='qwen3',
        quantization=dict(group_size=128, bits=bits))))
    tensors = {'model.embed_tokens.weight': np.array([[0, 1, 2, 0xFFFFFFFF]], np.uint32),
               'model.embed_tokens.scales': np.array([[0.5]], np.float16),
               'model.embed_tokens.biases': np.array([[-0.25]], np.float16),
               'model.norm.weight': np.array([1.25, 0.75], np.float16)}
    if omit: tensors.pop(omit)
    save_file(tensors, str(path / 'model.safetensors'))


def test_lazy_reader_and_loader_dispatch(tmp_path):
    checkpoint(tmp_path)
    w = load_weights(tmp_path)
    assert isinstance(w, MLXWeights)
    assert set(w) == {'model.embed_tokens.weight', 'model.norm.weight'}
    np.testing.assert_array_equal(w['model.norm.weight'], [1.25, 0.75])
    a = w['model.embed_tokens.weight']
    assert a.shape == (1, 128) and a[0, 0] == -0.25 and a[0, 32] == 0.25
    assert w['model.embed_tokens.weight'] is a
    assert 'model.embed_tokens.scales' not in w


@pytest.mark.parametrize('omit', ['model.embed_tokens.scales', 'model.embed_tokens.biases'])
def test_missing_affine_tensor_is_refused(tmp_path, omit):
    checkpoint(tmp_path, omit=omit)
    with pytest.raises(ValueError, match='Missing MLX'):
        MLXWeights(tmp_path)


def test_unsupported_mlx_format_is_refused(tmp_path):
    checkpoint(tmp_path, bits=4)
    with pytest.raises(ValueError, match='1-bit or ternary'):
        load_weights(tmp_path)


def test_yarn_unit_factor_keeps_default_rope():
    s = Spec(hidden=128, layers=1, n_q=4, n_kv=2, head_dim=32, ffn=256, vocab=32)
    from dataclasses import replace
    y = replace(s, **parameters({'max_position_embeddings': 8192},
                {'factor': 1, 'original_max_position_embeddings': 8192}, 32, s.theta))
    for pos in (0, 1, 8191):
        for a, b in zip(rope_tables(s, pos), rope_tables(y, pos)):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('params', [dict(factor=0), dict(factor=float('nan')),
    dict(original_max_position_embeddings=0), dict(beta_fast=-1),
    dict(attention_factor=float('inf')), dict(partial_rotary_factor=0.5)])
def test_invalid_yarn_is_refused(params):
    p = dict(factor=4, original_max_position_embeddings=8192, **{})
    p.update(params)
    with pytest.raises(ValueError):
        parameters({'max_position_embeddings': 32768}, p, 128, 5000000)


def test_bonsai_yarn_matches_transformers_golden():
    """Golden from the host's installed Transformers _compute_yarn_parameters, not this code."""
    ref = json.loads((Path(__file__).parent / 'data/bonsai_yarn_reference.json').read_text(encoding='utf-8-sig'))
    kw = parameters({'max_position_embeddings': 32768},
                    {'factor': 4, 'original_max_position_embeddings': 8192}, 128, 5000000)
    base = 1 / (5000000.0 ** (np.arange(64) * 2 / 128))
    inv = base / kw['rope_div']
    np.testing.assert_allclose(inv, ref['inv_freq'], rtol=2e-7, atol=1e-10)
    assert kw['rope_scale'] == pytest.approx(ref['attention_scale'], abs=1e-12)


def test_packed_tiny_qwen3_forward_matches_dense_weights(tmp_path):
    """A whole decoder forward through the lazy checkpoint decoder, with YaRN active."""
    from opentpu.llm.qwen3 import reference_logits
    cfg = dict(model_type='qwen3', hidden_size=128, num_hidden_layers=1,
               num_attention_heads=4, num_key_value_heads=2, head_dim=32,
               intermediate_size=256, vocab_size=64, rms_norm_eps=1e-6,
               tie_word_embeddings=True, max_position_embeddings=32768,
               rope_theta=5000000, rope_scaling=dict(rope_type='yarn', factor=4,
               original_max_position_embeddings=8192),
               quantization=dict(group_size=128, bits=1))
    (tmp_path / 'config.json').write_text(json.dumps(cfg))
    rng = np.random.default_rng(7)
    dense, stored = {}, {}

    def matrix(name, n, k):
        bits = rng.integers(0, 2, (n, k), np.uint8)
        scale = np.full((n, k // 128), np.float16(0.02), np.float16)
        dense[name + '.weight'] = ((2 * bits.astype(np.float32) - 1) *
                                   np.repeat(scale.astype(np.float32), 128, axis=1))
        stored[name + '.weight'] = np.packbits(bits, axis=1, bitorder='little').view('<u4')
        stored[name + '.scales'] = scale * np.float16(2)
        stored[name + '.biases'] = -scale

    matrix('model.embed_tokens', 64, 128)
    p = 'model.layers.0.'
    for n, a, b in [('self_attn.q_proj',128,128), ('self_attn.k_proj',64,128),
                    ('self_attn.v_proj',64,128), ('self_attn.o_proj',128,128),
                    ('mlp.gate_proj',256,128), ('mlp.up_proj',256,128),
                    ('mlp.down_proj',128,256)]:
        matrix(p+n, a, b)
    for n, size in [('model.norm.weight',128), (p+'input_layernorm.weight',128),
                    (p+'post_attention_layernorm.weight',128),
                    (p+'self_attn.q_norm.weight',32), (p+'self_attn.k_norm.weight',32)]:
        dense[n] = stored[n] = np.ones(size, np.float32)
    save_file(stored, str(tmp_path / 'model.safetensors'))
    spec = Spec.from_hf(tmp_path)
    got = reference_logits(spec, load_weights(tmp_path), [1, 7, 3, 12])
    expected = reference_logits(spec, dense, [1, 7, 3, 12])
    np.testing.assert_array_equal(got, expected)


def _t2(rng, n, k, scale=0.02):
    """[n, k] trits, their MLX ternary 2-bit pack (codes trit + 1, 16 a word, low pair first,
    bias -scale) and the dense values: independent of mlx_weights / bonsai2."""
    trits = rng.integers(-1, 2, (n, k)).astype(np.int8)
    codes = (trits + 1).astype(np.uint32).reshape(n, k // 16, 16)
    words = np.zeros((n, k // 16), np.uint32)
    for j in range(16):
        words |= codes[:, :, j] << np.uint32(2 * j)
    s = np.full((n, k // 128), np.float16(scale), np.float16)
    dense = trits.astype(np.float32) * np.float32(np.float16(scale))
    return words, s, -s, dense


def test_t2_ternary_groups_decode_and_repack_losslessly():
    from opentpu import quant as Q
    from opentpu.llm.mlx_weights import unpack_t2
    rng = np.random.default_rng(3)
    w, s, b, dense = _t2(rng, 8, 256)
    got = unpack_t2(w, s, b)
    np.testing.assert_array_equal(got, dense)
    Q.pack_ternary_gsc(got)                                  # exact ternary groups (or raises)
    with pytest.raises(ValueError):                          # not symmetric: no ternary pack
        unpack_t2(w, s, -s / 2)
    bad = w.copy(); bad[0, 0] |= np.uint32(3)                # code 3: reserved
    with pytest.raises(ValueError):
        unpack_t2(bad, s, b)


def test_ternary_bonsai_t2_tiny_qwen3_on_isa(tmp_path):
    """First-generation Ternary Bonsai's form (Qwen3, MLX ternary 2-bit / 128, tied head, YaRN):
    a tiny random model through the loader, the device graph on the ISA simulator with every
    projection and the head as tgsc (TMM GSC without Hadamard signs: a lossless repack), against qwen3's fp32 reference of
    the dense values."""
    import dataclasses
    from opentpu.isasim import lean_config
    from opentpu.llm import qwen3 as Q3
    cfg = dict(model_type='qwen3', hidden_size=256, num_hidden_layers=2,
               num_attention_heads=4, num_key_value_heads=2, head_dim=128,
               intermediate_size=512, vocab_size=128, rms_norm_eps=1e-6,
               tie_word_embeddings=True, max_position_embeddings=32768,
               rope_theta=1000000.0, rope_scaling=dict(rope_type='yarn', factor=4,
               original_max_position_embeddings=8192),
               quantization=dict(group_size=128, bits=2))
    (tmp_path / 'config.json').write_text(json.dumps(cfg))
    rng = np.random.default_rng(11)
    dense, stored = {}, {}

    def matrix(name, n, k, scale):
        w, s, b, d = _t2(rng, n, k, scale)
        stored[name + '.weight'], stored[name + '.scales'], stored[name + '.biases'] = w, s, b
        dense[name + '.weight'] = d

    matrix('model.embed_tokens', 128, 256, 0.05)
    for i in range(2):
        p = f'model.layers.{i}.'
        for n, a, b in [('self_attn.q_proj', 512, 256), ('self_attn.k_proj', 256, 256),
                        ('self_attn.v_proj', 256, 256), ('self_attn.o_proj', 256, 512),
                        ('mlp.gate_proj', 512, 256), ('mlp.up_proj', 512, 256),
                        ('mlp.down_proj', 256, 512)]:
            matrix(p + n, a, b, 0.06)
        for n, size in [(p + 'input_layernorm.weight', 256),
                        (p + 'post_attention_layernorm.weight', 256),
                        (p + 'self_attn.q_norm.weight', 128), (p + 'self_attn.k_norm.weight', 128)]:
            dense[n] = stored[n] = (1 + 0.1 * rng.standard_normal(size)).astype(np.float32)
    dense['model.norm.weight'] = stored['model.norm.weight'] = np.ones(256, np.float32)
    save_file(stored, str(tmp_path / 'model.safetensors'))
    spec = Spec.from_hf(tmp_path)
    W = load_weights(tmp_path)
    assert isinstance(W, MLXWeights)
    ids = [3, 17, 42, 99, 5]
    ref = Q3.reference_logits(spec, dense, ids)
    np.testing.assert_allclose(Q3.reference_logits(spec, W, ids), ref, rtol=1e-6, atol=1e-6)
    eng = Q3.Engine(spec, W, cfg=lean_config(DRAM_BYTES=1 << 28), cap=128, resident=True,
                    rows=1, wformat='tgsc', head_format='tgsc')
    dev = np.stack([np.asarray(eng.step(t)).reshape(-1) for t in ids])
    cos = (dev * ref).sum(1) / np.linalg.norm(dev, axis=1) / np.linalg.norm(ref, axis=1)
    assert cos.min() > 0.99, cos
    assert [int(r.argmax()) for r in dev] == [int(r.argmax()) for r in ref]


def test_tgsc_takes_the_grq_layout_where_the_card_has_it(monkeypatch):
    """TGSC matrices (no Hadamard signs) in TMM GRQ's block-major planes (qwen3.tgsc_grq) where
    Config.TGRQ and the shape allow (N and K / 128 multiples of 4): the same logits as the
    row-major serial GSC path (OTPU_GRQ=0) and as the fp32 reference of the dense values."""
    from opentpu.isasim import lean_config
    from opentpu.llm import qwen3 as Q3
    rng = np.random.default_rng(5)
    H, F, V = 512, 1024, 128
    spec = Q3.Spec(hidden=H, layers=2, n_q=4, n_kv=2, head_dim=128, ffn=F, vocab=V, qk_norm=True,
                   tied=True)

    def tern(n, k, s):
        t = rng.integers(-1, 2, (n, k)).astype(np.float32)
        g = rng.uniform(0.5, 1.5, (n, k // 128)).astype(np.float32) * s
        return (t.reshape(n, -1, 128) * g[..., None]).reshape(n, k)
    W = {"model.embed_tokens.weight": tern(V, H, 0.05), "model.norm.weight": np.ones(H, np.float32)}
    for i in range(2):
        p = f"model.layers.{i}."
        for n, a, b in [("self_attn.q_proj", 512, H), ("self_attn.k_proj", 256, H),
                        ("self_attn.v_proj", 256, H), ("self_attn.o_proj", H, 512),
                        ("mlp.gate_proj", F, H), ("mlp.up_proj", F, H), ("mlp.down_proj", H, F)]:
            W[p + n + ".weight"] = tern(a, b, 0.04)
        for n, size in [("input_layernorm", H), ("post_attention_layernorm", H),
                        ("self_attn.q_norm", 128), ("self_attn.k_norm", 128)]:
            W[p + n + ".weight"] = (1 + 0.1 * rng.standard_normal(size)).astype(np.float32)
    ids = [3, 17, 42, 99, 5, 7]
    ref = Q3.reference_logits(spec, W, ids)
    out = {}
    for grq in ("1", "0"):
        monkeypatch.setenv("OTPU_GRQ", grq)
        eng = Q3.Engine(spec, W, cfg=lean_config(DRAM_BYTES=1 << 28), cap=128, resident=True,
                        rows=1, wformat="tgsc")
        lw = eng.image.descriptors(0).layer(0)
        assert lw.wq.grq == (grq == "1") and lw.wg.grq == (grq == "1")
        out[grq] = np.stack([np.asarray(eng.step(t)).reshape(-1) for t in ids])
    np.testing.assert_allclose(out["1"], out["0"], rtol=1e-4, atol=1e-4 * np.abs(out["0"]).max())
    cos = (out["1"] * ref).sum(1) / np.linalg.norm(out["1"], axis=1) / np.linalg.norm(ref, axis=1)
    assert cos.min() > 0.99
