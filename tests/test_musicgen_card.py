"""A tiny random MusicGen (T5 + decoder + EnCodec) through the device modules on the ISA simulator: teacher-forced logits equal
the fp32 model's (cosine), most MACs on the device, and the remaining host work is named."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import musicgen_card as MG                      # noqa: E402
from transformers import EncodecConfig, MusicgenConfig, MusicgenDecoderConfig, MusicgenForConditionalGeneration, T5Config  # noqa: E402
from opentpu import torchdev as TD              # noqa: E402
from opentpu.isasim import lean_config          # noqa: E402


def tiny():
    torch.manual_seed(0)
    t5 = T5Config(vocab_size=100, d_model=32, d_kv=8, d_ff=64, num_layers=2, num_heads=4)
    enc = EncodecConfig(target_bandwidths=[1.5, 3.0], sampling_rate=600, audio_channels=1, hidden_size=16,
                        num_filters=4, num_residual_layers=1, upsampling_ratios=[2, 2], codebook_size=64,
                        codebook_dim=16, num_lstm_layers=2, trim_right_ratio=1.0, kernel_size=7, last_kernel_size=7,
                        residual_kernel_size=3)
    dec = MusicgenDecoderConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, ffn_dim=64,
                                num_codebooks=2, max_position_embeddings=64, pad_token_id=64, bos_token_id=64)
    cfg = MusicgenConfig(text_encoder=t5.to_dict(), audio_encoder=enc.to_dict(), decoder=dec.to_dict())
    return MusicgenForConditionalGeneration(cfg).eval()


def test_teacher_forced_logits_on_the_device_match_fp32():
    m = tiny()
    ids = torch.randint(1, 100, (1, 6))
    mask = torch.ones_like(ids)
    codes = torch.randint(0, 64, (2, 5))
    want = MG.teacher_forced(m, ids, mask, codes)
    runner = TD.Runner("isa", cfg=lean_config())
    cov = TD.Coverage()
    MG.to_device_all(m, runner, cov)
    with MG.device_context(runner, cov):
        got = MG.teacher_forced(m, ids, mask, codes)
    assert MG.cosine(got.numpy(), want.numpy()) > 0.998
    assert cov.total("device") > 0 and cov.total("host") == 0, cov.report()   # T5's biased attention on the device too


def test_encodec_decode_on_the_device_matches_fp32():
    """EnCodec's decoder (convolutions, transposed convolutions, ELU, the two-layer LSTM) on the ISA."""
    m = tiny()
    codes = torch.randint(0, 64, (1, 1, 2, 6))
    with torch.no_grad():
        want = m.audio_encoder.decode(codes, [None]).audio_values
    runner = TD.Runner("isa", cfg=lean_config())
    cov = TD.Coverage()
    MG.to_device_all(m, runner, cov)
    with MG.device_context(runner, cov), torch.no_grad():
        got = m.audio_encoder.decode(codes, [None]).audio_values
    assert MG.cosine(got.numpy(), want.numpy()) > 0.99
    assert cov.calls[("device", "linear")] >= 4 and cov.total("host") == 0, cov.report()


def test_device_ops_add_of_zero_does_not_divide_by_zero():
    """torchdev.device_ops builds its affine table lazily: add of 0 (MusicGen's sum()) once raised ZeroDivisionError."""
    runner = TD.Runner("isa", cfg=lean_config())
    cov = TD.Coverage()
    a = torch.randn(3, 4)
    with TD.device_ops(runner, cov, min_elems=1):
        r = torch.add(a, 0)
    assert torch.allclose(r, a, atol=1e-2)
