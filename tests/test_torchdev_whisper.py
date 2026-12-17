"""torchdev on an encoder-decoder (Whisper, tiny and random): the encoder and the decoder on the ISA against the
host, and the causal mask transformers leaves out of the decoder's self-attention (is_causal) kept by
DeviceAttention.hf; Whisper's positional embedding (an nn.Embedding subclass with its own forward) stays the
module's own."""
import contextlib
import wave

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def _tiny():
    torch.manual_seed(0)
    c = transformers.WhisperConfig(vocab_size=600, num_mel_bins=80, encoder_layers=2, encoder_attention_heads=4,
                                   decoder_layers=2, decoder_attention_heads=4, d_model=256, encoder_ffn_dim=512,
                                   decoder_ffn_dim=512, max_source_positions=64, max_target_positions=64,
                                   decoder_start_token_id=1, eos_token_id=2, pad_token_id=2, bos_token_id=1)
    m = transformers.WhisperForConditionalGeneration(c).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.dim() >= 2:
                p.normal_(0, 1.0 / np.sqrt(p[0].numel()))
            elif "norm" in n and n.endswith("weight"):
                p.uniform_(0.8, 1.2)
    return m


def test_whisper_on_the_isa_follows_the_host():
    from opentpu import torchdev as TD
    from opentpu.isasim import lean_config
    m = _tiny()
    feat = torch.randn(1, 80, 128)
    dec = torch.tensor([[1, 5, 9, 11]])
    with torch.no_grad():
        ref = m(input_features=feat, decoder_input_ids=dec).logits[0].numpy()
    runner = TD.Runner("isa", cfg=lean_config(DRAM_BYTES=1 << 28))
    cov = TD.Coverage()
    TD.to_device(m, runner, cov, rows=True, embeds=True)
    assert type(m.model.decoder.embed_positions.forward).__name__ == "method"     # its own forward
    TD.hf_attention(m, TD.DeviceAttention(runner, cov, 1, 1))
    with contextlib.ExitStack() as st, torch.no_grad():
        st.enter_context(TD.host_counter(cov))
        st.enter_context(TD.device_ops(runner, cov, min_elems=1))
        dev = m(input_features=feat, decoder_input_ids=dec).logits[0].numpy()
    cos = (dev * ref).sum(-1) / np.linalg.norm(dev, axis=-1) / np.linalg.norm(ref, axis=-1)
    assert cos.min() > 0.99, cos
    assert cov.calls[("device", "attention")] >= 6 and not any(w == "host" for w, _ in cov.calls)


def test_read_wav_resamples_to_16k(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    from whisper_card import read_wav
    sr, f = 24000, 440.0
    t = np.arange(sr) / sr
    x = (0.5 * np.sin(2 * np.pi * f * t) * 32767).astype(np.int16)
    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(x.tobytes())
    y = read_wav(p)
    assert len(y) == 16000 and abs(np.abs(y).max() - 0.5) < 0.01
