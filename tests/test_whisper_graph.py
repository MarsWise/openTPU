"""Whisper's encoder as one resident graph (opentpu/whisper_graph.py) against transformers' WhisperEncoder in fp32:
a small random Whisper (2 layers, 128 wide, 2 heads, 16 mel bins, 64 frames) on the ISA simulator."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
tr = pytest.importorskip("transformers")


@pytest.mark.parametrize("wsplit", [False, True])
def test_encoder_graph_matches_transformers(wsplit):
    from opentpu import resident as RS
    from opentpu.isasim import lean_config
    from opentpu.whisper_graph import Encoder
    torch.manual_seed(0)
    c = tr.WhisperConfig(d_model=128, encoder_layers=2, decoder_layers=1, encoder_attention_heads=2,
                         decoder_attention_heads=2, encoder_ffn_dim=256, decoder_ffn_dim=256, num_mel_bins=16,
                         max_source_positions=32, max_target_positions=32, vocab_size=64,
                         pad_token_id=1, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1)
    m = tr.WhisperModel(c).eval()
    sd = {k: v.detach().numpy() for k, v in m.state_dict().items()}
    feat = torch.randn(1, 16, 64)
    with torch.no_grad():
        want = m.encoder(feat).last_hidden_state[0].numpy()
    cfg = lean_config(DRAM_BYTES=1 << 26)
    e = Encoder(cfg, sd, prefix="encoder.", wsplit=wsplit, frames=64)
    img = e.g.image()
    e.put(img, feat[0].numpy())
    out, _ = RS.run_isa(cfg, e.g.compile(), img)
    got = e.read(out)
    cos = float((got * want).sum() / np.linalg.norm(got) / np.linalg.norm(want))
    print("wsplit", wsplit, "cos", cos)
    assert got.shape == want.shape
    assert cos > 0.999, cos
