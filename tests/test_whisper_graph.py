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


@pytest.mark.parametrize("bucket", [None, 8])
def test_decoder_steps_match_transformers(bucket):
    """The decoder graphs (prep once, a step a token) teacher-forced over 5 tokens against WhisperDecoder's logits;
    bucket: one step graph for every t of the bucket (row_at, the masked attention), its programs compiled once."""
    from opentpu import resident as RS
    from opentpu.isasim import lean_config
    from opentpu.whisper_graph import Decoder
    torch.manual_seed(0)
    c = tr.WhisperConfig(d_model=128, encoder_layers=1, decoder_layers=2, encoder_attention_heads=2,
                         decoder_attention_heads=2, encoder_ffn_dim=256, decoder_ffn_dim=256, num_mel_bins=16,
                         max_source_positions=32, max_target_positions=32, vocab_size=96,
                         pad_token_id=1, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1)
    m = tr.WhisperForConditionalGeneration(c).eval()
    sd = {k: v.detach().numpy() for k, v in m.state_dict().items()}
    enc = torch.randn(1, 32, 128)
    ids = [1, 5, 9, 33, 70]
    with torch.no_grad():
        want = m(encoder_outputs=(enc,), decoder_input_ids=torch.tensor([ids])).logits[0].numpy()
    cfg = lean_config(DRAM_BYTES=1 << 27)
    RS.Graph.qcache = {}
    try:
        eg = RS.Graph(cfg)
        eo = eg.tensor(32, 128)
        img = np.zeros(1 << 27, np.uint8)
        img[eo.addr:eo.addr + 4 * 32 * 128] = enc[0].numpy().astype(np.float32).view(np.uint8).reshape(-1)
        base = -(-eg.top // 4096) * 4096
        dp = Decoder(cfg, sd, eo, base, 0, Tmax=8, mode="prep", suppress=[3], bucket=bucket)
        dimg = dp.image()
        img[base:base + dimg.size] = dimg
        img, _ = RS.run_isa(cfg, dp.g.compile(), img)
        emb = sd["model.decoder.embed_tokens.weight"]
        pos = sd["model.decoder.embed_positions.weight"]
        progs = None
        for t, tk in enumerate(ids):
            ds = Decoder(cfg, sd, eo, base, t, Tmax=8, suppress=[3], bucket=bucket)
            img[ds.tok.addr:ds.tok.addr + 4 * 128] = emb[tk].astype(np.float32).view(np.uint8)
            if bucket:
                for at, b in ds.step_inputs(t, pos):
                    img[at:at + b.size] = b
                progs = progs or ds.g.compile()         # (the same programs every step)
            img, _ = RS.run_isa(cfg, progs if bucket else ds.g.compile(), img)
            got = ds.g.read(img, ds.logits)[0]
            keep = np.arange(got.size) != 3              # (the suppressed token: masked on the device)
            a, w = got[keep].astype(np.float64), want[t][keep].astype(np.float64)
            cos = float(a @ w / np.linalg.norm(a) / np.linalg.norm(w))
            w = want[t].copy()
            assert cos > 0.999, (t, cos)
            assert got[3] < -1e37
            am = ds.g.read(img, ds.am)[0]
            w[3] = -np.inf
            # the device's argmax is its own logits' (a near tie in this random model may pick the runner-up)
            assert int(am[1]) == int(np.argmax(np.where(keep, got, -np.inf))), (t, am)
            assert w[int(am[1])] >= np.max(w) - 0.02 * (np.max(w) - np.min(w[keep])), (t, am, np.argmax(w))
    finally:
        RS.Graph.qcache = None
