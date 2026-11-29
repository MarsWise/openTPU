"""One MusicGen-small decoder layer on the ISA against transformers' MusicgenDecoderLayer (fp32), with the real
layer weights (MUSICGEN_DIR = the folder with config.json and dec_l0.npz, fp16; skipped when not set)."""
import json
import os

import numpy as np
import pytest

DIR = os.environ.get("MUSICGEN_DIR")


@pytest.mark.skipif(not DIR, reason="MUSICGEN_DIR (config.json + dec_l0.npz) is not set")
def test_decoder_layer_on_the_isa_matches_transformers():
    torch = pytest.importorskip("torch")
    from transformers.models.musicgen.configuration_musicgen import MusicgenDecoderConfig
    from transformers.models.musicgen.modeling_musicgen import MusicgenDecoderLayer
    from opentpu import musicgen_graph as MG
    from opentpu import resident as RG
    from opentpu.isasim import lean_config
    layer = int(os.environ.get("MUSICGEN_LAYER", "0"))
    cfgj = json.load(open(os.path.join(DIR, "config.json")))["decoder"]
    cfg = MusicgenDecoderConfig(**{k: v for k, v in cfgj.items() if k in MusicgenDecoderConfig().to_dict()})
    z = np.load(os.path.join(DIR, "dec_l0.npz"), allow_pickle=False)
    pre = f"decoder.model.decoder.layers.{layer}."
    w = {k: z[k].astype(np.float32) for k in z.files if k.startswith(pre)}
    cfg._attn_implementation = "eager"
    ref_layer = MusicgenDecoderLayer(cfg).eval()
    sd = {k[len(pre):]: torch.from_numpy(v) for k, v in w.items()}
    ref_layer.load_state_dict(sd, strict=True)
    rng = np.random.default_rng(7)
    n, m, d = 8, 12, cfg.hidden_size
    x = (rng.standard_normal((n, d)) * 0.5).astype(np.float32)
    enc = (rng.standard_normal((m, d)) * 0.5).astype(np.float32)
    causal = torch.full((n, n), float("-inf")).triu(1)[None, None]
    with torch.no_grad():
        ref = ref_layer(torch.from_numpy(x)[None], attention_mask=causal, use_cache=False,
                        encoder_hidden_states=torch.from_numpy(enc)[None])
        ref = (ref[0] if isinstance(ref, tuple) else ref)[0].numpy()     # [n, d] (this version returns the tensor)
    dev = lean_config(DRAM_BYTES=1 << 29)
    g = RG.Graph(dev)
    xt, et, out = MG.build(g, w, x, enc, H=cfg.num_attention_heads, pre=pre)
    img = g.image()
    g.put(img, xt, x)
    g.put(img, et, enc)
    img, _ = RG.run_isa(dev, g.compile(), img)
    got = g.read(img, out)
    cos = float((got * ref).sum() / np.linalg.norm(got) / np.linalg.norm(ref))
    rel = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
    print(f"musicgen layer {layer}: cos {cos:.5f}, rel L2 {rel:.4f}, {len(g.ops)} ops")
    assert cos > 0.995
