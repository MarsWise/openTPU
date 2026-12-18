"""opentpu/liquid_codec.py: the inverse DFT as a matmul equals torch.fft.irfft; with the real checkpoint (LIQUID_CODEC_DIR)
the decoder on the ISA follows the host."""
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_irfft_basis_is_irfft():
    from opentpu.liquid_codec import irfft_basis
    n = 64
    w = np.hanning(n + 1)[:-1]
    rng = np.random.default_rng(0)
    z = rng.standard_normal((5, n + 2)).astype(np.float32)
    got = z @ irfft_basis(n, w)
    spec = torch.complex(torch.from_numpy(z[:, :n // 2 + 1]), torch.from_numpy(z[:, n // 2 + 1:]))
    want = torch.fft.irfft(spec, n, dim=-1).numpy() * w
    assert np.abs(got - want).max() < 1e-5


@pytest.mark.skipif(not os.environ.get("LIQUID_CODEC_DIR"), reason="LIQUID_CODEC_DIR (LFM3-Omni-2B audio_tokenizer) not set")
def test_codec_decode_on_the_isa():
    import contextlib
    from opentpu import torchdev as TD
    from opentpu.isasim import lean_config
    from opentpu.liquid_codec import LiquidCodec, reference_decode, to_device
    c = LiquidCodec(os.environ["LIQUID_CODEC_DIR"])
    torch.manual_seed(0)
    codes = torch.randint(0, 2016, (1, 12, 3))
    with torch.no_grad():
        ref = c.decode(codes)
        assert torch.nn.functional.cosine_similarity(ref.flatten(), reference_decode(c, codes).flatten(), 0) > 0.99999
    r = TD.Runner("isa", cfg=lean_config(DRAM_BYTES=1 << 29))
    cov = TD.Coverage()
    to_device(c, r, cov)
    restore = TD.patch_lfm_causal_conv(r, cov)
    with contextlib.ExitStack() as st, torch.no_grad():
        st.enter_context(TD.host_counter(cov))
        st.enter_context(TD.device_ops(r, cov, min_elems=1))
        y = c.decode(codes)
    restore()
    assert torch.nn.functional.cosine_similarity(y.flatten(), ref.flatten(), 0) > 0.99
    assert cov.total("host") == 0
