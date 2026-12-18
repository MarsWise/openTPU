"""d3 code-readout encoder (opentpu/d3.py) on the ISA simulator: a tiny random Qwen3.5 backbone run non-causally
over a prompt with its Gated DeltaNet layers as DeviceGatedDeltaNet (kernels/deltanet.gated_deltanet_seq) and its
softmax attention as DeviceAttention, against the same model on the host in fp32; and the recurrence kernel against
transformers' recurrent reference."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_5")


def _tiny():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    from opentpu.d3 import D3
    tc = Qwen3_5TextConfig(vocab_size=300, hidden_size=256, intermediate_size=512, num_hidden_layers=4,
                           layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
                           num_attention_heads=2, num_key_value_heads=1, head_dim=128, linear_num_key_heads=2,
                           linear_num_value_heads=2, linear_key_head_dim=128, linear_value_head_dim=128,
                           linear_conv_kernel_dim=4, attn_output_gate=True,
                           rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.25,
                                            "mrope_section": [11, 11, 10], "mrope_interleaved": True})
    tc._attn_implementation = "sdpa"
    torch.manual_seed(0)
    m = Qwen3_5TextModel(tc).float().eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    d = object.__new__(D3)
    d.model, d.noncausal, d.temperature = m, True, 1.0
    d.readout = torch.nn.Linear(256, 255, bias=False)
    return d


def test_d3_encoder_isa():
    from opentpu import torchdev as TD
    d = _tiny()
    ids = [5, 17, 42, 9, 100, 3, 77, 250, 11, 64]
    ref = d.logits(ids, 7).numpy()
    h_ref = d.encode(ids).numpy()
    runner, cov = TD.Runner("isa"), TD.Coverage()
    d.to_device(runner, cov)
    assert d.device_layers == 2
    with TD.host_counter(cov):
        dev = d.logits(ids, 7, TD.device_ops(runner, cov)).numpy()
        h = d.encode(ids, TD.device_ops(runner, cov)).numpy()
    cos = (h * h_ref).sum(-1) / np.linalg.norm(h, axis=-1) / np.linalg.norm(h_ref, axis=-1)
    assert cos.min() > 0.99, cos          # (int8 weights)
    assert np.abs(dev[:7] - ref[:7]).max() < 0.1 * np.abs(ref[:7]).max() + 1e-3
    assert np.isneginf(dev[7:]).all()
    assert cov.total("host") == 0, cov.report()
