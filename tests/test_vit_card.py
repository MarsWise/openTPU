"""tools/vit_card.py's flow on a tiny random ViT (2 layers) on the ISA simulator: device logits against the fp32 model."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from transformers import ViTConfig, ViTForImageClassification   # noqa: E402
import vit_card                                                   # noqa: E402
from opentpu import strict as ST, torchdev as TD                  # noqa: E402
from opentpu.isasim import lean_config                            # noqa: E402


def test_tiny_vit_logits_match_fp32_and_audit_counts_host_ops():
    torch.manual_seed(0)
    cfg = ViTConfig(image_size=32, patch_size=16, num_channels=3, hidden_size=64, num_hidden_layers=2,
                    num_attention_heads=2, intermediate_size=128, num_labels=7, attn_implementation="eager")
    model = ViTForImageClassification(cfg).eval()
    x = np.random.default_rng(0).standard_normal((1, 3, 32, 32)).astype(np.float32)
    with torch.no_grad():
        want = model(pixel_values=torch.from_numpy(x)).logits.numpy()[0]
    runner = TD.Runner("isa", cfg=lean_config())
    cov = TD.Coverage()
    TD.to_device(model, runner, cov, rows=True)
    TD.hf_attention(model, TD.DeviceAttention(runner, cov, 2, 2))
    got = vit_card.run_model(model, x, runner, cov)
    cos = float(got @ want / np.linalg.norm(got) / np.linalg.norm(want))
    assert cos > 0.98, cos
    assert cov.total("device") > 0
    PL = ST.Placement("vit", "")
    vit_card.placement_from(cov, PL)
    a = ST.audit(PL, "tiny vit", ecc=[(0, 0), (0, 0)])
    assert a["FPGA COMPUTE OPERATORS"] > 0
    print(cov.report(), a["HOST COMPUTE OPERATORS"])
