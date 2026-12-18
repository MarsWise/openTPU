"""FLUX.2 [klein] through diffusers' Flux2KleinPipeline under torchdev (opentpu/flux2.py) on the ISA simulator, on tiny
random components: the transformer's denoising steps, the scheduler and the VAE decoder against the same pipeline on the
host in fp32, with no host compute (tables memoized); and the text encoder's hidden states."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
diffusers = pytest.importorskip("diffusers")


def _pipe():
    from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, \
        Flux2Transformer2DModel
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    te = Qwen3ForCausalLM(Qwen3Config(vocab_size=200, hidden_size=128, intermediate_size=256, num_hidden_layers=3,
                                      num_attention_heads=2, num_key_value_heads=1, head_dim=64)).eval()
    tr = Flux2Transformer2DModel(patch_size=1, in_channels=16, num_layers=1, num_single_layers=1,
                                 attention_head_dim=32, num_attention_heads=2, joint_attention_dim=384,
                                 timestep_guidance_channels=64, axes_dims_rope=(8, 8, 8, 8),
                                 guidance_embeds=False).eval()
    vae = AutoencoderKLFlux2(block_out_channels=(32, 32), layers_per_block=1, latent_channels=4,
                             down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2,
                             norm_num_groups=8).eval()
    for m in (tr, vae):
        with torch.no_grad():
            for p in m.parameters():
                p.add_(0.02 * torch.randn_like(p))
    p = Flux2KleinPipeline(FlowMatchEulerDiscreteScheduler(shift=3.0, use_dynamic_shifting=True),
                           vae, te, None, tr, is_distilled=True)
    p.set_progress_bar_config(disable=True)
    return p


def test_flux2_transformer_vae_isa():
    from opentpu import flux2 as F2
    from opentpu import torchdev as TD
    p = _pipe()
    memos = F2.memo_tables(p.transformer, p.text_encoder)
    emb = torch.randn(1, 12, 384) * 0.5
    run = lambda: p(prompt_embeds=emb, height=32, width=32, num_inference_steps=2, guidance_scale=1.0,
                    generator=torch.Generator().manual_seed(1), output_type="np").images[0]
    with torch.no_grad():
        ref = run()
    for m in memos:
        m.frozen = True
    runner, cov = TD.Runner("isa"), TD.Coverage()
    F2.transformer_to_device(p.transformer, runner, cov)
    F2.vae_to_device(p.vae, runner, cov)
    with torch.no_grad(), TD.host_counter(cov), TD.device_ops(runner, cov, min_elems=1):
        img = run()
    c = F2.image_cos(img - 0.5, ref - 0.5)
    assert c > 0.98, c
    assert cov.total("host") == 0, cov.report()
    host = {k: v for k, v in cov.elems.items() if v}
    print(cov.report(), host)


def test_flux2_text_encoder_isa():
    from opentpu import flux2 as F2
    from opentpu import torchdev as TD
    p = _pipe()
    te = p.text_encoder
    F2.no_lm_head(te)
    memos = F2.memo_tables(te)
    ids = torch.tensor([[5, 17, 42, 9, 100, 3, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]])
    run = lambda: torch.stack([h for h in te(input_ids=ids, attention_mask=mask, output_hidden_states=True,
                                               use_cache=False).hidden_states[1:]], 1)
    with torch.no_grad():
        ref = run().numpy()
    for m in memos:
        m.frozen = True
    runner, cov = TD.Runner("isa"), TD.Coverage()
    F2.text_encoder_to_device(te, runner, cov)
    with torch.no_grad(), TD.host_counter(cov), TD.device_ops(runner, cov, min_elems=1):
        dev = run().numpy()
    c = F2.image_cos(dev[0, :, :6], ref[0, :, :6])
    assert c > 0.99, c
    assert cov.total("host") == 0 and not any(cov.elems.values()), cov.report()
