"""FLUX.2 [klein] (black-forest-labs/FLUX.2-klein-4B: Qwen3-4B text encoder, a 4B rectified-flow transformer, the
FLUX.2 VAE) on openTPU through diffusers' own Flux2KleinPipeline under torchdev (tools/flux2_card.py).

The pipeline's code runs unchanged; its modules' compute runs on the device:
  text encoder   every nn.Linear (DeviceLinear), the attention (hf_attention -> DeviceAttention), RMSNorms and
                 SwiGLU (rows / device_ops); its LM head is left out (the pipeline reads only the hidden states of
                 layers 9, 18, 27: no_lm_head)
  transformer    every nn.Linear, the joint attention (F.scaled_dot_product_attention under device_ops ->
                 DeviceAttention), AdaLN modulation, QK RMSNorm, RoPE products, SwiGLU (device_ops)
  scheduler      the Euler step x + dt v (device_ops)
  VAE decoder    convs (DeviceConv2d), GroupNorms, SiLU, the mid-block attention (sdpa), the latents'
                 batch-norm denormalization (device_ops)
Weights larger than DRAM: the text encoder's are resident while it runs, then released; the transformer's resident
until DRAM is full and the rest streamed from the host with each call (Runner.stream).
Tables (input steps, computed once on the host like a schedule's constants): the RoPE cos / sin of the image and
text positions, the sinusoidal timestep features of the 4 timesteps, the text encoder's RoPE tables (memo_tables:
each module's output memoized by its input, first computed by the host reference run).
"""
from __future__ import annotations

import numpy as np

TABLE_MODULES = ("Flux2PosEmbed", "Timesteps", "Qwen3RotaryEmbedding")


def _vals(args, kwargs):
    import torch
    return [a.detach().cpu().numpy().astype(np.float64) if isinstance(a, torch.Tensor) else a
            for a in list(args) + [kwargs[k] for k in sorted(kwargs)]]


def _close(u, v) -> bool:
    if len(u) != len(v):
        return False
    for a, b in zip(u, v):
        if isinstance(a, np.ndarray) != isinstance(b, np.ndarray):
            return False
        if isinstance(a, np.ndarray):
            if a.shape != b.shape or not np.allclose(a, b, rtol=1e-5, atol=1e-6):
                return False
        elif a != b:
            return False
    return True


class Memo:
    """A module's forward memoized by its inputs' values: a table computed once (on the first call, the host reference
    run's) and read back afterwards for inputs equal to within 1e-5 (a timestep t / 1000 * 1000 scaled on the device
    differs from the host's in the last bits). `frozen`: a miss raises (the device run computes no table on the
    host)."""

    def __init__(self, m):
        self.m, self.f, self.cache, self.frozen = m, m.forward, [], False
        self.skip = type(m).__name__.endswith("RotaryEmbedding")    # (its x only gives the dtype)

    def __call__(self, *args, **kwargs):
        k = _vals(args[1:] if self.skip else args, kwargs)
        for kk, out in self.cache:
            if _close(k, kk):
                return out
        if self.frozen:
            raise RuntimeError(f"{type(self.m).__name__}: a table not computed beforehand")
        out = self.f(*args, **kwargs)
        self.cache.append((k, out))
        return out


def memo_tables(*models) -> list:
    out = []
    for model in models:
        for m in model.modules():
            if type(m).__name__ in TABLE_MODULES:
                m.forward = Memo(m)
                out.append(m.forward)
    return out


def no_lm_head(text_encoder) -> None:
    """The pipeline uses the text encoder's hidden states only: its LM head (151K x 2560) is not computed."""
    import torch.nn as nn
    text_encoder.lm_head = nn.Identity()


def text_encoder_to_device(te, runner, cov) -> int:
    from . import torchdev as TD
    n = TD.to_device(te, runner, cov, rows=True)
    c = te.config
    TD.hf_attention(te, TD.DeviceAttention(runner, cov, c.num_attention_heads, c.num_key_value_heads))
    return n


def transformer_to_device(tr, runner, cov) -> int:
    from . import torchdev as TD
    return TD.to_device(tr, runner, cov, rows=True)


def vae_to_device(vae, runner, cov) -> int:
    from . import torchdev as TD
    return TD.to_device(vae.decoder, runner, cov, rows=True) + \
        (TD.to_device(vae.post_quant_conv, runner, cov) if getattr(vae, "post_quant_conv", None) is not None else 0)


def image_cos(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def psnr(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    mse = float(((a - b) ** 2).mean())
    return 99.0 if mse == 0 else float(10 * np.log10(1.0 / mse))
