"""Liquid Codec (LiquidAI/LFM3-Omni-2B's audio_tokenizer: 24 kHz audio <-> 12 FSQ codebooks at 12.5 frames/s), written from
the checkpoint's modeling_liquid_codec.py by reading it (that file is never imported or run: no trust_remote_code). The two
backbones are transformers' native Lfm3Model with the checkpoint's own geometry (configuration_liquid_codec.lfm_config):
8 layers, 512 wide, short convs (k 7) and gated GQA attention at layers 2, 4, 6 (8 Q / 2 KV heads of 64), sandwich norms,
FFN 2304; the encoder's attention is full causal, the decoder's a 30-token sliding window.

  encode: reflect pad -> STFT (n_fft 1280, hop 320, Hann) -> [log1p|X|, Re X / |X|, Im X / |X|] (1923 features) ->
          Conv1d 1x1 + SiLU -> Conv1d k3 (causal: padding 2, cut to length) + SiLU -> Conv1d k6 stride 6 (frames of 1920
          samples) -> Lfm3 encoder -> Linear 512 -> 256 -> FSQ (Linear 256 -> 48, 12 groups of levels (8, 7, 6, 6))
  decode: FSQ codes -> latents -> Linear 48 -> 256 -> Linear 256 -> 512 -> nearest x6 (75 frames/s) -> Lfm3 decoder
          (window 30) -> Linear 512 -> 1282 (641 log magnitudes, 641 phases) -> polar -> iSTFT (irfft, Hann, overlap-add)
          -> trim 480 a side -> / the window envelope

Every stage here is plain torch: run it under torchdev (to_device + device_ops + hf_attention + patch_lfm_causal_conv) and
the linears, convolutions, norms, attention, short convs and the inverse DFT (`irfft_basis` as a matmul) go to the device."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def lfm_config(cfg: dict, sliding_window: int | None = None):
    """configuration_liquid_codec.LiquidCodecConfig.lfm_config, as a transformers Lfm3Config."""
    from transformers import Lfm3Config
    kind = "full_attention" if sliding_window is None else "sliding_attention"
    return Lfm3Config(vocab_size=1, pad_token_id=None, bos_token_id=None, eos_token_id=None,
                      hidden_size=cfg["encoder_dim"], intermediate_size=2304, num_hidden_layers=8,
                      num_attention_heads=8, num_key_value_heads=2, head_dim=64, max_position_embeddings=131_072,
                      norm_eps=1e-5, conv_L_cache=7, conv_bias=False, use_sandwich_norm=True, use_attention_gate=True,
                      layer_types=[kind if i in (2, 4, 6) else "conv" for i in range(8)], sliding_window=sliding_window,
                      rope_parameters={kind: {"rope_type": "default", "rope_theta": 1_000_000.0,
                                              "partial_rotary_factor": 1.0}},
                      use_cache=False, tie_word_embeddings=False)


RENAME = ((".self_attn.gate_proj.", ".self_attn.g_proj."),)


def irfft_basis(n_fft: int, window) -> np.ndarray:
    """[2 * bins, n_fft]: frames = [Re | Im] @ basis is torch.fft.irfft(Re + i Im, n_fft, norm="backward") * window
    (the imaginary parts of the DC and Nyquist bins drop out, as irfft drops them)."""
    bins = n_fft // 2 + 1
    t = np.arange(n_fft)[None, :]
    k = np.arange(bins)[:, None]
    ang = 2 * np.pi * k * t / n_fft
    f = np.full((bins, 1), 2.0 / n_fft)
    f[[0, -1]] = 1.0 / n_fft
    re, im = np.cos(ang) * f, -np.sin(ang) * f
    im[[0, -1]] = 0.0
    return (np.concatenate([re, im]) * np.asarray(window, np.float64)[None, :]).astype(np.float32)


class LiquidCodec:
    """The codec's modules with the checkpoint's tensors in float32 (torch.nn modules, so torchdev can move them)."""

    def __init__(self, model_dir):
        import torch
        import torch.nn as nn
        from safetensors import safe_open
        from transformers.models.lfm3.modeling_lfm3 import Lfm3Model
        d = Path(model_dir)
        self.cfg = c = json.loads((d / "config.json").read_text())
        nf = c["stft_n_fft"] // 2 + 1
        self.n_fft, self.hop, self.win = c["stft_n_fft"], c["stft_hop_length"], c["stft_win_length"]
        self.stack, self.frame = c["stft_frame_stack"], c["frame_samples"]
        self.levels = list(c["fsq_levels"])
        self.n_q = c["n_q"]
        E, Q = c["encoder_dim"], c["quantizer_dim"]
        m = nn.Module()
        m.in_proj = nn.Conv1d(3 * nf, c["encoder_conv_dim"], 1)
        m.conv = nn.Conv1d(c["encoder_conv_dim"], c["encoder_conv_dim"], 3, padding=2)
        m.out = nn.Conv1d(c["encoder_conv_dim"], E, self.stack, stride=self.stack)
        m.encoder = Lfm3Model(lfm_config(c))
        m.decoder = Lfm3Model(lfm_config(c, c["decoder_window"]))
        for b in (m.encoder, m.decoder):
            b.embed_tokens = None
        m.to_quantizer = nn.Linear(E, Q)
        m.project_in = nn.Linear(Q, len(self.levels) * self.n_q)
        m.project_out = nn.Linear(len(self.levels) * self.n_q, Q)
        m.from_quantizer = nn.Linear(Q, E)
        m.lin = nn.Linear(E, 2 * nf)
        names = {"frontend.in_proj": "in_proj", "frontend.conv": "conv", "frontend.out": "out",
                 "encoder.lfm": "encoder", "decoder.lfm": "decoder", "to_quantizer": "to_quantizer",
                 "quantizer.project_in": "project_in", "quantizer.project_out": "project_out",
                 "from_quantizer": "from_quantizer", "decoder.lin": "lin"}
        sd = {}
        with safe_open(str(d / "model.safetensors"), "pt") as f:
            for k in f.keys():
                if k == "decoder.istft.window":
                    self.window = f.get_tensor(k).float()
                    continue
                for a, b in names.items():
                    if k.startswith(a + "."):
                        n = b + k[len(a):]
                        for x, y in RENAME:
                            n = n.replace(x, y)
                        sd[n] = f.get_tensor(k).float()
                        break
                else:
                    raise KeyError(f"unmapped codec tensor {k}")
        missing, extra = m.load_state_dict(sd, strict=False)
        missing = [k for k in missing if "rotary" not in k and "inv_freq" not in k]
        if missing or extra:
            raise KeyError(f"codec tensors: missing {missing[:4]}, unexpected {extra[:4]}")
        self.m = m.float().eval()
        self.basis = torch.from_numpy(irfft_basis(self.n_fft, self.window.numpy()))
        self.w2 = self.window.square()                         # (the window's square: a constant)
        self.bins = nf

    # -- FSQ ------------------------------------------------------------------------------------------
    def _consts(self):
        import torch
        lv = torch.tensor(self.levels)
        basis = torch.tensor([math.prod(self.levels[:i]) for i in range(len(self.levels))])
        return lv, basis

    def quantize(self, latents):
        """latents [B, T, 256] -> codes [B, 12, T] (FSQ, the checkpoint's _bound / round / index)."""
        import torch
        lv, basis = self._consts()
        z = self.m.project_in(latents).float()
        z = z.reshape(*z.shape[:-1], self.n_q, len(self.levels))
        half = (lv - 1) * (1 + 1e-3) / 2
        off = torch.where(lv % 2 == 0, 0.5, 0.0)
        z = torch.tanh(z + torch.atanh(off / half)) * half - off
        hw = lv // 2
        codes = z.round() / hw
        idx = ((codes * hw + hw) * basis).sum(-1).round().long()
        return idx.transpose(1, 2)

    def dequantize(self, codes):
        """codes [B, 12, T] -> [B, T, 48] FSQ latents in [-1, 1]: each code's four digits looked up in a table of
        (d - L // 2) / (L // 2) (numpy on the host: a code -> value table lookup, like an embedding row's)."""
        import torch
        lv = np.asarray(self.levels)
        basis = np.asarray([math.prod(self.levels[:i]) for i in range(len(self.levels))])
        hw = lv // 2
        idx = np.asarray(codes.detach().cpu()).transpose(0, 2, 1)[..., None]
        z = ((idx // basis) % lv - hw) / hw
        return torch.from_numpy(z.reshape(*z.shape[:-2], -1).astype(np.float32))

    # -- encode / decode -------------------------------------------------------------------------------
    def features(self, audio):
        import torch
        import torch.nn.functional as F
        pad = self.win - self.hop
        a = F.pad(audio.float()[:, None], (pad // 2, pad - pad // 2), mode="reflect")[:, 0]
        X = torch.stft(a, n_fft=self.n_fft, hop_length=self.hop, win_length=self.win, window=self.window,
                       center=False, return_complex=True)
        mag = X.abs()
        den = mag.clamp_min(1e-5)
        return torch.cat((torch.log1p(mag), X.real / den, X.imag / den), dim=1)

    def encode(self, audio):
        """audio [B, n] 24 kHz -> codes [B, 12, frames]."""
        import torch
        import torch.nn.functional as F
        n = -(audio.shape[-1] // -self.frame) * self.frame
        audio = F.pad(audio, (0, n - audio.shape[-1]))
        m = self.m
        h = F.silu(m.in_proj(self.features(audio)))
        h = F.silu(m.conv(h)[:, :, :h.shape[-1]])
        h = m.out(h).transpose(1, 2)
        h = m.encoder(inputs_embeds=h, use_cache=False).last_hidden_state
        with torch.no_grad():
            return self.quantize(m.to_quantizer(h))

    def spectrum(self, codes):
        """codes -> the decoder's [B, T * 6, 1282] (log magnitudes | phases)."""
        import torch.nn.functional as F
        import torch
        m = self.m
        e = m.from_quantizer(m.project_out(self.dequantize(codes)))
        # nearest-exact x6 is each frame repeated 6 times (a layout copy, numpy on the host)
        e = torch.from_numpy(np.repeat(e.detach().cpu().numpy(), self.stack, axis=1))
        h = m.decoder(inputs_embeds=e.contiguous(), use_cache=False).last_hidden_state
        return m.lin(h)

    def istft(self, spec):
        """[B, F, 1282] -> audio [B, (F - 1) * hop + win - 2 * trim] (/ the envelope): polar, irfft as a matmul with
        irfft_basis, overlap-add."""
        import torch
        logm, ang = spec[..., :self.bins], spec[..., self.bins:]
        mag = torch.exp(logm)
        z = torch.cat([mag * torch.cos(ang), mag * torch.sin(ang)], dim=-1)
        frames = z @ self.basis if not hasattr(self, "irfft") else self.irfft(z)      # [B, F, n_fft]
        B, F, N = frames.shape
        out = torch.zeros(B, (F - 1) * self.hop + N)
        env = torch.zeros((F - 1) * self.hop + N)
        w2 = self.w2
        for i in range(F):                                     # overlap-add (a layout sum: hop 320, 4 frames a sample)
            out[:, i * self.hop:i * self.hop + N] += frames[:, i]
            env[i * self.hop:i * self.hop + N] += w2
        trim = (self.win - self.hop) // 2
        return out[:, trim:-trim] / env[trim:-trim]

    def decode(self, codes):
        return self.istft(self.spectrum(codes))


def to_device(codec: LiquidCodec, runner, cov, wsplit: bool = True) -> int:
    """The codec's modules on the device (torchdev), and its inverse DFT as a device linear (irfft_basis; int8 hi + lo by
    default: exp(log magnitude) magnifies the spectrum's error); returns the modules moved. Run the decode inside
    torchdev.device_ops (polar's exp / cos / sin and the products) with patch_lfm_causal_conv active."""
    import torch.nn as nn
    from . import torchdev as TD
    n = TD.to_device(codec.m, runner, cov, rows=True, wsplit=wsplit)
    TD.hf_attention(codec.m, TD.DeviceAttention(runner, cov, 8, 2))
    lin = nn.Linear(codec.basis.shape[0], codec.basis.shape[1], bias=False)
    lin.weight.data = codec.basis.t().contiguous()
    codec.irfft = TD.DeviceLinear(lin, runner, cov, "istft.irfft", wsplit, op="irfft")
    return n + 1


def reference_decode(codec: LiquidCodec, codes):
    """The checkpoint's own istft path (torch.fft.irfft and fold) on the same spectrum: the check of irfft_basis."""
    import torch
    import torch.nn.functional as F
    spec = codec.spectrum(codes)
    logm, ang = torch.chunk(spec.transpose(1, 2).contiguous(), 2, 1)
    S = torch.polar(logm.float().exp(), ang.float())
    nfr = S.shape[-1]
    frames = torch.fft.irfft(S, codec.n_fft, dim=1, norm="backward") * codec.window[None, :, None]
    size = (nfr - 1) * codec.hop + codec.win
    fold = {"output_size": (1, size), "kernel_size": (1, codec.win), "stride": (1, codec.hop)}
    audio = F.fold(frames, **fold)[:, 0, 0]
    env = F.fold(codec.window.square().expand(1, nfr, -1).transpose(1, 2), **fold)[0, 0, 0]
    trim = (codec.win - codec.hop) // 2
    return audio[:, trim:-trim] / env[trim:-trim]
