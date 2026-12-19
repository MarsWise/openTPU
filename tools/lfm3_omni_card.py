"""LFM3-Omni-2B (LiquidAI, 2.17B) on the device through torchdev, component by component (--part vision | audio | depth | all).
Vision side:
the vision tower (14 layers: 7 short-conv blocks with a depthwise 3x3 spatial conv, 6 GQA attention blocks with axial RoPE, SwiGLU MLPs;
164M parameters) and the multimodal projector (pixel-unshuffled LayerNorm + MLP into the backbone's 2048 width, 25M), with the real
checkpoint's weights. Linears, convolutions (MXU conv2d / VPU depthwise2d), RMSNorm / SiLU / multiply rows ops and the vision attention
run as device kernels; the host does the axial RoPE tables, the patch grouping, softmax-free bookkeeping and every op the Coverage
counts as host. Audio side (--part audio): the 3-stride-2 conv downsampler (a depthwise 3x3 included), the 17-layer LFM2 conv/attention
encoder (hidden 768, sliding window 32: only inputs of at most 32 tokens, where the window mask is plain causal; a longer input raises)
and the audio projector. Depth decoder (--part depth): the 3-layer bidirectional LFM3 trunk over the 12 codebook slots and the 12 tied
codebook heads (2017 logits each); the codes' embedding lookups are one-hot MXU products (the host builds the one-hot from the codes). The LiquidCodec tokenizer and
the 1.73B backbone are separate stages (see docs/nextgen/MODEL_COMPATIBILITY.md); this tool does not claim them.

    python tools/lfm3_omni_card.py MODEL_DIR [--part vision|audio|depth|all] [--backend isa|board] [--grid 1 4 4] [--tf-path DIR]

MODEL_DIR: LiquidAI/LFM3-Omni-2B (LFM Open License v1.0; the weights are not in this repository). The checkpoint's own
modeling code is NOT run (trust_remote_code is not used): the vision tower is transformers' native `lfm3_vl` Lfm3VlVisionModel
(transformers >= 5.24; --tf-path puts a newer transformers first on sys.path) loaded with the checkpoint's tensors under one key
rename (patchifier -> patch_embed, q/k_layernorm -> q/k_norm). Checks, against the same modules in fp32 on the host:
tower output cosine, projector output cosine. Evidence: ISA SIMULATED (--backend isa) or PHYSICAL FPGA VERIFIED (board)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

KEY_RENAME = (("patchifier.", "patch_embed."), (".q_layernorm.", ".q_norm."), (".k_layernorm.", ".k_norm."))


def cosine(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def load_vision(model_dir: str):
    """(vision tower, projector, config dict) in fp32 from the Omni checkpoint's safetensors."""
    import torch
    from safetensors import safe_open
    from transformers.models.lfm3_vl import configuration_lfm3_vl as C
    from transformers.models.lfm3_vl import modeling_lfm3_vl as M
    cfg = json.load(open(Path(model_dir) / "config.json"))
    vc = C.Lfm3VlVisionConfig(**{k: v for k, v in cfg["vision_config"].items() if k not in ("model_type", "dtype")})
    tower = M.Lfm3VlVisionModel(vc).float().eval()
    top = C.Lfm3VlConfig(vision_config=vc.to_dict(), projector_hidden_size=cfg["projector_hidden_size"],
                         text_config={"hidden_size": cfg["text_config"]["hidden_size"], "num_hidden_layers": 1,
                                      "layer_types": ["conv"], "vocab_size": cfg["text_config"]["vocab_size"],
                                      "intermediate_size": cfg["text_config"]["intermediate_size"]})
    proj = M.Lfm3VlMultiModalProjector(top).float().eval()
    sd_t, sd_p = {}, {}
    with safe_open(str(Path(model_dir) / "model.safetensors"), "pt") as f:
        for k in f.keys():
            if k.startswith("model.vision_tower."):
                n = k[len("model.vision_tower."):]
                for a, b in KEY_RENAME:
                    n = n.replace(a, b)
                sd_t[n] = f.get_tensor(k).float()
            elif k.startswith("model.multi_modal_projector."):
                sd_p[k[len("model.multi_modal_projector."):]] = f.get_tensor(k).float()
    for m, sd, what in ((tower, sd_t, "vision tower"), (proj, sd_p, "projector")):
        r = m.load_state_dict(sd, strict=False)
        if r.missing_keys or r.unexpected_keys:
            raise SystemExit(f"{what}: checkpoint keys do not match transformers' module: {r}")
    return tower, proj, cfg


def _cfg_dict(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in ("model_type", "dtype", "architectures", "_name_or_path", "id2label", "label2id")}


def _load(model_dir: str, prefix: str, modules: dict):
    """Load the checkpoint tensors under `prefix` into the given modules ({sub-prefix: module}); every key must match both ways."""
    from safetensors import safe_open
    with safe_open(str(Path(model_dir) / "model.safetensors"), "pt") as f:
        for sub, m in modules.items():
            # the checkpoint (and its vendored modeling_lfm3.py) names the attention's per-head gate `gate_proj`; transformers 5.24 `g_proj`
            sd = {k[len(prefix + sub):].replace("self_attn.gate_proj.", "self_attn.g_proj."): f.get_tensor(k).float()
                  for k in f.keys() if k.startswith(prefix + sub)}
            r = m.load_state_dict(sd, strict=False)
            if r.missing_keys or r.unexpected_keys:
                raise SystemExit(f"{prefix + sub}: checkpoint keys do not match the module: {r}")


def build_audio(model_dir: str, cfg: dict):
    """(downsampler, native Lfm2Model encoder, projector) of the audio input side, fp32, real weights."""
    import torch
    import torch.nn as nn
    from transformers.models.lfm2 import configuration_lfm2 as C2
    from transformers.models.lfm2 import modeling_lfm2 as M2
    ac = cfg["audio_encoder_config"]
    ch = ac["conv_channels"]
    conv = {"kernel_size": 3, "stride": 2, "padding": 1}

    class Downsampler(nn.Module):             # modeling_lfm3_omni.Lfm3OmniDownsampler (read, not executed), without the padding masks
        def __init__(self):
            super().__init__()
            self.conv_in = nn.Conv2d(1, ch, **conv)
            self.conv_mid = nn.Conv2d(ch, ch, groups=ch, **conv)
            self.lin_mid = nn.Conv2d(ch, ch, kernel_size=1)
            self.conv_end = nn.Conv2d(ch, ch, groups=ch, **conv)
            self.lin_end = nn.Conv2d(ch, ch, kernel_size=1)
            self.lin_out = nn.Conv1d(ac["num_mel_bins"] * ch // 8, ac["hidden_size"], kernel_size=1)
            self.act = nn.SiLU()

        def forward(self, x):                  # x [B, mel, frames]
            h = self.act(self.conv_in(x.unsqueeze(1)))
            h = self.act(self.lin_mid(self.conv_mid(h)))
            h = self.act(self.lin_end(self.conv_end(h)))
            return self.lin_out(h.flatten(1, 2))

    class Projector(nn.Module):               # Lfm3OmniProjector
        def __init__(self):
            super().__init__()
            n, o = ac["hidden_size"], cfg["text_config"]["hidden_size"]
            self.layer_norm, self.linear_1, self.act, self.linear_2 = nn.LayerNorm(n), nn.Linear(n, o), nn.GELU(), nn.Linear(o, o)

        def forward(self, x):
            return self.linear_2(self.act(self.linear_1(self.layer_norm(x))))
    ds, pj = Downsampler().float().eval(), Projector().float().eval()
    lfm = M2.Lfm2Model(C2.Lfm2Config(**_cfg_dict(ac["text_config"]))).float().eval()
    lfm.embed_tokens = None
    _load(model_dir, "model.", {"audio_encoder.downsample.": ds, "audio_encoder.lfm.": lfm, "audio_projector.": pj})
    return ds, lfm, pj, ac["sliding_window"]


def build_depth(model_dir: str, cfg: dict):
    """The depth decoder: depth_linear, the native bidirectional Lfm3Model trunk (no token embedding), 12 codebook embeddings with their
    norms, and 12 tied heads (nn.Linear sharing the embedding's weight, so the device multiplies by it)."""
    import torch
    import torch.nn as nn
    from transformers.models.lfm3 import configuration_lfm3 as C3
    from transformers.models.lfm3 import modeling_lfm3 as M3
    dc, nb = cfg["depth_config"], cfg["num_codebooks"]
    hid, V = dc["hidden_size"], cfg["codebook_size"]

    class Cb(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding, self.embedding_norm = nn.Embedding(V, hid), M3.Lfm3RMSNorm(hid, eps=dc["norm_eps"])

    class Depth(nn.Module):
        def __init__(self):
            super().__init__()
            self.depth_linear = nn.Linear(cfg["text_config"]["hidden_size"], nb * hid)
            self.mask_embedding = nn.Parameter(torch.zeros(hid))
            self.model = M3.Lfm3Model(C3.Lfm3Config(**_cfg_dict(dc)))
            self.model.embed_tokens = None
            self.depth_embeddings = nn.ModuleList(Cb() for _ in range(nb))
            self.heads = None

        def tie_heads(self):
            self.heads = nn.ModuleList()
            for cb in self.depth_embeddings:
                h = nn.Linear(hid, V, bias=False)
                h.weight = cb.embedding.weight
                self.heads.append(h)

        def forward(self, hidden, codes, masked):      # Lfm3OmniDepthDecoder.forward (read, not executed)
            x = self.depth_linear(hidden).unflatten(-1, (nb, hid))
            emb = torch.stack([cb.embedding(codes[..., i]) for i, cb in enumerate(self.depth_embeddings)], dim=-2)
            x = x + torch.where(masked[..., None], self.mask_embedding.to(emb.dtype), emb)
            out = self.model(inputs_embeds=x, attention_mask={"full_attention": None}, is_causal=False, use_cache=False).last_hidden_state
            return torch.stack([self.heads[i](cb.embedding_norm(out[:, i])) for i, cb in enumerate(self.depth_embeddings)], dim=1)
    d = Depth().float().eval()
    _load(model_dir, "model.depth_decoder.", {"": d})
    d.tie_heads()
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("--part", default="vision", choices=("vision", "audio", "depth", "all"))
    ap.add_argument("--backend", default="board", choices=("isa", "board"))
    ap.add_argument("--grid", type=int, nargs=3, default=[1, 4, 4], metavar=("T", "H", "W"),
                    help="the patch grid (temporal, height, width) of the one synthetic image; H, W even (2x2 merge)")
    ap.add_argument("--frames", type=int, default=64, help="mel frames of the synthetic audio (8 per encoder token; at most 256 = 32 tokens)")
    ap.add_argument("--tf-path", default=None, help="a directory holding transformers >= 5.24 (lfm3_vl), put first on sys.path")
    ap.add_argument("--wsplit", action="store_true", help="int8 hi + lo weight halves (about 16-bit weights): separates weight-quantization "
                    "error from a bug")
    ap.add_argument("--dev", default="/dev/xdma0")
    from opentpu import strict as ST
    ST.add_args(ap)
    a = ap.parse_args()
    if a.tf_path:
        sys.path.insert(0, a.tf_path)
    PL = ST.Placement.from_args("lfm3_omni_card", a)
    import contextlib
    import torch
    try:
        from transformers.models.lfm3_vl import modeling_lfm3_vl  # noqa: F401
    except ImportError:
        raise SystemExit("transformers with lfm3_vl / lfm2 / lfm3 (>= 5.24) is required: pip install --target DIR transformers==5.24.1; "
                         "then --tf-path DIR")
    from opentpu import torchdev as TD
    from vit_card import placement_from
    want = ("vision", "audio", "depth") if a.part == "all" else (a.part,)
    cfg = json.load(open(Path(a.model) / "config.json"))
    torch.manual_seed(0)
    parts: dict = {}                       # name -> (modules to move, forward -> {output name: tensor})
    if "vision" in want:
        tower, proj, _ = load_vision(a.model)
        T, H, W = a.grid
        vc = tower.config
        g = torch.tensor([[T, H, W]])
        px = torch.randn(T * H * W, vc.in_channels * vc.temporal_patch_size * vc.patch_size ** 2)

        def vfwd(tower=tower, proj=proj, g=g, px=px):
            h = tower(px, grid_thw=g).last_hidden_state
            return {"vision tower": h, "vision projector": proj(h)}
        parts["vision"] = ([tower, proj], vfwd)
    if "audio" in want:
        ds, lfm, apj, window = build_audio(a.model, cfg)
        if a.frames % 8 or a.frames // 8 > window:
            raise SystemExit(f"--frames must be a multiple of 8 and at most {8 * window}: the encoder's sliding window ({window} tokens) "
                             "is not a key prefix mask for longer inputs, and the device attention takes prefix masks only")
        mel = torch.randn(1, cfg["audio_encoder_config"]["num_mel_bins"], a.frames)

        keep: dict = {}

        def afwd(ds=ds, lfm=lfm, apj=apj, mel=mel):
            h = lfm(inputs_embeds=ds(mel).transpose(1, 2), use_cache=False).last_hidden_state
            keep.setdefault("h_ref", h.detach().clone())      # the first (host reference) pass's encoder output
            return {"audio downsampler": ds(mel).transpose(1, 2), "audio encoder": h,
                    "audio projector (reference encoder output in)": apj(keep["h_ref"]),
                    "audio projector (device encoder output in)": apj(h)}
        parts["audio"] = ([ds, lfm, apj], afwd)
    if "depth" in want:
        dd = build_depth(a.model, cfg)
        nf, nb = 2, cfg["num_codebooks"]
        hid = torch.randn(nf, cfg["text_config"]["hidden_size"])
        codes = torch.randint(0, cfg["codebook_size"], (nf, nb))
        masked = torch.rand(nf, nb) < 0.5

        def dfwd(dd=dd, hid=hid, codes=codes, masked=masked):
            return {"depth decoder logits": dd(hid, codes, masked)}
        parts["depth"] = ([dd], dfwd)
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"CHECK {'PASS' if ok else 'FAIL'}: {what}" + (f" ({detail})" if detail else ""), flush=True)
        fails += 0 if ok else 1
    refs = {}
    t0 = time.time()
    with torch.no_grad():
        for name, (_, fwd) in parts.items():
            refs.update({k: v.clone() for k, v in fwd().items()})
    print(f"reference (fp32, host): {time.time() - t0:.1f} s: " + ", ".join(f"{k} {tuple(v.shape)}" for k, v in refs.items()), flush=True)
    board = ecc0 = None
    if a.backend == "isa":
        from opentpu.isasim import lean_config
        runner = TD.Runner("isa", cfg=lean_config(DRAM_BYTES=1 << 30))   # the weights are int8 (~170 MB per 164M parameters)
    else:
        from opentpu.host import memcal
        from opentpu.host.board import Board, XdmaTransport, device_config
        board = Board(XdmaTransport(a.dev), check=False)
        info = board.info()
        ecc0 = memcal.ecc(board.t)
        print(f"card: build {info.get('build_id') or 0:08x}, ECC {ecc0}", flush=True)
        runner = TD.Runner("board", cfg=device_config(info), board=board)
    cov = TD.Coverage()
    moved = 0
    for models, _ in parts.values():
        for m in models:
            moved += TD.to_device(m, runner, cov, rows=True, wsplit=a.wsplit, embeds=True)
            TD.hf_attention(m, TD.DeviceAttention(runner, cov, 1, 1))
    print(f"{moved} modules on the device", flush=True)
    restore = TD.patch_lfm_causal_conv(runner, cov)
    t0 = time.time()
    got = {}
    try:
        with contextlib.ExitStack() as st, torch.no_grad():
            st.enter_context(TD.host_counter(cov))
            st.enter_context(TD.device_ops(runner, cov, min_elems=1))
            for name, (_, fwd) in parts.items():
                got.update(fwd())
    finally:
        restore()
    print(f"device run: {time.time() - t0:.1f} s", flush=True)
    worst = 1.0
    # The device attention keeps K and V in int8 (the KV cache's format, shared with the LLMs): about 1-2% relative error per attention layer
    # (measured on the encoder's head shape), which the 7 attention layers of the audio encoder accumulate; the encoder's last hidden state has
    # one channel ~350x the median (16.8 vs 0.048), so the projector's LayerNorm scales the small channels' error up. The end-to-end projector
    # therefore has a lower bar (0.90) than the projector fed the reference encoder output (0.99); both numbers are printed.
    bar = {"audio projector (device encoder output in)": 0.90}
    for k, v in got.items():
        c = cosine(v, refs[k])
        worst = min(worst, c)
        print(f"{k} cosine {c:.5f}", flush=True)
        check(c > bar.get(k, 0.98 if "audio projector" not in k else 0.99), f"{k} on the device close to fp32", f"cos {c:.5f}")
    if "depth decoder logits" in got:
        agree = float((got["depth decoder logits"].argmax(-1) == refs["depth decoder logits"].argmax(-1)).float().mean())
        print(f"depth decoder: the device picks the fp32 reference's code in {agree * 100:.0f}% of the {got['depth decoder logits'].shape[0] * got['depth decoder logits'].shape[1]} codebook slots", flush=True)
    print(cov.report(), flush=True)
    if board is not None:
        e1 = memcal.ecc(board.t)
        PL.ecc = e1
        from opentpu.host.memcal import ECC_CHECK as _ECC_CHECK, ecc_ok as _ecc_ok
        check(_ecc_ok(ecc0, e1), _ECC_CHECK, f"{ecc0} -> {e1}")
    placement_from(cov, PL)
    print(PL.report(), flush=True)
    ST.audit_print(PL, f"LFM3-Omni-2B ({', '.join(parts)} part(s) only)", cycles=runner.cycles,
                   reference=f"transformers native lfm3_vl / lfm2 / lfm3 modules, fp32; worst cosine {worst:.5f}")
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    from opentpu import strict as _ST
    sys.exit(_ST.guard(main))
