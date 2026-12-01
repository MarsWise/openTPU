"""LFM3-Omni-2B (LiquidAI, 2.17B) on the device through torchdev, component by component. This file is the vision side:
the vision tower (14 layers: 7 short-conv blocks with a depthwise 3x3 spatial conv, 6 GQA attention blocks with axial RoPE, SwiGLU MLPs;
164M parameters) and the multimodal projector (pixel-unshuffled LayerNorm + MLP into the backbone's 2048 width, 25M), with the real
checkpoint's weights. Linears, convolutions (MXU conv2d / VPU depthwise2d), RMSNorm / SiLU / multiply rows ops and the vision attention
run as device kernels; the host does the axial RoPE tables, the patch grouping, softmax-free bookkeeping and every op the Coverage
counts as host. The audio encoder, the depth decoder, the LiquidCodec tokenizer and the 1.73B backbone are separate stages (see
docs/nextgen/MODEL_COMPATIBILITY.md); this tool does not claim them.

    python tools/lfm3_omni_card.py MODEL_DIR [--backend isa|board] [--grid 1 4 4] [--tf-path DIR]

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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("--backend", default="board", choices=("isa", "board"))
    ap.add_argument("--grid", type=int, nargs=3, default=[1, 4, 4], metavar=("T", "H", "W"),
                    help="the patch grid (temporal, height, width) of the one synthetic image; H, W even (2x2 merge)")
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
    import torch
    try:
        from transformers.models.lfm3_vl import modeling_lfm3_vl  # noqa: F401
    except ImportError:
        raise SystemExit("transformers with lfm3_vl (>= 5.24) is required: pip install --target DIR transformers==5.24.1; "
                         "then --tf-path DIR")
    from opentpu import torchdev as TD
    from vit_card import placement_from
    tower, proj, cfg = load_vision(a.model)
    T, H, W = a.grid
    vc = tower.config
    n = T * H * W
    pdim = vc.in_channels * vc.temporal_patch_size * vc.patch_size ** 2
    g = torch.tensor([[T, H, W]])
    torch.manual_seed(0)
    px = torch.randn(n, pdim)
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"CHECK {'PASS' if ok else 'FAIL'}: {what}" + (f" ({detail})" if detail else ""), flush=True)
        fails += 0 if ok else 1
    t0 = time.time()
    with torch.no_grad():
        ref_h = tower(px, grid_thw=g).last_hidden_state
        ref_y = proj(ref_h)
    print(f"reference (fp32, host): {time.time() - t0:.1f} s, tower {tuple(ref_h.shape)}, projector {tuple(ref_y.shape)}", flush=True)
    board = ecc0 = None
    if a.backend == "isa":
        from opentpu.isasim import lean_config
        runner = TD.Runner("isa", cfg=lean_config(DRAM_BYTES=1 << 30))   # the tower's int8 weights are ~170 MB; the card's DRAM image is not needed here
    else:
        from opentpu.host import memcal
        from opentpu.host.board import Board, XdmaTransport, device_config
        board = Board(XdmaTransport(a.dev), check=False)
        info = board.info()
        ecc0 = memcal.ecc(board.t)
        print(f"card: build {info.get('build_id') or 0:08x}, ECC {ecc0}", flush=True)
        runner = TD.Runner("board", cfg=device_config(info), board=board)
    cov = TD.Coverage()
    moved = TD.to_device(tower, runner, cov, rows=True, wsplit=a.wsplit) + TD.to_device(proj, runner, cov, rows=True, wsplit=a.wsplit)
    TD.hf_attention(tower, TD.DeviceAttention(runner, cov, vc.num_attention_heads, vc.num_key_value_heads))
    print(f"{moved} modules on the device", flush=True)
    t0 = time.time()
    import contextlib
    with contextlib.ExitStack() as st, torch.no_grad():
        st.enter_context(TD.host_counter(cov))
        st.enter_context(TD.device_ops(runner, cov, min_elems=1))
        got_h = tower(px, grid_thw=g).last_hidden_state
        got_y = proj(got_h)
    print(f"device run: {time.time() - t0:.1f} s", flush=True)
    ch, cy = cosine(got_h, ref_h), cosine(got_y, ref_y)
    print(f"tower output cosine {ch:.5f}, projector output cosine {cy:.5f}", flush=True)
    check(ch > 0.99, "vision tower on the device close to fp32", f"cos {ch:.5f}")
    check(cy > 0.99, "projector output (backbone-width image embeddings) close to fp32", f"cos {cy:.5f}")
    print(cov.report(), flush=True)
    if board is not None:
        e1 = memcal.ecc(board.t)
        PL.ecc = e1
        check(e1 == ecc0, "ECC counters unchanged (else: not trusted)", f"{ecc0} -> {e1}")
    placement_from(cov, PL)
    print(PL.report(), flush=True)
    ST.audit_print(PL, "LFM3-Omni-2B (vision tower + projector only)", cycles=runner.cycles,
                   reference=f"transformers lfm3_vl fp32, tower cos {ch:.5f}, projector cos {cy:.5f}")
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    from opentpu import strict as _ST
    sys.exit(_ST.guard(main))
