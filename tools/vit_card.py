"""ViT image classification on the device through torchdev (every nn.Linear, the patch-embedding Conv2d, LayerNorm, GELU, the residual
adds and the unmasked multi-head attention run as device kernels; the host lays tensors out):

    python tools/vit_card.py MODEL_DIR IMAGES_DIR [--backend isa|board] [--limit N] [--dev /dev/xdma0]

MODEL_DIR: a transformers ViTForImageClassification folder (google/vit-base-patch16-224 at a pinned revision is the reference model; its
files' sha256 are printed). The reference is the same model in fp32 on the host (a check, not part of the run); there is no ImageNet
validation set here, so the result is AGREEMENT with fp32 (top-1 equal, logits cosine), NOT ImageNet accuracy. The audit block's
HOST COMPUTE OPERATORS counts the matmul-family and elementwise ops PyTorch ran on the host (torchdev.Coverage)."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def prep(path, size, mean, std):
    from PIL import Image
    im = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    a = (np.asarray(im, np.float32) / 255.0 - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return a.transpose(2, 0, 1)[None].astype(np.float32)


def placement_from(cov, PL) -> None:
    """The Coverage's calls as a Placement: device calls by op, host matmul-family calls and host elementwise ops as compute steps."""
    for (w, op), n in sorted(cov.calls.items()):
        if w == "device":
            PL.device(f"{op} (device kernel)", n)
        else:
            PL.host(f"{op} x{n}", "compute", "PyTorch on the host (matmul family)")
    for op, n in cov.delems.items():
        PL.device(f"{op} (device elementwise / norm, {n} elements)", 1)
    for op, n in cov.elems.items():
        PL.host(f"{op} ({n} elements)", "compute", "PyTorch on the host (elementwise / reduction)")
    for op, n in getattr(cov, "lookups", {}).items():
        PL.host(f"{op} ({n} values gathered)", "io", "a table's rows looked up on the host (data movement)")
    for op, n in getattr(cov, "scalars", {}).items():
        PL.host(f"{op} ({n} scalar values)", "control", "the loop's scalar bookkeeping on the host")


def run_model(model, x, runner, cov, device_rows=True):
    import torch
    from opentpu import torchdev as TD
    ops = TD.device_ops(runner, cov, min_elems=1) if device_rows else contextlib.nullcontext()
    with torch.no_grad(), TD.host_counter(cov), ops:
        return model(pixel_values=torch.from_numpy(x)).logits.numpy()[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("images")
    ap.add_argument("--backend", default="board", choices=("isa", "board"))
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--dev", default="/dev/xdma0")
    from opentpu import strict as ST
    ST.add_args(ap)
    a = ap.parse_args()
    PL = ST.Placement.from_args("vit_card", a)
    import torch
    from transformers import ViTForImageClassification
    from opentpu import torchdev as TD
    for f in sorted(Path(a.model).glob("*.safetensors")):
        print(f"{f.name} sha256 {hashlib.sha256(f.read_bytes()).hexdigest()[:16]}", flush=True)
    model = ViTForImageClassification.from_pretrained(a.model, attn_implementation="eager").eval()
    ref = ViTForImageClassification.from_pretrained(a.model, attn_implementation="eager").eval()
    size = model.config.image_size
    board = ecc0 = None
    if a.backend == "isa":
        from opentpu.isasim import lean_config
        cfg = lean_config()
        runner = TD.Runner("isa", cfg=cfg)
    else:
        from opentpu.host import memcal
        from opentpu.host.board import Board, XdmaTransport, device_config
        board = Board(XdmaTransport(a.dev), check=False)
        info = board.info()
        cfg = device_config(info)
        ecc0 = memcal.ecc(board.t)
        print(f"card: build {info.get('build_id') or 0:08x}, ECC {ecc0}", flush=True)
        runner = TD.Runner("board", cfg=cfg, board=board)
    cov = TD.Coverage()
    n = TD.to_device(model, runner, cov, rows=True)
    att = TD.DeviceAttention(runner, cov, model.config.num_attention_heads, model.config.num_attention_heads)
    TD.hf_attention(model, att)
    print(f"{n} modules on the device", flush=True)
    files = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:a.limit]
    mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    t1, cosl, tms = 0, [], []
    fails = 0
    for f in files:
        x = prep(f, size, mean, std)
        with torch.no_grad():
            want = ref(pixel_values=torch.from_numpy(x)).logits.numpy()[0]
        t0 = time.time()
        got = run_model(model, x, runner, cov)
        tms.append(time.time() - t0)
        t1 += int(got.argmax() == want.argmax())
        cosl.append(float(got @ want / np.linalg.norm(got) / np.linalg.norm(want)))
    nn = len(files)

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"CHECK {'PASS' if ok else 'FAIL'}: {what}" + (f" ({detail})" if detail else ""), flush=True)
        fails += 0 if ok else 1
    print(f"{nn} images: top-1 equal {t1}/{nn}, logits cosine mean {np.mean(cosl):.5f} min {np.min(cosl):.5f}; "
          f"{np.mean(tms):.2f} s/image wall", flush=True)
    print(cov.report(), flush=True)
    check(nn > 0 and t1 / nn >= 0.9, "top-1 equals the fp32 reference's on >= 90 % of the images", f"{t1}/{nn}")
    check(np.min(cosl) > 0.98, "logits cosine > 0.98 on every image", f"min {np.min(cosl):.5f}")
    if board is not None:
        e1 = memcal.ecc(board.t)
        PL.ecc = e1
        from opentpu.host.memcal import ECC_CHECK as _ECC_CHECK, ecc_ok as _ecc_ok
        check(_ecc_ok(ecc0, e1), _ECC_CHECK, f"{ecc0} -> {e1}")
    placement_from(cov, PL)
    print(PL.report(), flush=True)
    ST.audit_print(PL, "ViT image classification", cycles=runner.cycles,
                   reference=f"HF fp32 logits: top-1 {t1}/{nn}, cosine min {np.min(cosl):.5f} (no ImageNet labels: not accuracy)")
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    from opentpu import strict as _ST
    sys.exit(_ST.guard(main))
