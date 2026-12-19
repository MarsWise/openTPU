"""ResNet-18 (torchvision, IMAGENET1K_V1, resnet18-f37072fd.pth) on the card through the ONNX path (opentpu/onnx_device.py):
the exported graph (batch norm folded) with every Conv (+ Relu fused), residual Add, Relu, MaxPool, GlobalAveragePool and the
classifier Gemm on the device kernels; the host lays tensors out. The reference is torch fp32 on the host (a check, not part of the run).

    python tools/resnet_card.py CHECKPOINT.pth IMAGES_DIR [--backend isa|board] [--limit N] [--dev /dev/xdma0]

There is no ImageNet validation set here: the result is AGREEMENT with the fp32 reference on real photographs (top-1 equal,
top-5 overlap, logits cosine), NOT ImageNet accuracy. Prints CHECK lines, TIMING, the strict audit block; RESULT PASS / FAIL."""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
SHA_PREFIX = "f37072fd47e89c5e"


def prep(path, size=224):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    s = 256 / min(im.size)
    im = im.resize((max(256, round(im.width * s)), max(256, round(im.height * s))), Image.BILINEAR)
    l, t = (im.width - size) // 2, (im.height - size) // 2
    a = np.asarray(im.crop((l, t, l + size, t + size)), np.float32) / 255.0
    a = (a - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return a.transpose(2, 0, 1)[None].astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("images")
    ap.add_argument("--backend", default="board", choices=("isa", "board"))
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--dev", default="/dev/xdma0")
    from opentpu import strict as ST
    ST.add_args(ap)
    a = ap.parse_args()
    PL = ST.Placement.from_args("resnet_card", a)
    import torch
    import torchvision
    from opentpu import onnx_cnn as O, onnx_device as OD
    h = hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest()
    print(f"checkpoint sha256 {h[:16]} (torchvision filename hash {SHA_PREFIX})", flush=True)
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"CHECK {'PASS' if ok else 'FAIL'}: {what}" + (f" ({detail})" if detail else ""), flush=True)
        fails += 0 if ok else 1
    check(h.startswith(SHA_PREFIX), "checkpoint is the pinned torchvision ResNet-18 IMAGENET1K_V1")
    m = torchvision.models.resnet18()
    m.load_state_dict(torch.load(a.checkpoint, weights_only=True))
    m.eval()
    onnx_path = Path("/tmp/resnet18_otpu.onnx")
    torch.onnx.export(m, torch.randn(1, 3, 224, 224), str(onnx_path), opset_version=18, input_names=["pixel_values"],
                      output_names=["logits"], dynamo=False)
    g = O.load(str(onnx_path))
    board = ecc0 = None
    if a.backend == "isa":
        from opentpu.isasim import lean_config
        cfg = lean_config()
    else:
        from opentpu.host import memcal
        from opentpu.host.board import Board, XdmaTransport, device_config
        board = Board(XdmaTransport(a.dev), check=False)
        info = board.info()
        cfg = device_config(info)
        ecc0 = memcal.ecc(board.t)
        print(f"card: build {info.get('build_id') or 0:08x}, ECC {ecc0}", flush=True)
    dr = OD.DeviceRun(g, OD.Launcher(cfg, board))
    dr.placement(PL)
    files = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:a.limit]
    t1, t5, cosl, tms = 0, 0, [], []
    for f in files:
        x = prep(f)
        with torch.no_grad():
            want = m(torch.from_numpy(x)).numpy()[0]
        t0 = time.time()
        got = O.run(g, x, hooks=dr.hooks())["logits"][0]
        tms.append(time.time() - t0)
        t1 += int(got.argmax() == want.argmax())
        t5 += len(set(np.argsort(-got)[:5]) & set(np.argsort(-want)[:5]))
        cosl.append(float(got @ want / np.linalg.norm(got) / np.linalg.norm(want)))
    n = len(files)
    print(f"{n} images: top-1 equal {t1}/{n}, top-5 overlap {t5 / (5 * n):.3f}, logits cosine mean {np.mean(cosl):.5f} "
          f"min {np.min(cosl):.5f}; {np.mean(tms):.2f} s/image wall", flush=True)
    check(n > 0 and t1 / n >= 0.9, "top-1 equals the fp32 reference's on >= 90 % of the images", f"{t1}/{n}")
    check(np.min(cosl) > 0.98, "logits cosine > 0.98 on every image", f"min {np.min(cosl):.5f}")
    if board is not None:
        e1 = memcal.ecc(board.t)
        PL.ecc = e1
        from opentpu.host.memcal import ECC_CHECK as _ECC_CHECK, ecc_ok as _ecc_ok
        check(_ecc_ok(ecc0, e1), _ECC_CHECK, f"{ecc0} -> {e1}")
    print(PL.report(), flush=True)
    ST.audit_print(PL, "ResNet-18 (torchvision IMAGENET1K_V1)", cycles=dr.L.cycles,
                   reference=f"torch fp32 logits: top-1 {t1}/{n}, cosine min {np.min(cosl):.5f} (no ImageNet labels: not accuracy)")
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    from opentpu import strict as _ST
    sys.exit(_ST.guard(main))
