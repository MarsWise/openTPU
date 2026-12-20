"""ResNet-18 (torchvision IMAGENET1K_V1) with its whole graph resident on the card (opentpu/onnx_graph.py): compiled once,
then a frame = the input rows written, one chained run of every program (resident.ChainPlan), the 1000 logits read. No host
operator between input and logits (tools/resnet_card.py, the per-operator path, has the host write and read every operator).

    python tools/resnet_graph.py CHECKPOINT.pth IMAGES_DIR [--backend isa|board] [--limit N] [--dev /dev/xdma0]

The reference is torch fp32 on the host (a check, not part of the run). AGREEMENT with fp32 on real photographs (top-1, top-5,
logits cosine), NOT ImageNet accuracy. Prints the card's cycles against the wall a frame: the card's busy share."""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools.resnet_card import SHA_PREFIX, prep  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("images")
    ap.add_argument("--backend", default="board", choices=("isa", "board"))
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--dev", default="/dev/xdma0")
    a = ap.parse_args()
    import torch
    import torchvision
    from opentpu import onnx_cnn as O, onnx_graph as OG, resident as RS
    h = hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest()
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"CHECK {'PASS' if ok else 'FAIL'}: {what}" + (f" ({detail})" if detail else ""), flush=True)
        fails += 0 if ok else 1
    check(h.startswith(SHA_PREFIX), "checkpoint is the pinned torchvision ResNet-18 IMAGENET1K_V1", h[:16])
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
    t0 = time.time()
    lo = OG.build(g, cfg)
    pl = lo.plan
    progs = [(op.name, op.prog) for op in pl.ops]
    print(f"plan: {len(pl.ops)} device ops, DRAM image {pl.size / 2**20:.1f} MiB, "
          f"{sum(len(p) for _, p in progs)} instructions, compiled in {time.time() - t0:.1f}s", flush=True)
    print("placement (every ONNX operator on the device): " +
          ", ".join(f"{k.strip()} {v}" for k, v in lo.placed.items()), flush=True)
    img = pl.image(pl.size, cfg.D)
    ib = pl.inputs[lo.inp]
    ov = lo.outputs["logits"]
    ob = ov.buf
    at = -(-(pl.size + (1 << 20)) // 4096) * 4096
    chain = None
    if board is not None:
        t0 = time.time()
        board.write(0, img)
        chain = RS.ChainPlan(board, progs, at)
        print(f"image written and chain prepared in {time.time() - t0:.1f}s: {chain.stats}", flush=True)
    files = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:a.limit]
    t1 = t5 = 0
    cosl, walls, cards, cyc = [], [], [], 0
    khz = (board.info().get("core_khz") if board is not None else None) or 133333
    for f in files:
        x = prep(f)
        with torch.no_grad():
            want = m(torch.from_numpy(x)).numpy()[0]
        OG.put_input(lo, img, x)
        t0 = time.perf_counter()
        if board is None:
            out = pl.run_isa(cfg, img)
            got = OG.read_output(pl, out, ov)[0]
        else:
            board.write(ib.addr, img[ib.addr:ib.addr + ib.nbytes])
            st = chain.run(board)
            buf = np.zeros(ob.addr + ob.nbytes, np.uint8)
            buf[ob.addr:] = board.read(ob.addr, ob.nbytes)
            got = OG.read_output(pl, buf, ov)[0]
            cards.append(st["cycles"] / khz / 1e3)
            cyc += st["cycles"]
        walls.append(time.perf_counter() - t0)
        t1 += int(got.argmax() == want.argmax())
        t5 += len(set(np.argsort(-got)[:5]) & set(np.argsort(-want)[:5]))
        cosl.append(float(got @ want / np.linalg.norm(got) / np.linalg.norm(want)))
    n = len(files)
    print(f"{n} images: top-1 equal {t1}/{n}, top-5 overlap {t5 / (5 * n):.3f}, logits cosine mean {np.mean(cosl):.5f} "
          f"min {np.min(cosl):.5f}", flush=True)
    if board is not None and n:
        w = np.median(walls[1:] if n > 1 else walls)
        c = np.median(cards[1:] if n > 1 else cards)
        print(f"TIMING: frame wall median {w * 1e3:.1f} ms (input write + chained run + logits read), card busy {c * 1e3:.1f} ms "
              f"= {100 * c / w:.0f} % of the wall; {cyc / n:.0f} cycles a frame", flush=True)
    check(n > 0 and t1 / n >= 0.9, "top-1 equals the fp32 reference's on >= 90 % of the images", f"{t1}/{n}")
    check(n > 0 and np.min(cosl) > 0.98, "logits cosine > 0.98 on every image", f"min {np.min(cosl):.5f}")
    if board is not None:
        from opentpu.host import memcal
        e1 = memcal.ecc(board.t)
        check(memcal.ecc_ok(ecc0, e1), memcal.ECC_CHECK, f"{ecc0} -> {e1}")
    print("strict: every ONNX operator ran on the device (onnx_graph refuses any other); host: preprocessing, the input "
          "rows' write, the logits' read", flush=True)
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
