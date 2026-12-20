"""YOLO26n (HF export, opset 18, end-to-end head: 300 queries, no NMS) with every convolution on the
card, COCO val2017 mAP and a per-image comparison with onnxruntime.

    python tools/yolo26_card.py MODEL.onnx COCO_DIR [--backend onnx|numpy|isa|board] [--limit N]
        [--dev /dev/xdma0] [--out dets.json] [--ref-backend onnx]

COCO_DIR: val2017/ and annotations/instances_val2017.json. Preprocessing: letterbox to 640 (pad 114,
RGB, / 255); output: logits [300, 80] (pre-sigmoid), boxes [300, 4] normalized cx, cy, w, h; score
sigmoid(max logit), class argmax, conf 0.001.

backend board / isa: opentpu/onnx_device.py: each Conv (MXU conv2d, VPU depthwise2d, SiLU fused)
is one launch (int8 weights, int8 activation rows); EVERYTHING ELSE runs on the host (numpy
interpreter): Concat / Slice / Split / Reshape / Transpose / MaxPool / Resize / Add / MatMul /
Softmax / the head. The placement report says so with the device's multiply-add share; this is not
a fully FPGA-accelerated model, and --strict-fpga refuses to run it for that reason.
onnx / numpy: the float references (onnxruntime / onnx_cnn's interpreter).

Per image vs onnxruntime: cosine of the logits, max |box diff| (pixels, over the reference's
detections above 0.25), the share of those matched by a device detection (same class, IoU > 0.5).
Then COCOeval (bbox) for the reference and the backend. Prints CHECK lines; ECC before / after on
the card. No bitstream load, no rescan.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def letterbox(path, size=640):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    r = min(size / im.height, size / im.width)
    im2 = im.resize((int(round(im.width * r)), int(round(im.height * r))), Image.BILINEAR)
    out = np.full((size, size, 3), 114, np.float32)
    a = np.asarray(im2, np.float32)
    out[:a.shape[0], :a.shape[1]] = a
    return np.ascontiguousarray((out / 255.0).transpose(2, 0, 1))[None], r


def decode(logits, boxes, size=640, conf=0.001):
    """[300, 80] logits, [300, 4] normalized (cx, cy, w, h) -> [(x0, y0, x1, y1, score, class)] in letterbox px.
    (Checked on the real model: dog.jpg's top box is [0.52, 0.57, 0.45, 0.85]; read as xyxy, 72 % of the 300
    boxes had x1 < x0 -- the first card run's detection matching and mAP 0.000 came from that.)"""
    p = 1.0 / (1.0 + np.exp(-np.clip(logits, -60, 60)))
    cls = p.argmax(1)
    sc = p[np.arange(len(p)), cls]
    k = sc >= conf
    c = boxes[k] * size
    b = np.stack([c[:, 0] - c[:, 2] / 2, c[:, 1] - c[:, 3] / 2, c[:, 0] + c[:, 2] / 2, c[:, 1] + c[:, 3] / 2], 1)
    return [(*b[i], float(sc[k][i]), int(cls[k][i])) for i in range(len(b))]


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def compare(ref, dev, thr=0.25):
    """(share of the reference's detections above thr matched by a device one, max box diff px)."""
    rr = [d for d in ref if d[4] >= thr]
    dd = [d for d in dev if d[4] >= thr * 0.5]
    hit, worst = 0, 0.0
    for r in rr:
        best = max((iou(r, d) for d in dd if d[5] == r[5]), default=0.0)
        if best > 0.5:
            hit += 1
            m = max((d for d in dd if d[5] == r[5]), key=lambda d: iou(r, d))
            worst = max(worst, max(abs(np.array(r[:4]) - np.array(m[:4]))))
    return (hit / len(rr) if rr else 1.0), worst, len(rr)


def graph_runner(g, cfg, board, PL, host_head: bool = False):
    """The resident graph (onnx_graph) up to the six head convolutions, then (default) the end-to-end head on the
    device too (kernels/yolo26_head.py: decode, top-300, row gather): a callable x -> outputs."""
    from opentpu import onnx_graph as OG, resident as RS
    from opentpu.kernels import yolo26_head as YH
    heads = [n.inputs[0] for n in g.nodes if n.op == "Reshape" and n.name.startswith("/model.23/")
             and n.inputs[0].endswith("Conv_output_0")]
    t0 = time.time()
    lo = OG.build(g, cfg, outputs=heads, extend=None if host_head else YH.extend)
    pl = lo.plan
    progs = [(op.name, op.prog) for op in pl.ops]
    print(f"resident graph: {len(pl.ops)} device ops, DRAM image {pl.size / 2**20:.1f} MiB, "
          f"{sum(len(p) for _, p in progs)} instructions, built in {time.time() - t0:.1f}s; "
          + ", ".join(f"{k.strip()} {v}" for k, v in lo.placed.items()), flush=True)
    for k, v in lo.placed.items():
        PL.device(k.strip(), v)
    if host_head:
        tail = sorted({n.op for n in g.nodes if n.name not in OG.needed(g, heads)})
        PL.host(f"end-to-end head decode after the six head convolutions ({', '.join(tail)})", "compute",
                "--host-head")
    else:
        PL.host("logits / pred_boxes: the [300, 96] head rows read and split into columns", "io")
    img = pl.image(pl.size, cfg.D)
    ib = pl.inputs[lo.inp]
    stats = {"card_s": [], "dev_s": [], "tail_s": [], "cycles": []}
    chain = None
    if board is not None:
        board.write(0, img)
        chain = RS.ChainPlan(board, progs, -(-(pl.size + (1 << 20)) // 4096) * 4096)
        print(f"image written, chain prepared: {chain.stats}", flush=True)
        khz = board.info().get("core_khz") or 133333

    def run(x):
        OG.put_input(lo, img, x)
        t = time.time()
        vals = {}
        if board is None:
            out = pl.run_isa(cfg, img)
            for name, v in lo.outputs.items():
                vals[name] = OG.read_output(pl, out, v) if host_head else pl.read(out, v)
        else:
            board.write(ib.addr, img[ib.addr:ib.addr + ib.nbytes])
            st = chain.run(board)
            stats["card_s"].append(st["cycles"] / khz / 1e3)
            stats["cycles"].append(st["cycles"])
            for name, v in lo.outputs.items():
                b = v.buf
                buf = np.zeros(b.addr + b.nbytes, np.uint8)
                buf[b.addr:] = board.read(b.addr, b.nbytes)
                vals[name] = OG.read_output(pl, buf, v) if host_head else pl.read(buf, v)
        t1 = time.time()
        if host_head:
            out = OG.host_tail(g, lo, vals)
        else:
            rows = vals["head"].reshape(-1, YH.TC)
            out = {g.outputs[0]: rows[None, :, :lo.ncls].copy(), g.outputs[1]: rows[None, :, lo.ncls:lo.ncls + 4].copy()}
        stats["dev_s"].append(t1 - t)
        stats["tail_s"].append(time.time() - t1)
        return out
    run.stats = stats
    return run


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("coco")
    ap.add_argument("--backend", default="board", choices=("onnx", "numpy", "isa", "board"))
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--out")
    ap.add_argument("--graph", action="store_true",
                    help="isa / board: the whole graph up to the six head convolutions resident on the device "
                         "(opentpu/onnx_graph.py, one chained run a frame) and the end-to-end head on the device "
                         "(kernels/yolo26_head.py)")
    ap.add_argument("--host-head", action="store_true", help="--graph: the head's decode / top-300 on the host instead")
    from opentpu import strict as ST
    ST.add_args(ap)
    a = ap.parse_args()
    from opentpu import onnx_cnn as O
    from opentpu import onnx_device as OD
    import onnxruntime as ort
    PL = ST.Placement.from_args("yolo26_card", a)
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"CHECK {'PASS' if ok else 'FAIL'}: {what}" + (f" ({detail})" if detail else ""),
              flush=True)
        fails += 0 if ok else 1

    g = O.load(a.model)
    sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    board = dr = ecc0 = gr = None
    if a.backend in ("isa", "board"):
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
        if a.graph:
            gr = graph_runner(g, cfg, board, PL, host_head=a.host_head)
            hooks = None
        else:
            dr = OD.DeviceRun(g, OD.Launcher(cfg, board))
            dr.placement(PL)                            # --strict-fpga: refused here, before any run
            hooks = dr.hooks()
    else:
        PL.host(f"the whole graph ({a.backend}, float reference)", "check", "no device involved")
        hooks = None
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO(f"{a.coco}/annotations/instances_val2017.json")
    cats = sorted(gt.getCatIds())
    ids = sorted(gt.getImgIds())[:a.limit]
    dets_ref, dets_dev, cosl, dps, hits, worst = [], [], [], [], [], 0.0
    dpw, p99 = (0.0, ''), []
    frame_s = []
    t0 = time.time()
    for i, iid in enumerate(ids):
        info = gt.loadImgs(iid)[0]
        x, r = letterbox(f"{a.coco}/val2017/{info['file_name']}")
        lr, br = sess.run(None, {g.inputs[0]: x})
        if a.backend == "onnx":
            ld, bd = lr, br
        else:
            t_f = time.time()
            out = gr(x) if gr is not None else O.run(g, x, hooks=hooks)
            frame_s.append(time.time() - t_f)
            ld, bd = out[g.outputs[0]], out[g.outputs[1]]
        dref, ddev = decode(lr[0], br[0]), decode(ld[0], bd[0])
        cosl.append(float((lr * ld).sum() / np.linalg.norm(lr) / np.linalg.norm(ld)))
        sg = lambda v: 1.0 / (1.0 + np.exp(-v))
        dd = np.abs(sg(lr) - sg(ld))
        dps.append(float(dd.max()))
        p99.append(float(np.percentile(dd, 99.9)))
        if dps[-1] > dpw[0]:
            q, c = np.unravel_index(int(dd.argmax()), dd.shape[1:] if dd.ndim == 3 else dd.shape)
            dpw = (dps[-1], f"{info['file_name']} query {q} class {c}: reference {float(sg(lr).reshape(-1, 80)[q, c]):.3f}, "
                            f"backend {float(sg(ld).reshape(-1, 80)[q, c]):.3f}")
        h, w_, n_ = compare(dref, ddev)
        hits.append(h)
        worst = max(worst, w_)
        for lst, d in ((dets_ref, dref), (dets_dev, ddev)):
            for x0, y0, x1, y1, s, c in d:
                lst.append({"image_id": iid, "category_id": cats[c], "score": float(s),
                            "bbox": [float(x0 / r), float(y0 / r), float((x1 - x0) / r), float((y1 - y0) / r)]})
        print(f"{i + 1}/{len(ids)} {info['file_name']}: logits cosine {cosl[-1]:.5f}, max |dp| {dps[-1]:.4f}, "
              f"detections matched {h:.2f} of {n_}, max box diff {w_:.1f} px, "
              f"{(time.time() - t0) / (i + 1):.1f} s/image", flush=True)
    if a.out:
        json.dump({"ref": dets_ref, "dev": dets_dev}, open(a.out, "w"), default=float)
    maps = {}
    for name, dets in (("onnxruntime", dets_ref), (a.backend, dets_dev)):
        if not dets:
            maps[name] = (0.0, 0.0)
            continue
        ev = COCOeval(gt, gt.loadRes(dets), "bbox")
        ev.params.imgIds = ids
        ev.evaluate(); ev.accumulate(); ev.summarize()
        maps[name] = (float(ev.stats[0]), float(ev.stats[1]))
    print(f"RESULT yolo26n images={len(ids)} onnxruntime mAP50-95={maps['onnxruntime'][0]:.4f} "
          f"mAP50={maps['onnxruntime'][1]:.4f}; {a.backend} mAP50-95={maps[a.backend][0]:.4f} "
          f"mAP50={maps[a.backend][1]:.4f}", flush=True)
    # raw logits of the ~24 000 near-zero class scores carry int8 noise no detection sees (cosine 0.987 on a dog whose
    # score and box match to 0.001 / 1 px). The score difference is REPORTED with its worst case, not gated: the first
    # card run (5 images) had max |dp| 0.742 while every reference detection above 0.25 was found (1.000), the boxes
    # were within 6 px and mAP50-95 0.4383 against 0.4435, so one score moved without changing the result; a gate
    # needs the distribution over more images first.
    print(f"INFO score difference |sigmoid(logit) - onnxruntime's|: max {max(dps):.4f} ({dpw[1]}); "
          f"99.9th percentile per image, worst {max(p99):.4f}; logits cosine min {min(cosl):.5f}", flush=True)
    check(float(np.mean(hits)) > 0.9, "the reference's detections above 0.25 found by the backend (mean) > 0.9",
          f"{np.mean(hits):.3f}, max box diff {worst:.1f} px")
    if a.backend != "onnx":
        check(maps[a.backend][0] >= 0.9 * maps["onnxruntime"][0],
              "mAP50-95 within 10 % of onnxruntime's", f"{maps[a.backend][0]:.4f} vs {maps['onnxruntime'][0]:.4f}")
    if dr is not None:
        share = dr.device_macs / max(dr.total_macs * len(ids), 1)
        print(f"device: {dr.L.programs} launches, {dr.device_macs / len(ids) / 1e9:.2f} of "
              f"{dr.total_macs / 1e9:.2f} GMAC a frame in convolutions on the card ({share:.0%}); "
              f"device cycles {dr.L.cycles}", flush=True)
    if board is not None:
        e1 = memcal.ecc(board.t)
        from opentpu.host.memcal import ECC_CHECK as _ECC_CHECK, ecc_ok as _ecc_ok
        check(_ecc_ok(ecc0, e1), _ECC_CHECK, f"{ecc0} -> {e1}")
    if gr is not None and frame_s:
        st = gr.stats
        n = len(frame_s)
        w = float(np.median(frame_s[1:] if n > 1 else frame_s))
        c = float(np.median(st["card_s"][1:] if n > 1 else st["card_s"])) if st["card_s"] else 0.0
        print(f"TIMING resident graph: frame wall median {w * 1e3:.0f} ms (input write + one chained run + six head reads + "
              f"host split / decode), card busy {c * 1e3:.0f} ms" + (f" = {100 * c / w:.0f} % of the wall" if c else "") +
              f"; device part {np.median(st['dev_s']) * 1e3:.0f} ms, host decode {np.median(st['tail_s']) * 1e3:.0f} ms",
              flush=True)
    if frame_s and dr is not None:
        n = len(frame_s)
        R = dr.L.R
        print(f"TIMING per frame (mean of {n}): graph run {sum(frame_s) / n:.2f} s = kernel calls {dr.L.total_s / n:.2f} s "
              f"(card run + transfers {R.device_s / n:.2f} s, trace/placement {R.compile_s / n:.2f} s, "
              f"other in the call {(dr.L.total_s - R.device_s - R.compile_s) / n:.2f} s) + host operators and "
              f"marshalling {(sum(frame_s) - dr.L.total_s) / n:.2f} s; programs traced {R.stats['traced']}, "
              f"cache hits {R.stats['cached']}, resident weights {R.weight_bytes} B, "
              f"activations+programs {R.call_bytes / n / 1e6:.1f} MB/frame", flush=True)
    if len(frame_s) > 1:
        rest = frame_s[1:]
        print(f"TIMING by frame: " + ", ".join(f"{s:.2f}" for s in frame_s) + f" s; first frame (traces + assembles every program) "
              f"{frame_s[0]:.2f} s, frames 2..{len(frame_s)} mean {sum(rest) / len(rest):.2f} s (min {min(rest):.2f}, max {max(rest):.2f}) "
              f"= {1 / (sum(rest) / len(rest)):.2f} frames/s steady state", flush=True)
    prof = getattr(board, "_otpu_prof", None) if board is not None else None
    if prof and prof["n"]:
        print(f"TIMING inside the card calls ({prof['n']} launches, all frames): image write {prof['write']:.1f} s "
              f"({prof['write_b'] / 1e6:.0f} MB), program load {prof['load']:.1f} s, run to halt {prof['run']:.1f} s, "
              f"output read {prof['read']:.1f} s ({prof['read_b'] / 1e6:.0f} MB)", flush=True)
    lp = board.__dict__.get("_otpu_load_prof") if board is not None else None
    if lp and lp["n"]:
        print(f"TIMING of the program loads ({lp['n']}): assemble + wait entries {lp['asm']:.1f} s, "
              f"load_program (DRAM + IMEM writes, checks) {lp['load_program']:.1f} s", flush=True)
    print(PL.report(), flush=True)
    import subprocess
    try:
        commit = subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True,
                                cwd=str(Path(__file__).resolve().parents[1])).stdout.strip()
    except OSError:
        commit = "unknown"
    print("=== FPGA-ONLY AUDIT (operator counts; see opentpu/strict.py audit)\n" + ST.audit_text(ST.audit(
        PL, "yolo26n (HF export, end-to-end head)", ST.CARD_BUILD or "NOT READ FROM A CARD (ISA run; reference build 16b4564a-lean, CFG 81dc3958)", commit,
        cycles=dr.L.cycles if dr is not None else (sum(gr.stats["cycles"]) if gr is not None else 0),
        ecc=e1 if board is not None else None,
        reference=f"onnxruntime: max |dp| {max(dps):.4f}, logits cosine min {min(cosl):.5f}")), flush=True)
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    from opentpu import strict as _ST
    sys.exit(_ST.guard(main))
