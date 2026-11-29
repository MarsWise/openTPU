"""YOLO26n's convolution geometries on the ISA simulator with the model's real weights.

For every distinct (kernel, groups, stride, Cin, Cout) in the ONNX graph one real layer is taken and
run at a small spatial size (kernels/conv.py conv2d on the MXU, depthwise2d on the VPU, the
card's lean configuration) on a random input and compared with the float convolution + SiLU of
the same weights: the relative error is the int8 weight/activation quantization's.
Evidence: ISA SIMULATED (not a card run, not a full-image run).

Usage: python tools/yolo26_layers.py MODEL.onnx [--size 10] [--max-err 0.03]
"""
import argparse
import sys
import zlib

import numpy as np

sys.path.insert(0, ".")
from opentpu import onnx_cnn as O                      # noqa: E402
from opentpu.isasim import lean_config                 # noqa: E402
from opentpu.kernels import conv as C                  # noqa: E402
from opentpu.runtime import Input, Output, Weight, compile_kernel, run   # noqa: E402


def geometries(g):
    """{key: first Conv node} and the silu set."""
    silu = O.fuse_silu(g)
    seen = {}
    for n in g.nodes:
        if n.op != "Conv":
            continue
        w = g.init[n.inputs[1]]
        a = n.attrs
        key = (w.shape[2], a.get("group", 1), a.get("strides", [1, 1])[0], w.shape[1] * a.get("group", 1),
               w.shape[0], n.outputs[0] in silu)
        seen.setdefault(key, n)
    return seen


def run_layer(g, n, size, cfg, silu):
    rng = np.random.default_rng(zlib.crc32(n.name.encode()))
    w = g.init[n.inputs[1]]
    b = g.init[n.inputs[2]] if len(n.inputs) > 2 else np.zeros(w.shape[0], np.float32)
    co, cg, k, _ = w.shape
    grp = n.attrs.get("group", 1)
    ci = cg * grp
    stride = n.attrs.get("strides", [1, 1])[0]
    pad = n.attrs.get("pads", [0, 0, 0, 0])[0]
    x = rng.standard_normal((size, size, ci)).astype(np.float32)
    act = "silu" if silu else "none"
    if grp == 1:
        OH, OW, *_ = C.geometry(size, size, ci, k, k, stride, pad, cfg.D)
        args = dict(x=Input(C.pad_input(x, k, k, stride, pad, cfg.D)),
                    w=Weight(C.pack_conv_weight(w, cfg.D), fmt="int8"), b=Input(b),
                    y=Output((OH * OW, co)), H=size, W=size, Cin=ci, Cout=co, KH=k, KW=k,
                    stride=stride, pad=pad, act=act)
        kern = C.conv2d
    elif grp == ci == co:
        OH, OW, *_ = C.dw_geometry(size, size, ci, k, stride, pad)
        args = dict(x=Input(C.pad_input_dw(x, pad)), w=Input(C.pack_dw_weight(w)), b=Input(b),
                    y=Output((OH * OW, co)), H=size, W=size, C=ci, K=k, stride=stride, pad=pad, act=act)
        kern = C.depthwise2d
    else:
        raise NotImplementedError(f"{n.name}: groups {grp}")
    comp, imgs = compile_kernel(kern, cfg, **args)
    got = run(comp, imgs, "isa").outputs["y"]
    xn = np.transpose(x, (2, 0, 1))[None]
    want = O._conv(xn, w, b, n.attrs)
    if silu:
        want = want / (1 + np.exp(-np.clip(want, -60, 60)))
    want = np.transpose(want[0], (1, 2, 0)).reshape(-1, co)
    return float(np.linalg.norm(got - want) / np.linalg.norm(want))


def attention_check(g, cfg, x, block):
    """The PSA attention of `block` (model.10 / model.22's) on the device's sdpa kernel (the MXU's QK^T and PV,
    the VPU's softmax) at its real shape (2 heads, 400 tokens, key dim 32, value dim 64) on the
    real q, k, v of the image x: o against the ONNX MatMul -> Softmax -> MatMul."""
    from opentpu.kernels import sdpa as A
    tr = {}
    O.run(g, x, trace=tr)
    nm = [n for n in g.nodes if n.op == "Split" and n.name.endswith(block + "/attn/Split")][0]
    q, k, v = (tr[o][0] for o in nm.outputs)
    H, dk, L = q.shape
    dv = v.shape[1]
    dp = A.up(dv, cfg.D)

    def rows(t, d):                        # [H, d, L] -> head-major [H * L, dp]
        a = np.zeros((H * L, dp), np.float32)
        for h in range(H):
            a[h * L:(h + 1) * L, :d] = t[h].T
        return a
    mm = [n for n in g.nodes if n.op == "MatMul" and n.name.startswith(nm.name.rsplit("/", 1)[0])]
    # a program of the whole 400 queries is 6401 instructions (IMEM holds 4096): the queries in
    # chunks of QC, each a call with the same keys and values
    QC = 100
    sm = [n for n in g.nodes if n.op == "Mul" and n.name.startswith(nm.name.rsplit("/", 1)[0])][0]
    scale = float(g.init[sm.inputs[1]])                  # the exporter's Mul between QK^T and Softmax
    kr, vr = rows(k, dk), rows(v, dv)
    qfull = rows(q, dk)
    parts = []
    for c0 in range(0, L, QC):
        qc = np.concatenate([qfull[h * L + c0:h * L + c0 + QC] for h in range(H)])
        args = dict(q=Input(qc), k=Input(kr), v=Input(vr),
                    o=Output((QC, H * dv)), kv=Input(np.zeros(A.kv_words(H, L, dv, cfg.D), np.float32)),
                    H=H, KVH=H, Lq=QC, Lk=L, dv=dv, scale=scale)
        parts.append(run(*compile_kernel(A.sdpa, cfg, **args), "isa").outputs["o"])
    got = np.concatenate(parts)
    want = tr[mm[1].outputs[0]][0]                      # [H, dv, L]
    want = np.concatenate([want[h].T for h in range(H)], axis=1)
    return float(np.linalg.norm(got - want) / np.linalg.norm(want))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--size", type=int, default=10)
    ap.add_argument("--max-err", type=float, default=0.03)
    a = ap.parse_args()
    g = O.load(a.model)
    silu = O.fuse_silu(g)
    cfg = lean_config()
    bad = 0
    for key, n in sorted(geometries(g).items()):
        err = run_layer(g, n, a.size, cfg, n.outputs[0] in silu)
        ok = err < a.max_err
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} k{key[0]} g{key[1]} s{key[2]} {key[3]}->{key[4]} "
              f"{'silu' if key[5] else 'none'}: rel {err:.4f}  ({n.name})", flush=True)
    x = np.random.default_rng(1).random((1, 3, 640, 640), dtype=np.float32)
    for blk in ("model.10/m/m.0", "model.22/m.0/m.0.1"):
        err = attention_check(g, cfg, x, blk)
        ok = err < a.max_err
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} attention {blk}: 2 heads x 400 tokens, dk 32, dv 64: rel {err:.4f}", flush=True)
    print(f"RESULT: {'PASS' if not bad else 'FAIL'} ({bad} failed)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
