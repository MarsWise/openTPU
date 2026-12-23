"""YOLO26's end-to-end head after its six head convolutions, on the device (no host pick or compute).

The exported head (HF export, opset 18, /model.23/ after the one2one_cv2 / cv3 convolutions) does, per anchor
point p of the three levels (8400 at 640 px):
    box  (l, t, r, b) = the cv2 conv's 4 channels; with the anchor (ax, ay) = (x + 0.5, y + 0.5) and the level's
         stride s: X1 = (ax - l) s, Y1 = (ay - t) s, X2 = (ax + r) s, Y2 = (ay + b) s;
         pred box = ((X1 + X2) / 2, (Y1 + Y2) / 2, X2 - X1, Y2 - Y1) / 640
    score = max over the 80 class logits (cv3 conv);
then TopK(300) of the scores (sorted, the lower index first among equals) and the rows of logits [80] and boxes [4]
of those anchors (GatherElements by the tiled indices).

On the device: decode_k writes a table T [8400, 96] (cols 0..79 the logits, 80..83 the box, the rest unused: a
row of 384 bytes, LDX's D-byte rows) and the scores S [8400]; topk_k takes K rounds of ARGMAX over S (the picked
one masked to -3e38), the indices into I [K]; gather_k moves rows I of T into O [K, 96] with one LDX.
The host reads O: logits O[:, :80], pred_boxes O[:, 80:84].
"""
from __future__ import annotations

import numpy as np

from .. import language as ol

TC = 96                 # table columns (80 logits + 4 box + padding to D-byte rows)
NEG = -3.0e38


def anchors(h: int, w: int) -> np.ndarray:
    """[h * w, 2] (x + 0.5, y + 0.5), row-major pixels."""
    ys, xs = np.mgrid[0:h, 0:w]
    return np.stack([xs.reshape(-1) + 0.5, ys.reshape(-1) + 0.5], 1).astype(np.float32)


@ol.jit
def decode_k(box, cls, anc, T, S, n: int, ncls: int, stride: float, size: float, rows: int = 400):
    """One level: box [n, 4], cls [n, ncls], anc [n, 2] -> T [n, TC] rows (logits, box), S [n, 1] max logit.
    A hardware loop over blocks of R pixels (R the largest divisor of n up to `rows`): dense loads, the logits
    copied into the table tile by one VPU pass, the box columns computed, one store of the whole block."""
    R = max(d for d in range(1, min(rows, n) + 1) if n % d == 0)
    t = ol.zeros([R, TC])
    c = ol.empty([R, ncls])
    b = ol.empty([R, 4])
    a = ol.empty([R, 2])
    k = 1.0 / size
    for i in ol.range(n // R):
        ol.load(cls[i * R:i * R + R, :], out=c)
        ol.load(box[i * R:i * R + R, :], out=b)
        ol.load(anc[i * R:i * R + R, :], out=a)
        t[:, 0:ncls].set(c)
        x1 = (a[:, 0:1] - b[:, 0:1]) * stride
        y1 = (a[:, 1:2] - b[:, 1:2]) * stride
        x2 = (a[:, 0:1] + b[:, 2:3]) * stride
        y2 = (a[:, 1:2] + b[:, 3:4]) * stride
        t[:, ncls:ncls + 1].set((x1 + x2) * 0.5 * k)
        t[:, ncls + 1:ncls + 2].set((y1 + y2) * 0.5 * k)
        t[:, ncls + 2:ncls + 3].set((x2 - x1) * k)
        t[:, ncls + 3:ncls + 4].set((y2 - y1) * k)
        del x1, y1, x2, y2
        ol.store(T[i * R:i * R + R, :], t)
        mx = ol.max(c, axis=1)
        ol.store(S[i * R:i * R + R, :], mx[:, None])
        del mx


@ol.jit
def topk_k(x, io, idx, N: int, K: int):
    """idx [K] = the indices of the K largest of x [1, N], the largest first, the lower index first among equals
    (ONNX TopK sorted): K rounds of ARGMAX and a mask of the picked element. io [1, N] = 0 .. N - 1."""
    t = ol.load(x)
    iov = ol.load(io)
    for k in range(K):
        p = ol.current().argmax(t)
        ol.store(idx[k:k + 1], p[1:2])
        hit = ol.equal(iov, p[1:2][:, None])
        t.set(t * (hit * -1.0 + 1.0) + hit * NEG)
        del p, hit


@ol.jit
def gather_k(T, idx, O, K: int):
    """O [K, TC] = rows idx of T (one LDX)."""
    i = ol.load(idx)
    rows = ol.gather_rows(T, i)
    ol.store(O, rows)


def reference(levels, size: float = 640.0, K: int = 300):
    """numpy of the head: levels [(box [h, w, 4], cls [h, w, C], stride)] -> logits [K, C], boxes [K, 4]."""
    Ts, Ss = [], []
    for box, cls, s in levels:
        h, w, _ = box.shape
        a = anchors(h, w).astype(np.float32)
        b = box.reshape(-1, 4).astype(np.float32)
        x1, y1 = (a[:, 0] - b[:, 0]) * s, (a[:, 1] - b[:, 1]) * s
        x2, y2 = (a[:, 0] + b[:, 2]) * s, (a[:, 1] + b[:, 3]) * s
        Ts.append(np.concatenate([cls.reshape(h * w, -1), np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1],
                                                                    1) / size], 1))
        Ss.append(cls.reshape(h * w, -1).max(1))
    T, S = np.concatenate(Ts), np.concatenate(Ss)
    order = np.argsort(-S, kind="stable")[:K]
    C = Ts[0].shape[1] - 4
    return T[order, :C], T[order, C:C + 4]


def extend(lo, g=None, K: int = 300, size: float | None = None):
    """Append the head to an onnx_graph lowering whose outputs are YOLO26's six head convolutions (box, cls per
    level, the export's order): decode per level, top-K, gather. lo.outputs gets "head" ([K, TC] rows) and loses
    the six convolutions. Call before layout (onnx_graph.build's extend)."""
    from .. import cnngraph as G
    from ..compiler import Affine, Tensor
    pl = lo.plan
    names = list(lo.outputs)
    if len(names) % 2:
        raise NotImplementedError("YOLO26 head: (box, cls) convolution pairs")
    levels = []
    for bn, cn in zip(names[0::2], names[1::2]):
        vb, vc = lo.outputs[bn], lo.outputs[cn]
        if vb.C != 4 or (vb.buf.H, vb.buf.W) != (vc.buf.H, vc.buf.W) or not (vb.whole and vc.whole):
            raise NotImplementedError(f"YOLO26 head: {bn} / {cn} are not a level's box / class convolutions")
        levels.append((vb, vc))
    inp = pl.inputs[lo.inp]
    size = float(size or getattr(pl, "input_size", {}).get(lo.inp, (inp.H, inp.W))[1])
    N = sum(v.buf.H * v.buf.W for v, _ in levels)
    ncls = levels[0][1].C
    if ncls + 4 > TC:
        raise NotImplementedError(f"YOLO26 head: {ncls} classes")
    T = pl.buf("head.table", N, 1, TC)
    S = pl.buf("head.scores", N, 1, 1)
    I = pl.buf("head.index", K, 1, 1)
    O = pl.buf("head.rows", K, 1, TC)
    io = pl.const("head.io", np.arange(N, dtype=np.float32)[None])
    r0 = 0
    for vb, vc in levels:
        h, w = vb.buf.H, vb.buf.W
        n = h * w
        an = pl.const(f"head.anchors{h}x{w}", anchors(h, w))

        def bound(p, vb=vb, vc=vc, an=an, n=n, r0=r0, s=size / w):
            return dict(box=Tensor(Affine(vb.buf.addr), (n, 4), (4, 1)),
                        cls=Tensor(Affine(vc.buf.addr), (n, ncls), (ncls, 1)),
                        anc=Tensor(Affine(an[2]), (n, 2), (2, 1)),
                        T=Tensor(Affine(T.addr + 4 * r0 * TC), (n, TC), (TC, 1)),
                        S=Tensor(Affine(S.addr + 4 * r0), (n, 1), (1, 1)),
                        n=n, ncls=ncls, stride=float(s), size=size)
        pl.kernel_op(f"head.decode{h}x{w}", decode_k, bound, G.Val(T))
        r0 += n
    pl.kernel_op("head.topk", topk_k, lambda p: dict(
        x=Tensor(Affine(S.addr), (1, N), (N, 1)), io=Tensor(Affine(io[2]), (1, N), (N, 1)),
        idx=Tensor(Affine(I.addr), (K,), (1,)), N=N, K=K), G.Val(I))
    pl.kernel_op("head.gather", gather_k, lambda p: dict(
        T=Tensor(Affine(T.addr), (N, TC), (TC, 1)), idx=Tensor(Affine(I.addr), (K,), (1,)),
        O=Tensor(Affine(O.addr), (K, TC), (TC, 1)), K=K), G.Val(O))
    for nm in names:
        pl.outputs.remove(lo.outputs.pop(nm))
    lo.outputs["head"] = G.Val(O)
    pl.outputs.append(lo.outputs["head"])
    lo.placed.update({"YOLO26 head decode (VPU)": len(levels), "TopK (VPU ARGMAX rounds)": 1,
                      "GatherElements (LDX row gather)": 1})
    lo.ncls = ncls
    return lo
