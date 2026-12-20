"""An exported ONNX CNN with its whole graph resident on the device (cnngraph.Plan), no host
operator between the input write and the output read.

opentpu/onnx_device.py runs the same graphs one kernel launch per operator with the host
writing every input and reading every output (12-25 % of the card busy on ResNet-18 /
YOLO26n, 2026-12-19: 4.3 ms of host a launch). Here the graph is lowered once into
cnngraph's ops over NHWC buffers at fixed DRAM addresses, compiled once, and run as one
chained program (resident.ChainPlan) a frame: the host writes the input rows and reads the
output, nothing between.

Operators (static shapes, batch 1):
* Conv, groups 1 (MXU conv2d) or groups = channels (VPU depthwise2d), square kernel, equal
  strides and pads, no dilation; a following Relu, or Sigmoid + Mul (exported SiLU), read only
  by it becomes the convolution's activation;
* Add of two values one of which is a convolution's output read only by the Add: that
  convolution's residual (in its epilogue); a Relu read only after it becomes the epilogue's
  `post` (ResNet's relu(bn2(conv2(x)) + identity));
* MaxPool (square, any stride, symmetric pads, ceil_mode 0) on the VPU;
* Resize nearest x2 (upsample2x), Concat over channels (producers write the slices);
* GlobalAveragePool, Flatten, Gemm (transB 1, alpha = beta = 1): the classifier;
* anything else: NotImplementedError naming the operator (strict: no host fallback).

Evidence class of this module: SOFTWARE VERIFIED / ISA SIMULATED (tests/test_onnx_graph.py);
a card run is PHYSICAL FPGA VERIFIED only through a run log (tools/resnet_graph.py).
"""
from __future__ import annotations

import numpy as np

from . import cnngraph as G
from . import onnx_cnn as O
from . import language as ol
from . import quant as Q
from .compiler import Affine, QTensor, Tensor
from .kernels import conv as C


@ol.jit
def gap_k(x, y, H: int, W: int, C: int):
    """y [1, C] = the mean over the H x W pixels of x ([H, W, C] view, pixels C words apart):
    one [W, C] tile a row summed on the VPU, then its W rows folded."""
    acc = ol.zeros([W, C])
    t = ol.empty([W, C])
    for h in ol.range(H):
        ol.load(x[h, 0:W, :], out=t)
        acc.set(acc + t)
    o = ol.empty([1, C])
    o.set(acc[0:1, :])
    for r in range(1, W):
        o.set(o + acc[r:r + 1, :])
    o.set(o * (1.0 / (H * W)))
    ol.store(y, o)


def _raw(a: np.ndarray) -> np.ndarray:
    """Any array's bytes as float32 words (padded): Plan.const keeps fp32 arrays bit for bit."""
    b = np.ascontiguousarray(a).view(np.uint8).reshape(-1)
    b = np.concatenate([b, np.zeros(-b.size % 4, np.uint8)])
    return b.view(np.float32)


class Lowered:
    """lower()'s result: the plan, the input buffer's name, the output values by ONNX name,
    and the placement (ONNX op -> count, every one on the device)."""

    def __init__(self, plan: G.Plan, inp: str, outputs: dict, placed: dict):
        self.plan, self.inp, self.outputs, self.placed = plan, inp, outputs, placed


def lower(g: O.Graph, D: int, wsplit: bool = False) -> Lowered:
    pl = G.Plan(wsplit)
    uses: dict[str, list] = {}
    for n in g.nodes:
        for i in n.inputs:
            uses.setdefault(i, []).append(n)
    relu = O.fuse_relu(g)
    silu = O.fuse_silu(g)
    skip: set[str] = set()                    # nodes folded into an earlier op
    env: dict[str, G.Val] = {}
    producer: dict[int, G.Op] = {}
    order: dict[int, int] = {}                # id(Op) -> its index in pl.ops
    placed: dict[str, int] = {}
    if len(g.inputs) != 1:
        raise NotImplementedError("one graph input")
    inp = g.inputs[0]
    _, c, h, w = g.shapes[inp]
    b = pl.buf(inp, h, w, c)
    pl.inputs[inp] = b
    env[inp] = G.Val(b)
    flat: dict[str, str] = {}                 # Flatten output -> the [1, 1, C] value it views

    def count(k):
        placed[k] = placed.get(k, 0) + 1

    def add_op(op):
        order[id(op)] = len(pl.ops)
        pl.ops.append(op)
        producer[id(op.out)] = op

    def one_use(name):
        return len(uses.get(name, [])) == 1 and name not in g.outputs

    for n in g.nodes:
        if n.name in skip:
            continue
        at = n.attrs
        if n.op == "Conv":
            x = env[n.inputs[0]]
            wt = g.init[n.inputs[1]].astype(np.float32)
            bias = (g.init[n.inputs[2]].astype(np.float32) if len(n.inputs) > 2 and n.inputs[2]
                    else np.zeros(wt.shape[0], np.float32))
            co, cg, kh, kw = wt.shape
            st = at.get("strides", [1, 1])
            pd = at.get("pads", [0, 0, 0, 0])
            grp = at.get("group", 1)
            if kh != kw or st[0] != st[1] or len(set(pd)) != 1 or \
                    any(d != 1 for d in at.get("dilations", [1, 1])) or at.get("auto_pad", "NOTSET") \
                    not in ("NOTSET", b"NOTSET"):
                raise NotImplementedError(f"Conv {n.name}: kernel {kh}x{kw}, strides {st}, pads {pd}")
            if not x.whole:
                raise NotImplementedError(f"Conv {n.name}: input is a channel slice")
            out_name, act = n.outputs[0], "none"
            if out_name in relu:
                act = "relu"
                skip.add(relu[out_name].name)
                out_name = relu[out_name].outputs[0]
            elif out_name in silu:
                act = "silu"
                s, m = silu[out_name]
                skip.update((s.name, m.name))
                out_name = m.outputs[0]
            H, W = x.buf.H, x.buf.W
            OH = (H + 2 * pd[0] - kh) // st[0] + 1
            OW = (W + 2 * pd[0] - kh) // st[0] + 1
            v = G.Val(pl.buf(out_name, OH, OW, co))
            if grp == 1:
                op = G.Op("conv", n.name, x, v, dict(K=kh, stride=st[0], pad=pd[0], act=act))
                pl.weights[n.name] = (C.pack_conv_weight(wt, D), bias)
                count("Conv (MXU conv2d)")
            elif grp == x.C == co and cg == 1:
                op = G.Op("dw", n.name, x, v, dict(K=kh, stride=st[0], pad=pd[0], act=act))
                pl.weights[n.name] = (C.pack_dw_weight(wt), bias)
                count("Conv (VPU depthwise2d)")
            else:
                raise NotImplementedError(f"Conv {n.name}: groups {grp}")
            add_op(op)
            env[out_name] = v
            count(f"  fused {act}") if act != "none" else None
        elif n.op == "Add":
            a, c2 = n.inputs
            if a in g.init or c2 in g.init:
                raise NotImplementedError(f"Add {n.name} of a constant")
            cands = []
            for mine, other in ((a, c2), (c2, a)):
                op = producer.get(id(env[mine]))
                if op is not None and op.kind in ("conv", "dw") and op.res is None and \
                        one_use(mine) and op.p.get("post", "none") == "none":
                    cands.append((order[id(op)], op, mine, other))
            if not cands:
                raise NotImplementedError(f"Add {n.name}: not a convolution's residual")
            _, op, mine, other = max(cands, key=lambda t: t[0])   # the later producer: the
            va, vb = env[mine], env[other]                       # other value is ready by then
            if (va.buf.H, va.buf.W, va.C) != (vb.buf.H, vb.buf.W, vb.C):
                raise NotImplementedError(f"Add {n.name}: shapes differ")
            op.res = vb
            out_name = n.outputs[0]
            nxt = uses.get(out_name, [])
            if len(nxt) == 1 and nxt[0].op == "Relu" and op.kind == "conv" and \
                    out_name not in g.outputs:
                op.p["post"] = "relu"
                skip.add(nxt[0].name)
                out_name = nxt[0].outputs[0]
                count("  Add + Relu (conv epilogue)")
            else:
                count("  Add (conv epilogue)")
            env[out_name] = va
        elif n.op == "MaxPool":
            x = env[n.inputs[0]]
            k = at["kernel_shape"]
            st = at.get("strides", [1, 1])
            pd = at.get("pads", [0, 0, 0, 0])
            if k[0] != k[1] or st[0] != st[1] or len(set(pd)) != 1 or at.get("ceil_mode", 0) or \
                    any(d != 1 for d in at.get("dilations", [1, 1])) or not x.whole:
                raise NotImplementedError(f"MaxPool {n.name}: {k} {st} {pd}")
            OH, OW, *_ = C.dw_geometry(x.buf.H, x.buf.W, x.C, k[0], st[0], pd[0])
            v = G.Val(pl.buf(n.outputs[0], OH, OW, x.C))
            add_op(G.Op("pool", n.name, x, v, dict(K=k[0], pad=pd[0], stride=st[0])))
            env[n.outputs[0]] = v
            count("MaxPool (VPU max-pool)")
        elif n.op == "Resize":
            x = env[n.inputs[0]]
            oshape = g.shapes[n.outputs[0]]
            mode = at.get("mode", "nearest")
            mode = mode.decode() if isinstance(mode, bytes) else mode
            if mode != "nearest" or oshape[2:] != [2 * x.buf.H, 2 * x.buf.W] or not x.whole:
                raise NotImplementedError(f"Resize {n.name}: {mode} to {oshape}")
            v = G.Val(pl.buf(n.outputs[0], 2 * x.buf.H, 2 * x.buf.W, x.C))
            add_op(G.Op("up", n.name, x, v))
            env[n.outputs[0]] = v
            count("Resize nearest x2 (VPU)")
        elif n.op == "Concat":
            if at.get("axis") != 1:
                raise NotImplementedError(f"Concat {n.name} over axis {at.get('axis')}")
            vals = [env[p] for p in n.inputs]
            H, W = vals[0].buf.H, vals[0].buf.W
            if any((v.buf.H, v.buf.W) != (H, W) for v in vals):
                raise NotImplementedError(f"Concat {n.name} of different sizes")
            cb = pl.buf(n.outputs[0], H, W, sum(v.C for v in vals))
            c0 = 0
            for p, v in zip(n.inputs, vals):
                op = producer.get(id(v))
                if op is not None and one_use(p) and v.whole and v.buf is not cb and \
                        op.kind != "kernel":
                    old = v.buf
                    v.buf, v.c0 = cb, c0
                    pl.bufs.remove(old)
                else:
                    add_op(G.Op("copy", f"{n.name}.copy{c0}", v, G.Val(cb, c0, v.C)))
                c0 += v.C
            env[n.outputs[0]] = G.Val(cb)
            count("Concat (channel slices)")
        elif n.op == "GlobalAveragePool":
            x = env[n.inputs[0]]
            if not x.whole:
                raise NotImplementedError(f"GlobalAveragePool {n.name} of a channel slice")
            ob = pl.buf(n.outputs[0], 1, 1, x.C)

            def bound(p, x=x, ob=ob):
                return dict(x=x.buf.interior(), y=Tensor(Affine(ob.addr), (1, x.C), (x.C, 1)),
                            H=x.buf.H, W=x.buf.W, C=x.C)
            pl.kernel_op(n.name, gap_k, bound, G.Val(ob))
            env[n.outputs[0]] = G.Val(ob)
            count("GlobalAveragePool (VPU)")
        elif n.op in ("Flatten", "Reshape", "Squeeze"):
            x = env.get(n.inputs[0])
            if x is None or (x.buf.H, x.buf.W) != (1, 1) or not x.whole:
                raise NotImplementedError(f"{n.op} {n.name} of anything but a [1, C, 1, 1] value")
            env[n.outputs[0]] = x
            count(f"{n.op} (a view)")
        elif n.op == "Gemm":
            x = env[n.inputs[0]]
            wt = g.init.get(n.inputs[1])
            if wt is None or at.get("transA", 0) or not at.get("transB", 0) or \
                    at.get("alpha", 1.0) != 1.0 or at.get("beta", 1.0) != 1.0:
                raise NotImplementedError(f"Gemm {n.name}: {at}")
            N, K = wt.shape
            if (x.buf.H, x.buf.W, x.C) != (1, 1, K):
                raise NotImplementedError(f"Gemm {n.name}: input {x.buf.H}x{x.buf.W}x{x.C}")
            bias = (g.init[n.inputs[2]].astype(np.float32) if len(n.inputs) > 2 and n.inputs[2]
                    else np.zeros(N, np.float32))
            from .kernels.linear import pack_weight
            from .resident import dense_k
            pw = pack_weight(wt.astype(np.float32), D)
            q, sc = Q.quantize_mxu(pw, "int8", D)
            hq, hs = pl.const(f"{n.name}.q", _raw(q)), pl.const(f"{n.name}.s", _raw(sc))
            hb = pl.const(f"{n.name}.b", bias)
            ob = pl.buf(n.outputs[0], 1, 1, N)

            def bound(p, x=x, ob=ob, hq=hq, hs=hs, hb=hb, N=N, K=K, Kp=pw.shape[1]):
                return dict(x=Tensor(Affine(x.buf.addr), (1, K), (K, 1)),
                            w=QTensor.weight(hq[2], hs[2], N, Kp, "int8", D),
                            b=Tensor(Affine(hb[2]), (N,), (1,)),
                            y=Tensor(Affine(ob.addr), (1, N), (N, 1)), M=1, K=K)
            pl.kernel_op(n.name, dense_k, bound, G.Val(ob))
            env[n.outputs[0]] = G.Val(ob)
            count("Gemm (MXU dense)")
        else:
            raise NotImplementedError(f"{n.op} {n.name}: no device lowering (strict: no host "
                                      "fallback)")
    outs = {}
    for o in g.outputs:
        if o not in env:
            raise NotImplementedError(f"output {o} is not a device value")
        outs[o] = env[o]
        pl.outputs.append(env[o])
    pl.env = env
    pl.out_node = None
    return Lowered(pl, inp, outs, placed)


def build(g: O.Graph, cfg, wsplit: bool = False) -> Lowered:
    """lower, layout, compile (one program an op)."""
    lo = lower(g, cfg.D, wsplit)
    size = lo.plan.layout(cfg.D)
    if size > cfg.DRAM_BYTES:
        raise ValueError(f"graph image {size} bytes, DRAM {cfg.DRAM_BYTES}")
    lo.plan.size = size
    lo.plan.compile(cfg)
    return lo


def read_output(plan: G.Plan, img: np.ndarray, v: G.Val) -> np.ndarray:
    """An output value as NCHW (or [1, N] for a [1, 1, N] value)."""
    a = plan.read(img, v)
    if a.shape[:2] == (1, 1):
        return a.reshape(1, -1)
    return np.transpose(a, (2, 0, 1))[None]


def put_input(lo: Lowered, img: np.ndarray, x: np.ndarray) -> None:
    """NCHW batch-1 input into its buffer."""
    lo.plan.put_input(img, lo.inp, np.transpose(np.asarray(x, np.float32)[0], (1, 2, 0)))
