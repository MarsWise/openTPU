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


def _psa(g: O.Graph, r: O.Node, uses: dict):
    """YOLO26's position-sensitive attention as exported: Reshape(qkv conv) -> [1, nh, c, HW],
    Split over c into q, k, v; softmax(q^T k * scale) applied to v; Reshape back to
    [1, nh * dv, H, W]; v also reshaped to [1, nh * dv, H, W] (the positional conv's input).
    Returns the block's names, or None."""
    sh = g.shapes.get(r.outputs[0])
    us = uses.get(r.outputs[0], [])
    if not sh or len(sh) != 4 or len(us) != 1 or us[0].op != "Split" or \
            us[0].attrs.get("axis") not in (2, -2) or len(us[0].outputs) != 3:
        return None
    sp = us[0]
    q, k, v = sp.outputs
    dq, dk, dv = (int(x) for x in g.init[sp.inputs[1]])

    def only(name, op):
        u = uses.get(name, [])
        return u[0] if len(u) == 1 and u[0].op == op else None
    tq = only(q, "Transpose")
    mm = only(tq.outputs[0], "MatMul") if tq else None
    mul = only(mm.outputs[0], "Mul") if mm else None
    smx = only(mul.outputs[0], "Softmax") if mul else None
    tp = only(smx.outputs[0], "Transpose") if smx else None
    mm2 = only(tp.outputs[0], "MatMul") if tp else None
    rs = only(mm2.outputs[0], "Reshape") if mm2 else None
    vu = uses.get(v, [])
    rv = [u for u in vu if u.op == "Reshape"]
    if not (rs and mm.inputs == [tq.outputs[0], k] and mm2.inputs[0] == v and len(rv) == 1 and
            len(vu) == 2 and tq.attrs.get("perm") == [0, 1, 3, 2] and
            tp.attrs.get("perm") == [0, 1, 3, 2] and smx.attrs.get("axis", -1) in (-1, 3)):
        return None
    c = [i for i in mul.inputs if i in g.init]
    if len(c) != 1 or g.init[c[0]].size != 1:
        return None
    return dict(nh=sh[1], cdim=sh[2], dq=dq, dk=dk, dv=dv, scale=float(g.init[c[0]].reshape(-1)[0]),
                out=rs.outputs[0], v4=rv[0].outputs[0],
                skip={sp.name, tq.name, mm.name, mul.name, smx.name, tp.name, mm2.name, rs.name,
                      rv[0].name})


def _expand_attention(pl: G.Plan, cfg) -> None:
    """Each "attn" op as the programs of resident.Graph.attention (the keys quantized into
    its scratch, then the queries in blocks that fit IMEM), a head after another; placed where
    the op was. Called after layout (the buffers' addresses)."""
    from . import resident as RS
    ops = []
    for op in pl.ops:
        if op.kind != "attn":
            ops.append(op)
            continue
        p = op.p
        L, dh, dv = p["L"], p["dh"], p["dv"]
        ob, vb = op.out.buf, p["v"]
        for b in [ob, vb] + [x for hk in p["heads"] for x in hk]:
            if b.border or b.tail:              # the attention reads and writes [L, C] rows
                raise AssertionError(f"{op.name}: buffer {b.name} has a border / tail")
        for h, (qb, kb) in enumerate(p["heads"]):
            rg = RS.Graph(cfg, base=p["kv"].addr)
            q = RS.DT(qb.addr, L, dh)
            k = RS.DT(kb.addr, L, dh)
            v = RS.DT(vb.addr + 4 * h * dv, L, dv, rs=vb.C)
            o = RS.DT(ob.addr + 4 * h * dv, L, dv, rs=ob.C)
            if dh != dv:
                raise NotImplementedError("attention with q / k wider than v")
            rg.attention(q, k, v, H=1, KVH=1, dh=dh, groups=[(0, L, L)], scale=p["scale"], o=o,
                         name=f"{op.name}.h{h}")
            if rg.top > p["kv"].addr + p["kv"].nbytes:
                raise ValueError(f"{op.name}: attention scratch {rg.top - p['kv'].addr} bytes, "
                                 f"{p['kv'].nbytes} reserved")
            for name, kern, args in rg.ops:
                e = G.Op("kernel", name, None, op.out)
                pl.extra.append((e, kern, lambda _p, args=args: args))
                ops.append(e)
    pl.ops = ops


class Lowered:
    """lower()'s result: the plan, the input buffer's name, the output values by ONNX name,
    and the placement (ONNX op -> count, every one on the device)."""

    def __init__(self, plan: G.Plan, inp: str, outputs: dict, placed: dict):
        self.plan, self.inp, self.outputs, self.placed = plan, inp, outputs, placed


def needed(g: O.Graph, outputs) -> set:
    """The names of the nodes the given tensors depend on."""
    prod = {o: n for n in g.nodes for o in n.outputs}
    need, todo = set(), list(outputs)
    while todo:
        n = prod.get(todo.pop())
        if n is None or n.name in need:
            continue
        need.add(n.name)
        todo.extend(i for i in n.inputs if i and i not in g.init)
    return need


# lower(): a graph-input 3x3 stride-2 convolution of <= 4 channels (a CNN's stem) as space-to-depth
S2D_STEM = True


def lower(g: O.Graph, D: int, wsplit: bool = False, outputs=None) -> Lowered:
    """outputs: the tensors the device graph ends at (default the graph's own); the nodes after
    them are the caller's (host_tail)."""
    pl = G.Plan(wsplit)
    outputs = list(g.outputs) if outputs is None else list(outputs)
    want = needed(g, outputs)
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
    pl.input_size = {inp: (h, w)}             # (the image's size: the stem below may change the buffer's shape)
    pl.s2d = {}
    env[inp] = G.Val(b)
    flat: dict[str, str] = {}                 # Flatten output -> the [1, 1, C] value it views

    def count(k):
        placed[k] = placed.get(k, 0) + 1

    def add_op(op):
        order[id(op)] = len(pl.ops)
        pl.ops.append(op)
        producer[id(op.out)] = op

    def one_use(name):
        return len([u for u in uses.get(name, []) if u.name in want]) == 1 and \
            name not in outputs

    whole_of: dict[tuple, G.Val] = {}

    def whole(v: G.Val, why: str) -> G.Val:
        """A channel slice copied into a buffer of its own (once): a convolution reads whole
        rows of its input buffer."""
        if v.whole:
            return v
        key = (id(v.buf), v.c0, v.C)
        if key not in whole_of:
            w = G.Val(pl.buf(f"{why}.in{v.c0}", v.buf.H, v.buf.W, v.C))
            add_op(G.Op("copy", f"{why}.copy{v.c0}", v, w))
            whole_of[key] = w
            count("Slice -> copy (VPU)")
        return whole_of[key]

    for n in g.nodes:
        if n.name in skip or n.name not in want:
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
            x = whole(x, n.name)
            s2d = (S2D_STEM and grp == 1 and x.buf is b and kh == 3 and st[0] == 2 and pd[0] == 1 and cg <= 4
                   and b.H % 2 == 0 and b.W % 2 == 0 and len(uses.get(inp, [])) == 1)
            if s2d:
                # the stem as space-to-depth: a 3x3 stride-2 convolution of the image (pad 1) is a 2x2
                # stride-1 one (pad 0) over z [H/2 + 1, W/2 + 1, 4 C], z[j, k, (di, dj, c)] =
                # x[2j + di - 1, 2k + dj - 1, c] (laid out by put_input, as the padding is): one kernel
                # row of 2 x 4C values instead of 3 x C in a 128-wide K block, 2 MMs a tile instead
                # of 3, and the patches roll (stride 1)
                b2 = pl.buf(f"{inp}.s2d", b.H // 2 + 1, b.W // 2 + 1, 4 * cg)
                pl.inputs[inp] = b2
                pl.s2d[inp] = cg
                env[inp] = x = G.Val(b2)
                w2 = np.zeros((co, 4 * cg, 2, 2), np.float32)
                for a_ in range(2):
                    for b_ in range(2):
                        for di in range(2):
                            for dj in range(2):
                                if 2 * a_ + di < 3 and 2 * b_ + dj < 3:
                                    w2[:, (di * 2 + dj) * cg:(di * 2 + dj + 1) * cg, a_, b_] = \
                                        wt[:, :, 2 * a_ + di, 2 * b_ + dj]
                wt, kh, st, pd = w2, 2, [1, 1], [0, 0, 0, 0]
                count("Conv stem as space-to-depth 2x2 (MXU conv2d; the image laid out by the host)")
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
            # A run of inputs that are, in order, every channel of one buffer b written by one op and read
            # otherwise only through channel views copied elsewhere (YOLO26's C3k2: cat(y0, y1, m(y1)) with
            # y0 | y1 = cv1's output): b's producer writes straight into cb's channels and its views follow it
            # (no copies of y0 and y1).
            c0 = 0
            skip_in = set()
            i0 = 0
            while i0 < len(vals):
                b = vals[i0].buf
                j, cc = i0, 0
                while j < len(vals) and vals[j].buf is b and vals[j].c0 == cc:
                    cc += vals[j].C
                    j += 1
                prod = [op for op in pl.ops if op.out is not None and op.out.buf is b]
                readers = [op for op in pl.ops if (op.inp is not None and op.inp.buf is b and op.kind != "copy")
                           or (op.res is not None and op.res.buf is b and op.kind == "kernel")]
                if j - i0 >= 2 and cc == b.C and len(prod) == 1 and prod[0].kind in ("conv", "dw") and \
                        not readers and b is not cb and b not in pl.inputs.values() and \
                        all(env.get(o) is None or env[o].buf is not b for o in outputs):
                    off = sum(v.C for v in vals[:i0])
                    moved = set()
                    for v in list(env.values()) + [x for op in pl.ops for x in (op.inp, op.out, op.res)]:
                        if isinstance(v, G.Val) and v.buf is b and id(v) not in moved:
                            v.buf, v.c0 = cb, v.c0 + off
                            moved.add(id(v))
                    pl.bufs.remove(b)
                    skip_in.update(range(i0, j))
                    count("Concat: a producer written into its channels (no copy)")
                i0 = max(j, i0 + 1)
            for k_in, (p, v) in enumerate(zip(n.inputs, vals)):
                if k_in in skip_in:
                    c0 += v.C
                    continue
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
        elif n.op == "Slice" and len(g.shapes.get(n.inputs[0], [])) == 4 and \
                n.inputs[0] in env:
            x = env[n.inputs[0]]
            st, en = int(g.init[n.inputs[1]][0]), int(g.init[n.inputs[2]][0])
            ax = int(g.init[n.inputs[3]][0]) if len(n.inputs) > 3 and n.inputs[3] else 0
            step = int(g.init[n.inputs[4]][0]) if len(n.inputs) > 4 and n.inputs[4] else 1
            en = min(en, x.C)
            if ax != 1 or step != 1 or st < 0 or len(g.init[n.inputs[1]]) != 1:
                raise NotImplementedError(f"Slice {n.name}: axis {ax}, step {step}")
            env[n.outputs[0]] = G.Val(x.buf, x.c0 + st, en - st)
            count("Slice over channels (a view)")
        elif n.op == "Split" and at.get("axis") == 1 and n.inputs[0] in env:
            x = env[n.inputs[0]]
            sizes = [int(v) for v in g.init[n.inputs[1]]]
            c0 = 0
            for o, c in zip(n.outputs, sizes):
                env[o] = G.Val(x.buf, x.c0 + c0, c)
                c0 += c
            count("Split over channels (views)")
        elif n.op == "Reshape" and n.inputs[0] in env and _psa(g, n, uses) is not None:
            blk = _psa(g, n, uses)
            skip.update(blk["skip"])
            x = whole(env[n.inputs[0]], n.name)
            nh, cdim, dq, dk, dv, sc = (blk[k] for k in ("nh", "cdim", "dq", "dk", "dv", "scale"))
            H, W = x.buf.H, x.buf.W
            dh = max(dq, dv)
            vb = pl.buf(f"{n.name}.v", H, W, nh * dv)      # v as [1, nh * dv, H, W] (its users:
            vd = pl.buf(f"{n.name}.vd", H, W, nh * dv)     # the positional conv: a border);
            ob = pl.buf(f"{n.name}.o", H, W, nh * dv)      # vd the attention's own, dense
            from .kernels.sdpa import kv_words
            kvb = pl.buf(f"{n.name}.kv", 1, 1, kv_words(1, H * W, dh, D) + 1024)
            heads = []
            for h in range(nh):
                b0 = x.c0 + h * cdim
                qb = pl.buf(f"{n.name}.q{h}", H, W, dh)
                kb = pl.buf(f"{n.name}.k{h}", H, W, dh)
                for src, dst in (((b0, dq), G.Val(qb, 0, dq)), ((b0 + dq, dk), G.Val(kb, 0, dk)),
                                 ((b0 + dq + dk, dv), G.Val(vd, h * dv, dv)),
                                 ((b0 + dq + dk, dv), G.Val(vb, h * dv, dv))):
                    add_op(G.Op("copy", f"{n.name}.h{h}.copy{src[0]}", G.Val(x.buf, *src), dst))
                heads.append((qb, kb))
            op = G.Op("attn", n.name, None, G.Val(ob),
                      dict(heads=heads, v=vd, kv=kvb, nh=nh, dh=dh, dv=dv, scale=sc, L=H * W))
            add_op(op)
            env[blk["out"]] = op.out
            env[blk["v4"]] = G.Val(vb)
            count("PSA attention (copies + MXU flash attention)")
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
    for o in outputs:
        if o not in env:
            raise NotImplementedError(f"output {o} is not a device value")
        outs[o] = env[o]
        pl.outputs.append(env[o])
    pl.env = env
    pl.out_node = None
    return Lowered(pl, inp, outs, placed)


def build(g: O.Graph, cfg, wsplit: bool = False, outputs=None, extend=None) -> Lowered:
    """lower, extend(lo) (appended device ops), layout, compile (one program an op)."""
    lo = lower(g, cfg.D, wsplit, outputs)
    if extend is not None:
        extend(lo)
    size = lo.plan.layout(cfg.D)
    _expand_attention(lo.plan, cfg)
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
    """NCHW batch-1 input into its buffer (space-to-depth for a stem lowered so: lower's S2D_STEM)."""
    xh = np.transpose(np.asarray(x, np.float32)[0], (1, 2, 0))
    if lo.inp in getattr(lo.plan, "s2d", {}):
        xh = space_to_depth(xh)
    lo.plan.put_input(img, lo.inp, xh)


def space_to_depth(x: np.ndarray) -> np.ndarray:
    """[H, W, C] (H, W even) -> z [H/2 + 1, W/2 + 1, 4C], z[j, k, (di, dj, c)] = x[2j + di - 1, 2k + dj - 1, c]
    (zero outside): the stem's input for its 2x2 stride-1 form."""
    H, W, C = x.shape
    Hz, Wz = H // 2 + 1, W // 2 + 1
    xp = np.zeros((2 * Hz, 2 * Wz, C), np.float32)
    xp[1:H + 1, 1:W + 1] = x
    return np.ascontiguousarray(xp.reshape(Hz, 2, Wz, 2, C).transpose(0, 2, 1, 3, 4).reshape(Hz, Wz, 4 * C))


def host_tail(g: O.Graph, lo: Lowered, vals: dict) -> dict:
    """The nodes after the device graph's outputs on the host's numpy interpreter (onnx_cnn's
    operators): vals the device outputs by name (NCHW). Returns the graph's outputs."""
    want = needed(g, list(lo.outputs))
    v = dict(g.init)
    v.update(vals)
    for n in g.nodes:
        if n.name in want:
            continue
        r = O._op(n, [v[i] if i != "" else None for i in n.inputs])
        for o, val in zip(n.outputs, r if isinstance(r, (tuple, list)) else (r,)):
            v[o] = val
    return {o: v[o] for o in g.outputs}
