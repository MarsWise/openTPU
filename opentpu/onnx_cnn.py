"""ONNX CNN / detector importer: the graph of an exported model (YOLO26n, opset 18) as nodes with
static shapes, a numpy interpreter of the operators it uses, and the placement of every operator
(device kernel / host layout / host).

The interpreter is the reference of the device path: `run(g, x, hooks)` evaluates the nodes in
order with numpy (float32) and calls `hooks[op_type]` for an operator the caller runs elsewhere
(the ISA simulator's conv, the card). `fuse_silu` finds the Conv -> Sigmoid -> Mul(conv, sigmoid)
triples (an exported SiLU: the folded batch norm is in the conv's weights) that the device runs
as one convolution with the SiLU activation.

Evidence class of this module: SOFTWARE VERIFIED (numpy == onnxruntime, tests/test_onnx_cnn.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Node:
    op: str
    name: str
    inputs: list
    outputs: list
    attrs: dict


@dataclass
class Graph:
    nodes: list
    init: dict                      # name -> np.ndarray (weights and constants)
    shapes: dict                    # tensor name -> static shape (batch 1)
    inputs: list
    outputs: list
    meta: dict = field(default_factory=dict)


def load(path: str, batch: int = 1) -> Graph:
    import onnx
    from onnx import helper, numpy_helper, shape_inference
    m = onnx.load(path)
    for t in list(m.graph.input) + list(m.graph.output):
        t.type.tensor_type.shape.dim[0].dim_value = batch
    m = shape_inference.infer_shapes(m)
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in list(m.graph.value_info) + list(m.graph.output) + list(m.graph.input)}
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    nodes = []
    for n in m.graph.node:
        if n.op_type == "Constant":                       # a constant node: an initializer
            a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
            init[n.output[0]] = numpy_helper.to_array(a["value"])
            continue
        nodes.append(Node(n.op_type, n.name, list(n.input), list(n.output),
                          {x.name: helper.get_attribute_value(x) for x in n.attribute}))
    for k, v in init.items():
        shapes.setdefault(k, list(v.shape))
    return Graph(nodes, init, shapes, [i.name for i in m.graph.input],
                 [o.name for o in m.graph.output],
                 {"opset": m.opset_import[0].version, "producer": m.producer_name})


def fuse_relu(g: Graph) -> dict:
    """{conv output name: relu node}: Conv -> Relu with the conv's output read by nothing else."""
    uses = {}
    for n in g.nodes:
        for i in n.inputs:
            uses.setdefault(i, []).append(n)
    prod = {o: n for n in g.nodes for o in n.outputs}
    out = {}
    for n in g.nodes:
        if n.op == "Relu":
            pc = prod.get(n.inputs[0])
            if pc is not None and pc.op == "Conv" and len(uses[n.inputs[0]]) == 1:
                out[n.inputs[0]] = n
    return out


def fuse_silu(g: Graph) -> dict:
    """{conv output name: (sigmoid node, mul node)}: Conv -> Sigmoid, Mul(conv out, sigmoid out)
    with the conv's output read by nothing else."""
    uses = {}
    for n in g.nodes:
        for i in n.inputs:
            uses.setdefault(i, []).append(n)
    prod = {o: n for n in g.nodes for o in n.outputs}
    out = {}
    for n in g.nodes:
        if n.op != "Mul" or len(n.inputs) != 2:
            continue
        a, b = n.inputs
        for c, s in ((a, b), (b, a)):
            pc, ps = prod.get(c), prod.get(s)
            if pc is not None and ps is not None and pc.op == "Conv" and ps.op == "Sigmoid" \
                    and ps.inputs[0] == c and {x.name for x in uses[c]} == {ps.name, n.name}:
                out[c] = (ps, n)
    return out


# ---- numpy operators (NCHW, float32) ----

def _conv(x, w, b, a):
    n, ci, h, wd = x.shape
    co, cg, kh, kw = w.shape
    g = a.get("group", 1)
    sh, sw = a.get("strides", [1, 1])
    pt, pl, pb, pr = a.get("pads", [0, 0, 0, 0])
    xp = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)))
    oh, ow = (xp.shape[2] - kh) // sh + 1, (xp.shape[3] - kw) // sw + 1
    out = np.zeros((n, co, oh, ow), np.float32)
    cpg, opg = ci // g, co // g
    for gi in range(g):
        xs = xp[:, gi * cpg:(gi + 1) * cpg]
        ws = w[gi * opg:(gi + 1) * opg]
        acc = np.zeros((n, opg, oh, ow), np.float32)
        for i in range(kh):
            for j in range(kw):
                patch = xs[:, :, i:i + sh * oh:sh, j:j + sw * ow:sw]
                acc += np.einsum("nchw,oc->nohw", patch, ws[:, :, i, j], optimize=True)
        out[:, gi * opg:(gi + 1) * opg] = acc
    if b is not None:
        out += b[None, :, None, None]
    return out


def _maxpool(x, a):
    kh, kw = a["kernel_shape"]
    sh, sw = a.get("strides", [1, 1])
    pt, pl, pb, pr = a.get("pads", [0, 0, 0, 0])
    xp = np.pad(x, ((0, 0), (0, 0), (pt, pb), (pl, pr)), constant_values=-np.inf)
    oh, ow = (xp.shape[2] - kh) // sh + 1, (xp.shape[3] - kw) // sw + 1
    out = np.full((x.shape[0], x.shape[1], oh, ow), -np.inf, np.float32)
    for i in range(kh):
        for j in range(kw):
            out = np.maximum(out, xp[:, :, i:i + sh * oh:sh, j:j + sw * ow:sw])
    return out


def _slice(x, starts, ends, axes, steps):
    sl = [slice(None)] * x.ndim
    for s, e, ax, st in zip(starts, ends, axes, steps):
        sl[int(ax)] = slice(int(s), int(e) if abs(int(e)) < 2 ** 60 else None, int(st))
    return x[tuple(sl)]


def _softmax(x, axis):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def _resize_nearest(x, scales, sizes):
    """asymmetric / floor nearest (the exporter's mode)."""
    h, w = x.shape[2:]
    oh, ow = (int(sizes[2]), int(sizes[3])) if sizes is not None and len(sizes) else \
        (int(h * scales[2]), int(w * scales[3]))
    ys = np.minimum((np.arange(oh) * h // oh), h - 1)
    xs = np.minimum((np.arange(ow) * w // ow), w - 1)
    return x[:, :, ys][:, :, :, xs]


def run(g: Graph, x: np.ndarray, hooks: dict | None = None, trace: dict | None = None):
    """Evaluate the graph on x [1, 3, H, W]: a dict of outputs. hooks[op](node, args) -> value
    overrides an operator (None: the numpy one); trace (a dict) receives every node output."""
    hooks = hooks or {}
    v = dict(g.init)
    v[g.inputs[0]] = np.asarray(x, np.float32)
    for n in g.nodes:
        a = [v[i] if i != "" else None for i in n.inputs]
        h = hooks.get(n.op)
        r = h(n, a) if h else None
        if r is None:
            r = _op(n, a)
        outs = r if isinstance(r, (tuple, list)) else (r,)
        for o, val in zip(n.outputs, outs):
            v[o] = val
            if trace is not None:
                trace[o] = val
    return {o: v[o] for o in g.outputs}


def _op(n: Node, a: list):
    t, at = n.op, n.attrs
    if t == "Conv":
        return _conv(a[0], a[1], a[2] if len(a) > 2 else None, at)
    if t == "Sigmoid":
        return (1 / (1 + np.exp(-a[0]))).astype(np.float32)
    if t == "Mul":
        return (a[0] * a[1]).astype(np.float32)
    if t == "Add":
        return (a[0] + a[1]).astype(np.float32)
    if t == "Sub":
        return (a[0] - a[1]).astype(np.float32)
    if t == "Div":
        return (a[0] / a[1]).astype(np.float32)
    if t == "Concat":
        return np.concatenate(a, axis=at["axis"])
    if t == "Slice":
        st, en = a[1], a[2]
        ax = a[3] if len(a) > 3 else np.arange(len(st))
        stp = a[4] if len(a) > 4 else np.ones(len(st), np.int64)
        return _slice(a[0], st, en, ax, stp)
    if t == "Split":
        sizes = a[1] if len(a) > 1 else None
        ax = at.get("axis", 0)
        idx = np.cumsum(sizes)[:-1]
        return tuple(np.split(a[0], idx, axis=ax))
    if t == "Reshape":
        shp = [int(s) for s in a[1]]
        shp = [a[0].shape[i] if s == 0 and not at.get("allowzero", 0) else s for i, s in enumerate(shp)]
        return a[0].reshape(shp)
    if t == "Transpose":
        return np.transpose(a[0], at["perm"])
    if t == "Unsqueeze":
        r = a[0]
        for ax in sorted(int(i) for i in a[1]):
            r = np.expand_dims(r, ax)
        return r
    if t == "Squeeze":
        return np.squeeze(a[0], axis=tuple(int(i) for i in a[1]))
    if t == "MatMul":
        return np.matmul(a[0], a[1]).astype(np.float32)
    if t == "Softmax":
        return _softmax(a[0], at.get("axis", -1)).astype(np.float32)
    if t == "MaxPool":
        return _maxpool(a[0], at)
    if t == "Relu":
        return np.maximum(a[0], 0).astype(np.float32)
    if t == "GlobalAveragePool":
        return a[0].mean(axis=tuple(range(2, a[0].ndim)), keepdims=True).astype(np.float32)
    if t == "Flatten":
        ax = at.get("axis", 1)
        return a[0].reshape(int(np.prod(a[0].shape[:ax])), -1)
    if t == "Gemm":
        x, w = a[0], a[1]
        y = (x.T if at.get("transA", 0) else x) @ (w.T if at.get("transB", 0) else w)
        y = at.get("alpha", 1.0) * y
        if len(a) > 2 and a[2] is not None:
            y = y + at.get("beta", 1.0) * a[2]
        return y.astype(np.float32)
    if t == "Resize":
        return _resize_nearest(a[0], a[2] if len(a) > 2 and a[2] is not None and a[2].size else None,
                               a[3] if len(a) > 3 else None)
    if t == "Tile":
        return np.tile(a[0], [int(r) for r in a[1]])
    if t == "GatherElements":
        return np.take_along_axis(a[0], a[1].astype(np.int64), axis=at.get("axis", 0))
    if t == "ReduceMax":
        ax = tuple(int(i) for i in a[1]) if len(a) > 1 else None
        return a[0].max(axis=ax, keepdims=bool(at.get("keepdims", 1)))
    if t == "TopK":
        k = int(a[1][0])
        ax = at.get("axis", -1)
        idx = np.argsort(-a[0], axis=ax, kind="stable")
        idx = np.take(idx, np.arange(k), axis=ax)
        return np.take_along_axis(a[0], idx, axis=ax), idx.astype(np.int64)
    raise NotImplementedError(f"ONNX operator {t} ({n.name})")


# ---- placement ----

# op -> (where it runs on the card, evidence)
DEVICE = {
    "Conv": "MXU conv2d (groups 1) / VPU depthwise2d (groups = C)",
    "Sigmoid": "VPU (fused as the SiLU of the conv's epilogue when it is one)",
    "Mul": "VPU epilogue (SiLU) or eltwise",
    "Add": "VPU epilogue residual / eltwise",
    "MaxPool": "VPU (kernels/conv.py max pool)",
    "Relu": "VPU (fused into the conv epilogue, or eltwise)", "GlobalAveragePool": "VPU row mean",
    "Flatten": "layout (a view)", "Gemm": "MXU (kernels/linear.py)",
    "Resize": "copy_rows (nearest x2)",
    "Concat": "channel slice written by the producer (cnngraph) or a row copy",
    "Slice": "channel slice: a view of the producer's buffer (a C2f / C3k2 half)",
    "Split": "channel slices: views",
    "MatMul": "MXU (kernels/attention.py / sdpa.py: QK^T and PV, 2 heads x 400 tokens)",
    "Softmax": "VPU / attention kernel",
    "Reshape": "layout (a view or a row move)",
    "Transpose": "layout (a view or a row move)",
    "Unsqueeze": "layout (no data)", "Squeeze": "layout (no data)",
    "Tile": "layout (index broadcast)",
    "Sub": "VPU eltwise", "Div": "VPU eltwise (a constant: a multiply)",
    "ReduceMax": "VCMP / VPU row max",
    "TopK": "VCMP + sort (kernels/sort.py, nms_fpga.py) for k = 300",
    "GatherElements": "kernels/gather.py",
}


def coverage(g: Graph) -> dict:
    """{op: count} and the ops with no placement."""
    from collections import Counter
    c = Counter(n.op for n in g.nodes)
    return {"counts": dict(c), "unplaced": sorted(o for o in c if o not in DEVICE)}
