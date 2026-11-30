"""Run an ONNX CNN's convolutions on the device, one kernel launch per convolution, the rest of the
graph through onnx_cnn's numpy interpreter on the host.

This is NOT a resident graph: each Conv (groups 1: MXU conv2d, groups = channels: VPU depthwise2d,
the exported SiLU fused into its epilogue) is compiled to its own program, its input rows written
to the card, run, its output read back; the host does every other operator (Concat, Slice, Split,
Reshape, Transpose, MaxPool, Resize, MatMul / Softmax, the head) and the layout in between. `Placement`
(opentpu/strict.py) says so, with the multiply-add share of the device. Evidence class of a run
through this module: ISA SIMULATED (backend "isa") or PHYSICAL FPGA VERIFIED for the convolutions only
(backend a Board), never a fully FPGA-accelerated model.
"""
from __future__ import annotations

import time

import numpy as np

from . import onnx_cnn as O
from .kernels import conv as C
from .runtime import Input, Output, Weight, compile_kernel


class Launcher:
    """Kernels on the ISA simulator (board None) or on the card (a host.board.Board), through
    torchdev.Runner: a convolution's weights are quantized and written to DRAM once (resident),
    and a call alike in every shape reuses its traced program, so frame 2 on moves only the
    activations and the program. (Frame 1 on the old path: 510 launches, each compiling the kernel
    and writing the weights again; 28-34 s a frame against 0.25 s of device time.)"""

    def __init__(self, cfg, board=None, resident: bool = True):
        from .torchdev import Runner
        self.cfg, self.board = cfg, board
        if board is not None and cfg.S != 1:
            raise ValueError("onnx_device: one slice only")
        self.R = Runner("isa" if board is None else "board", cfg=cfg, board=board, resident=resident)
        self.programs = 0
        self.total_s = 0.0              # wall time inside the kernel calls (compile + card + transfers)

    @property
    def cycles(self) -> int:
        return self.R.cycles

    def __call__(self, kernel, **args) -> dict:
        self.programs += 1
        t = time.perf_counter()
        try:
            return {"y": self.R.run(kernel, out="y", **args)}
        finally:
            self.total_s += time.perf_counter() - t


def conv_macs(n: O.Node, g: O.Graph) -> int:
    w = g.init[n.inputs[1]]
    co, cg, kh, kw = w.shape
    oh, ow = g.shapes[n.outputs[0]][2:]
    return int(co * cg * kh * kw * oh * ow)


class DeviceRun:
    """hooks for O.run: Conv on the device. `fused`: O.fuse_silu(g)."""

    def __init__(self, g: O.Graph, launcher: Launcher, silu: bool = True, ops: bool = True):
        """ops: the arithmetic between the convolutions on the device too (Add / Sub / Mul / Div,
        MaxPool, nearest x2 Resize, Softmax, ReduceMax: kernels/eltwise.py, kernels/conv.py);
        False: those stay on the host numpy interpreter (the first device path)."""
        self.g, self.L, self.cfg, self.ops = g, launcher, launcher.cfg, ops
        self.dev_nodes: dict[str, int] = {}     # op -> nodes the device ran
        self.attn = self._find_attention() if ops else {}   # last MatMul's output -> its chain
        self._att_in: dict = {}                              # chain id -> (q^T, k) seen at the first MatMul
        self._chain = {x.outputs[0]: c for c in self.attn.values() for x in c["nodes"][:-1]}
        self.fused = O.fuse_silu(g) if silu else {}
        self.relu = O.fuse_relu(g)               # conv output -> its Relu node (fused into the epilogue)
        self.relu_out = {r.outputs[0] for r in self.relu.values()}
        self.sig = {s.outputs[0] for s, _ in self.fused.values()}
        self.mul = {m.outputs[0]: c for c, (_, m) in self.fused.items()}
        self.device_macs = 0
        self._wcache: dict = {}         # conv node -> its Weight (one object: resident once, program cached)
        self.host_ops: dict[str, int] = {}
        self.device_ops: dict[str, int] = {}
        self.total_macs = sum(conv_macs(n, g) for n in g.nodes if n.op == "Conv")

    def hooks(self) -> dict:
        h = {"Conv": self._conv, "Sigmoid": self._sigmoid, "Mul": self._mul, "Relu": self._relu}
        if self.ops:
            h.update({"MatMul": self._matmul, "Transpose": self._transpose})
            h.update({"Add": self._bin, "Sub": self._bin, "Div": self._bin, "MaxPool": self._maxpool,
                      "Resize": self._resize, "Softmax": self._softmax, "ReduceMax": self._reducemax,
                      "TopK": self._topk, "GatherElements": self._gather,
                      "GlobalAveragePool": self._gap, "Gemm": self._gemm})
        return h

    def kind(self, n) -> str | None:
        """"mxu" / "vpu" for a convolution the device kernels take, None for one they do not."""
        at = n.attrs
        w = self.g.init[n.inputs[1]]
        co, cg, k, k2 = w.shape
        grp = at.get("group", 1)
        stride = at.get("strides", [1, 1])[0]
        pad = at.get("pads", [0, 0, 0, 0])[0]
        if k != k2 or at.get("strides", [1, 1])[1] != stride or any(p != pad for p in at.get("pads", [pad] * 4)) \
                or any(d != 1 for d in at.get("dilations", [1, 1])):
            return None
        if grp == 1:
            return "mxu"
        return "vpu" if grp == cg * grp == co and cg == 1 else None

    def _conv(self, n, a):
        x, w, b = a[0], a[1], a[2] if len(a) > 2 else None
        grp, at = n.attrs.get("group", 1), n.attrs
        _, ci, H, W = x.shape
        co, cg, k, k2 = w.shape
        stride = at.get("strides", [1, 1])[0]
        pad = at.get("pads", [0, 0, 0, 0])[0]
        if self.kind(n) is None:
            self.host_ops[f"Conv groups {grp} k{k}"] = self.host_ops.get(f"Conv groups {grp} k{k}", 0) + 1
            return None
        act = "silu" if n.outputs[0] in self.fused else ("relu" if n.outputs[0] in self.relu else "none")
        xh = np.transpose(x[0], (1, 2, 0))
        bias = np.zeros(co, np.float32) if b is None else b
        if grp == 1:
            OH, OW, *_ = C.geometry(H, W, ci, k, k, stride, pad, self.cfg.D)
            out = self.L(C.conv2d, x=Input(C.pad_input(xh, k, k, stride, pad, self.cfg.D)),
                         w=self._weight(n, w), b=Input(bias),
                         y=Output((OH * OW, co)), H=H, W=W, Cin=ci, Cout=co, KH=k, KW=k,
                         stride=stride, pad=pad, act=act)["y"]
            key = "Conv (MXU conv2d)"
        elif grp == ci == co:
            OH, OW, *_ = C.dw_geometry(H, W, ci, k, stride, pad)
            out = self.L(C.depthwise2d, x=Input(C.pad_input_dw(xh, pad)), w=Input(C.pack_dw_weight(w)),
                         b=Input(bias), y=Output((OH * OW, co)), H=H, W=W, C=ci, K=k, stride=stride,
                         pad=pad, act=act)["y"]
            key = "Conv (VPU depthwise2d)"
        self.device_ops[key] = self.device_ops.get(key, 0) + 1
        self.device_macs += conv_macs(n, self.g)
        return np.transpose(out.reshape(OH, OW, co), (2, 0, 1))[None].astype(np.float32)

    def _weight(self, n, w):
        """The same Weight object for a convolution on every frame: torchdev.Runner keys a resident
        weight and a cached program by it, so a fresh Weight a frame would be written and traced again."""
        key = n.outputs[0]
        if key not in self._wcache:
            self._wcache[key] = Weight(C.pack_conv_weight(w, self.cfg.D), fmt="int8")
        return self._wcache[key]

    def _relu(self, n, a):
        if n.outputs[0] in self.relu_out:                  # ran in the conv's epilogue
            self._count("Relu fused into a convolution's epilogue")
            return a[0]
        if not self.ops:
            return None
        from .kernels import eltwise as E
        x = a[0]
        N = self._rows_of(int(x.size))
        out = self.L.R.rows(E.unary, {"x": np.ascontiguousarray(x.reshape(-1, N), np.float32)}, N, fn="relu")
        self._count("Relu (VPU eltwise)")
        return out.reshape(x.shape).astype(np.float32)

    def _gap(self, n, a):
        from .kernels import eltwise as E
        x = a[0]
        if x.ndim != 4 or x.shape[0] != 1:
            return None
        _, c, h, w = x.shape
        out = self.L.R.rows(E.row_mean, {"x": np.ascontiguousarray(x.reshape(c, h * w), np.float32)}, h * w, out_cols=1)
        self._count("GlobalAveragePool (VPU row mean)")
        return out.reshape(1, c, 1, 1).astype(np.float32)

    def _gemm(self, n, a):
        """y = x W^T + b with the MXU (kernels/linear.py): the classifier of a CNN (transB 1, alpha = beta = 1)."""
        from .kernels import linear as LK
        at = n.attrs
        x, w = a[0], a[1]
        if at.get("transA", 0) or not at.get("transB", 0) or at.get("alpha", 1.0) != 1.0 or at.get("beta", 1.0) != 1.0 \
                or x.shape[0] != 1:
            return None
        N, K = w.shape
        b = np.zeros(N, np.float32) if len(a) < 3 or a[2] is None else a[2].astype(np.float32)
        key = n.outputs[0]
        if key not in self._wcache:
            self._wcache[key] = Weight(LK.pack_weight(w.astype(np.float32), self.cfg.D), fmt="int8")
        out = self.L(LK.linear, x=Input(LK.pad_rows(np.ascontiguousarray(x, np.float32), self.cfg.D)),
                     w=self._wcache[key], b=Input(b), y=Output((1, N)), M=1, K=K, N=N)["y"]
        self._count("Gemm (MXU linear)")
        self.device_macs += int(N * K)
        return out.reshape(1, N).astype(np.float32)

    def _sigmoid(self, n, a):
        if n.outputs[0] in self.sig:                      # the SiLU ran in the conv's epilogue
            self.device_ops["Sigmoid+Mul (SiLU in the conv epilogue)"] = \
                self.device_ops.get("Sigmoid+Mul (SiLU in the conv epilogue)", 0) + 1
            return np.zeros((1,), np.float32)
        return None

    def _mul(self, n, a):
        if n.outputs[0] in self._chain:
            self._att_scale_seen = True
            return np.zeros((1,), np.float32)
        c = self.mul.get(n.outputs[0])
        if c is None:
            if self.ops:
                return self._bin(n, a)
            return None
        return a[n.inputs.index(c)]

    # ---- the operators between the convolutions: one kernel launch each, the host only lays the
    # operands out (broadcast, transpose to rows) and reads the result back
    @staticmethod
    def _rows_of(total: int, cap: int = 1024) -> int:
        """The row length N of a flat tensor of `total` words seen as [M, N]: its largest divisor
        <= cap (a long row needs a wide TMEM tile; an odd total would leave N = 1)."""
        for d in range(min(cap, total), 0, -1):
            if total % d == 0:
                return d
        return 1

    def _find_attention(self) -> dict:
        """The attention blocks of the graph: MatMul(q^T, k) -> Mul(scale) -> Softmax(-1) ->
        Transpose(0, 1, 3, 2) -> MatMul(v, .), each read once, as kernels/sdpa.py computes
        softmax(q k^T * scale) v (YOLO26n's A2C2f / PSA blocks). {last MatMul's output: chain}."""
        g = self.g
        prod = {o: n for n in g.nodes for o in n.outputs}
        uses = {}
        for n in g.nodes:
            for i in n.inputs:
                uses.setdefault(i, []).append(n)
        out = {}
        for m2 in g.nodes:
            if m2.op != "MatMul":
                continue
            tr = prod.get(m2.inputs[1])
            if tr is None or tr.op != "Transpose" or list(tr.attrs.get("perm", [])) != [0, 1, 3, 2]:
                continue
            sm = prod.get(tr.inputs[0])
            if sm is None or sm.op != "Softmax" or sm.attrs.get("axis", -1) % 4 != 3:
                continue
            mu = prod.get(sm.inputs[0])
            if mu is None or mu.op != "Mul":
                continue
            c = [i for i in mu.inputs if i in g.init and g.init[i].size == 1]
            m1 = prod.get(next((i for i in mu.inputs if i not in c), ""))
            if len(c) != 1 or m1 is None or m1.op != "MatMul":
                continue
            chain = [m1, mu, sm, tr, m2]
            if any(len(uses.get(x.outputs[0], [])) != 1 for x in chain[:-1]):
                continue                                    # an intermediate read elsewhere: not fusable
            qs, ks = g.shapes[m1.inputs[0]], g.shapes[m1.inputs[1]]
            vs = g.shapes[m2.inputs[0]]
            if len(qs) != 4 or qs[0] != 1 or qs[1] != ks[1] or ks[1] != vs[1] or ks[3] != vs[3] \
                    or qs[2] != ks[3] or qs[3] != ks[2]:
                continue
            out[m2.outputs[0]] = {"nodes": chain, "scale": float(g.init[c[0]].reshape(())), "id": m2.outputs[0]}
        return out

    def _matmul(self, n, a):
        """The first MatMul of an attention chain records q^T and k, the intermediate steps pass a
        placeholder (nothing is computed on the host for them), the last runs sdpa on the device."""
        key = n.outputs[0]
        if key in self.attn:
            ch = self.attn[key]
            q, k = self._att_in.pop(ch["id"])
            return self._attention(ch, q, k, a[0])
        if key in self._chain:
            self._att_in[self._chain[key]["id"]] = (a[0], a[1])
            return np.zeros((1,), np.float32)
        return None

    def _transpose(self, n, a):
        if n.outputs[0] in self._chain:
            return np.zeros((1,), np.float32)
        return None

    def _attention(self, ch, qT, k, v):
        """softmax(q^T k * scale) applied to v: qT [1, H, Lq, dk], k [1, H, dk, Lk], v [1, H, dv, Lk]
        -> [1, H, dv, Lq] (kernels/sdpa.py: q, k zero-padded to the value width, the heads own their KV)."""
        from .torchdev import DeviceAttention
        _, H, Lq, dk = qT.shape
        Lk, dv = k.shape[3], v.shape[2]
        w = max(dk, dv)
        q3 = np.zeros((Lq, H, w), np.float32)
        q3[:, :, :dk] = qT[0].transpose(1, 0, 2)
        k3 = np.zeros((Lk, H, w), np.float32)
        k3[:, :, :dk] = k[0].transpose(2, 0, 1)
        v3 = np.zeros((Lk, H, w), np.float32)
        v3[:, :, :dv] = v[0].transpose(2, 0, 1)
        att = DeviceAttention(self.L.R, None, H, H)
        dp = -(-w // self.cfg.D) * self.cfg.D
        o = att._run(q3, k3, v3, H, H, w, dp, ch["scale"])        # [Lq, H * w]
        self._count("Attention (sdpa: QK^T, scale, softmax, PV)")
        self.device_ops["attention steps inside the sdpa launch"] = \
            self.device_ops.get("attention steps inside the sdpa launch", 0) + 4
        return o.reshape(Lq, H, w)[:, :, :dv].transpose(1, 2, 0)[None].astype(np.float32)

    def _count(self, key: str) -> None:
        self.device_ops[key] = self.device_ops.get(key, 0) + 1
        self.dev_nodes[key] = self.dev_nodes.get(key, 0) + 1

    def _bin(self, n, a):
        """Add / Sub / Mul / Div of two fp32 tensors (numpy broadcasting). A number against a
        tensor: eltwise.affine (x * c + d; a / number as a * (1 / number)); two tensors: both laid
        out to the result's shape, eltwise.binary."""
        from .kernels import eltwise as E
        x, y = np.asarray(a[0]), np.asarray(a[1])
        if x.dtype != np.float32 or y.dtype != np.float32:
            return None
        shp = np.broadcast_shapes(x.shape, y.shape)
        total = int(np.prod(shp)) if shp else 1
        if total == 0:
            return None
        N = self._rows_of(total)
        op = n.op.lower()
        R = self.L.R
        if y.size == 1 and x.size == total:
            c = float(y.reshape(()))
            if op == "div" and c == 0.0:
                return None
            ab = {"add": (1.0, c), "sub": (1.0, -c), "mul": (c, 0.0), "div": (1.0 / c, 0.0)}[op]
            out = R.rows(E.affine, {"x": x.reshape(-1, N)}, N, a=ab[0], b=ab[1])
        elif x.size == 1 and y.size == total and op in ("add", "sub", "mul"):
            c = float(x.reshape(()))
            ab = {"add": (1.0, c), "sub": (-1.0, c), "mul": (c, 0.0)}[op]
            out = R.rows(E.affine, {"x": y.reshape(-1, N)}, N, a=ab[0], b=ab[1])
        else:
            A = np.ascontiguousarray(np.broadcast_to(x, shp)).reshape(-1, N)
            B = np.ascontiguousarray(np.broadcast_to(y, shp)).reshape(-1, N)
            out = R.rows(E.binary, {"a": A, "b": B}, N, op=op)
        self._count(f"{n.op} (VPU eltwise)")
        return out.reshape(shp).astype(np.float32)

    def _maxpool(self, n, a):
        at = n.attrs
        k = at["kernel_shape"]
        st = at.get("strides", [1, 1])
        pd = at.get("pads", [0, 0, 0, 0])
        x = a[0]
        if x.shape[0] != 1 or k[0] != k[1] or st[0] != st[1] or len(set(pd)) != 1 or at.get("ceil_mode", 0) \
                or any(d != 1 for d in at.get("dilations", [1, 1])):
            return None
        _, ch, H, W = x.shape
        K, stride, pad = k[0], st[0], pd[0]
        OH, OW, *_ = C.dw_geometry(H, W, ch, K, stride, pad)
        xh = np.transpose(x[0], (1, 2, 0))
        out = self.L(C.maxpool2d, x=Input(C.pad_input_pool(xh, pad)), y=Output((OH * OW, ch)),
                     H=H, W=W, C=ch, K=K, stride=stride, pad=pad)["y"]
        self._count("MaxPool (VPU max-pool)")
        return np.transpose(out.reshape(OH, OW, ch), (2, 0, 1))[None].astype(np.float32)

    def _resize(self, n, a):
        x = a[0]
        sc = a[2] if len(a) > 2 and a[2] is not None and a[2].size else None
        if sc is None or x.shape[0] != 1 or [float(v) for v in sc] != [1.0, 1.0, 2.0, 2.0]:
            return None
        _, ch, H, W = x.shape
        xh = np.transpose(x[0], (1, 2, 0)).reshape(H, W * ch)
        out = self.L(C.upsample2x, x=Input(np.ascontiguousarray(xh)), y=Output((4 * H * W, ch)),
                     H=H, W=W, C=ch)["y"]
        self._count("Resize (VPU nearest x2)")
        return np.transpose(out.reshape(2 * H, 2 * W, ch), (2, 0, 1))[None].astype(np.float32)

    def _softmax(self, n, a):
        from .kernels import eltwise as E
        if n.outputs[0] in self._chain:
            return np.zeros((1,), np.float32)
        x = a[0]
        ax = n.attrs.get("axis", -1) % x.ndim
        if ax != x.ndim - 1:
            return None
        N = x.shape[-1]
        out = self.L.R.rows(E.softmax, {"x": np.ascontiguousarray(x.reshape(-1, N))}, N)
        self._count("Softmax (VPU)")
        return out.reshape(x.shape).astype(np.float32)

    def _topk(self, n, a):
        """Sorted largest-K values and indices along the last axis: K rounds of ARGMAX on the
        device (kernels/eltwise.py topk_rows); the pairs come back as fp32 and the indices are
        converted to int64 on the host (a type change, not a computation)."""
        from .kernels import eltwise as E
        x, k = a[0], int(np.asarray(a[1]).reshape(-1)[0])
        at = n.attrs
        if x.ndim != 2 or at.get("axis", -1) % 2 != 1 or not at.get("largest", 1) or x.shape[0] != 1:
            return None
        M, N = x.shape
        io = np.arange(N, dtype=np.float32)[None]
        out = self.L.R.run(E.topk_rows, out="y", x=Input(np.ascontiguousarray(x, np.float32)), io=Input(io),
                           y=Output((M * k, 2)), M=M, N=N, K=k).reshape(M, k, 2)
        self._count("TopK (VPU: argmax rounds)")
        return out[..., 0].astype(np.float32), out[..., 1].astype(np.int64)

    def _gather(self, n, a):
        """GatherElements along axis 1 of [1, R, C] by an index [1, K, C] whose rows repeat one row
        index (the exported head: TopK's indices tiled over the channels) is a row gather: the
        device moves the K rows (resident.copies_k); the host only builds the moves from the indices
        (TopK's output, a few hundred words). Another index shape stays on the host."""
        from .resident import copies_k
        x, idx = a[0], np.asarray(a[1])
        if n.attrs.get("axis", 0) != 1 or x.ndim != 3 or x.shape[0] != 1 or idx.shape[0] != 1 \
                or idx.shape[2] != x.shape[2] or not (idx == idx[..., :1]).all():
            return None
        rows = idx[0, :, 0].astype(np.int64)
        if rows.min() < 0 or rows.max() >= x.shape[1]:
            return None
        K, C = len(rows), x.shape[2]
        moves = tuple((int(r), k, 0) for k, r in enumerate(rows))
        out = self.L.R.run(copies_k, out="dst", src=Input(np.ascontiguousarray(x[0], np.float32)),
                           dst=Output((K, C)), moves=moves, width=C)
        self._count("GatherElements (device row moves)")
        return out.reshape(1, K, C).astype(np.float32)

    def _reducemax(self, n, a):
        from .kernels import eltwise as E
        x = a[0]
        ax = [int(i) % x.ndim for i in a[1]] if len(a) > 1 and a[1] is not None else None
        if ax != [x.ndim - 1] and not (ax is None and x.ndim == 1):
            return None
        N = x.shape[-1]
        out = self.L.R.rows(E.row_max, {"x": np.ascontiguousarray(x.reshape(-1, N))}, N, out_cols=1)
        self._count("ReduceMax (VPU row max)")
        r = out.reshape(x.shape[:-1] + ((1,) if n.attrs.get("keepdims", 1) else ()))
        return r.astype(np.float32)

    def op_key(self, n) -> str | None:
        """The device kind a non-convolution node runs as with `ops` (static: from the graph's
        shapes and constants, the same tests the hooks make), None when it stays on the host."""
        if not self.ops:
            return None
        g, at = self.g, n.attrs
        if n.outputs[0] in self.attn:
            return "Attention (sdpa: QK^T, scale, softmax, PV)"
        if n.outputs[0] in self._chain:
            return "attention steps inside the sdpa launch"
        if n.op in ("Add", "Sub", "Mul", "Div"):
            return f"{n.op} (VPU eltwise)"
        if n.op == "Relu":
            return "Relu (VPU eltwise)"
        if n.op == "GlobalAveragePool":
            sh = g.shapes[n.inputs[0]]
            return "GlobalAveragePool (VPU row mean)" if len(sh) == 4 and sh[0] == 1 else None
        if n.op == "Gemm":
            ok = at.get("transB", 0) and not at.get("transA", 0) and at.get("alpha", 1.0) == 1.0 \
                and at.get("beta", 1.0) == 1.0 and g.shapes[n.inputs[0]][0] == 1
            return "Gemm (MXU linear)" if ok else None
        if n.op == "MaxPool":
            k, st, pd = at["kernel_shape"], at.get("strides", [1, 1]), at.get("pads", [0, 0, 0, 0])
            ok = g.shapes[n.inputs[0]][0] == 1 and k[0] == k[1] and st[0] == st[1] and len(set(pd)) == 1 \
                and not at.get("ceil_mode", 0) and all(d == 1 for d in at.get("dilations", [1, 1]))
            return "MaxPool (VPU max-pool)" if ok else None
        if n.op == "Resize":
            sc = g.init.get(n.inputs[2]) if len(n.inputs) > 2 else None
            ok = sc is not None and sc.size and [float(v) for v in sc] == [1.0, 1.0, 2.0, 2.0] \
                and g.shapes[n.inputs[0]][0] == 1
            return "Resize (VPU nearest x2)" if ok else None
        if n.op == "GatherElements":
            return "GatherElements (device row moves)" if at.get("axis", 0) == 1 else None
        if n.op == "TopK":
            sh = g.shapes[n.inputs[0]]
            ok = len(sh) == 2 and sh[0] == 1 and at.get("axis", -1) % 2 == 1 and at.get("largest", 1)
            return "TopK (VPU: argmax rounds)" if ok else None
        if n.op == "Softmax":
            nd = len(g.shapes[n.inputs[0]])
            return "Softmax (VPU)" if at.get("axis", -1) % nd == nd - 1 else None
        if n.op == "ReduceMax":
            nd = len(g.shapes[n.inputs[0]])
            ax = g.init.get(n.inputs[1]) if len(n.inputs) > 1 else None
            ok = ax is not None and [int(i) % nd for i in ax] == [nd - 1]
            return "ReduceMax (VPU row max)" if ok else None
        return None

    def placement(self, PL) -> None:
        """Fill a strict.Placement from the graph (before any run): the convolutions the device
        kernels take, the SiLUs fused into them, and every host operator."""
        lv, PL.level = PL.level, ""                       # (recorded whole, enforced once at the end)
        cnt, dev, host_conv = {}, {}, {}
        for n in self.g.nodes:
            if n.op == "Conv":
                k = self.kind(n)
                if k is None:
                    w = self.g.init[n.inputs[1]]
                    key = f"Conv groups {n.attrs.get('group', 1)} k{w.shape[2]}"
                    host_conv[key] = host_conv.get(key, 0) + 1
                else:
                    key = "Conv (MXU conv2d)" if k == "mxu" else "Conv (VPU depthwise2d)"
                    dev[key] = dev.get(key, 0) + 1
                continue
            if n.op == "Sigmoid" and n.outputs[0] in self.sig or (n.op == "Mul" and n.outputs[0] in self.mul) \
                    or n.outputs[0] in self.relu_out:
                continue
            k = self.op_key(n)
            if k is not None:
                dev[k] = dev.get(k, 0) + 1
                continue
            cnt[n.op] = cnt.get(n.op, 0) + 1
        dev["SiLU fused into a convolution's epilogue"] = len(self.fused)
        if self.relu:
            dev["Relu fused into a convolution's epilogue"] = len(self.relu)
        for k, v in dev.items():
            PL.device(k, v)
        compute = {"Add", "Sub", "Div", "Mul", "Sigmoid", "MatMul", "Softmax", "ReduceMax", "TopK", "MaxPool", "Relu",
                   "GlobalAveragePool", "Gemm"}
        for op, c in sorted(cnt.items()):
            kind = "compute" if op in compute else "control"
            PL.host(f"{op} x{c}", kind, "host numpy (onnx_cnn.run); " +
                    ("tensor arithmetic" if kind == "compute" else "layout / index movement"))
        for k, v in host_conv.items():
            PL.host(f"{k} x{v}", "compute", "convolution the device kernels do not take")
        PL.level = lv
        PL.enforce()
