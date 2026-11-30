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

    def __init__(self, g: O.Graph, launcher: Launcher, silu: bool = True):
        self.g, self.L, self.cfg = g, launcher, launcher.cfg
        self.fused = O.fuse_silu(g) if silu else {}
        self.sig = {s.outputs[0] for s, _ in self.fused.values()}
        self.mul = {m.outputs[0]: c for c, (_, m) in self.fused.items()}
        self.device_macs = 0
        self._wcache: dict = {}         # conv node -> its Weight (one object: resident once, program cached)
        self.host_ops: dict[str, int] = {}
        self.device_ops: dict[str, int] = {}
        self.total_macs = sum(conv_macs(n, g) for n in g.nodes if n.op == "Conv")

    def hooks(self) -> dict:
        return {"Conv": self._conv, "Sigmoid": self._sigmoid, "Mul": self._mul}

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
        act = "silu" if n.outputs[0] in self.fused else "none"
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

    def _sigmoid(self, n, a):
        if n.outputs[0] in self.sig:                      # the SiLU ran in the conv's epilogue
            self.device_ops["Sigmoid+Mul (SiLU in the conv epilogue)"] = \
                self.device_ops.get("Sigmoid+Mul (SiLU in the conv epilogue)", 0) + 1
            return np.zeros((1,), np.float32)
        return None

    def _mul(self, n, a):
        c = self.mul.get(n.outputs[0])
        if c is None:
            return None
        return a[n.inputs.index(c)]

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
            if n.op == "Sigmoid" and n.outputs[0] in self.sig or (n.op == "Mul" and n.outputs[0] in self.mul):
                continue
            cnt[n.op] = cnt.get(n.op, 0) + 1
        dev["SiLU fused into a convolution's epilogue"] = len(self.fused)
        for k, v in dev.items():
            PL.device(k, v)
        compute = {"Add", "Sub", "Div", "Mul", "Sigmoid", "MatMul", "Softmax", "ReduceMax", "TopK", "MaxPool"}
        for op, c in sorted(cnt.items()):
            kind = "compute" if op in compute else "control"
            PL.host(f"{op} x{c}", kind, "host numpy (onnx_cnn.run); " +
                    ("tensor arithmetic" if kind == "compute" else "layout / index movement"))
        for k, v in host_conv.items():
            PL.host(f"{k} x{v}", "compute", "convolution the device kernels do not take")
        PL.level = lv
        PL.enforce()
