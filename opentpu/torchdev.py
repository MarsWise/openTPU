"""PyTorch modules on openTPU: a model's nn.Linear layers run as device kernels
(kernels/linear.py) on the ISA simulator or the card, the rest of its graph in PyTorch on the
host, every multiply-accumulate counted by where it ran (Coverage).

This is the first stage of bringing a model graph to the device (as tools/yolox_run.py was for
YOLOX before opentpu/cnngraph.py): it runs a real checkpoint's own forward, so its numerics are
checked against the framework at once, and it reports exactly which work is still on the host.
Each call writes its activations and the layer's weights (int8 MX, quantized once per layer)
and runs one program; weights are not yet resident across calls (a resident image is the next
stage). Nothing here falls back silently: a layer the kernel cannot take raises.
"""
from __future__ import annotations

import collections
import time

import numpy as np

PROG_GAP = 1 << 20


class ProgramTooLong(RuntimeError):
    """A kernel's program is longer than IMEM holds (the board's loader takes IMEM_WORDS / 8
    instructions; a longer one would run overwritten -- SmolVLA base's linears on r4, rel L2 0.88
    against float, before the loader refused it). n: its instructions, cap: IMEM's."""

    def __init__(self, name: str, n: int, cap: int):
        super().__init__(f"{name}: a program of {n} instructions, IMEM holds {cap}")
        self.n, self.cap = n, cap


def run_on_board(board, comp, img, out: str = "y", base: int = 0):
    """Run one compiled kernel on the card: its DRAM image (up to its last placed byte) at 0, the
    program above it, then the output read back. Returns (output, run stats)."""
    from . import quant as Q
    from .runtime import Input, Output, Weight, collect
    D = comp.cfg.D
    top = 0                     # the end of every placed argument: all of it is written, so the
    for a, addr in comp.layout.params.values():     # card never reads a beat it has not written
        if isinstance(a, Output):
            top = max(top, addr + 4 * int(np.prod(a.shape)))
        elif isinstance(a, Weight):
            n, k = a.array.shape
            top = max(top, addr[0] + n * Q.row_bytes(k, a.fmt, D),
                      addr[1] + n * Q.scale_bytes(k, a.fmt, D))
        elif isinstance(a, Input):
            top = max(top, addr + a.array.nbytes)
        else:
            raise NotImplementedError(f"placing {type(a).__name__} on the card")
    top = -(-top // 4096) * 4096
    prof = board.__dict__.setdefault("_otpu_prof", {"write": 0.0, "load": 0.0, "run": 0.0, "read": 0.0,
                                                      "n": 0, "write_b": 0, "read_b": 0})
    t0 = time.perf_counter()
    board.write(base, img[base:top].copy())       # (base: another image below, an Engine's: left as it is)
    t1 = time.perf_counter()
    board.load(top + PROG_GAP, comp.programs[0])
    t2 = time.perf_counter()
    st = board.run(timeout=60.0)
    t3 = time.perf_counter()
    # collect() reads only the outputs' words, all below `top`: a copy of the whole DRAM image (img.copy(): 2 GiB on the
    # card's Config, ~0.24 s of memcpy a launch) was the cost of every launch -- YOLO26n's 28 s a frame against
    # 0.25 s of card time (2026-11-30 card run: the output-read phase 121 s of 510 launches, 237 ms each)
    dram = np.zeros(top, np.uint8)
    for a, addr in comp.layout.params.values():
        if isinstance(a, Output):
            n = 4 * int(np.prod(a.shape))
            dram[addr:addr + n] = board.read(addr, n)
            prof["read_b"] += n
    t4 = time.perf_counter()
    prof["write"] += t1 - t0
    prof["load"] += t2 - t1
    prof["run"] += t3 - t2
    prof["read"] += t4 - t3
    prof["n"] += 1
    prof["write_b"] += top
    o = collect(comp, [dram], [None], st).outputs
    return ({k: o[k] for k in out} if isinstance(out, tuple) else o[out]), st


class Runner:
    """Runs kernels on `backend`: "isa" (the ISA simulator) or "board" (the card at `dev`, its
    bitstream's Config); check_isa: every board run also on the ISA simulator from the same
    image, outputs required bit-identical. resident (default): a Weight argument is quantized
    and written to DRAM once, the first time it is used, and stays there (runtime.Resident);
    each call then moves only its activations, outputs and program. resident=False: every
    call's image carries its weights, as before. (SmolVLA base on r4: 2.35 G card cycles,
    ~18 s, in ~1415 s of device calls; per call the host also compiles the kernel and computes
    its wait entries, tens to ~100 ms each -- weights are one part of that overhead.)"""

    def __init__(self, backend: str = "isa", cfg=None, dev: str = "/dev/xdma0",
                 check_isa: bool = False, resident: bool = True, cache_programs: bool = True,
                 board=None, base: int = 0):
        """base: the first DRAM byte the calls may use (an Engine's image and program area below it, shared card)."""
        self.backend, self.check_isa = backend, check_isa
        self.base = int(base)
        self.board = None
        if backend == "board":
            from .host.board import Board, XdmaTransport, device_config
            # board: an already open card (a tool that applied its DDR preset and reads its ECC itself)
            self.board = board if board is not None else Board(XdmaTransport(dev), check=False)
            cfg = cfg or device_config(self.board.info())
        elif backend != "isa":
            raise ValueError(f"backend {backend}: isa or board")
        if cfg is None:
            from .isasim import board_config
            cfg = board_config(DRAM_BYTES=1 << 28)
        self.cfg = cfg
        self.stats = collections.Counter()
        self.cycles = 0
        self.device_s = 0.0
        self.compile_s = 0.0            # tracing / placing a call's image (host time, outside the card)
        self.mismatch = 0
        # resident weights: quantized and written once, top-down from the end of DRAM; each
        # call places only its activations and outputs below them (and its program above those)
        self.resident = resident and cfg.S == 1
        self._heap = cfg.DRAM_BYTES
        self._res = {}                  # id(Weight) -> (Resident, the Weight: kept alive)
        self._regions = []              # (addr, bytes): what the ISA simulator's images get
        self.cache_programs = cache_programs
        self._progs = {}                # call key -> (the programs as text, their Compiled)
        self.stream, self.streamed = False, 0       # (_resident_or)
        self.weight_bytes = 0           # written once
        self.call_bytes = 0             # written per call (activations, programs)

    def _resident_of(self, w):
        """w's Resident: its quantized rows and scales written once (the card, or kept for the
        ISA simulator's images), placed below the previous ones."""
        from . import quant as Q
        from .runtime import ALIGN, Resident
        r = self._res.get(id(w))
        if r is not None:
            return r[0]
        D = self.cfg.D
        N, K = w.array.shape
        q, sc = Q.quantize_mxu(w.array, w.fmt, D)
        q = np.ascontiguousarray(q).view(np.uint8).reshape(-1)
        sc = np.ascontiguousarray(sc).view(np.uint8).reshape(-1)
        saddr = (self._heap - sc.size) // ALIGN * ALIGN
        daddr = (saddr - q.size) // ALIGN * ALIGN
        floor = self.base + min(self.MIN_CALL_BYTES, (self.cfg.DRAM_BYTES - self.base) // 2)
        if daddr < floor:
            raise MemoryError(f"resident weights: {self.weight_bytes + q.size + sc.size} bytes "
                              f"leave less than {floor} for a call's data")
        self._heap = daddr
        if self.board is not None:
            self.board.write(daddr, q.copy())
            self.board.write(saddr, sc.copy())
        if self.board is None or self.check_isa:    # the ISA simulator's images get them too
            self._regions += [(daddr, q), (saddr, sc)]
        self.weight_bytes += q.size + sc.size
        res = Resident(daddr, saddr, N, K, w.fmt)
        self._res[id(w)] = (res, w)
        return res

    def _resident_or(self, w):
        """w's Resident; with stream=True, w itself once DRAM is full (its call's image carries it: the weights of a
        model larger than DRAM -- FLUX.2-klein's 4B transformer -- streamed from the host each call)."""
        if self.stream and id(w) not in self._res:
            try:
                return self._resident_of(w)
            except MemoryError:
                self.streamed += 1
                return w
        return self._resident_of(w)

    def release(self) -> None:
        """Forget the resident weights (DRAM reused by the next model's: a pipeline's phases)."""
        self._heap, self._res, self._regions, self._progs = self.cfg.DRAM_BYTES, {}, [], {}

    def _key(self, kernel, limit, args):
        """A call's program cache key: the kernel and each argument's shape (an
        Input / Output), placement (a Resident) or value (anything else); None when an argument
        has no key (a non-resident Weight: its bytes are in the image, the program is not)."""
        from .runtime import Input, Output, Resident
        parts = [kernel.__name__, id(kernel)]          # (the limit only bounds placement:
        #                                                 the same args place at the same addresses)
        for k in sorted(args):
            v = args[k]
            if isinstance(v, Input):
                parts.append((k, "in", v.array.shape))
            elif isinstance(v, Output):
                parts.append((k, "out", v.shape))
            elif isinstance(v, Resident):
                parts.append((k, "res", v.daddr, v.saddr, v.N, v.K, v.fmt))
            elif isinstance(v, (int, float, str, bool, type(None))):
                parts.append((k, v))
            elif isinstance(v, tuple) and all(isinstance(x, (int, float, str, bool)) for x in v):
                parts.append((k, v))
            else:
                return None
        return tuple(parts)

    def _compile(self, kernel, limit, args):
        """compile_kernel, with each distinct call's programs traced once: a call alike in
        every key part (the same layer at the same shapes, its weights resident) places its
        data and reuses the programs and store records (with this call's Output objects).
        Tracing a linear took 37-88 ms a call on the host (2026-10-24); SmolVLA's Euler steps
        repeat the same calls. OTPU_PROG_CACHE_CHECK=1 traces anyway and compares."""
        import os
        from .compiler import Compiled
        from .runtime import Output, compile_kernel, place
        key = self._key(kernel, limit, args) if self.cache_programs else None
        hit = self._progs.get(key) if key is not None else None
        if hit is None or os.environ.get("OTPU_PROG_CACHE_CHECK") == "1":
            comp, imgs = compile_kernel(kernel, self.cfg, _dram_limit=limit, _dram_base=self.base, **args)
            if hit is not None and [list(map(str, p)) for p in comp.programs] != hit[0]:
                raise RuntimeError(f"{kernel.__name__}: the cached program differs from a fresh "
                                   "trace (a kernel that reads its inputs' data while tracing)")
            if key is not None and hit is None:
                self._progs[key] = ([list(map(str, p)) for p in comp.programs], comp)
                self.stats["traced"] += 1
            return comp, imgs
        comp0 = hit[1]
        dram, layout, _ = place(self.cfg, args, limit, self.base)
        # the store records name the Output objects of the call that traced them: this call's
        new_of = {}
        for name, (a, _) in comp0.layout.params.items():
            if isinstance(a, Output):
                new_of[id(a)] = layout.params[name][0]
        stores = [[(new_of.get(id(h), h), off, n) for h, off, n in recs] for recs in comp0.stores]
        self.stats["cached"] += 1
        return Compiled(self.cfg, comp0.programs, stores, layout), dram.images

    WIDE = 4096                                 # the widest row an elementwise run takes as it is

    def rows(self, kernel, xs: dict, N: int, vecs: dict | None = None, out_cols: int = 0,
             **kw) -> np.ndarray:
        """A row-wise kernel (kernels/eltwise.py) over [M, N] arrays xs (by argument name, the
        same M), vecs [N] arrays, kw its other arguments: y [M, N], the rows in chunks whose
        programs fit IMEM."""
        from .runtime import Input, Output
        M = next(iter(xs.values())).shape[0]
        if N > self.WIDE and M == 1 and kw.get("brow") and vecs:     # (one row and its [N] operand: the same shape)
            xs = {**xs, **{k: np.asarray(v).reshape(1, N) for k, v in vecs.items()}}
            vecs, kw = None, {k: v for k, v in kw.items() if k != "brow"}
        if N > self.WIDE and not vecs and not out_cols and not kw.get("brow") and not kw.get("bcol") and \
                kernel.__name__ in ("unary", "scalar_fn", "affine", "binary"):
            # an elementwise op on rows wider than TMEM takes (a 2 s waveform: 48000 samples a row) runs on the same
            # elements as narrower rows (a reshape: the same order)
            tot = M * N
            w = next((w for w in range(self.WIDE, 0, -1) if tot % w == 0), 1)
            y = self.rows(kernel, {k: np.ascontiguousarray(v).reshape(-1, w) for k, v in xs.items()}, w, **kw)
            return y.reshape(M, N)
        NO = out_cols or N                       # the result's columns (y [M, NO])
        out = np.empty((M, NO), np.float32)
        steps = self.__dict__.setdefault("_row_steps", {})
        m0, step = 0, steps.get((kernel.__name__, N), M)
        while m0 < M:
            n = min(step, M - m0)
            args = {k: Input(np.ascontiguousarray(v[m0:m0 + n])) for k, v in xs.items()}
            args.update({k: Input(v) for k, v in (vecs or {}).items()})
            try:
                out[m0:m0 + n] = self.run(kernel, y=Output((n, NO)), M=n, N=N, **args, **kw)
            except ProgramTooLong as e:
                if n <= 1:
                    raise
                step = max(1, min(n - 1, n * e.cap // e.n) // 16 * 16 or 1)
                steps[(kernel.__name__, N)] = step
                continue
            m0 += n
        return out

    MIN_CALL_BYTES = 64 << 20   # DRAM kept for a call's data and program (half a small DRAM)

    def run(self, kernel, out: str = "y", _also: tuple = (), **args):
        """The kernel's output `out` (and, with _also, a dict of it and those outputs)."""
        from .runtime import Weight, compile_kernel, run
        also = tuple(_also)
        limit = None
        if self.resident:
            args = {k: (self._resident_or(v) if isinstance(v, Weight) and v.shard is None else v)
                    for k, v in args.items()}
            # the call's data, then the program PROG_GAP above it, all below the weights
            limit = self._heap - PROG_GAP - 4 * self.cfg.IMEM_WORDS - 4096
        t_c = time.perf_counter()
        comp, imgs = self._compile(kernel, limit, args)
        self.compile_s += time.perf_counter() - t_c
        for addr, b in self._regions:           # the ISA simulator: the resident weights too
            for img in imgs:                    # (on the card they are already there; the
                img[addr:addr + b.size] = b     # card's image is written only up to its top)
        from . import quant as Q
        from .runtime import Input
        D = self.cfg.D
        self.call_bytes += 32 * sum(len(p) for p in comp.programs)     # 8 words an instruction
        for a, _ in comp.layout.params.values():
            if isinstance(a, Input):
                self.call_bytes += a.array.nbytes
            elif isinstance(a, Weight):                                 # as quantized and sent
                n, k = a.array.shape
                self.call_bytes += n * (Q.row_bytes(k, a.fmt, D) + Q.scale_bytes(k, a.fmt, D))
        cap = self.cfg.IMEM_WORDS // 8
        n = max(len(p) for p in comp.programs)
        if n > cap:
            raise ProgramTooLong(kernel.__name__, n, cap)
        t0 = time.perf_counter()
        if also:                    # several outputs: a dict by name
            out = (out, *also)
        pick = (lambda o: {k: o[k] for k in out}) if also else (lambda o: o[out])
        if self.board is None:
            y = pick(run(comp, imgs, "isa").outputs)
        else:
            y, st = run_on_board(self.board, comp, imgs[0], out, self.base)
            self.cycles += int((st or {}).get("cycles") or 0)
            if self.check_isa:
                z = pick(run(comp, imgs, "isa").outputs)
                cat = lambda o: np.concatenate([np.ravel(v) for v in o.values()]) if also else o
                y_, z = cat(y), cat(z)
                if not np.array_equal(y_.view(np.uint32), z.view(np.uint32)):
                    self.mismatch += 1
                    raise RuntimeError(f"{kernel.__name__}: card != ISA simulator "
                                       f"(max |d| {float(np.abs(y_ - z).max())})")
        self.device_s += time.perf_counter() - t0
        self.stats["runs"] += 1
        return y


class Coverage:
    """Multiply-accumulates by where they ran: "device" (kernels) and "host" (PyTorch ops of
    the matmul family seen while the model ran), by op name."""

    def __init__(self):
        self.macs = collections.Counter()
        self.calls = collections.Counter()
        self.elems = collections.Counter()      # host elementwise / reduction ops: outputs
        self.delems = collections.Counter()     # device elementwise / norm ops: outputs
        self.lookups = collections.Counter()    # host table lookups (embedding rows gathered): outputs, data movement
        self.scalars = collections.Counter()    # host scalar ops (at most 4 outputs: a loop's bookkeeping)

    def add(self, where: str, op: str, macs: int) -> None:
        self.macs[where, op] += int(macs)
        self.calls[where, op] += 1

    def total(self, where: str) -> int:
        return sum(v for (w, _), v in self.macs.items() if w == where)

    def report(self) -> str:
        d, h = self.total("device"), self.total("host")
        lines = [f"MACs on the device {d:,} ({100 * d / max(d + h, 1):.2f}%), host {h:,}"]
        for (w, op), v in sorted(self.macs.items(), key=lambda kv: -kv[1]):
            lines.append(f"  {w:6s} {op:28s} {v:>16,} MACs in {self.calls[w, op]} calls")
        if self.delems:
            top = ", ".join(f"{k} {v:,}" for k, v in self.delems.most_common(8))
            lines.append(f"device elementwise / norm outputs {sum(self.delems.values()):,} "
                         f"elements ({top})")
        if self.lookups:
            lines.append(f"host table lookups (data movement) {sum(self.lookups.values()):,} values "
                         f"({', '.join(f'{k} {v:,}' for k, v in self.lookups.most_common(4))})")
        if self.scalars:
            lines.append(f"host scalar bookkeeping {sum(self.scalars.values()):,} values "
                         f"({', '.join(f'{k} {v:,}' for k, v in self.scalars.most_common(4))})")
        if self.elems:
            top = ", ".join(f"{k} {v:,}" for k, v in self.elems.most_common(8))
            lines.append(f"host elementwise / norm / reduction outputs {sum(self.elems.values()):,}"
                         f" elements (no MACs; {top})")
        return "\n".join(lines)


def host_counter(cov: Coverage):
    """A TorchFunctionMode counting the MACs of matmul-family ops PyTorch runs on the host
    (matmul / bmm / mm / einsum / linear / conv / scaled_dot_product_attention)."""
    import torch
    from torch.overrides import TorchFunctionMode

    def numel(t):
        return int(t.numel()) if isinstance(t, torch.Tensor) else 0

    moves = {"reshape", "view", "transpose", "permute", "expand", "to", "contiguous", "clone",
             "__getitem__", "__setitem__", "split", "chunk", "stack", "cat", "size", "dim",
             "flatten", "unflatten", "unsqueeze", "squeeze", "repeat", "expand_as", "view_as", "type", "type_as",
             "float", "bfloat16", "half", "detach", "cpu", "zeros_like", "ones_like",
             "empty_like", "narrow", "select", "unbind", "masked_fill", "where", "copy_",
             "__get__", "numel", "shape", "item", "tolist", "__len__", "__eq__", "__ne__",
             "__lt__", "__gt__", "__le__", "__ge__", "__bool__", "__and__", "__or__",
             "__invert__", "arange", "full", "zeros", "ones", "empty", "tensor", "from_numpy",
             "cumsum", "sum_bool", "long", "bool", "int", "argmax", "max", "min", "concatenate",
             "concat", "pad", "movedim", "moveaxis", "swapaxes", "swapdims", "t"}   # (pad: a layout copy)

    class Count(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            name = getattr(func, "__name__", str(func))
            try:
                if name in ("matmul", "bmm", "mm", "__matmul__") and len(args) >= 2:
                    a, b = args[0], args[1]
                    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                        out = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2]) \
                            if a.dim() > 2 and b.dim() > 2 else ()
                        m = a.shape[-2] if a.dim() >= 2 else 1
                        n = b.shape[-1] if b.dim() >= 2 else 1
                        cov.add("host", name, int(np.prod(out)) * m * a.shape[-1] * n)
                elif name == "linear":
                    x, w = args[0], args[1]
                    cov.add("host", "linear", numel(x) // x.shape[-1] * w.numel())
                elif name == "scaled_dot_product_attention":
                    q, k = (args[0], args[1]) if len(args) >= 2 else (kwargs["query"], kwargs["key"])
                    cov.add("host", "sdpa", 2 * numel(q) * k.shape[-2])
                elif name == "einsum":
                    cov.add("host", "einsum", 0)        # counted below by the inner op
                elif name in ("conv1d", "conv2d", "conv_transpose1d"):
                    x, w = args[0], args[1]
                    out = func(*args, **kwargs)
                    cov.add("host", name, out.numel() // out.shape[1] * w.numel())
                    return out
            except Exception:                       # counting must never change the run
                pass
            out = func(*args, **kwargs)
            try:
                if name in ("dropout", "dropout1d", "dropout2d", "alpha_dropout") and not (
                        kwargs.get("training", args[2] if len(args) > 2 else False)) or name == "dropout" and \
                        float(kwargs.get("p", args[1] if len(args) > 1 else 0.5)) == 0.0:
                    return out                      # (dropout outside training: the input, a move)
                if name == "interpolate" and kwargs.get("mode", args[3] if len(args) > 3 else "nearest") == "nearest":
                    return out                      # (nearest upsampling: each value copied, a move)
                if name in ("scatter", "scatter_", "index_put_", "index_put"):
                    return out                      # (values placed at indices: a move)
                if name in ("randn", "randn_like", "rand", "normal_", "uniform_"):
                    cov.lookups[name] += out.numel() if isinstance(out, torch.Tensor) else 0
                    return out                      # (the seed's noise: an input, like a tokenizer's ids)
                if name in ("embedding", "embedding_bag", "index_select", "gather") and isinstance(out, torch.Tensor):
                    cov.lookups[name] += out.numel()        # (a table's rows gathered: data movement)
                    return out
                if isinstance(out, torch.Tensor) and out.is_floating_point() and out.numel() <= 4 and \
                        name not in moves:
                    cov.scalars[name] += out.numel()        # (a loop's scalar bookkeeping: control)
                    return out
                if name not in moves and name not in ("matmul", "bmm", "mm", "__matmul__",
                                                      "linear", "scaled_dot_product_attention",
                                                      "einsum") \
                        and isinstance(out, torch.Tensor) and out.is_floating_point():
                    cov.elems[name] += out.numel()
            except Exception:
                pass
            return out
    return Count()


class DeviceLinear:
    """Replaces an nn.Linear's forward: y = x W^T + b on the device (kernels/linear.py).
    wsplit: int8 hi + lo weights (conv.split_weight; two MMs)."""

    def __init__(self, lin, runner: Runner, cov: Coverage, name: str = "", wsplit: bool = False,
                 op: str = "linear"):
        from .kernels import linear as L
        from .runtime import Weight
        D = runner.cfg.D
        w = lin.weight.detach().float().cpu().numpy()
        self.N, self.K = w.shape
        self.b = (lin.bias.detach().float().cpu().numpy() if lin.bias is not None
                  else np.zeros(self.N, np.float32))
        packed = L.pack_weight(w, D)
        if wsplit:
            from .kernels.conv import split_weight
            hi, lo = split_weight(packed, D)
            self.w, self.wlo = Weight(hi, fmt="int8"), Weight(lo, fmt="int8")
        else:
            self.w, self.wlo = Weight(packed, fmt="int8"), None
        self.runner, self.cov, self.name, self.op = runner, cov, name, op
        self.lin, self.wsplit, self._parts = lin, wsplit, None

    def _split_columns(self, e) -> None:
        """A layer too large for one program even at D rows (FLUX.2's 3072 x 18432 SwiGLU input): its output
        columns in parts (multiples of D) each its own DeviceLinear, the results concatenated (the same products)."""
        import torch
        import torch.nn as nn
        D = self.runner.cfg.D
        parts = max(2, -(-e.n * 5 // (e.cap * 4)))
        cols = -(-(-(-self.N // parts)) // D) * D       # ceil(ceil(N / parts) / D) * D
        self._parts = []
        W, B = self.lin.weight.detach(), (self.lin.bias.detach() if self.lin.bias is not None else None)
        for c0 in range(0, self.N, cols):
            c1 = min(self.N, c0 + cols)
            sub = torch.nn.utils.skip_init(nn.Linear, self.K, c1 - c0, bias=B is not None)   # (no host init)
            sub.weight.data = W[c0:c1].float()
            if B is not None:
                sub.bias.data = B[c0:c1].float()
            self._parts.append(DeviceLinear(sub, self.runner, self.cov, f"{self.name}[{c0}:{c1}]",
                                            self.wsplit, self.op))
        self.w = self.wlo = None                    # (the parts hold the weights)

    def __call__(self, x):
        import torch
        from .kernels import linear as L
        from .runtime import Input, Output
        if self._parts is not None:                 # (each part counts its own MACs)
            return torch.cat([p(x) for p in self._parts], -1)
        shp, dt = x.shape, x.dtype
        a = x.detach().float().reshape(-1, self.K).cpu().numpy()
        M = a.shape[0]
        if M == 0:
            return torch.zeros(*shp[:-1], self.N, dtype=dt)
        kw = dict(wlo=self.wlo) if self.wlo is not None else {}
        D = self.runner.cfg.D
        # the kernel's program grows with M (a row tile at a time, unrolled): rows in chunks of
        # `step` (a multiple of D: each chunk's tiles and their activation scales are the whole
        # run's, so the result is the same bit for bit) small enough for IMEM
        y = np.empty((M, self.N), np.float32)
        m0, step = 0, getattr(self, "_step", None) or M
        while m0 < M:
            n = min(step, M - m0)
            try:
                y[m0:m0 + n] = self.runner.run(
                    L.linear, x=Input(L.pad_rows(a[m0:m0 + n], D)), w=self.w, b=Input(self.b),
                    y=Output((n, self.N)), M=n, K=self.K, N=self.N, **kw)
            except ProgramTooLong as e:
                if n <= D:
                    if self.N <= D:
                        raise
                    self._split_columns(e)
                    return self(x)
                step = max(D, min(n - 1, n * e.cap // e.n) // D * D)
                self._step = step
                continue
            m0 += n
        self.cov.add("device", self.op, M * self.K * self.N)
        return torch.from_numpy(np.ascontiguousarray(y)).reshape(*shp[:-1], self.N).to(dt)


class DeviceConv2d:
    """Replaces an nn.Conv2d's forward (groups 1, square kernel and stride, zeros padding, no
    dilation) with kernels/conv.conv2d on the device, batch by batch (NCHW in and out)."""

    def __init__(self, conv, runner: Runner, cov: Coverage, name: str = "",
                 wsplit: bool = False):
        from .kernels import conv as C
        from .runtime import Weight
        pad = (0, 0) if conv.padding == "valid" else conv.padding
        if conv.groups != 1 or conv.dilation != (1, 1) or conv.padding_mode != "zeros" \
                or conv.kernel_size[0] != conv.kernel_size[1] \
                or conv.stride[0] != conv.stride[1] or isinstance(pad, str) \
                or pad[0] != pad[1]:
            raise NotImplementedError(f"{name}: conv {conv} not on the device kernel")
        D = runner.cfg.D
        w = conv.weight.detach().float().cpu().numpy()
        self.Cout, self.Cin, self.K, _ = w.shape
        self.s, self.p = conv.stride[0], pad[0]
        self.b = (conv.bias.detach().float().cpu().numpy() if conv.bias is not None
                  else np.zeros(self.Cout, np.float32))
        packed = C.pack_conv_weight(w, D)
        if wsplit:
            hi, lo = C.split_weight(packed, D)
            self.w, self.wlo = Weight(hi, fmt="int8"), Weight(lo, fmt="int8")
        else:
            self.w, self.wlo = Weight(packed, fmt="int8"), None
        self.runner, self.cov, self.name = runner, cov, name

    def __call__(self, x):
        import torch
        from .kernels import conv as C
        from .runtime import Input, Output
        D, dt = self.runner.cfg.D, x.dtype
        outs = []
        for xb in x.detach().float().cpu().numpy():
            _, H, W = xb.shape
            OH, OW, *_ = C.geometry(H, W, self.Cin, self.K, self.K, self.s, self.p, D)
            outs.append(self._image(xb.transpose(1, 2, 0), H, W, OH, OW))
            self.cov.add("device", "conv2d", OH * OW * self.Cout * self.Cin * self.K * self.K)
        return torch.from_numpy(np.ascontiguousarray(np.stack(outs))).to(dt)

    def _image(self, xh, H, W, OH, OW):
        """One NHWC image -> [Cout, OH, OW]. An input row wider than TMEM's largest tile (the FLUX.2 VAE's 256
        channels x 256 pixels) runs in strips of output columns: each strip's input columns (with the K - 1 halo)
        cut from the zero-padded image (a move), convolved with pad 0, the strips' outputs side by side."""
        from .compiler import CompileError
        from .kernels import conv as C
        from .runtime import Input, Output
        D, K, s, p = self.runner.cfg.D, self.K, self.s, self.p
        kw = dict(wlo=self.wlo) if self.wlo is not None else {}
        strip = self.__dict__.get("_strip")
        if strip is None or strip >= OW:
            try:
                y = self.runner.run(C.conv2d, x=Input(C.pad_input(xh, K, K, s, p, D)), w=self.w,
                                    b=Input(self.b), y=Output((OH * OW, self.Cout)), H=H, W=W, Cin=self.Cin,
                                    Cout=self.Cout, KH=K, KW=K, stride=s, pad=p, act="none", **kw)
                return y.reshape(OH, OW, self.Cout).transpose(2, 0, 1)
            except CompileError as e:
                if "TMEM exhausted" not in str(e) or OW < 2:
                    raise
                strip = self._strip = max(1, OW // 2)
        xp = np.zeros((H + 2 * p, W + 2 * p, self.Cin), np.float32)
        xp[p:p + H, p:p + W] = xh
        out = np.empty((self.Cout, OH, OW), np.float32)
        c0 = 0
        while c0 < OW:
            n = min(strip, OW - c0)
            seg = np.ascontiguousarray(xp[:, c0 * s:(c0 + n - 1) * s + K])
            Hs, Ws = seg.shape[:2]
            try:
                y = self.runner.run(C.conv2d, x=Input(C.pad_input(seg, K, K, s, 0, D)), w=self.w,
                                    b=Input(self.b), y=Output((OH * n, self.Cout)), H=Hs, W=Ws, Cin=self.Cin,
                                    Cout=self.Cout, KH=K, KW=K, stride=s, pad=0, act="none", **kw)
            except CompileError as e:
                if "TMEM exhausted" not in str(e) or n < 2:
                    raise
                strip = self._strip = max(1, n // 2)
                continue
            out[:, :, c0:c0 + n] = y.reshape(OH, n, self.Cout).transpose(2, 0, 1)
            c0 += n
        return out


class DeviceDepthwiseConv2d:
    """Replaces a depthwise nn.Conv2d's forward (groups = channels = out channels, square kernel and stride, zeros
    padding, no dilation) with kernels/conv.depthwise2d on the VPU (fp32), image by image (NCHW in and out)."""

    def __init__(self, conv, runner: Runner, cov: Coverage, name: str = ""):
        pad = conv.padding
        if conv.groups != conv.in_channels or conv.out_channels != conv.in_channels or conv.dilation != (1, 1) \
                or conv.padding_mode != "zeros" or conv.kernel_size[0] != conv.kernel_size[1] \
                or conv.stride[0] != conv.stride[1] or isinstance(pad, str) or pad[0] != pad[1]:
            raise NotImplementedError(f"{name}: conv {conv} not on the depthwise kernel")
        from .kernels import conv as C
        w = conv.weight.detach().float().cpu().numpy()
        self.C, self.K, self.s, self.p = conv.in_channels, conv.kernel_size[0], conv.stride[0], pad[0]
        self.w = C.pack_dw_weight(w)
        self.b = (conv.bias.detach().float().cpu().numpy() if conv.bias is not None
                  else np.zeros(self.C, np.float32))
        self.runner, self.cov, self.name = runner, cov, name

    def __call__(self, x):
        import torch
        from .kernels import conv as C
        from .runtime import Input, Output
        dt, outs = x.dtype, []
        for xb in x.detach().float().cpu().numpy():
            _, H, W = xb.shape
            OH, OW, *_ = C.dw_geometry(H, W, self.C, self.K, self.s, self.p)
            y = self.runner.run(C.depthwise2d, x=Input(C.pad_input_dw(xb.transpose(1, 2, 0), self.p)),
                                w=Input(self.w), b=Input(self.b), y=Output((OH * OW, self.C)), H=H, W=W,
                                C=self.C, K=self.K, stride=self.s, pad=self.p, act="none")
            self.cov.add("device", "depthwise2d", OH * OW * self.C * self.K * self.K)
            outs.append(y.reshape(OH, OW, self.C).transpose(2, 0, 1))
        return torch.from_numpy(np.ascontiguousarray(np.stack(outs))).to(dt)


def lfm_causal_conv1d(runner: Runner, cov: Coverage):
    """transformers' lfm2 / lfm3 `causal_conv1d_fn(x [B, C, L], weight [C, K], bias, activation)` on the device: the depthwise causal short
    convolution y[t] = sum_k w[:, k] * x[t - (K - 1 - k)] as K row-shifted multiplies (the shift is a layout move: a zero-padded copy of
    the rows) and K - 1 adds, all kernels/eltwise.py binary programs over [L, C] rows (a [C] row operand broadcast on the device)."""
    import torch
    from .kernels import eltwise as E

    def fn(hidden_states, weight, bias=None, activation=None, **kwargs):
        if activation not in (None, "silu", "swish"):
            raise NotImplementedError(f"causal_conv1d_fn with activation {activation!r} is not on the device")
        B, C, L = hidden_states.shape
        w = weight.detach().float().cpu().numpy()
        K = w.shape[-1]
        outs = []
        for b in range(B):
            X = hidden_states[b].detach().float().cpu().numpy().T.copy()          # [L, C] rows
            acc = None
            for k in range(K):
                sh = K - 1 - k
                S = np.zeros_like(X)
                if sh < L:
                    S[sh:] = X[:L - sh]
                P = runner.rows(E.binary, {"a": S}, C, {"b": np.ascontiguousarray(w[:, k])}, op="mul", brow=True)
                cov.delems["mul"] += P.size
                if acc is None:
                    acc = P
                else:
                    acc = runner.rows(E.binary, {"a": acc, "b": P}, C, op="add")
                    cov.delems["add"] += acc.size
            if bias is not None:
                acc = runner.rows(E.binary, {"a": acc}, C, {"b": bias.detach().float().cpu().numpy().copy()}, op="add", brow=True)
                cov.delems["add"] += acc.size
            if activation is not None:          # (Qwen3.5's Gated DeltaNet: SiLU after the conv)
                acc = runner.rows(E.unary, {"x": acc}, C, fn="silu")
                cov.delems["silu"] += acc.size
            outs.append(acc.T)
        return torch.from_numpy(np.ascontiguousarray(np.stack(outs))).to(hidden_states.dtype)
    return fn


def patch_lfm_causal_conv(runner: Runner, cov: Coverage):
    """Point transformers' lfm2 / lfm3 modules' `causal_conv1d_fn` at lfm_causal_conv1d; returns a function that restores them."""
    import importlib
    fn, saved = lfm_causal_conv1d(runner, cov), []
    for name in ("lfm2.modeling_lfm2", "lfm3.modeling_lfm3"):
        try:
            m = importlib.import_module("transformers.models." + name)
        except ImportError:
            continue
        if hasattr(m, "causal_conv1d_fn"):
            saved.append((m, m.causal_conv1d_fn))
            m.causal_conv1d_fn = fn

    def restore():
        for m, f in saved:
            m.causal_conv1d_fn = f
    return restore


class DeviceGatedDeltaNet:
    """Replaces a Qwen3.5 Gated DeltaNet layer's forward over a whole prompt without a cache (the d3 code-readout
    encoder, opentpu/d3.py: every layer runs over all the prompt's tokens before the next). Its projections are the
    module's own nn.Linear (DeviceLinear under to_device), the causal depthwise conv + SiLU is lfm_causal_conv1d, the
    recurrence is kernels/deltanet.gated_deltanet_seq (gates, L2 norms and the state's updates on the device; the state
    in DRAM between token chunks) and the gated RMSNorm runs as torch ops (on the device under device_ops). transformers'
    forward computes the same with the gates on the host and the chunked delta rule."""

    def __init__(self, m, runner: Runner, cov: Coverage, name: str = ""):
        self.m, self.runner, self.cov, self.name = m, runner, cov, name
        self.conv = lfm_causal_conv1d(runner, cov)

    def __call__(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        import torch
        m = self.m
        if cache is not None:
            raise NotImplementedError("DeviceGatedDeltaNet runs a whole prompt without a cache")
        if attention_mask is not None and not bool(attention_mask.all()):
            raise NotImplementedError("DeviceGatedDeltaNet: a padded batch")
        B, L, _ = hidden_states.shape
        dk, dv, H, HK = m.head_k_dim, m.head_v_dim, m.num_v_heads, m.num_k_heads
        mixed = m.in_proj_qkv(hidden_states)
        z = m.in_proj_z(hidden_states).reshape(B, L, -1, dv)
        b = m.in_proj_b(hidden_states)
        a = m.in_proj_a(hidden_states)
        mixed = self.conv(mixed.transpose(1, 2), m.conv1d.weight.squeeze(1), m.conv1d.bias,
                          activation=m.activation).transpose(1, 2)
        q, k, v = torch.split(mixed, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
        q, k = q.reshape(B, L, HK, dk), k.reshape(B, L, HK, dk)
        if HK != H:                             # (a layout move: each key head serves H / HK value heads)
            q, k = q.repeat_interleave(H // HK, dim=2), k.repeat_interleave(H // HK, dim=2)
        v = v.reshape(B, L, H, dv)
        f = lambda t: np.ascontiguousarray(t.detach().float().cpu().numpy())
        Al, dtb = f(m.A_log), f(m.dt_bias)
        out = np.empty((B, L, H, dv), np.float32)
        for i in range(B):
            out[i] = self._seq(f(q[i]), f(k[i]), f(v[i]), f(a[i]), f(b[i]), Al, dtb)
        self.cov.add("device", "deltanet", 4 * B * L * H * dk * dv)
        core = torch.from_numpy(out).to(hidden_states.dtype)
        core = m.norm(core.reshape(-1, dv), z.reshape(-1, dv)).reshape(B, L, -1)
        return m.out_proj(core)

    def _seq(self, q, k, v, a, b, Al, dtb):
        from .kernels.deltanet import gated_deltanet_seq
        from .runtime import Input, Output
        L, H, dk = q.shape
        dv = v.shape[2]
        state = np.zeros((H, dv, dk), np.float32)
        out = np.empty((L, H, dv), np.float32)
        steps = self.__dict__.setdefault("_steps", {})
        step, t = steps.get((H, dk, dv), L), 0
        while t < L:
            n = min(step, L - t)
            sl = slice(t, t + n)
            try:
                res = self.runner.run(gated_deltanet_seq, out="state_out", state=Input(state), q=Input(q[sl]),
                                      k=Input(k[sl]), v=Input(v[sl]), a=Input(a[sl]), b=Input(b[sl]), A_log=Input(Al),
                                      dt_bias=Input(dtb), state_out=Output((H, dv, dk)), y=Output((n, H, dv)),
                                      _also=("y",))
            except ProgramTooLong as e:
                if n <= 1:
                    raise
                step = max(1, min(n - 1, int(n * e.cap * 0.9) // e.n))
                steps[(H, dk, dv)] = step
                continue
            state, out[sl] = res["state_out"].reshape(H, dv, dk), res["y"].reshape(n, H, dv)
            t += n
        return out


def patch_qwen35_deltanet(model, runner: Runner, cov: Coverage) -> int:
    """Every Qwen3.5 Gated DeltaNet layer of `model` (its forward) as DeviceGatedDeltaNet; returns their number."""
    n = 0
    for name, m in model.named_modules():
        if type(m).__name__ in ("Qwen3_5GatedDeltaNet", "Qwen3NextGatedDeltaNet"):
            m.forward = DeviceGatedDeltaNet(m, runner, cov, name)
            n += 1
    return n


class DeviceEmbedding:
    """nn.Embedding (a small vocabulary) as one MXU product: the one-hot rows of the indices (the host builds the indices' one-hot,
    an addressing step) times the table, kernels/linear.py with the table transposed as the weight. The selected row is the table's
    (int8 weight, or hi + lo with wsplit) value, not a host copy of it."""

    MAX_VOCAB = 8192

    def __init__(self, emb, runner: Runner, cov: Coverage, name: str = "", wsplit: bool = False):
        import torch
        V, D = emb.weight.shape
        if V > self.MAX_VOCAB:
            raise NotImplementedError(f"{name}: embedding of {V} rows is not on the one-hot product (limit {self.MAX_VOCAB})")
        lin = torch.nn.Linear(V, D, bias=False)
        with torch.no_grad():
            lin.weight.copy_(emb.weight.detach().float().t())
        self.V, self.D = V, D
        self.lin = DeviceLinear(lin, runner, cov, name, wsplit, op="embedding")

    def __call__(self, idx):
        import torch
        ix = idx.detach().cpu().numpy().reshape(-1)
        oh = np.zeros((ix.size, self.V), np.float32)
        oh[np.arange(ix.size), ix] = 1.0
        y = self.lin(torch.from_numpy(oh))
        return y.reshape(*idx.shape, self.D)


class _Gemm:
    """y = x W^T (x [M, K], W [N, K] float32) as kernels/linear.py on the device, no bias."""

    def __init__(self, w, runner: Runner, cov: Coverage, name: str, wsplit: bool, op: str,
                 b=None):
        import torch
        lin = torch.nn.Linear(w.shape[1], w.shape[0], bias=b is not None)
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(np.ascontiguousarray(w, np.float32)))
            if b is not None:                       # the bias on the device (kernels/linear.py)
                lin.bias.copy_(torch.from_numpy(np.ascontiguousarray(b, np.float32)))
        self.lin = DeviceLinear(lin, runner, cov, name, wsplit, op=op)

    def __call__(self, a):
        import torch
        return self.lin(torch.from_numpy(np.ascontiguousarray(a, np.float32))).numpy()


class DeviceConv1d:
    """Replaces an nn.Conv1d's forward (groups 1, no dilation, zeros padding): the host lays the
    input out as rows of Cin x k (im2col, a layout move), the device multiplies them by the
    weight [Cout, Cin k] and adds the bias (kernels/linear.py)."""

    def __init__(self, conv, runner: Runner, cov: Coverage, name: str = "",
                 wsplit: bool = False):
        pad = conv.padding
        if conv.groups != 1 or conv.dilation != (1,) or conv.padding_mode != "zeros" \
                or isinstance(pad, str):
            raise NotImplementedError(f"{name}: conv {conv} not on the device kernel")
        w = conv.weight.detach().float().cpu().numpy()
        self.Cout, self.Cin, self.k = w.shape
        self.s, self.p = conv.stride[0], pad[0]
        self.b = (conv.bias.detach().float().cpu().numpy() if conv.bias is not None
                  else np.zeros(self.Cout, np.float32))
        self.g = _Gemm(w.reshape(self.Cout, -1), runner, cov, name, wsplit, "conv1d", self.b)

    def __call__(self, x):
        import torch
        dt = x.dtype
        xb = np.pad(x.detach().float().cpu().numpy(), ((0, 0), (0, 0), (self.p, self.p)))
        B, _, L = xb.shape
        Lo = (L - self.k) // self.s + 1
        idx = np.arange(Lo)[:, None] * self.s + np.arange(self.k)[None, :]     # [Lo, k]
        cols = xb[:, :, idx].transpose(0, 2, 1, 3).reshape(B * Lo, self.Cin * self.k)
        y = self.g(cols).reshape(B, Lo, self.Cout)
        return torch.from_numpy(np.ascontiguousarray(y.transpose(0, 2, 1))).to(dt)


class DeviceConvTranspose1d:
    """Replaces an nn.ConvTranspose1d's forward (groups 1, no dilation) as the equivalent
    convolution: the input with stride - 1 zeros between its positions and k - 1 - p zeros at
    each end (output_padding more at the right), the kernel flipped and transposed. The host only
    lays the input out (a layout move, im2col); the device multiplies and adds the bias
    (kernels/linear.py): no host col2im sums."""

    def __init__(self, conv, runner: Runner, cov: Coverage, name: str = "",
                 wsplit: bool = False):
        if conv.groups != 1 or conv.dilation != (1,) or conv.padding_mode != "zeros":
            raise NotImplementedError(f"{name}: conv {conv} not on the device kernel")
        w = conv.weight.detach().float().cpu().numpy()          # [Cin, Cout, k]
        self.Cin, self.Cout, self.k = w.shape
        self.s, self.p, self.op = conv.stride[0], conv.padding[0], conv.output_padding[0]
        if self.p > self.k - 1:
            raise NotImplementedError(f"{name}: padding {self.p} > k - 1")
        b = (conv.bias.detach().float().cpu().numpy() if conv.bias is not None
             else np.zeros(self.Cout, np.float32))
        wf = np.ascontiguousarray(w[:, :, ::-1].transpose(1, 0, 2))   # [Cout, Cin, k] flipped
        self.g = _Gemm(wf.reshape(self.Cout, -1), runner, cov, name, wsplit,
                       "conv_transpose1d", b)

    def __call__(self, x):
        import torch
        dt = x.dtype
        xb = x.detach().float().cpu().numpy()
        B, _, L = xb.shape
        e = self.k - 1 - self.p
        up = np.zeros((B, self.Cin, (L - 1) * self.s + 1 + 2 * e + self.op), np.float32)
        up[:, :, e:e + (L - 1) * self.s + 1:self.s] = xb
        Lo = up.shape[2] - self.k + 1
        idx = np.arange(Lo)[:, None] + np.arange(self.k)[None, :]
        cols = up[:, :, idx].transpose(0, 2, 1, 3).reshape(B * Lo, self.Cin * self.k)
        y = self.g(cols).reshape(B, Lo, self.Cout)
        return torch.from_numpy(np.ascontiguousarray(y.transpose(0, 2, 1))).to(dt)


class DeviceMaxPool2d:
    """nn.MaxPool2d (square kernel and stride, no dilation, floor mode) with the maxima on the
    device (kernels/eltwise.py row_max): the host gathers each output's window (a layout move,
    -inf padding), the device reduces it."""

    def __init__(self, m, runner: Runner, cov: Coverage, name: str):
        k, st, p = (m.kernel_size, m.stride or m.kernel_size, m.padding)
        k, st, p = (v if isinstance(v, int) else v[0] for v in (k, st, p))
        if m.dilation not in (1, (1, 1)) or m.ceil_mode or m.return_indices:
            raise NotImplementedError(f"{name}: {m} not on the device kernel")
        self.k, self.s, self.p, self.runner, self.cov = k, st, p, runner, cov

    def __call__(self, x):
        import torch
        from .kernels import eltwise as E
        k, s, p = self.k, self.s, self.p
        xb = np.pad(x.detach().float().cpu().numpy(), ((0, 0), (0, 0), (p, p), (p, p)),
                    constant_values=-np.inf)
        B, C, H, W = xb.shape
        OH, OW = (H - k) // s + 1, (W - k) // s + 1
        iy = (np.arange(OH)[:, None] * s + np.arange(k)[None, :])[:, None, :, None]
        ix = (np.arange(OW)[:, None] * s + np.arange(k)[None, :])[None, :, None, :]
        win = xb[:, :, iy, ix].reshape(B * C * OH * OW, k * k)      # [.., OH, OW, k, k]
        win = np.where(np.isneginf(win), np.float32(-3.0e38), win)  # (finite padding)
        y = self.runner.rows(E.row_max, {"x": np.ascontiguousarray(win)}, k * k, out_cols=1)
        self.cov.delems["max_pool2d"] += y.size
        return torch.from_numpy(y.reshape(B, C, OH, OW)).to(x.dtype)


def key_prefixes(mask):
    """A boolean attention mask [Lq, Lk] whose every row sees a prefix of the keys, as
    [(n, rows)]: the distinct prefix lengths and the query rows of each; None if some row's
    keys are not a prefix (then the mask is not one DeviceAttention runs)."""
    m = np.asarray(mask, bool)
    n = m.sum(1)
    pre = np.arange(m.shape[1])[None, :] < n[:, None]
    if not np.array_equal(m, pre):
        return None
    return [(int(k), np.nonzero(n == k)[0]) for k in np.unique(n)]


class DeviceAttention:
    """Masked multi-head attention on the device (kernels/sdpa.py) for masks whose rows each
    see a prefix of the keys -- SmolVLA's prefix-LM, causal-block and cross-attention masks:
    one device run per distinct prefix, its query rows against those keys. Called as SmolVLA's
    eager_attention_forward(attention_mask [B, Lq, Lk], batch_size, head_dim, q [B, Lq, H, d],
    k [B, Lk, KVH, d], v [B, Lk, KVH, d]) -> [B, Lq, H * d]. A mask of another form raises
    (allow_host: it runs on the host instead, counted there)."""

    def __init__(self, runner: Runner, cov: Coverage, n_heads: int, n_kv_heads: int,
                 host_fn=None, allow_host: bool = False):
        self.runner, self.cov, self.H, self.KVH = runner, cov, n_heads, n_kv_heads
        self.host_fn, self.allow_host = host_fn, allow_host

    def hf(self, module, query, key, value, attention_mask, dropout: float = 0.0,
           scaling: float | None = None, **kwargs):
        """As a transformers attention function (AttentionInterface: query [B, H, Lq, d], key /
        value [B, KVH, Lk, d], an additive or boolean mask or None) -> ([B, Lq, H, d], None)."""
        import torch
        B, H, Lq, d = query.shape
        Lk = key.shape[2]
        pb = kwargs.get("position_bias")
        if pb is not None:                  # T5: an additive bias per head (relative positions) plus the mask
            return self._hf_bias(query, key, value, attention_mask, pb, scaling), None
        if attention_mask is None:
            m = torch.ones(B, Lq, Lk, dtype=torch.bool)
            causal = kwargs.get("is_causal")
            if causal is None:
                causal = getattr(module, "is_causal", False)
            if causal and Lq > 1:           # (transformers leaves the causal mask out where its own
                #                             kernels take is_causal: Whisper's decoder; query row i
                #                             sees the keys up to Lk - Lq + i)
                m = m & (torch.arange(Lk)[None, :] <= torch.arange(Lq)[:, None] + (Lk - Lq))
        else:
            am = attention_mask[:, 0] if attention_mask.dim() == 4 else attention_mask
            m = am if am.dtype == torch.bool else (am == 0)
            m = m.expand(B, Lq, Lk)
        empty = ~m.any(-1)
        if empty.any():                     # a row that sees no key (MusicGen's unconditional half: an all-padding
            #                                 text) attends to every key, as eager attention's finfo.min mask makes it
            m = m | empty[..., None]
        y = self(m, B, d, query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
                 heads=(H, key.shape[1]), scale=scaling)
        return y.reshape(B, Lq, H, d), None

    def _hf_bias(self, query, key, value, attention_mask, position_bias, scaling):
        """softmax(q k^T * scaling + position_bias + mask) v on the device (sdpa_bias, a bias per head: HB = H); query
        [B, H, Lq, d], key / value [B, KVH, Lk, d], position_bias [1 or B, H, Lq, Lk], attention_mask additive or boolean
        or None -> [B, Lq, H, d]."""
        import torch
        from .kernels import sdpa as A
        B, H, Lq, d = query.shape
        KVH, Lk = key.shape[1], key.shape[2]
        bias = position_bias.detach().float()
        if attention_mask is not None:
            am = attention_mask.detach()
            am = torch.where(am, 0.0, -torch.inf) if am.dtype == torch.bool else am.float()
            bias = bias + am                    # (a layout step on the host: the two additive terms as one bias array)
        bias = bias.expand(B, H, Lq, Lk).clone()
        dead = ~torch.isfinite(bias).any(-1, keepdim=True)
        bias = torch.where(dead, 0.0, bias)    # (a row that sees no key: every key, as above)
        bias = torch.clamp(bias, min=-1e30).cpu().numpy()
        scale = d ** -0.5 if scaling is None else float(scaling)
        dp = A.up(d, self.runner.cfg.D)
        outs = []
        for b in range(B):
            q = query[b].transpose(0, 1).detach().float().cpu().numpy()
            k = key[b].transpose(0, 1).detach().float().cpu().numpy()
            v = value[b].transpose(0, 1).detach().float().cpu().numpy()
            outs.append(self._run_bias(q, k, v, np.ascontiguousarray(bias[b], np.float32), H, KVH, d, dp, scale))
            self.cov.add("device", "attention", 2 * H * Lq * Lk * d)
        return torch.from_numpy(np.stack(outs)).reshape(B, Lq, H, d).to(query.dtype)

    def __call__(self, attention_mask, batch_size, head_dim, query_states, key_states,
                 value_states, heads=None, scale=None):
        import torch
        from .kernels import sdpa as A
        from .runtime import Input, Output
        D, dv = self.runner.cfg.D, head_dim
        H, KVH = heads or (self.H, self.KVH)
        scale = dv ** -0.5 if scale is None else float(scale)
        dp = A.up(dv, D)
        outs = []
        for b in range(batch_size):
            mask = attention_mask[b].detach().cpu().numpy()
            segs = key_prefixes(mask)
            q = query_states[b].detach().float().cpu().numpy()      # [Lq, H, d]
            k = key_states[b].detach().float().cpu().numpy()        # [Lk, KVH, d]
            v = value_states[b].detach().float().cpu().numpy()
            Lq = q.shape[0]
            o = np.zeros((Lq, H * dv), np.float32)
            if segs is None:                       # any other mask: the bias kernel (0 / -inf tiles)
                if not mask.any(axis=1).all():
                    raise NotImplementedError("a query row that sees no key")
                bias = np.where(mask, 0.0, -np.inf).astype(np.float32)[None]
                o = self._run_bias(q, k, v, bias, H, KVH, dv, dp, scale)
                self.cov.add("device", "attention", 2 * H * int(mask.sum()) * dv)
                outs.append(o)
                continue
            for n, rows in segs:
                if n == 0:
                    raise NotImplementedError("a query row that sees no key")
                o[rows] = self._run(q[rows], k[:n], v[:n], H, KVH, dv, dp, scale)
                self.cov.add("device", "attention", 2 * H * len(rows) * n * dv)
            outs.append(o)
        return torch.from_numpy(np.stack(outs)).to(query_states.dtype)

    def _run_bias(self, q, k, v, bias, H, KVH, dv, dp, scale):
        """o [r, H * dv] = softmax(q k^T * scale + bias) v on the device (kernels/sdpa.sdpa_bias): bias [HB, r, n]
        (HB 1 or H), 0 where a key counts and -inf where not; a program longer than IMEM runs in query-row chunks."""
        from .kernels import sdpa as A
        from .runtime import Input, Output
        D = self.runner.cfg.D
        r, n = q.shape[0], k.shape[0]
        steps = self.__dict__.setdefault("_bsteps", {})
        key = (H, KVH, n, dv, bias.shape[0])
        step = steps.get(key, r)
        if step < r:
            return np.concatenate([self._run_bias(q[i:i + step], k, v, bias[:, i:i + step], H, KVH, dv, dp, scale)
                                   for i in range(0, r, step)])
        qq = np.zeros((H, r, dp), np.float32)
        qq[:, :, :dv] = q.transpose(1, 0, 2)
        kk = np.zeros((KVH, n, dp), np.float32)
        vv = np.zeros((KVH, n, dp), np.float32)
        kk[:, :, :dv] = k.transpose(1, 0, 2)
        vv[:, :, :dv] = v.transpose(1, 0, 2)
        blk = min(128, A.up(n, D))
        try:
            return self.runner.run(A.sdpa_bias, out="o", q=Input(qq.reshape(-1, dp)),
                                   k=Input(kk.reshape(-1, dp)), v=Input(vv.reshape(-1, dp)),
                                   bias=Input(A.pack_bias(bias, self.runner.cfg.MCOLS, blk)),
                                   o=Output((r, H * dv)),
                                   kv=Input(np.zeros(A.kv_words(KVH, n, dv, D), np.float32)),
                                   H=H, KVH=KVH, Lq=r, Lk=n, dv=dv, scale=scale, HB=bias.shape[0])
        except ProgramTooLong as e:
            if r > 1:
                steps[key] = max(1, min(r - 1, int(r * e.cap * 0.9) // e.n))
                return self._run_bias(q, k, v, bias, H, KVH, dv, dp, scale)
            raise

    def _run(self, q, k, v, H, KVH, dv, dp, scale):
        """o [r, H * dv] = sdpa(q [r, H, dv], k / v [n, KVH, dv]) on the device. A program longer
        than IMEM (SmolVLA base's long prefixes on r5-m8: 111,620 instructions) runs in query-row
        chunks (each row sees the same keys), then, at one row, in KV-head groups (each KV head
        with its H / KVH query heads); the chunk size is remembered per shape."""
        from .kernels import sdpa as A
        from .runtime import Input, Output
        D = self.runner.cfg.D
        r, n = q.shape[0], k.shape[0]
        steps = self.__dict__.setdefault("_steps", {})
        key = (H, KVH, n, dv)
        step = steps.get(key, r)
        if step < r:
            return np.concatenate([self._run(q[i:i + step], k, v, H, KVH, dv, dp, scale)
                                   for i in range(0, r, step)])
        qq = np.zeros((H, r, dp), np.float32)
        qq[:, :, :dv] = q.transpose(1, 0, 2)
        kk = np.zeros((KVH, n, dp), np.float32)
        vv = np.zeros((KVH, n, dp), np.float32)
        kk[:, :, :dv] = k.transpose(1, 0, 2)
        vv[:, :, :dv] = v.transpose(1, 0, 2)
        try:
            return self.runner.run(A.sdpa, out="o", q=Input(qq.reshape(-1, dp)),
                                   k=Input(kk.reshape(-1, dp)), v=Input(vv.reshape(-1, dp)),
                                   o=Output((r, H * dv)),
                                   kv=Input(np.zeros(A.kv_words(KVH, n, dv, D), np.float32)),
                                   H=H, KVH=KVH, Lq=r, Lk=n, dv=dv, scale=scale)
        except ProgramTooLong as e:
            # KV heads first (each with its H / KVH query heads, all the rows: the program shrinks by KVH and a long
            # key run keeps many rows a call), then query-row chunks. (Rows first left Whisper's 1500 keys at one row
            # and one head a run: 30,000 runs an encoder layer, 160 s of host round trips.)
            if KVH > 1:
                G = H // KVH
                return np.concatenate(
                    [self._run(q[:, g * G:(g + 1) * G], k[:, g:g + 1], v[:, g:g + 1], G, 1, dv, dp,
                               scale).reshape(r, G * dv) for g in range(KVH)], axis=1)
            if r > 1:
                steps[key] = max(1, min(r - 1, int(r * e.cap * 0.9) // e.n))
                return self._run(q, k, v, H, KVH, dv, dp, scale)
            raise


def hf_attention(model, att: DeviceAttention, name: str = "opentpu") -> int:
    """Every transformers sub-model of `model` whose config names an attention implementation
    runs its attention through `att` (registered as transformers attention function `name`).
    Returns the number of configs switched."""
    from transformers import AttentionInterface
    AttentionInterface.register(name, att.hf)
    try:                                    # transformers 5 builds no mask at all for an attention name without a mask
        #                                     function (padding, causal and sliding windows lost): sdpa's boolean masks
        from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
        AttentionMaskInterface.register(name, sdpa_mask)
    except ImportError:                     # (transformers 4: the mask is built whatever the name)
        pass
    n = 0
    for m in model.modules():
        c = getattr(m, "config", None)
        if c is not None and getattr(c, "_attn_implementation", None) not in (None, name):
            c._attn_implementation = name
            n += 1
    return n


class DeviceLSTM:
    """Replaces an nn.LSTM's forward (unidirectional, no projection; EnCodec's): per layer the input gates of every step
    as one device MM (x W_ih^T + b_ih + b_hh), then at each step the recurrent MM h W_hh^T on the device and the cell
    (sigmoid / tanh gates, c = f c + i g, h = o tanh c) as torch elementwise ops -- on the device under device_ops (the
    card scripts run inside it), on the host otherwise (counted there by host_counter's elementwise tally)."""

    def __init__(self, lstm, runner: Runner, cov: Coverage, name: str = "", wsplit: bool = False):
        import torch.nn as nn
        if lstm.bidirectional or lstm.proj_size or lstm.mode != "LSTM":
            raise NotImplementedError("DeviceLSTM: a bidirectional or projected LSTM")
        self.batch_first, self.L, self.Hd = lstm.batch_first, lstm.num_layers, lstm.hidden_size
        self.ih, self.hh = [], []
        for l in range(self.L):
            wi, wh = getattr(lstm, f"weight_ih_l{l}"), getattr(lstm, f"weight_hh_l{l}")
            bi = getattr(lstm, f"bias_ih_l{l}", None)
            bh = getattr(lstm, f"bias_hh_l{l}", None)
            li = nn.Linear(wi.shape[1], wi.shape[0], bias=True)
            lh = nn.Linear(wh.shape[1], wh.shape[0], bias=False)
            with __import__("torch").no_grad():
                li.weight.copy_(wi)
                li.bias.zero_()
                if bi is not None:
                    li.bias.add_(bi)
                if bh is not None:
                    li.bias.add_(bh)
                lh.weight.copy_(wh)
            self.ih.append(DeviceLinear(li, runner, cov, f"{name}.ih{l}", wsplit))
            self.hh.append(DeviceLinear(lh, runner, cov, f"{name}.hh{l}", wsplit))

    def __call__(self, x, hx=None):
        import torch
        if self.batch_first:
            x = x.transpose(0, 1)
        T, B, _ = x.shape
        H = self.Hd
        h0 = hx[0] if hx is not None else torch.zeros(self.L, B, H, dtype=x.dtype)
        c0 = hx[1] if hx is not None else torch.zeros(self.L, B, H, dtype=x.dtype)
        hs, cs = [], []
        y = x
        for l in range(self.L):
            gi = self.ih[l](y.contiguous())                      # [T, B, 4H]
            h, c = h0[l].contiguous(), c0[l].contiguous()
            out = []
            for t in range(T):
                g = gi[t] + self.hh[l](h)
                i, f, gg, o = g.split(H, dim=-1)
                i, f, o = torch.sigmoid(i.contiguous()), torch.sigmoid(f.contiguous()), torch.sigmoid(o.contiguous())
                gg = torch.tanh(gg.contiguous())
                c = f * c + i * gg
                h = o * torch.tanh(c)
                out.append(h)
            y = torch.stack(out)
            hs.append(h)
            cs.append(c)
        if self.batch_first:
            y = y.transpose(0, 1)
        return y, (torch.stack(hs), torch.stack(cs))


class DeviceRows:
    """Replaces a row-wise module's forward (an activation, LayerNorm, RMSNorm over the last
    dimension) with kernels/eltwise.py on the device: the input's leading dimensions flattened
    into rows, the result in the input's dtype."""

    def __init__(self, runner: Runner, cov: Coverage, name: str, kind: str, fn: str = "",
                 w=None, b=None, eps: float = 0.0):
        self.runner, self.cov, self.name, self.kind, self.fn = runner, cov, name, kind, fn
        self.w = None if w is None else w.detach().float().cpu().numpy().copy()
        self.b = None if b is None else b.detach().float().cpu().numpy().copy()
        self.eps = float(eps)

    def __call__(self, x, *args, **kwargs):
        import torch
        from .kernels import eltwise as E
        N, dt = x.shape[-1], x.dtype
        a = x.detach().float().reshape(-1, N).cpu().numpy()
        if self.kind == "act":
            y = self.runner.rows(E.unary, {"x": a}, N, fn=self.fn)
        elif self.kind == "layer_norm":
            y = self.runner.rows(E.layer_norm, {"x": a}, N, {"w": self.w, "b": self.b},
                                 eps=self.eps)
        else:
            y = self.runner.rows(E.rms_norm, {"x": a}, N, {"w": self.w}, eps=self.eps)
        self.cov.delems[self.fn or self.kind] += y.size
        return torch.from_numpy(y).reshape(x.shape).to(dt)


class DeviceGroupNorm:
    """nn.GroupNorm on the device (kernels/eltwise.py group_norm): x [B, C, *spatial] as the
    (group, sample) rows of (C / G) * spatial elements; the gain and bias per element."""

    def __init__(self, m, runner: Runner, cov: Coverage, name: str):
        self.runner, self.cov, self.name = runner, cov, name
        self.G, self.C, self.eps = m.num_groups, m.num_channels, float(m.eps)
        self.w = (m.weight.detach().float().cpu().numpy().copy() if m.weight is not None
                  else np.ones(self.C, np.float32))
        self.b = (m.bias.detach().float().cpu().numpy().copy() if m.bias is not None
                  else np.zeros(self.C, np.float32))

    def __call__(self, x):
        import torch
        B, C, G, dt = x.shape[0], x.shape[1], self.G, x.dtype
        L = int(np.prod(x.shape[2:])) if x.dim() > 2 else 1
        a = x.detach().float().reshape(B, G, -1).transpose(0, 1).contiguous().numpy()     # [G, B, N]
        N = a.shape[2]
        wg = np.ascontiguousarray(np.repeat(self.w, L).reshape(G, N))
        bg = np.ascontiguousarray(np.repeat(self.b, L).reshape(G, N))
        y = self._groups(a, wg, bg) if N <= self.runner.WIDE else self._wide(a, wg, bg)
        self.cov.delems["group_norm"] += y.size
        return torch.from_numpy(y).transpose(0, 1).reshape(x.shape).to(dt)

    def _groups(self, a, wg, bg):
        """kernels/eltwise.group_norm over chunks of whole groups (its rows are (group, sample) pairs: a chunk of rows
        must hold whole groups, G = the chunk's groups -- Runner.rows' row chunks would split them)."""
        from .kernels import eltwise as E
        from .runtime import Input, Output
        G, B, N = a.shape
        y = np.empty_like(a)
        g0, gs = 0, self.__dict__.get("_gs", G)
        while g0 < G:
            n = min(gs, G - g0)
            try:
                y[g0:g0 + n] = self.runner.run(
                    E.group_norm, x=Input(np.ascontiguousarray(a[g0:g0 + n].reshape(n * B, N))),
                    w=Input(wg[g0:g0 + n]), b=Input(bg[g0:g0 + n]), y=Output((n * B, N)), M=n * B, N=N, G=n,
                    eps=self.eps).reshape(n, B, N)
            except ProgramTooLong as e:
                if n <= 1:
                    raise
                gs = self._gs = max(1, min(n - 1, n * e.cap // e.n))
                continue
            g0 += n
        return y

    def _wide(self, a, wg, bg):
        """Rows wider than TMEM (the FLUX.2 VAE's 16 channels x 32 x 32 = 16384 values a group): two passes on the
        device -- the row's sum and sum of squares in chunks (reduce_rows), then x * rstd + (-mean * rstd) a chunk at
        a time (binary, the row's two numbers broadcast), then the per-element gain and bias. var = E[x^2] - mean^2."""
        from .kernels import eltwise as E
        r = self.runner
        G, B, N = a.shape
        R = G * B
        c = next(w for w in range(r.WIDE, 0, -1) if N % w == 0)
        k = N // c
        A = np.ascontiguousarray(a.reshape(R * k, c))
        s1 = r.rows(E.reduce_rows, {"x": A}, c, out_cols=1, op="sum")
        sq = r.rows(E.binary, {"a": A, "b": A}, c, op="mul")
        s2 = r.rows(E.reduce_rows, {"x": sq}, c, out_cols=1, op="sum")
        S1 = r.rows(E.reduce_rows, {"x": s1.reshape(R, k)}, k, out_cols=1, op="sum")
        S2 = r.rows(E.reduce_rows, {"x": s2.reshape(R, k)}, k, out_cols=1, op="sum")
        m = r.rows(E.affine, {"x": S1.reshape(1, R)}, R, a=1.0 / N, b=0.0)
        q = r.rows(E.affine, {"x": S2.reshape(1, R)}, R, a=1.0 / N, b=0.0)
        m2 = r.rows(E.binary, {"a": m, "b": m}, R, op="mul")
        var = r.rows(E.binary, {"a": q, "b": m2}, R, op="sub")
        rstd = r.rows(E.unary, {"x": r.rows(E.affine, {"x": var}, R, a=1.0, b=self.eps)}, R, fn="rsqrt")
        shift = r.rows(E.unary, {"x": r.rows(E.binary, {"a": m, "b": rstd}, R, op="mul")}, R, fn="neg")
        rep = lambda v: np.ascontiguousarray(np.repeat(v.reshape(R), k).reshape(R * k, 1))     # (a move)
        y = r.rows(E.binary, {"a": A, "b": rep(rstd)}, c, op="mul", bcol=True)
        y = r.rows(E.binary, {"a": y, "b": rep(shift)}, c, op="add", bcol=True)
        W = np.ascontiguousarray(np.repeat(wg, B, axis=0).reshape(R * k, c))                   # (moves)
        Bb = np.ascontiguousarray(np.repeat(bg, B, axis=0).reshape(R * k, c))
        y = r.rows(E.binary, {"a": y, "b": W}, c, op="mul")
        y = r.rows(E.binary, {"a": y, "b": Bb}, c, op="add")
        return y.reshape(G, B, N)


class DeviceSpatialSoftmax:
    """LeRobot's SpatialSoftmax (keypoints = softmax over H*W of each channel, times the
    coordinate grid) with the softmax and both expectations on the device
    (kernels/eltwise.py softmax_xy); its 1x1 conv (nets) runs as the device conv it is."""

    def __init__(self, m, runner: Runner, cov: Coverage, name: str):
        self.m, self.runner, self.cov, self.name = m, runner, cov, name
        g = m.pos_grid.detach().float().cpu().numpy()
        self.px, self.py = np.ascontiguousarray(g[:, 0]), np.ascontiguousarray(g[:, 1])

    def __call__(self, features):
        import torch
        from .kernels import eltwise as E
        m = self.m
        if m.nets is not None:
            features = m.nets(features)
        HW = m._in_h * m._in_w
        a = features.detach().float().reshape(-1, HW).contiguous().numpy()
        y = self.runner.rows(E.softmax_xy, {"x": a}, HW, {"px": self.px, "py": self.py},
                             out_cols=2)
        self.cov.delems["spatial_softmax"] += a.size
        return torch.from_numpy(y).view(-1, m._out_c, 2).to(features.dtype)


def device_ddpm(scheduler, runner: Runner, cov: Coverage, steps: int | None = None) -> bool:
    """A diffusers DDPMScheduler's step (epsilon prediction, fixed_small variance, x0 clipping)
    on the device (kernels/ddpm.py): the scalar coefficients of the timestep on the host, the
    update of the sample on the device; the variance noise drawn as diffusers draws it (torch's
    generator, only for t > 0), so a seeded run matches. Other configurations keep the
    scheduler's own step. Returns whether the step was replaced."""
    import torch
    c = scheduler.config
    if type(scheduler).__name__ != "DDPMScheduler" or c.prediction_type != "epsilon" or \
            c.variance_type != "fixed_small" or getattr(c, "thresholding", False):
        return False
    orig = scheduler.step
    coeffs = {}

    def coeff(t: int) -> dict:
        """The timestep's scalar coefficients: schedule constants (as the weights are),
        computed once per timestep, outside the run's counted work."""
        if t not in coeffs:
            with torch.no_grad():
                prev_t = scheduler.previous_timestep(t)
                a = scheduler.alphas_cumprod[t]
                ap = scheduler.alphas_cumprod[prev_t] if prev_t >= 0 else scheduler.one
                beta = 1 - a
                cur = a / ap
                coeffs[t] = dict(
                    inv_sqrt_alpha_bar=float(1 / a.sqrt()),
                    sqrt_one_minus_alpha_bar=float(beta.sqrt()),
                    mean_x0=float(ap.sqrt() * (1 - cur) / beta),
                    mean_xt=float(cur.sqrt() * (1 - ap) / beta),
                    noise_scale=float(scheduler._get_variance(t).sqrt()) if t > 0 else 0.0,
                    clip_range=float(c.clip_sample_range) if c.clip_sample else 3.0e38)
        return coeffs[t]
    if steps:                                      # the run's schedule, precomputed at setup
        scheduler.set_timesteps(steps)
        for t in scheduler.timesteps.tolist():
            coeff(int(t))

    def step(model_output, timestep, sample, generator=None, return_dict=True, **kw):
        from types import SimpleNamespace
        from .kernels.ddpm import ddpm_epsilon_rows
        if kw or model_output.dtype != torch.float32:
            return orig(model_output, timestep, sample, generator=generator,
                        return_dict=return_dict, **kw)
        t = int(timestep)
        noise = torch.zeros_like(model_output)
        if t > 0:       # the variance noise: drawn as diffusers draws it (an input, as the seed)
            noise = torch.randn(model_output.shape, generator=generator, dtype=model_output.dtype)
        N = sample.shape[-1]
        y = runner.rows(ddpm_epsilon_rows,
                        {"sample": sample.reshape(-1, N).contiguous().numpy(),
                         "epsilon": model_output.reshape(-1, N).contiguous().numpy(),
                         "noise": noise.reshape(-1, N).contiguous().numpy()}, N,
                        **coeff(t))
        cov.delems["ddpm_step"] += y.size
        out = torch.from_numpy(y).reshape(sample.shape)
        return SimpleNamespace(prev_sample=out) if return_dict else (out,)
    scheduler.step = step
    return True


class DeviceSinusoidalEmb:
    """LeRobot's DiffusionSinusoidalPosEmb (sin and cos of the timestep times the frequencies
    exp(-i ln(10000) / (half - 1))) with sin / cos on the device (eltwise.sincos_embed, TFN);
    the frequencies are the module's constants, computed once."""

    def __init__(self, m, runner: Runner, cov: Coverage, name: str):
        import math
        half = m.dim // 2
        self.f = np.exp(np.arange(half) * -(math.log(10000) / (half - 1))).astype(np.float32)
        self.dim, self.runner, self.cov = 2 * half, runner, cov

    def __call__(self, x):
        import torch
        from .kernels import eltwise as E
        a = x.detach().float().reshape(-1, 1).contiguous().numpy()
        y = self.runner.rows(E.sincos_embed, {"x": a}, self.dim, {"f": self.f})
        self.cov.delems["sincos"] += y.size
        return torch.from_numpy(y).reshape(*x.shape, self.dim)


def row_module(m, runner: Runner, cov: Coverage, name: str):
    """The DeviceRows for module m, or None when its kind is not taken (an activation the
    target cannot run exactly: GELU's erf form needs the table functions)."""
    import torch.nn as nn
    cls = type(m).__name__
    if isinstance(m, nn.MaxPool2d):
        try:
            return DeviceMaxPool2d(m, runner, cov, name)
        except NotImplementedError:
            return None
    if isinstance(m, nn.GroupNorm):
        return DeviceGroupNorm(m, runner, cov, name)
    if cls == "DiffusionSinusoidalPosEmb" and getattr(runner.cfg, "TFN", False):
        return DeviceSinusoidalEmb(m, runner, cov, name)
    if cls == "SpatialSoftmax" and hasattr(m, "pos_grid") and hasattr(m, "_out_c"):
        return DeviceSpatialSoftmax(m, runner, cov, name)
    if isinstance(m, nn.LayerNorm) and len(m.normalized_shape) == 1 and \
            m.weight is not None and m.bias is not None:
        return DeviceRows(runner, cov, name, "layer_norm", w=m.weight, b=m.bias, eps=m.eps)
    if cls.endswith("RMSNorm") and cls in RMS_NORMS and getattr(m, "weight", None) is not None:
        eps = getattr(m, "variance_epsilon", getattr(m, "eps", None))
        if eps is not None:
            return DeviceRows(runner, cov, name, "rms_norm", w=m.weight, eps=eps)
    fn = ACT_MODULES.get(cls)
    if cls in ("GELU", "GELUActivation") and getattr(m, "approximate", "none") == "tanh":
        fn = "gelu_tanh"
    if fn == "gelu" and not getattr(runner.cfg, "TFN", False):
        return None
    if fn is not None:
        return DeviceRows(runner, cov, name, "act", fn=fn)
    return None


# RMSNorms whose forward is x * rsqrt(mean(x^2) + eps) * weight (not Gemma's 1 + weight)
RMS_NORMS = {"LlamaRMSNorm", "Qwen2RMSNorm", "Qwen3RMSNorm", "MistralRMSNorm", "Idefics3RMSNorm",
             "SmolLM3RMSNorm", "Lfm2RMSNorm", "Lfm3RMSNorm", "Lfm3VlVisionRMSNorm"}
ACT_MODULES = {"SiLU": "silu", "SiLUActivation": "silu", "Sigmoid": "sigmoid", "Tanh": "tanh",
               "ReLU": "relu", "GELUTanh": "gelu_tanh", "PytorchGELUTanh": "gelu_tanh",
               "GELU": "gelu", "GELUActivation": "gelu", "Mish": "mish"}


def device_ops(runner: Runner, cov: Coverage, min_elems: int = 1024):
    """A TorchFunctionMode running fp32 elementwise arithmetic on the device (kernels/eltwise.py)
    from min_elems outputs up: sums, differences, products and quotients of two tensors (the
    same shape; a [N] row or a [.., 1] column operand broadcast on the device; any other
    broadcast materialized by the host, a layout move), the same with a Python number (an
    affine x * a + b), in place or not, and the functional activations (silu, sigmoid, tanh,
    relu, gelu; sin / cos with the table functions). Anything else is PyTorch's."""
    import torch
    from torch.overrides import TorchFunctionMode
    from .kernels import eltwise as E
    ops = {"add": "add", "__add__": "add", "__radd__": "add", "mul": "mul", "__mul__": "mul",
           "__rmul__": "mul", "sub": "sub", "__sub__": "sub", "__rsub__": "rsub",
           "div": "div", "__truediv__": "div", "true_divide": "div",
           "add_": "add", "__iadd__": "add", "mul_": "mul", "__imul__": "mul",
           "sub_": "sub", "__isub__": "sub", "div_": "div", "__itruediv__": "div"}
    inplace = {"add_", "__iadd__", "mul_", "__imul__", "sub_", "__isub__", "div_",
               "__itruediv__"}
    tfn = bool(getattr(runner.cfg, "TFN", False))
    unary = {"silu": "silu", "sigmoid": "sigmoid", "tanh": "tanh", "relu": "relu",
             "mish": "mish", "exp": "exp", "elu": "elu", "log": "log", "rsqrt": "rsqrt",
             "sqrt": "sqrt", "neg": "neg", "__neg__": "neg"}
    if tfn:
        unary.update(sin="sin", cos="cos", gelu="gelu")

    def fp(t):              # (a parameter under no_grad counts: T5LayerNorm's weight * x)
        return isinstance(t, torch.Tensor) and t.dtype == torch.float32 and \
            not (t.requires_grad and torch.is_grad_enabled()) and t.dim() >= 1

    def done(name, a, y, key):
        cov.delems[key] += y.size
        y = torch.from_numpy(y).reshape(a.shape)
        return a.copy_(y) if name in inplace else y

    class Ops(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            name = getattr(func, "__name__", "")
            if name == "scaled_dot_product_attention" and len(args) < 3 and "query" in kwargs:
                kwargs = dict(kwargs)               # (diffusers passes query= key= value=)
                args = (kwargs.pop("query"), kwargs.pop("key"), kwargs.pop("value")) + tuple(args)
            if name == "scaled_dot_product_attention" and len(args) >= 3 and fp(args[0]) and \
                    not float(kwargs.get("dropout_p", args[4] if len(args) > 4 else 0.0) or 0.0):
                # F.scaled_dot_product_attention(q [B, H, Lq, d], k / v [B, KVH, Lk, d], attn_mask, dropout_p,
                # is_causal, scale, enable_gqa) -> [B, H, Lq, d] as DeviceAttention (diffusers' attention processors)
                q, k, v = args[:3]
                mask = kwargs.get("attn_mask", args[3] if len(args) > 3 else None)
                causal = bool(kwargs.get("is_causal", args[5] if len(args) > 5 else False))
                att = DeviceAttention(runner, cov, q.shape[1], k.shape[1])
                y, _ = att.hf(None, q, k.float(), v.float(), mask, scaling=kwargs.get("scale"), is_causal=causal)
                return y.transpose(1, 2).contiguous()
            if name in ("layer_norm", "rms_norm") and fp(args[0]) and args[0].numel() >= min_elems:
                # F.layer_norm(x, shape, weight, bias, eps) / F.rms_norm(x, shape, weight, eps) over the last dim
                x = args[0]
                al = list(args) + [None] * 5
                shape = kwargs.get("normalized_shape", al[1])
                N = x.shape[-1]
                if tuple(shape) == (N,):
                    w = kwargs.get("weight", al[2])
                    if name == "layer_norm":
                        b, eps = kwargs.get("bias", al[3]), kwargs.get("eps", al[4])
                        eps = 1e-5 if eps is None else eps
                    else:
                        b, eps = None, kwargs.get("eps", al[3])
                        eps = torch.finfo(torch.float32).eps if eps is None else eps
                    vec = lambda t, d: (np.full(N, d, np.float32) if t is None
                                        else t.detach().float().reshape(N).contiguous().numpy().copy())
                    A = x.reshape(-1, N).contiguous().numpy()
                    if name == "layer_norm":
                        y = runner.rows(E.layer_norm, {"x": A}, N, {"w": vec(w, 1.0), "b": vec(b, 0.0)}, eps=float(eps))
                    else:
                        y = runner.rows(E.rms_norm, {"x": A}, N, {"w": vec(w, 1.0)}, eps=float(eps))
                    cov.delems[name] += y.size
                    return torch.from_numpy(y).reshape(x.shape)
            if name == "elu" and len(args) == 1 and float(kwargs.get("alpha", 1.0)) == 1.0 and \
                    not kwargs.get("inplace", False) and set(kwargs) <= {"alpha", "inplace"}:
                kwargs = {}                          # (ELU with alpha 1: EnCodec's)
            if name in unary and len(args) == 1 and not kwargs.get("inplace", False) and \
                    set(kwargs) <= {"inplace"} and fp(args[0]) and args[0].numel() >= min_elems:
                a = args[0]
                N = a.shape[-1]
                y = runner.rows(E.unary, {"x": a.reshape(-1, N).contiguous().numpy()}, N,
                                fn=unary[name])
                return done(name, a, y, unary[name])
            if name in ("__rtruediv__", "__rdiv__", "__rpow__", "pow", "__pow__") and len(args) == 2 and \
                    not kwargs and fp(args[0]) and args[0].numel() >= min_elems and \
                    isinstance(args[1], (int, float)) and not isinstance(args[1], bool):
                a, c = args[0], float(args[1])
                fn = {"__rtruediv__": "rdiv", "__rdiv__": "rdiv", "__rpow__": "rpow"}.get(name)
                if fn is None:                                    # x ** c: c 2, 0.5, -0.5, 1
                    fn = {2.0: "sq", 0.5: "sqrt", -0.5: "rsqrt", -1.0: "recip"}.get(c)
                if fn is not None and (fn != "rpow" or c > 0):
                    N = a.shape[-1]
                    y = runner.rows(E.scalar_fn, {"x": a.reshape(-1, N).contiguous().numpy()},
                                    N, fn=fn, c=c)
                    return done(name, a, y, fn)
            if name in ("neg", "__neg__", "negative") and len(args) == 1 and not kwargs and fp(args[0]) \
                    and args[0].numel() >= min_elems:                      # rotate_half's -x2: the affine x * -1
                a = args[0]
                N = a.shape[-1]
                y = runner.rows(E.affine, {"x": a.reshape(-1, N).contiguous().numpy()}, N, a=-1.0, b=0.0)
                return done(name, a, y, "neg")
            if name in ("sum", "mean", "amax", "logsumexp", "softmax") and len(args) >= 1 and fp(args[0]) and \
                    args[0].numel() >= min_elems and args[0].dim() >= 1:
                a = args[0]
                dim = kwargs.get("dim", args[1] if len(args) > 1 else None)
                keep = bool(kwargs.get("keepdim", args[2] if len(args) > 2 and name != "softmax" else False))
                extra = set(kwargs) - {"dim", "keepdim", "dtype", "_stacklevel"}
                if isinstance(dim, (tuple, list)) and len(dim) == 1:
                    dim = dim[0]
                if isinstance(dim, int) and not extra and kwargs.get("dtype") in (None, torch.float32):
                    d = dim % a.dim()
                    # the reduced dimension last (a layout move when it is not), rows of it on the VPU
                    x = a.movedim(d, -1).contiguous() if d != a.dim() - 1 else a.contiguous()
                    N = x.shape[-1]
                    if N > 16384:                   # (a row wider than a TMEM tile's: torch's)
                        return func(*args, **kwargs)
                    xm = x.reshape(-1, N).numpy()
                    if name == "softmax":
                        y = runner.rows(E.softmax_rows, {"x": xm}, N)
                        cov.delems["softmax"] += y.size
                        out = torch.from_numpy(y).reshape(x.shape)
                        return out.movedim(-1, d) if d != a.dim() - 1 else out
                    op = {"sum": "sum", "mean": "mean", "amax": "max", "logsumexp": "lse"}[name]
                    y = runner.rows(E.reduce_rows, {"x": xm}, N, out_cols=1, op=op)
                    cov.delems[name] += xm.size
                    out = torch.from_numpy(y).reshape(x.shape[:-1])
                    if keep:
                        out = out.unsqueeze(d)
                    return out
            if name == "argmax" and len(args) >= 1 and fp(args[0]) and args[0].numel() >= min_elems:
                a = args[0]
                dim = kwargs.get("dim", args[1] if len(args) > 1 else None)
                keep = bool(kwargs.get("keepdim", args[2] if len(args) > 2 else False))
                if dim is not None and dim in (-1, a.dim() - 1) and a.shape[-1] < (1 << 24):
                    # the greedy pick on the device (resident.argmax_rows_k: VOP ARGMAX a row; the first maximum, as
                    # torch's): the host reads two words a row, not the row
                    from .resident import argmax_rows_k
                    from .runtime import Input, Output
                    N = a.shape[-1]
                    x = a.reshape(-1, N).contiguous().numpy()
                    M = x.shape[0]
                    y = np.concatenate([runner.run(argmax_rows_k, x=Input(x[i:i + 64]), y=Output((min(64, M - i), 2)),
                                                   rows=tuple(range(min(64, M - i))))
                                        for i in range(0, M, 64)])
                    cov.delems["argmax"] += M * N
                    idx = torch.from_numpy(y[:, 1].astype(np.int64)).reshape(a.shape[:-1])
                    return idx.unsqueeze(-1) if keep else idx
            if name in ("clamp", "clip", "clamp_min", "clamp_max") and len(args) >= 1 and fp(args[0]) and \
                    args[0].numel() >= min_elems:
                lo = kwargs.get("min", args[1] if len(args) > 1 and name != "clamp_max" else None)
                hi = kwargs.get("max", args[2] if len(args) > 2 else (args[1] if name == "clamp_max" and len(args) > 1
                                                                       else None))
                if all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool)) for v in (lo, hi)):
                    a = args[0]
                    N = a.shape[-1]
                    y = runner.rows(E.clamp, {"x": a.reshape(-1, N).contiguous().numpy()}, N,
                                    lo=-3.0e38 if lo is None else float(lo), hi=3.0e38 if hi is None else float(hi))
                    cov.delems["clamp"] += y.size
                    return torch.from_numpy(y).reshape(a.shape)
            op = ops.get(name)
            if op is not None and len(args) == 2 and not kwargs and isinstance(args[0], torch.Tensor) and \
                    isinstance(args[1], torch.Tensor) and fp(args[0]) != fp(args[1]) and \
                    (args[0].dtype in (torch.int64, torch.int32, torch.bool) or
                     args[1].dtype in (torch.int64, torch.int32, torch.bool)):
                # an integer / boolean operand (a 0 / 1 mask times hidden states: MusicGen's encoder rows) as fp32
                args = tuple(t if t.dtype == torch.float32 else t.float() for t in args)
            if op is not None and len(args) == 2 and not kwargs and isinstance(args[0], torch.Tensor) and \
                    isinstance(args[1], torch.Tensor) and args[0].dim() == 0 and fp(args[1]) and \
                    args[0].dtype == torch.float32 and op in ("add", "mul") and name not in inplace:
                args = (args[1], float(args[0]))     # (a 0-d tensor + rows: EnCodec's sum starting at full((), 0))
            if op is not None and len(args) == 2 and not kwargs and isinstance(args[1], torch.Tensor) and \
                    args[1].dim() == 0 and args[1].dtype == torch.float32:
                args = (args[0], float(args[1]))
            if op is not None and len(args) == 2 and not kwargs:
                a, b = args
                num = isinstance(b, (int, float)) and not isinstance(b, bool)
                if num and fp(a) and a.numel() >= min_elems and (op != "div" or b != 0):
                    # (lazily: an eager dict would divide 1.0 by b for an add of 0 -- MusicGen's sum() starts at 0)
                    sc, sh = {"add": lambda: (1.0, b), "sub": lambda: (1.0, -b), "rsub": lambda: (-1.0, b),
                              "mul": lambda: (b, 0.0), "div": lambda: (1.0 / b, 0.0)}[op]()
                    N = a.shape[-1]
                    y = runner.rows(E.affine, {"x": a.reshape(-1, N).contiguous().numpy()}, N,
                                    a=float(sc), b=float(sh))
                    return done(name, a, y, op)
                if op == "rsub" or not (fp(a) and fp(b)):
                    return func(*args, **kwargs)
                if op in ("add", "mul") and name not in inplace and \
                        a.dim() == b.dim() and a.numel() < b.numel():
                    a, b = b, a                          # commutative: the full tensor first
                try:
                    full = torch.broadcast_shapes(a.shape, b.shape)
                except RuntimeError:
                    return func(*args, **kwargs)
                if full != a.shape:
                    if name in inplace:
                        return func(*args, **kwargs)
                    a = a.expand(full).contiguous()      # (a layout move)
                if a.numel() < min_elems:
                    return func(*args, **kwargs)
                N = a.shape[-1]
                A = a.reshape(-1, N).contiguous().numpy()
                if b.shape == a.shape:
                    y = runner.rows(E.binary, {"a": A, "b": b.reshape(-1, N).contiguous()
                                               .numpy()}, N, op=op)
                elif b.numel() == N and b.shape[-1] == N:
                    y = runner.rows(E.binary, {"a": A}, N, {"b": b.reshape(N).contiguous()
                                                            .numpy()}, op=op, brow=True)
                elif b.shape[-1] == 1 and N > 1 and \
                        b.numel() * N == a.numel() and \
                        tuple(b.shape[:-1]) == tuple(a.shape[-b.dim():-1]) == tuple(a.shape[:-1]):
                    y = runner.rows(E.binary, {"a": A, "b": b.reshape(-1, 1).contiguous()
                                               .numpy()}, N, op=op, bcol=True)
                else:                                    # (any other broadcast: materialized)
                    y = runner.rows(E.binary, {"a": A, "b": b.expand(a.shape).reshape(-1, N)
                                               .contiguous().numpy()}, N, op=op)
                return done(name, args[0] if name in inplace else a, y, op)
            return func(*args, **kwargs)
    return Ops()


def to_device(model, runner: Runner, cov: Coverage, select=None, wsplit: bool = False,
              convs: bool = True, rows: bool = False, embeds: bool = False) -> int:
    """Every nn.Linear (and, with convs, every nn.Conv2d the kernel takes, nn.Conv1d and
    nn.ConvTranspose1d) of `model`
    (select(name, module) -> bool, default all) runs on the device; with rows, also its
    activations, LayerNorms and RMSNorms (row_module). Returns the number of modules moved."""
    import torch.nn as nn
    n = 0
    for name, m in model.named_modules():
        if select is not None and not select(name, m):
            continue
        if isinstance(m, nn.Linear):
            m.forward = DeviceLinear(m, runner, cov, name, wsplit)
            n += 1
        elif convs and isinstance(m, nn.Conv2d):
            if m.groups > 1 and m.groups == m.in_channels == m.out_channels:
                m.forward = DeviceDepthwiseConv2d(m, runner, cov, name)
            else:
                m.forward = DeviceConv2d(m, runner, cov, name, wsplit)
            n += 1
        elif embeds and isinstance(m, nn.Embedding) and m.num_embeddings <= DeviceEmbedding.MAX_VOCAB \
                and type(m).forward is nn.Embedding.forward:    # (not a subclass with its own forward:
            #                                                      Whisper's positional embedding takes cache_length)
            m.forward = DeviceEmbedding(m, runner, cov, name, wsplit)
            n += 1
        elif convs and isinstance(m, nn.Conv1d) and m.groups > 1:
            continue          # a depthwise Conv1d is not on a kernel here (LFM's short conv goes through patch_lfm_causal_conv; a call that
            #                   still reaches the host's conv1d is counted there by host_counter)
        elif isinstance(m, nn.LSTM) and not m.bidirectional and not m.proj_size:
            m.forward = DeviceLSTM(m, runner, cov, name, wsplit)
            n += 1
        elif convs and isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
            kind = DeviceConv1d if isinstance(m, nn.Conv1d) else DeviceConvTranspose1d
            m.forward = kind(m, runner, cov, name, wsplit)
            n += 1
        elif rows:
            r = row_module(m, runner, cov, name)
            if r is not None:
                m.forward = r
                n += 1
    return n
