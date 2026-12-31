"""Row-wise elementwise and normalization kernels for models run layer by layer on the device
(opentpu/torchdev.py): the work a PyTorch graph does between its matmuls -- activations, the
products and sums of two tensors, LayerNorm and RMSNorm over the last dimension. Each takes
[M, N] fp32 rows (a tensor's leading dimensions flattened) and runs on the VPU, a tile of rows
at a time; the activations use the table functions (TFN) on a target that has them
(kernels/lib.py), and GELU's erf form only there.
"""
from __future__ import annotations

from .. import language as ol
from . import lib
from .vit import layernorm_

UNARY = {
    "silu": lib.silu, "sigmoid": lib.sigmoid, "tanh": lib.tanh, "gelu": lib.gelu,
    "gelu_tanh": lib.gelu_tanh, "relu": lambda x: ol.maximum(x, 0.0), "mish": lib.mish,
    "sin": lambda x: ol.tfn("sin", x), "cos": lambda x: ol.tfn("cos", x),
    "quick_gelu": lambda x: x * lib.sigmoid(x * 1.702),     # (CLIP's)
    "exp": lambda x: ol.exp2(x * 1.4426950408889634),       # e^x = 2^(x log2 e)
    "elu": lambda x: ol.maximum(x, 0.0) + ol.exp2(ol.minimum(x, 0.0) * 1.4426950408889634) - 1.0,
    "log": lambda x: ol.log2(x) * 0.6931471805599453,       # ln x = log2(x) ln 2
    "rsqrt": lambda x: ol.rsqrt(x),
    "sqrt": lambda x: x * ol.rsqrt(ol.maximum(x, 1e-30)),   # (sqrt 0 = 0)
    "neg": lambda x: x * -1.0,
}
BINARY = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b,
          "div": lambda a, b: a * ol.recip(b)}


# Tiles a loop alternates between: the next tile's load (DMA) can run while this one is computed
# (VPU) and stored -- with one tile the load waits for the store (write after read).
PING = 2


def rows_ping(N: int, tiles: int, M: int, reserve_vectors: int = 4,
              extra: int = 0) -> tuple[int, int]:
    """(rows a tile, tiles to alternate): PING sets of `tiles` when they fit TMEM and the loop has
    more than one block, else one set (rows_a_tile's). `extra`: [R, N] temporaries the block's
    work holds besides its tiles, once whatever the sets (a TFN's result: with one set it fit the
    room rows_a_tile leaves, two sets of [16, 2816] and the temporary did not -- LFM3-Omni's SiLU,
    2026-12-31)."""
    R1 = rows_a_tile(N, tiles, reserve_vectors)
    if M <= R1 or PING == 1:
        return R1, 1
    try:
        return rows_a_tile(N, tiles * PING + extra, reserve_vectors), PING
    except ol.CompileError:
        return R1, 1


def rows_a_tile(N: int, tiles: int, reserve_vectors: int = 4) -> int:
    """Rows a tile so that `tiles` [R, N] tiles and a few [N] vectors fit TMEM (ACT_ROWS at
    most: the VPU's row block)."""
    room = ol.tmem_words() - reserve_vectors * N - 2048
    R = min(ol.current().cfg.act_rows, room // (tiles * N))
    # TMEM allocation is aligned: with a few words live the largest free gap can be half of TMEM, and a tile with its spare words must
    # fit it (a [16, 4096] tile of 65536 + 32 words did not fit a 65536-word gap: the LFM3 projector's GELU).
    R = min(R, max(1, (ol.tmem_words() // 2 - 512) // N))
    # Next-fit placement leaves a live few-word buffer between the tiles: all of them within 3/4 of TMEM (three [R, 2816] tiles of 126.7k
    # words of 131072 -- the LFM3 depth decoder's binary multiply -- did not fit).
    R = min(R, max(1, (3 * ol.tmem_words() // 4 - 2048) // (tiles * N)))
    if R < 1:
        raise ol.CompileError(f"eltwise: rows of {N} words do not fit TMEM ({ol.tmem_words()})")
    return R


def stream_rows(x, M: int, N: int, tiles: int, body, reserve_vectors: int = 4, row0: int = 0):
    """Rows row0 .. row0 + M - 1 of x [*, N] through TMEM a block at a time, software-pipelined:
    block i+1's load is issued before body(v, m0, n) computes and stores block i (the DMA starts
    LD / ST in program order, so a load placed after a store waits for the VPU work the store
    waits for). Blocks alternate between PING dense tile sets when they fit TMEM. `tiles`: the
    [R, N] tiles a block needs live (rows_a_tile's count); body stores its own result."""
    R, ping = rows_ping(N, tiles, M, reserve_vectors)
    ts = [ol.empty([R, N], dense=True) for _ in range(ping)]
    blocks = [(m0, min(R, M - m0)) for m0 in range(0, M, R)]

    def view(i):
        return ts[i % ping][0:blocks[i][1], :]

    ol.load(x[row0:row0 + blocks[0][1], :], out=view(0))
    for i, (m0, n) in enumerate(blocks):
        v = view(i)
        if i + 1 < len(blocks):
            m1, n1 = blocks[i + 1]
            ol.load(x[row0 + m1:row0 + m1 + n1, :], out=view(i + 1))
        body(v, m0, n)


@ol.jit
def unary(x, y, M: int, N: int, fn: str):
    """y [M, N] = fn(x)."""
    f = UNARY[fn]
    k = 3 if fn in ("elu",) else 1                     # (ELU's max / exp2 / min live together)
    R, ping = rows_ping(N, k, M, extra=1)           # (f's result before v.set copies it)
    ts = [ol.empty([R, N], dense=True) for _ in range(ping)]
    blocks = [(m0, min(R, M - m0)) for m0 in range(0, M, R)]

    def view(i):
        m0, n = blocks[i]
        return ts[i % len(ts)][0:n, :]

    ol.load(x[0:blocks[0][1], :], out=view(0))
    for i, (m0, n) in enumerate(blocks):
        v = view(i)
        if i + 1 < len(blocks):          # the next block's load before this one's store (the DMA runs in order)
            m1, n1 = blocks[i + 1]
            ol.load(x[m1:m1 + n1, :], out=view(i + 1))
        v.set(f(v))
        ol.store(y[m0:m0 + n, :], v)


@ol.jit
def binary(a, b, y, M: int, N: int, op: str, brow: bool = False, bcol: bool = False):
    """y [M, N] = a op b; b [M, N], or [N] broadcast over the rows (brow), or [M, 1] one value
    a row broadcast over its columns (bcol: FiLM's per-channel scale and shift)."""
    f = BINARY[op]
    inv = op == "div"                        # a / b: a * (1 / b), the reciprocal of b first
    if inv:
        f = BINARY["mul"]
    # Both inputs and the result of f(va, vb) are live before va.set copies it.
    # Reserving only two tiles exhausts TMEM for wide rows, e.g. SmolVLA base.
    R, ping = rows_ping(N, 3, M, reserve_vectors=1 if brow else 0)
    tas = [ol.empty([R, N], dense=True) for _ in range(ping)]
    if brow:
        bv = ol.load(b)
        if inv:
            bv = ol.recip(bv)
    else:
        tbs = [ol.empty([R, N], dense=True) for _ in range(ping)]
    blocks = [(m0, min(R, M - m0)) for m0 in range(0, M, R)]

    def fetch(i):
        """Block i's loads; its views."""
        m0, n = blocks[i]
        va = tas[i % ping][0:n, :]
        ol.load(a[m0:m0 + n, :], out=va)
        vb = None
        if bcol:
            vb = tbs[i % ping][0:n, 0:1]
            ol.load(b[m0:m0 + n, :], out=vb)
        elif not brow:
            vb = tbs[i % ping][0:n, :]
            ol.load(b[m0:m0 + n, :], out=vb)
        return va, vb

    nxt = fetch(0)
    for i, (m0, n) in enumerate(blocks):
        va, vb = nxt
        if i + 1 < len(blocks):          # the next block's loads before this one's store (the DMA runs in order)
            nxt = fetch(i + 1)
        if brow:
            va.set(f(va, bv[None, :]))
        elif bcol:
            col = ol.sum(vb, axis=1)
            va.set(f(va, (ol.recip(col) if inv else col)[:, None]))
        else:
            va.set(f(va, ol.recip(vb) if inv else vb))
        ol.store(y[m0:m0 + n, :], va)


@ol.jit
def layer_norm(x, w, b, y, M: int, N: int, eps: float):
    """y [M, N] = LayerNorm over N with gain w and bias b ([N]): torch's two passes (the mean,
    then the centered variance)."""
    wv, bv = ol.load(w), ol.load(b)
    if ol.has_aff() and M > 1:             # G and H laid out for VOP AFF once (one row:
        wv, bv = ol.aff_params(wv, bv), None   # MUL + MAC is as fast as the layout's copies)

    def body(v, m0, n):
        layernorm_(v, wv, bv, eps)
        ol.store(y[m0:m0 + n, :], v)
    stream_rows(x, M, N, 2, body)


@ol.jit
def rms_norm(x, w, y, M: int, N: int, eps: float):
    """y [M, N] = x / sqrt(mean(x^2) + eps) * w ([N])."""
    wv = ol.load(w)

    def body(v, m0, n):
        if ol.has_aff():                   # in place: x r w in one pass (VOP AFF)
            r = ol.rsqrt(ol.sum(v * v, axis=1) * (1.0 / N) + eps)
            ol.aff(v, r, wv, out=v)
        else:
            v.set(lib.rmsnorm(v, wv, eps))
        ol.store(y[m0:m0 + n, :], v)
    stream_rows(x, M, N, 2, body)


@ol.jit
def group_norm(x, w, b, y, M: int, N: int, G: int, eps: float):
    """nn.GroupNorm's normalization: x [M, N] rows are the (sample, group) pairs in group-major
    order (rows g*B .. g*B + B - 1 are group g's, B = M / G), N = (C / G) * spatial elements;
    w, b [G, N] the per-element gain and bias of each group's channels (the channel's value
    repeated over its spatial positions). Mean, then the centered variance (torch's), as
    LayerNorm over each row."""
    B = M // G
    for g in range(G):
        wv, bv = ol.load(w[g:g + 1, :]), ol.load(b[g:g + 1, :])

        def body(v, m0, n, g=g, wv=wv, bv=bv):
            layernorm_(v, wv[0, :], bv[0, :], eps)
            ol.store(y[g * B + m0:g * B + m0 + n, :], v)
        stream_rows(x, B, N, 2, body, reserve_vectors=2, row0=g * B)


@ol.jit
def softmax_xy(x, px, py, y, M: int, N: int):
    """Spatial soft-argmax (LeRobot SpatialSoftmax): per row the softmax over its N positions,
    then the expected coordinates y [M, 2] = (sum p * px, sum p * py) with px, py [N]."""
    R = rows_a_tile(N, 3, reserve_vectors=2)
    xv, yv = ol.load(px), ol.load(py)
    t = ol.empty([R, N], dense=True)
    o = ol.empty([R, 2])
    for m0 in range(0, M, R):
        n = min(R, M - m0)
        v = t[0:n, :]
        ol.load(x[m0:m0 + n, :], out=v)
        mx = ol.max(v, axis=1)
        v.set(ol.exp2((v - mx[:, None]) * ol.LOG2E))
        r = ol.recip(ol.sum(v, axis=1))
        ov = o[0:n, :]
        ov[:, 0:1].set((ol.sum(v * xv[None, :], axis=1) * r)[:, None])
        ov[:, 1:2].set((ol.sum(v * yv[None, :], axis=1) * r)[:, None])
        ol.store(y[m0:m0 + n, :], ov)


@ol.jit
def softmax(x, y, M: int, N: int):
    """y [M, N] = softmax over each row of x (an attention's scores, a classifier's logits): the
    row maximum subtracted, exp2 on the VPU, the sum's reciprocal."""
    R, ping = rows_ping(N, 2, M)
    ts = [ol.empty([R, N], dense=True) for _ in range(ping)]
    blocks = [(m0, min(R, M - m0)) for m0 in range(0, M, R)]

    def view(i):
        return ts[i % ping][0:blocks[i][1], :]

    ol.load(x[0:blocks[0][1], :], out=view(0))
    for i, (m0, n) in enumerate(blocks):
        v = view(i)
        if i + 1 < len(blocks):          # the next block's load before this one's store
            m1, n1 = blocks[i + 1]
            ol.load(x[m1:m1 + n1, :], out=view(i + 1))
        mx = ol.max(v, axis=1)
        v.set(ol.exp2((v - mx[:, None]) * ol.LOG2E))
        r = ol.recip(ol.sum(v, axis=1))
        v.set(v * r[:, None])
        ol.store(y[m0:m0 + n, :], v)


@ol.jit
def row_mean(x, y, M: int, N: int):
    """y [M, 1] = the mean of each row of x [M, N] (a global average pool's channels)."""
    def body(v, m0, n):
        ol.store(y[m0:m0 + n, :], (ol.sum(v, axis=1) * (1.0 / N))[:, None])
    stream_rows(x, M, N, 2, body, reserve_vectors=5)


@ol.jit
def row_max(x, y, M: int, N: int):
    """y [M, 1] = the maximum of each row of x [M, N] (a max-pool's windows)."""
    def body(v, m0, n):
        ol.store(y[m0:m0 + n, :], ol.max(v, axis=1)[:, None])
    stream_rows(x, M, N, 2, body, reserve_vectors=5)


@ol.jit
def sincos_embed(x, f, y, M: int, N: int):
    """y [M, N] = [sin(x f), cos(x f)]: x [M, 1] (timesteps), f [N / 2] the frequencies (the
    sinusoidal timestep embedding). The table functions' sin / cos (Config.TFN)."""
    H = N // 2
    R = rows_a_tile(N, 4, reserve_vectors=1)
    fv = ol.load(f)
    tx = ol.empty([R, 1])
    ff = ol.zeros([R, H])
    ff.set(ff + fv[None, :])                 # the frequencies in every row
    t = ol.empty([R, H])
    o = ol.empty([R, N], dense=True)
    for m0 in range(0, M, R):
        n = min(R, M - m0)
        xv = tx[0:n, :]
        ol.load(x[m0:m0 + n, :], out=xv)
        a = t[0:n, :]
        a.set(ff[0:n, :] * ol.sum(xv, axis=1)[:, None])
        ov = o[0:n, :]
        ov[:, 0:H].set(ol.tfn("sin", a))
        ov[:, H:N].set(ol.tfn("cos", a))
        ol.store(y[m0:m0 + n, :], ov)


@ol.jit
def affine(x, y, M: int, N: int, a: float, b: float):
    """y [M, N] = x * a + b (a tensor's product, sum or difference with a number)."""
    def body(v, m0, n):
        if a == 1.0:
            v.set(v + b)
        elif b == 0.0:
            v.set(v * a)
        else:
            v.set(v * a + b)
        ol.store(y[m0:m0 + n, :], v)
    stream_rows(x, M, N, 2, body)


@ol.jit
def scalar_fn(x, y, M: int, N: int, fn: str, c: float):
    """y [M, N] = a function of x and the number c: rdiv c / x, rpow c ** x (c > 0, as
    2^(x log2 c)), sq x^2, sqrt, rsqrt, recip."""
    import math

    def body(v, m0, n):
        if fn == "rdiv":
            v.set(ol.recip(v) * c)
        elif fn == "rpow":
            v.set(ol.exp2(v * math.log2(c)))
        elif fn == "sq":
            v.set(v * v)
        elif fn == "sqrt":
            v.set(v * ol.rsqrt(v))
        elif fn == "rsqrt":
            v.set(ol.rsqrt(v))
        else:
            v.set(ol.recip(v))
        ol.store(y[m0:m0 + n, :], v)
    stream_rows(x, M, N, 2, body)


@ol.jit
def topk_rows(x, io, y, M: int, N: int, K: int):
    """y [M * K, 2] = per row of x [M, N] its K largest (value, index) pairs, the largest first and
    the lower index first among equal values (ONNX TopK, sorted): K rounds of ARGMAX (the first
    maximum of the row) and a mask of that one element (io [N] = 0 .. N - 1; the picked element
    is set to -3e38 by value * (1 - hit) + hit * -3e38, hit = io == index). io: [1, N]. Needs Config.VCMP."""
    t = ol.empty([1, N])
    iov = ol.load(io)
    for m in range(M):
        ol.load(x[m:m + 1, :], out=t)
        for k in range(K):
            p = ol.current().argmax(t)                    # [2]: the value and its index
            ol.store(y[m * K + k:m * K + k + 1, :], p)
            hit = ol.equal(iov, p[1:2][:, None])          # 1 at the picked column
            t.set(t * (hit * -1.0 + 1.0) + hit * -3.0e38)


@ol.jit
def reduce_rows(x, y, M: int, N: int, op: str):
    """y [M, 1] = a reduction of each row of x [M, N]: "sum", "mean", "max" or "lse" (log-sum-exp, max-shifted)."""
    def body(v, m0, n):
        if op == "max":
            r = ol.max(v, axis=1)
        elif op == "lse":
            mx = ol.max(v, axis=1)
            v.set(ol.exp2((v - mx[:, None]) * ol.LOG2E))
            r = mx + ol.log2(ol.sum(v, axis=1)) * ol.LN2
        else:
            r = ol.sum(v, axis=1)
            if op == "mean":
                r = r * (1.0 / N)
        ol.store(y[m0:m0 + n, :], r[:, None])
    stream_rows(x, M, N, 2, body)


@ol.jit
def softmax_rows(x, y, M: int, N: int):
    """y = softmax(x) over each row of x [M, N] (max-shifted)."""
    def body(v, m0, n):
        mx = ol.max(v, axis=1)
        v.set(ol.exp2((v - mx[:, None]) * ol.LOG2E))
        v.set(v * ol.recip(ol.sum(v, axis=1))[:, None])
        ol.store(y[m0:m0 + n, :], v)
    stream_rows(x, M, N, 2, body)


@ol.jit
def clamp(x, y, M: int, N: int, lo: float, hi: float):
    """y = min(max(x, lo), hi) row by row."""
    def body(v, m0, n):
        v.set(ol.minimum(ol.maximum(v, lo), hi))
        ol.store(y[m0:m0 + n, :], v)
    stream_rows(x, M, N, 2, body)