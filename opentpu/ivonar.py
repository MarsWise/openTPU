"""Ivonar Nano (github.com/LuisOezdem/ivonar-inference, Apache-2.0; read-only study): the pieces
the card needs before a graph can be lowered -- the checkpoint's q2_g128 ternary format converted
to the card's TMM GSC format (lossless), and a numpy single-token decode step of its Mamba-3-style
mixer, tested against the runtime's own PyTorch module (tests/test_ivonar.py, IVONAR_SRC).

q2_g128 (their quantization.py): a [N, K] linear is `packed` uint8 [N, ceil(K/4)] -- four codes a
byte, least-significant pair first, code = value + 1 (0 = -1, 1 = 0, 2 = +1, 3 reserved) -- and
`weight_scales` float16 [N, ceil(K/128)], one per row and group of 128 inputs; the activation is
quantized per token to int8 (amax / 127, clamped at 1e-5) inside the linear. The card's TMM GSC is
the same arithmetic: ternary symbols (00 = 0, 01 = +1, 10 = -1) with an fp32 scale per row and
128-input group (quant.pack_ternary_gsc), the activation QACT int8 per row.

Evidence class: SOFTWARE VERIFIED (numpy against torch on random weights). No real checkpoint
has been loaded and nothing here ran on the card or the ISA simulator.
"""
from __future__ import annotations

import numpy as np

from . import quant as Q

GROUP = 128


def unpack_q2g128(packed: np.ndarray, scales: np.ndarray, in_features: int) -> np.ndarray:
    """Dequantized float32 weights [N, K] of a q2_g128 linear (their dequantize_ternary_codes)."""
    p = np.asarray(packed, np.uint8)
    codes = np.stack([p & 3, (p >> 2) & 3, (p >> 4) & 3, (p >> 6) & 3], axis=-1)
    codes = codes.reshape(p.shape[0], -1)[:, :in_features].astype(np.int8)
    if (codes == 3).any():
        raise ValueError("the reserved code 3 in a packed ternary buffer")
    t = codes - 1
    groups = -(-in_features // GROUP)
    s = np.repeat(np.asarray(scales, np.float32), GROUP, axis=1)[:, :in_features]
    assert s.shape[1] == in_features and np.asarray(scales).shape[1] == groups
    return (t.astype(np.float32) * s).astype(np.float32)


def to_gsc(packed: np.ndarray, scales: np.ndarray, in_features: int, D: int = 128):
    """-> (gsc payload, scale bytes, K padded) for TMM GSC: the same weights, the card's symbols.
    K is padded with zero weights to a multiple of 128 (Ivonar's MLA latent 192 -> 256); the
    activation must be zero padded likewise. Lossless: raises if a value is not +-scale / 0."""
    w = unpack_q2g128(packed, scales, in_features)
    kp = -(-in_features // D) * D
    if kp != in_features:
        w = np.pad(w, ((0, 0), (0, kp - in_features)))
    payload, sc = Q.pack_ternary_gsc(w, D)
    return payload, sc, kp


def quantize_act(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Their quantize_activations: x rounded to int8 steps of amax / 127 (per last axis)."""
    x = np.asarray(x, np.float32)
    s = np.maximum(np.abs(x).max(axis=-1, keepdims=True) / 127.0, eps).astype(np.float32)
    return (np.clip(np.rint(x / s), -127, 127) * s).astype(np.float32)


def linear(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """A TernaryLinear: int8-quantized activation times the dequantized weights."""
    return quantize_act(x) @ w.T


def _softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class Mamba:
    """The recurrent mixer's one-token step (their RecurrentMixer._ssd_chunk with one token).

    Per head h, state index s (S = state_dim) and channel d (head_dim): a complex state
    H[h, s, d] and the previous token's force F[h, s, d] = b[s] * u[d] (a trapezoidal rule):
        dt = dt_min + (dt_max - dt_min) * sigmoid(.)          b, c = tanh(.)      (per h, s)
        a  = exp(dt * -softplus(log_decay)) * exp(i dt theta)    (a complex scalar per h, s)
        carry = H + F_prev * dt / 2           (real part)
        y[d]  = sum_s c[s] * Re(a[s] * carry[s, d]) + (sum_s c b dt / 2) * u[d]
        H'    = a * carry + dt / 2 * (b u)    ;  F' = b u
    then y + skip * u, gated by sigmoid(gate), and out_proj. The input path is in_proj
    (value | gate), a causal depthwise conv (width k) + SiLU on value, and bc_dt_proj.
    This is a DIAGONAL recurrence (an elementwise complex multiply-add per state element and a
    reduction over s), not a delta rule: DSTEP (Gated DeltaNet: S = S e + beta (v - S k e) k^T) does
    not compute it."""

    def __init__(self, w_in, w_bcdt, w_out, log_decay, theta, skip, conv_w, conv_b, heads, state,
                 dt_min=1e-3, dt_max=0.1):
        self.w_in, self.w_bcdt, self.w_out = w_in, w_bcdt, w_out
        self.decay = -_softplus(np.asarray(log_decay, np.float32))
        self.theta = np.asarray(theta, np.float32)
        self.skip = np.asarray(skip, np.float32)
        self.cw = np.asarray(conv_w, np.float32)[:, 0, :]          # [H, k]
        self.cb = np.asarray(conv_b, np.float32)
        self.heads, self.S = heads, state
        self.H = w_in.shape[1]
        self.hd = self.H // heads
        self.k = self.cw.shape[1]
        self.dt_min, self.dt_max = dt_min, dt_max

    def initial_state(self):
        return {"ssm": np.zeros((self.heads, self.S, self.hd, 2), np.float32),
                "force": np.zeros((self.heads, self.S, self.hd), np.float32),
                "conv": np.zeros((self.H, self.k - 1), np.float32)}

    def step(self, x, st):
        """x [H] (the normalized hidden of one token) -> (y [H], new state)."""
        vg = linear(x, self.w_in)
        value, gate = vg[:self.H], vg[self.H:]
        pad = np.concatenate([st["conv"], value[:, None]], axis=1)            # [H, k]
        conv = (pad * self.cw).sum(axis=1) + self.cb
        value = conv / (1 + np.exp(-conv))
        nconv = pad[:, 1:]
        u = value.reshape(self.heads, self.hd)
        g = _sigmoid(gate).reshape(self.heads, self.hd)
        bc = linear(x, self.w_bcdt).reshape(self.heads, 3, self.S)
        b, c = np.tanh(bc[:, 0]), np.tanh(bc[:, 1])
        dt = self.dt_min + (self.dt_max - self.dt_min) * _sigmoid(bc[:, 2])
        mag = np.exp(np.clip(dt * self.decay, -60.0, 0.0))
        ar, ai = mag * np.cos(dt * self.theta), mag * np.sin(dt * self.theta)   # [h, S]
        hr, hi = st["ssm"][..., 0], st["ssm"][..., 1]                          # [h, S, d]
        cr = hr + st["force"] * (0.5 * dt)[..., None]
        ci = hi
        y = np.einsum("hs,hsd->hd", c * ar, cr) - np.einsum("hs,hsd->hd", c * ai, ci)
        y = y + (c * b * dt * 0.5).sum(-1)[:, None] * u
        force = b[..., None] * u[:, None, :]
        nr = ar[..., None] * cr - ai[..., None] * ci + (0.5 * dt)[..., None] * force
        ni = ar[..., None] * ci + ai[..., None] * cr
        y = (y + self.skip * u) * g
        out = linear(y.reshape(-1), self.w_out)
        return out.astype(np.float32), {"ssm": np.stack([nr, ni], -1).astype(np.float32),
                                        "force": force.astype(np.float32), "conv": nconv}
