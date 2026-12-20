"""Qwen3.5's text layers over a whole prompt as one resident graph (resident.Graph): the embedding rows written once,
one chained run, the final hidden states (or a readout of the last row) read once. The d3 code-readout encoder
(opentpu/d3.py: vllm-sr/d3-edge, softmax attention NOT causal, the Gated DeltaNet scans causal as always).

tools/d3_card.py ran the same layers through torchdev, a launch per PyTorch op (4 questions in 34 s on 61eee804, the
card busy ~14 % of it). Per layer here:
  x += mixer(RMSNorm(x)) ;  x += down(silu(gate(h)) * up(h)), h = RMSNorm(x)      (Qwen3.5's norms: x * (1 + w))
  linear_attention  in_proj_qkv -> causal depthwise conv (K taps) + SiLU (dwcausal_k) -> q | k | v column views;
                    in_proj_z / b / a; the recurrence (kernels/deltanet.gated_deltanet_seq: gates, L2 norms, the
                    state in DRAM between token chunks); RMSNormGated (per head norm * w * silu(z)); out_proj
  full_attention    q / gate as two linears (q_proj's rows split by head: [q_h | gate_h]), k, v; per head RMSNorm of
                    q and k; partial RoPE (the first rotary_dim of each head: ropep_k); bidirectional attention
                    (resident.Graph.attention, GQA) over the prompt's `nk` keys; * sigmoid(gate); o_proj
Prompts shorter than the graph's L: rows past `nk` are padding the real rows never read (the scans are causal, the
attention sees keys 0 .. nk - 1, the MLPs are per row).

Evidence: ISA SIMULATED (tests/test_qwen35_graph.py: a small random Qwen3.5 vs transformers); through d3_card.py
--graph, PHYSICAL FPGA VERIFIED.
"""
from __future__ import annotations

import numpy as np

from . import language as ol
from . import resident as RS
from .compiler import Affine, Tensor


@ol.jit
def dwcausal_k(x, w, y, L: int, C: int, K: int, act: str = "silu", rows: int = 8, cols: int = 2048):
    """y [L, C] = act(sum_k w[k] * x[t + k]) with x [L + K - 1, C] the input after K - 1 zero rows (a causal
    depthwise convolution, w [K, C] tap-major); blocks of rows x columns that fit TMEM."""
    from .kernels import eltwise as E
    f = E.UNARY[act] if act != "none" else None
    cols = min(cols, C)
    T = ol.empty([rows + K - 1, cols])             # (allocated once: a block's tiles are views of them)
    A = ol.empty([rows, cols])
    Wt = [ol.empty([cols]) for _ in range(K)]
    for c0 in range(0, C, cols):
        cw = min(cols, C - c0)
        wt = [Wt[k][0:cw] for k in range(K)]
        for k in range(K):
            ol.load(w[k, c0:c0 + cw], out=wt[k])
        for r0 in range(0, L, rows):
            n = min(rows, L - r0)
            tv = T[0:n + K - 1, 0:cw]
            ol.load(x[r0:r0 + n + K - 1, c0:c0 + cw], out=tv)
            av = A[0:n, 0:cw]
            av.set(tv[0:n, :] * wt[0][None, :])
            for k in range(1, K):
                av.set(av + tv[k:k + n, :] * wt[k][None, :])
            if f is not None:
                av.set(f(av))
            ol.store(y[r0:r0 + n, c0:c0 + cw], av)


@ol.jit
def ropep_k(x, cos, sin, y, H: int, dh: int, rd: int):
    """Partial rotate-half RoPE: per head of x [L, H * dh] the first rd columns rotated (cos / sin [L, rd / 2]),
    the rest left as they are."""
    L = x.shape[0]
    h2 = rd // 2
    R = max(1, min(L, ol.current().cfg.act_rows))
    t = ol.empty([R, H * dh])
    for r0 in range(0, L, R):
        n = min(R, L - r0)
        v = t[0:n, :]
        ol.load(x[r0:r0 + n, :], out=v)
        c, s = ol.load(cos[r0:r0 + n, :]), ol.load(sin[r0:r0 + n, :])
        for h in range(H):
            x1 = v[:, h * dh:h * dh + h2]
            x2 = v[:, h * dh + h2:h * dh + rd]
            a = x1 * c - x2 * s
            x2.set(x2 * c + x1 * s)
            x1.set(a)
            del a
        ol.store(y[r0:r0 + n, :], v)


def split_q(sd: dict, a: str, H: int, hd: int, d: int):
    """q_proj's rows as (the queries' [H * hd, d], the gates' [H * hd, d]): its output per head is [q_h | gate_h].
    Kept in sd (a + "q_proj.q" / ".gate") so a graph built again reuses the same arrays (Graph.qcache)."""
    if a + "q_proj.q" not in sd:
        qw = np.asarray(sd[a + "q_proj.weight"], np.float32).reshape(H, 2, hd, d)
        sd[a + "q_proj.q"] = np.ascontiguousarray(qw[:, 0].reshape(H * hd, d))
        sd[a + "q_proj.gate"] = np.ascontiguousarray(qw[:, 1].reshape(H * hd, d))
    return sd[a + "q_proj.q"], sd[a + "q_proj.gate"]


def rms(g, x, w, eps, y, name, rows: int = 512):
    """Graph.rms_norm in programs of at most `rows` rows (the rows are independent; one program over d3's 2048 head
    rows was 4738 instructions)."""
    from .kernels import eltwise as E
    wv = g.vec(w)
    for i, r0 in enumerate(range(0, x.L, rows)):
        r1 = min(x.L, r0 + rows)
        g.op(f"{name}.{i}", E.rms_norm, x=x.rows(r0, r1), w=wv, y=y.rows(r0, r1), M=r1 - r0, N=x.C, eps=eps)
    return y


class Encoder:
    """sd: the text model's state dict (HF Qwen3_5TextModel names, `prefix` before "layers."); tc: its config (an
    object or dict with the HF field names). L rows (a prompt of nk <= L tokens), noncausal softmax attention."""

    def __init__(self, cfg, sd: dict, tc, L: int, nk: int | None = None, prefix: str = "", readout=None,
                 wsplit: bool = False, chunk: int | None = None):
        get = (lambda k: tc[k]) if isinstance(tc, dict) else (lambda k: getattr(tc, k))
        nk = L if nk is None else nk

        def w(n):
            return np.asarray(sd[prefix + n], np.float32)
        d, eps = get("hidden_size"), get("rms_norm_eps")
        hd, H, KVH = get("head_dim"), get("num_attention_heads"), get("num_key_value_heads")
        rp = get("rope_parameters") if not isinstance(tc, dict) or "rope_parameters" in tc else {}
        rd = int(hd * rp.get("partial_rotary_factor", 1.0))
        theta = rp.get("rope_theta", 10000.0)
        types = get("layer_types")[:get("num_hidden_layers")]
        HV, HKk = get("linear_num_value_heads"), get("linear_num_key_heads")
        dk, dv, K = get("linear_key_head_dim"), get("linear_value_head_dim"), get("linear_conv_kernel_dim")
        if HV != HKk:
            raise NotImplementedError("Gated DeltaNet with key heads shared by value heads")
        g = RS.Graph(cfg)
        self.g, self.L, self.nk, self.d = g, L, nk, d
        x = g.tensor(L, d)
        hn = g.tensor(L, d)
        t = g.tensor(L, d)
        F = get("intermediate_size")
        fg, fu = g.tensor(L, F), g.tensor(L, F)
        # Gated DeltaNet buffers
        Cc = 2 * HKk * dk + HV * dv
        mx = g.tensor(L, Cc, K - 1)                     # in_proj_qkv's rows after K - 1 zero rows (the conv's
        cq = g.tensor(L, Cc)                            # causal padding; the bottom pad rows unused)
        z, zs, core, nrm = (g.tensor(L, HV * dv) for _ in range(4))
        ab, bb = g.tensor(L, HV), g.tensor(L, HV)
        st0 = g.tensor(HV * dv, dk)
        st1 = g.tensor(HV * dv, dk)
        # attention buffers
        q, gate = g.tensor(L, H * hd), g.tensor(L, H * hd)
        kk, vv = g.tensor(L, KVH * hd), g.tensor(L, KVH * hd)
        o = g.tensor(L, H * hd)
        pos = np.arange(L, dtype=np.float32)[:, None]
        inv = 1.0 / theta ** (np.arange(0, rd, 2, dtype=np.float32) / rd)
        ang = (pos * inv[None, :]).astype(np.float32)
        cs, sn = g.tensor(L, rd // 2), g.tensor(L, rd // 2)
        g.consts += [(cs.addr, np.cos(ang).astype(np.float32)), (sn.addr, np.sin(ang).astype(np.float32))]
        from .kernels.sdpa import kv_words
        kv = g.alloc(4 * kv_words(KVH, L, hd, cfg.D))
        from .kernels.deltanet import gated_deltanet_seq
        self.chunk = chunk
        for i, kind in enumerate(types):
            p = f"layers.{i}."
            rms(g, x, 1.0 + w(p + "input_layernorm.weight"), eps, hn, f"l{i}.ln1")
            if kind == "linear_attention":
                a = p + "linear_attn."
                mxr = RS.DT(mx.addr, L, Cc, mx.pad)
                g.linear(hn, w(a + "in_proj_qkv.weight"), None, y=mxr, name=f"l{i}.qkv", wsplit=wsplit)
                cw = w(a + "conv1d.weight").reshape(Cc, K)
                wt = g.tensor(K, Cc)
                g.consts.append((wt.addr, np.ascontiguousarray(cw.T)))
                xin = Tensor(mx.addr + 4 * ((mx.pad - (K - 1)) * Cc), (L + K - 1, Cc), (Cc, 1))
                g.op(f"l{i}.conv", dwcausal_k, x=xin, w=wt.rows(), y=cq.rows(), L=L, C=Cc, K=K, act="silu")
                g.linear(hn, w(a + "in_proj_z.weight"), None, y=z, name=f"l{i}.z", wsplit=wsplit)
                g.linear(hn, w(a + "in_proj_b.weight"), None, y=bb, name=f"l{i}.b", wsplit=wsplit)
                g.linear(hn, w(a + "in_proj_a.weight"), None, y=ab, name=f"l{i}.a", wsplit=wsplit)
                Al, dtb = g.vec(w(a + "A_log")), g.vec(w(a + "dt_bias"))
                qv = lambda r0, n: Tensor(cq.addr + 4 * r0 * Cc, (n, HKk, dk), (Cc, dk, 1))
                kv_ = lambda r0, n: Tensor(cq.addr + 4 * (r0 * Cc + HKk * dk), (n, HKk, dk), (Cc, dk, 1))
                vv_ = lambda r0, n: Tensor(cq.addr + 4 * (r0 * Cc + 2 * HKk * dk), (n, HV, dv), (Cc, dv, 1))
                stt = lambda s: Tensor(s.addr, (HV, dv, dk), (dv * dk, dk, 1))
                n0 = self.chunk or self._fit_chunk(cfg, gated_deltanet_seq, L, HV, dk, dv, Cc)
                self.chunk = n0
                cur_in = None
                for j, r0 in enumerate(range(0, L, n0)):
                    n = min(n0, L - r0)
                    src, dst = (st0, st1) if j % 2 == 0 else (st1, st0)
                    if j == 0:                          # a zero state at the prompt's start (st0 is never
                        src = self._zero(g, HV * dv, dk)  # written: a const of zeros)
                    g.op(f"l{i}.gdn.{j}", gated_deltanet_seq, state=stt(src), q=qv(r0, n), k=kv_(r0, n),
                         v=vv_(r0, n), a=Tensor(ab.addr + 4 * r0 * HV, (n, HV), (HV, 1)),
                         b=Tensor(bb.addr + 4 * r0 * HV, (n, HV), (HV, 1)), A_log=Al, dt_bias=dtb,
                         state_out=stt(dst), y=Tensor(core.addr + 4 * r0 * HV * dv, (n, HV, dv), (HV * dv, dv, 1)))
                    cur_in = dst
                rms(g, RS.DT(core.addr, L * HV, dv), w(a + "norm.weight"), eps, RS.DT(nrm.addr, L * HV, dv),
                    f"l{i}.gnorm")
                g.unary(z, "silu", y=zs, name=f"l{i}.zsilu")
                g.mul(nrm, zs, y=nrm, name=f"l{i}.gate")
                g.linear(nrm, w(a + "out_proj.weight"), None, y=t, name=f"l{i}.out", wsplit=wsplit)
            else:
                a = p + "self_attn."
                qo, go = split_q(sd, prefix + a, H, hd, d)
                g.linear(hn, qo, None, y=q, name=f"l{i}.q", wsplit=wsplit)
                g.linear(hn, go, None, y=gate, name=f"l{i}.gate_proj", wsplit=wsplit)
                g.linear(hn, w(a + "k_proj.weight"), None, y=kk, name=f"l{i}.k", wsplit=wsplit)
                g.linear(hn, w(a + "v_proj.weight"), None, y=vv, name=f"l{i}.v", wsplit=wsplit)
                rms(g, RS.DT(q.addr, L * H, hd), 1.0 + w(a + "q_norm.weight"), eps, RS.DT(q.addr, L * H, hd),
                    f"l{i}.qn")
                rms(g, RS.DT(kk.addr, L * KVH, hd), 1.0 + w(a + "k_norm.weight"), eps, RS.DT(kk.addr, L * KVH, hd),
                    f"l{i}.kn")
                for nm, tt, hh in (("qr", q, H), ("kr", kk, KVH)):
                    g.op(f"l{i}.{nm}", ropep_k, x=tt.rows(), cos=cs.rows(), sin=sn.rows(), y=tt.rows(), H=hh, dh=hd,
                         rd=rd)
                g.attention(q, kk, vv, H=H, KVH=KVH, dh=hd, groups=[(0, L, nk)], scale=hd ** -0.5, o=o,
                            name=f"l{i}.attn", kv_at=kv)
                g.unary(gate, "sigmoid", y=gate, name=f"l{i}.sig")
                g.mul(o, gate, y=o, name=f"l{i}.og")
                g.linear(o, w(a + "o_proj.weight"), None, y=t, name=f"l{i}.o", wsplit=wsplit)
            g.add(x, t, y=x, name=f"l{i}.res1")
            m = p + "mlp."
            rms(g, x, 1.0 + w(p + "post_attention_layernorm.weight"), eps, hn, f"l{i}.ln2")
            g.linear(hn, w(m + "gate_proj.weight"), None, y=fg, act="silu", name=f"l{i}.gp", wsplit=wsplit)
            g.linear(hn, w(m + "up_proj.weight"), None, y=fu, name=f"l{i}.up", wsplit=wsplit)
            g.mul(fg, fu, y=fg, name=f"l{i}.gu")
            g.linear(fg, w(m + "down_proj.weight"), None, y=t, name=f"l{i}.down", wsplit=wsplit)
            g.add(x, t, y=x, name=f"l{i}.res2")
        self.out = rms(g, x, 1.0 + w("norm.weight"), eps, hn, "norm")
        self.logits = None
        if readout is not None:
            last = RS.DT(hn.addr + 4 * (nk - 1) * d, 1, d)
            self.logits = g.linear(last, np.asarray(readout, np.float32), None, name="readout", wsplit=wsplit)
        self.x = x
        if g.top > cfg.DRAM_BYTES:
            raise MemoryError(f"Qwen3.5 graph: {g.top / 2**20:.0f} MiB, DRAM {cfg.DRAM_BYTES / 2**20:.0f} MiB")

    _zeros = None

    def _zero(self, g, rows, cols):
        if self._zeros is None:
            self._zeros = g.tensor(rows, cols)          # (an image's buffers start zero: never written)
        return self._zeros

    @staticmethod
    def _fit_chunk(cfg, kern, L, H, dk, dv, C):
        """Tokens a gated_deltanet_seq program takes (its length grows with them): halved until it fits IMEM."""
        from .runtime import compile_kernel
        n = min(L, 64)
        while n > 1:
            args = dict(state=Tensor(0, (H, dv, dk), (dv * dk, dk, 1)), q=Tensor(0, (n, H, dk), (C, dk, 1)),
                        k=Tensor(0, (n, H, dk), (C, dk, 1)), v=Tensor(0, (n, H, dv), (C, dv, 1)),
                        a=Tensor(0, (n, H), (H, 1)), b=Tensor(0, (n, H), (H, 1)), A_log=Tensor(0, (H,), (1,)),
                        dt_bias=Tensor(0, (H,), (1,)), state_out=Tensor(0, (H, dv, dk), (dv * dk, dk, 1)),
                        y=Tensor(0, (n, H, dv), (H * dv, dv, 1)))
            try:
                comp, _ = compile_kernel(kern, cfg, **args)
                if len(comp.programs[0]) <= cfg.IMEM_WORDS // 8:
                    return n
            except ol.CompileError:
                pass
            n //= 2
        return 1

    def put(self, img: np.ndarray, emb: np.ndarray) -> None:
        """emb [n, d] the prompt's embedding rows (n <= L; the rest stay zero)."""
        f = img.view(np.float32)
        e = np.asarray(emb, np.float32)
        f[self.x.addr // 4:self.x.addr // 4 + e.size] = e.reshape(-1)

    def read(self, img: np.ndarray) -> np.ndarray:
        return self.g.read(img, self.out)
