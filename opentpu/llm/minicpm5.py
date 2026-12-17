"""MiniCPM5-MoE (openbmb/MiniCPM5-15B-A2.5B; transformers' native minicpm5_moe, the checkpoint's
own code is not run) on LFM2's MoE engine, as qwen3moe.py does Qwen3-MoE.

The architecture (transformers' modeling_minicpm5_moe.py, read):

  attention  GQA (32 query heads, 2 KV heads of 128 at 15B: a query group of 16, wider than the
             MXU, attended in parts of MCOLS heads), RoPE over the whole head, no q / k norm;
             q_proj [n_q 2d, H] holds each head's query rows and then its gate rows (view
             [n_q, 2d], chunk): the output of every head is times sigmoid(gate x), elementwise
             (lfm2.Spec.gated, the gate rows as self_attn.out_gate.weight)
  MLP        the first `first_k_dense_replace` layers dense SwiGLU (intermediate_size); the
             others a MoE: sigmoid router with the expert-score correction bias (the choice on
             score + bias, DeepSeek-V3), the k best (group-limited when n_group > 1:
             MoESpec.groups), their scores renormalized and times routed_scaling_factor, plus
             a shared expert (n_shared_experts x moe_intermediate_size) added without a gate
             (MoESpec.shared_gate False)
  final      model.norm, an LM head of its own

Names maps LFM2's checkpoint names (what lfm2.Image.build, reference_logits and the expert
server read) to MiniCPM5's; the expert tensors are read without the host cache (Qwen3-MoE's
reason: tens of GB as fp32)."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from . import moe as MO
from .lfm2 import ATTN, Spec


def spec_from_hf(model_dir) -> Spec:
    c = json.loads((Path(model_dir) / "config.json").read_text())
    if c.get("model_type") != "minicpm5_moe":
        raise ValueError(f"not a MiniCPM5-MoE config: {c.get('model_type')}")
    if c.get("use_gated_attention", True) is False:
        raise ValueError("MiniCPM5-MoE without gated attention is not supported")
    if c.get("attention_bias"):
        raise ValueError("MiniCPM5-MoE with attention biases is not supported")
    rs = c.get("rope_scaling") or c.get("rope_parameters") or {}
    if isinstance(rs, dict) and rs.get("rope_type", rs.get("type", "default")) not in ("default", None):
        raise ValueError(f"RoPE type {rs.get('rope_type', rs.get('type'))} is not supported")
    L = c["num_hidden_layers"]
    first = c.get("first_k_dense_replace", 1)
    types = c.get("mlp_layer_types") or ["dense" if i < first else "sparse" for i in range(L)]
    first = types.index("sparse") if "sparse" in types else L
    if types != ["dense"] * first + ["sparse"] * (L - first):
        raise ValueError("MiniCPM5-MoE with dense layers after the first MoE layer is not supported")
    if not c.get("norm_topk_prob", True):
        raise ValueError("MiniCPM5-MoE without norm_topk_prob is not supported")
    ng, tg = c.get("n_group", 1) or 1, c.get("topk_group", 1) or 1
    moe = MO.MoESpec(E=c["n_routed_experts"], k=c["num_experts_per_tok"], ffn=c["moe_intermediate_size"],
                     first=first, rule="sigmoid_bias", norm=True,
                     scale=float(c.get("routed_scaling_factor", 1.0)),
                     shared=c["moe_intermediate_size"] * c.get("n_shared_experts", 1),
                     shared_gate=False, groups=(ng, tg) if ng > 1 else ())
    eos = c.get("eos_token_id", 1)
    theta = (rs.get("rope_theta") if isinstance(rs, dict) else None) or c.get("rope_theta", 1e6)
    return Spec(hidden=c["hidden_size"], kinds=(ATTN,) * L, n_q=c["num_attention_heads"],
                n_kv=c["num_key_value_heads"],
                head_dim=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
                ffn=c["intermediate_size"], vocab=c["vocab_size"], eps=c.get("rms_norm_eps", 1e-6),
                theta=float(theta), tied=bool(c.get("tie_word_embeddings", False)),
                bos=c.get("bos_token_id", 0), eos=tuple(eos) if isinstance(eos, list) else (eos,),
                moe=moe, embed="int8", qk_norm=False, gated=True)


class Names(Mapping):
    """LFM2's names over a MiniCPM5-MoE checkpoint mapping W (qwen3.Weights / LazyWeights or a
    dict): the query and gate halves of q_proj split per head."""

    def __init__(self, W, spec: Spec):
        self.W, self.spec = W, spec

    def _q(self, i: int, half: int) -> np.ndarray:
        s = self.spec
        a = np.asarray(self.W[f"model.layers.{i}.self_attn.q_proj.weight"], np.float32)
        a = a.reshape(s.n_q, 2 * s.head_dim, -1)
        return np.ascontiguousarray(a[:, half * s.head_dim:(half + 1) * s.head_dim].reshape(
            s.n_q * s.head_dim, -1))

    def _src(self, k: str) -> str | None:
        if k == "model.embedding_norm.weight":
            return "model.norm.weight"
        if not k.startswith("model.layers."):
            return k
        parts = k.split(".")
        i, rest = int(parts[2]), ".".join(parts[3:])
        p = f"model.layers.{i}."
        m = {"operator_norm.weight": "input_layernorm.weight",
             "ffn_norm.weight": "post_attention_layernorm.weight",
             "self_attn.k_proj.weight": "self_attn.k_proj.weight",
             "self_attn.v_proj.weight": "self_attn.v_proj.weight",
             "self_attn.out_proj.weight": "self_attn.o_proj.weight",
             "feed_forward.w1.weight": "mlp.gate_proj.weight",
             "feed_forward.w3.weight": "mlp.up_proj.weight",
             "feed_forward.w2.weight": "mlp.down_proj.weight",
             "feed_forward.gate.weight": "mlp.gate.weight",
             "feed_forward.expert_bias": "mlp.gate.e_score_correction_bias",
             "feed_forward.shared.w1.weight": "mlp.shared_experts.gate_proj.weight",
             "feed_forward.shared.w3.weight": "mlp.shared_experts.up_proj.weight",
             "feed_forward.shared.w2.weight": "mlp.shared_experts.down_proj.weight"}
        if rest in m:
            return p + m[rest]
        if rest.startswith("feed_forward.experts."):
            e, w = parts[5], parts[6]
            return p + f"mlp.experts.{e}." + {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}[w] \
                + ".weight"
        return None

    def __getitem__(self, k: str):
        if k.endswith("self_attn.q_proj.weight") or k.endswith("self_attn.out_gate.weight"):
            return self._q(int(k.split(".")[2]), 0 if k.endswith("q_proj.weight") else 1)
        src = self._src(k)
        if src is None:
            raise KeyError(k)
        if ".experts." in src and hasattr(self.W, "_where"):    # uncached (module docstring)
            import torch
            from .qwen3 import finite
            h, kk, rows = self.W._where[src]
            t = h.get_tensor(kk) if rows is None else h.get_slice(kk)[rows[0]:rows[1]]
            return finite(t.to(torch.float32).numpy(), src)
        return self.W[src]

    def __contains__(self, k) -> bool:
        if isinstance(k, str) and (k.endswith("self_attn.q_proj.weight")
                                   or k.endswith("self_attn.out_gate.weight")):
            return k.replace("out_gate", "q_proj") in self.W or \
                f"model.layers.{k.split('.')[2]}.self_attn.q_proj.weight" in self.W
        src = self._src(k) if isinstance(k, str) else None
        return src is not None and src in self.W

    def __iter__(self):
        return iter(())

    def __len__(self) -> int:
        return 0

    def __getattr__(self, n):
        return getattr(self.W, n)


def load_weights(model_dir, spec: Spec | None = None) -> Names:
    from .qwen3 import LazyWeights
    spec = spec or spec_from_hf(model_dir)
    return Names(LazyWeights(model_dir), spec)
