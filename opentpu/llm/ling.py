"""Ling 2.0 (inclusionAI Ling-mini-2.0, model_type bailing_moe, BailingMoeV2ForCausalLM) on LFM2's MoE
engine. transformers has no native class for it: the architecture below is read from the checkpoint's
modeling_bailing_moe_v2.py (read, never executed; trust_remote_code is not used), revision a810f641:

  attention  query_key_value [(n_q + 2 n_kv) d, H] (the query rows, then the keys', then the values');
             per-head RMSNorm of q and k (query_layernorm, key_layernorm; use_qk_norm) before RoPE;
             RoPE on the first partial_rotary_factor * d dimensions with that width's frequencies
             (rotate_half within them, the rest passed: lfm2.Spec.rotary); dense = the output projection
  MLP        the first `first_k_dense_replace` layers dense SwiGLU; the others: a sigmoid router on fp32
             logits, the choice on score + expert_bias limited to the topk_group best of n_group groups
             (a group's score its two best; the others -inf: MoESpec.group_fill), the k best's scores
             renormalized (+1e-20) and times routed_scaling_factor; plus the shared expert(s) without a
             gate (num_shared_experts x moe_intermediate_size)
  final      model.norm, lm_head (untied); embeddings model.word_embeddings
Refused: attention biases (use_bias / use_qkv_bias), no qk norm, the MTP layers (num_nextn_predict_layers),
dense layers after the first MoE layer, RoPE scaling."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from . import moe as MO
from .lfm2 import ATTN, Spec


def spec_from_hf(model_dir) -> Spec:
    c = json.loads((Path(model_dir) / "config.json").read_text())
    if c.get("model_type") != "bailing_moe":
        raise ValueError(f"not a Ling 2.0 (bailing_moe) config: {c.get('model_type')}")
    if c.get("use_bias") or c.get("use_qkv_bias"):
        raise ValueError("Ling with attention biases is not supported")
    if not c.get("use_qk_norm", False):
        raise ValueError("Ling without q / k norms is not supported")
    if c.get("num_nextn_predict_layers"):
        raise ValueError("Ling's MTP layers are not supported")
    if c.get("rope_scaling"):
        raise ValueError(f"RoPE scaling {c['rope_scaling']} is not supported")
    if c.get("score_function", "sigmoid") != "sigmoid" or not c.get("moe_router_enable_expert_bias", True):
        raise ValueError("Ling: a sigmoid router with the expert bias only")
    if not c.get("norm_topk_prob", True):
        raise ValueError("Ling without norm_topk_prob is not supported")
    d = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    rot = int(d * c.get("partial_rotary_factor", 1.0))
    if rot % 2 or rot > d:
        raise ValueError(f"partial rotary width {rot}")
    ng, tg = c.get("n_group", 1) or 1, c.get("topk_group", 1) or 1
    moe = MO.MoESpec(E=c["num_experts"], k=c["num_experts_per_tok"], ffn=c["moe_intermediate_size"],
                     first=c.get("first_k_dense_replace", 0), rule="sigmoid_bias", norm=True,
                     scale=float(c.get("routed_scaling_factor", 1.0)),
                     shared=c["moe_intermediate_size"] * (c.get("num_shared_experts") or 0),
                     shared_gate=False, groups=(ng, tg) if ng > 1 else (), group_fill=-1.0)
    eos = c.get("eos_token_id", 1)
    return Spec(hidden=c["hidden_size"], kinds=(ATTN,) * c["num_hidden_layers"],
                n_q=c["num_attention_heads"], n_kv=c["num_key_value_heads"], head_dim=d,
                ffn=c["intermediate_size"], vocab=c["vocab_size"], eps=c.get("rms_norm_eps", 1e-6),
                theta=float(c.get("rope_theta", 1e4)), tied=bool(c.get("tie_word_embeddings", False)),
                bos=c.get("bos_token_id", 0) or 0, eos=tuple(eos) if isinstance(eos, list) else (eos,),
                moe=moe, embed="int8", qk_norm=True, rotary=0 if rot == d else rot)


class Names(Mapping):
    """LFM2's names over a Ling 2.0 checkpoint mapping W: query_key_value split into q / k / v."""

    def __init__(self, W, spec: Spec):
        self.W, self.spec = W, spec

    def _qkv(self, i: int, part: int) -> np.ndarray:
        s = self.spec
        a = np.asarray(self.W[f"model.layers.{i}.attention.query_key_value.weight"], np.float32)
        q, k = s.n_q * s.head_dim, s.n_kv * s.head_dim
        lo, hi = [(0, q), (q, q + k), (q + k, q + 2 * k)][part]
        return np.ascontiguousarray(a[lo:hi])

    QKV = {"self_attn.q_proj.weight": 0, "self_attn.k_proj.weight": 1, "self_attn.v_proj.weight": 2}

    def _src(self, k: str) -> str | None:
        if k == "model.embedding_norm.weight":
            return "model.norm.weight"
        if k == "model.embed_tokens.weight":
            return "model.word_embeddings.weight"
        if not k.startswith("model.layers."):
            return k
        parts = k.split(".")
        i, rest = int(parts[2]), ".".join(parts[3:])
        p = f"model.layers.{i}."
        m = {"operator_norm.weight": "input_layernorm.weight",
             "ffn_norm.weight": "post_attention_layernorm.weight",
             "self_attn.q_layernorm.weight": "attention.query_layernorm.weight",
             "self_attn.k_layernorm.weight": "attention.key_layernorm.weight",
             "self_attn.out_proj.weight": "attention.dense.weight",
             "feed_forward.w1.weight": "mlp.gate_proj.weight",
             "feed_forward.w3.weight": "mlp.up_proj.weight",
             "feed_forward.w2.weight": "mlp.down_proj.weight",
             "feed_forward.gate.weight": "mlp.gate.weight",
             "feed_forward.expert_bias": "mlp.gate.expert_bias",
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
        for n, part in self.QKV.items():
            if k.endswith(n) and k.startswith("model.layers."):
                return self._qkv(int(k.split(".")[2]), part)
        src = self._src(k)
        if src is None:
            raise KeyError(k)
        if ".experts." in src and ".shared_experts." not in src and hasattr(self.W, "_where"):
            import torch
            from .qwen3 import finite
            h, kk, rows = self.W._where[src]
            t = h.get_tensor(kk) if rows is None else h.get_slice(kk)[rows[0]:rows[1]]
            return finite(t.to(torch.float32).numpy(), src)
        return self.W[src]

    def __contains__(self, k) -> bool:
        if not isinstance(k, str):
            return False
        for n in self.QKV:
            if k.endswith(n) and k.startswith("model.layers."):
                return f"model.layers.{k.split('.')[2]}.attention.query_key_value.weight" in self.W
        src = self._src(k)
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
