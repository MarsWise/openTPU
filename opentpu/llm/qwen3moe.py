"""Qwen3-MoE (model_type "qwen3_moe": Qwen3-30B-A3B, Qwen3-Coder-30B-A3B) on the LFM2 engine.

A Qwen3-MoE decoder is LFM2-MoE's attention layers only: per layer an RMSNorm, GQA attention
with a per-head RMSNorm of q and k (q_norm / k_norm) before a full RoPE, an RMSNorm and a routed
SwiGLU mixture of experts. Its router is the softmax one (moe.MoESpec rule "softmax": the k
largest logits' softmax, which is Hugging Face's softmax over all experts renormalized over the
chosen k when norm_topk_prob), no shared expert, no expert bias. So the model is an lfm2.Spec
whose kinds are all ATTN, and its checkpoint is read under LFM2's tensor names (Names). The
experts beyond the card's DRAM stream from the pool as LFM2.5-8B-A1B's do (moe.py, path (a)).

Refused (not silently approximated): norm_topk_prob false, dense MLP layers (mlp_only_layers,
decoder_sparse_step != 1), sliding windows, attention biases, RoPE scaling other than none."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np

MODEL_TYPE = "qwen3_moe"

# LFM2 name suffix (after model.layers.<i>.) -> Qwen3-MoE's
_LAYER = {"operator_norm.weight": "input_layernorm.weight",
          "ffn_norm.weight": "post_attention_layernorm.weight",
          "self_attn.q_layernorm.weight": "self_attn.q_norm.weight",
          "self_attn.k_layernorm.weight": "self_attn.k_norm.weight",
          "self_attn.out_proj.weight": "self_attn.o_proj.weight",
          "feed_forward.gate.weight": "mlp.gate.weight"}
_EXPERT = {"w1.weight": "gate_proj.weight", "w3.weight": "up_proj.weight",
           "w2.weight": "down_proj.weight"}
_TOP = {"model.embedding_norm.weight": "model.norm.weight"}


def spec_from_hf(model_dir):
    """The lfm2.Spec of a Qwen3-MoE checkpoint folder's config.json."""
    from . import lfm2 as L
    from . import moe as MO
    from . import formats as FM
    from . import rope_parameters
    c = json.loads((Path(model_dir) / "config.json").read_text())
    if c.get("model_type") != MODEL_TYPE:
        raise ValueError(f"{model_dir}: not a Qwen3-MoE checkpoint ({c.get('model_type')!r})")
    if not c.get("norm_topk_prob", False):
        raise ValueError("Qwen3-MoE with norm_topk_prob false (a softmax over all experts, not "
                         "renormalized) is not supported")
    if c.get("mlp_only_layers") or c.get("decoder_sparse_step", 1) != 1:
        raise ValueError("Qwen3-MoE with dense MLP layers (mlp_only_layers / "
                         "decoder_sparse_step) is not supported")
    if c.get("use_sliding_window"):
        raise ValueError("Qwen3-MoE sliding-window attention is not supported")
    if c.get("attention_bias"):
        raise ValueError("Qwen3-MoE attention biases are not supported")
    rope = rope_parameters(c, model_dir)
    eos = c.get("eos_token_id", 151645)
    g = Path(model_dir) / "generation_config.json"
    if g.exists():
        eos = json.loads(g.read_text()).get("eos_token_id", eos)
    E = c.get("num_experts", c.get("num_local_experts"))     # (transformers 5 writes the latter)
    moe = MO.MoESpec(E=E, k=c["num_experts_per_tok"],
                     ffn=c["moe_intermediate_size"], first=0, rule="softmax", norm=True)
    L_ = c["num_hidden_layers"]
    return L.Spec(hidden=c["hidden_size"], kinds=(L.ATTN,) * L_,
                  n_q=c["num_attention_heads"], n_kv=c["num_key_value_heads"],
                  head_dim=c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"],
                  ffn=c["moe_intermediate_size"], vocab=c["vocab_size"],
                  eps=c.get("rms_norm_eps", 1e-6),
                  theta=rope.get("rope_theta", c.get("rope_theta", 1e6)),
                  tied=bool(c.get("tie_word_embeddings", False)),
                  bos=c.get("bos_token_id") or 0,
                  eos=tuple(eos) if isinstance(eos, list) else (eos,), moe=moe,
                  embed="int8", mix=FM.mix_for(c))


class Names(Mapping):
    """A Qwen3-MoE checkpoint (W: Hugging Face names) under LFM2's names, read lazily: the
    router's zero expert bias (the softmax rule has none) made here. Attributes the engine reads
    from a weights object (model_dir, part, release, ...) pass through to W."""

    def __init__(self, W, spec):
        self.W, self.spec = W, spec
        self._bias = np.zeros(spec.moe.E, np.float32)

    @staticmethod
    def source(name: str) -> str | None:
        """The checkpoint's name for LFM2 name `name` (None: the made expert bias)."""
        if name in _TOP:
            return _TOP[name]
        if not name.startswith("model.layers."):
            return name
        _, _, i, rest = name.split(".", 3)
        p = f"model.layers.{i}."
        if rest == "feed_forward.expert_bias":
            return None
        if rest in _LAYER:
            return p + _LAYER[rest]
        if rest.startswith("feed_forward.experts."):
            _, _, e, w = rest.split(".", 3)
            if w in _EXPERT:
                return f"{p}mlp.experts.{e}.{_EXPERT[w]}"
        return name

    def __getitem__(self, name):
        src = self.source(name)
        if src is None:
            return self._bias
        if ".mlp.experts." in src and hasattr(self.W, "_where"):
            return self._expert(src)
        return self.W[src]

    def _expert(self, src):
        """An expert's matrix read and converted every time, not kept: qwen3.Weights caches each
        tensor of at most 16 MiB, and Qwen3-Coder-30B's 18,432 expert matrices of 6 MiB in fp32
        would fill the host's memory (~110 GB) during the reference or the pool's packing."""
        import torch
        from .qwen3 import finite
        h, k, rows = self.W._where[src]
        t = h.get_tensor(k) if rows is None else h.get_slice(k)[rows[0]:rows[1]]
        return finite(t.to(torch.float32).numpy(), src)

    def __contains__(self, name):
        src = self.source(name)
        return src is None or src in self.W

    def __iter__(self):
        back = {v: k for k, v in _LAYER.items()}
        top = {v: k for k, v in _TOP.items()}
        for n in self.W:
            if n in top:
                yield top[n]
            elif n.startswith("model.layers."):
                _, _, i, rest = n.split(".", 3)
                p = f"model.layers.{i}."
                if rest in back:
                    yield p + back[rest]
                elif rest.startswith("mlp.experts."):
                    _, _, e, w = rest.split(".", 3)
                    inv = {v: k for k, v in _EXPERT.items()}
                    yield f"{p}feed_forward.experts.{e}.{inv.get(w, w)}"
                else:
                    yield n
            else:
                yield n
        for i in range(self.spec.layers):
            yield f"model.layers.{i}.feed_forward.expert_bias"

    def __len__(self):
        return sum(1 for _ in self)

    def __getattr__(self, name):
        if name in ("W", "spec", "_bias"):
            raise AttributeError(name)
        return getattr(self.W, name)


def load_weights(model_dir, spec=None):
    """A Qwen3-MoE checkpoint folder's tensors under LFM2's names (Names over qwen3.Weights)."""
    from .qwen3 import Weights
    return Names(Weights(model_dir), spec if spec is not None else spec_from_hf(model_dir))
