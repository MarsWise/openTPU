"""Running real LLMs on openTPU: Qwen3 (qwen3.py), LFM2 (lfm2.py), Qwen3.5 (qwen35.py), Gemma 4
(gemma4.py) and the Llama-likes SmolLM3 and Phi-3 / Phi-4-mini (llama.py, on Qwen3's code)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# short names for the checkpoints the tools know, downloaded into models/<dir>; the last three
# are mixture-of-experts models bigger than the card's DRAM, their experts streamed from a pool
# file (opentpu/host/streamed.py), as is MiniCPM-V 4.7's language model (Qwen3.5-35B-A3B's
# architecture: docs/minicpmv.md). Gemma 4's are the instruct checkpoints (-it): the base ones
# (gemma-4-E2B, ...) have no chat template and continue a chat's text instead of answering
MODELS = {"qwen3": "Qwen3-0.6B", "lfm2": "LFM2.5-230M", "qwen35": "Qwen3.5-0.8B",
          "lfm2-2.6b": "LFM2-2.6B", "smollm3": "SmolLM3-3B", "phi4-mini": "Phi-4-mini-instruct",
          "qwen35-2b": "Qwen3.5-2B", "qwen35-4b": "Qwen3.5-4B", "gemma4": "gemma-4-E2B-it",
          "gemma4-e4b": "gemma-4-E4B-it", "lfm2-8b": "LFM2.5-8B-A1B",
          "qwen35-35b": "Qwen3.5-35B-A3B", "gemma4-26b": "gemma-4-26B-A4B-it",
          "minicpmv-35b": "MiniCPM-V-4.7-35B-A3B",
          "bonsai4b": "Ternary-Bonsai-2-4B-mlx-2bit",
          "bonsai2-4b": "Ternary-Bonsai-2-4B-mlx-2bit",
          # AMD ReasonLite (amd/ReasonLite-0.6B, -Turbo): Qwen3-0.6B distilled, the Qwen3 engine
          "reasonlite": "ReasonLite-0.6B", "reasonlite-turbo": "ReasonLite-0.6B-Turbo"}


def model_dir(name) -> Path:
    """A short name from MODELS (models/<dir> of the repository) or a checkpoint directory."""
    return ROOT / "models" / MODELS[name] if name in MODELS else Path(name)


def rope_parameters(c: dict, model_dir, types=("default",)) -> dict:
    """A config's RoPE parameters as transformers reads them (rope_scaling, then
    rope_parameters over it). A RoPE type outside `types` is refused: Hugging Face's YaRN,
    linear or dynamic scaling change the frequencies or cos / sin, the outputs with them."""
    rp = dict(c.get("rope_scaling") or {})
    rp.update(c.get("rope_parameters") or {})
    kind = rp.get("rope_type", rp.get("type", "default"))
    if kind not in types:
        raise ValueError(f"{model_dir}: RoPE type {kind!r} is not supported")
    return rp


def load_spec(path):
    """The Spec of a Hugging Face checkpoint directory, chosen by its config's model_type."""
    t = json.loads((Path(path) / "config.json").read_text()).get("model_type")
    if t == "qwen3":
        from .qwen3 import Spec
    elif t == "prism_hadamard_qwen35":
        from .bonsai2 import spec_from_hf
        return spec_from_hf(path)
    elif t in ("lfm2", "lfm2_moe"):
        from .lfm2 import Spec
    elif t == "qwen3_moe":              # (lfm2's Spec, attention layers only: llm/qwen3moe.py)
        from .qwen3moe import spec_from_hf as qwen3moe_spec
        return qwen3moe_spec(path)
    elif t == "nanbeige":               # (Ouro's looped stack without its second norms)
        from .ouro_dev import Spec as OuroSpec
        return OuroSpec.from_nanbeige(path)
    elif t == "bailing_moe":            # (lfm2's Spec, Ling 2.0: llm/ling.py)
        from .ling import spec_from_hf as ling_spec
        return ling_spec(path)
    elif t == "minicpm5_moe":           # (lfm2's Spec, gated attention: llm/minicpm5.py)
        from .minicpm5 import spec_from_hf as minicpm5_spec
        return minicpm5_spec(path)
    elif t in ("qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text"):
        from .qwen35 import Spec
    elif t == "minicpmv4_7":            # (qwen35's Spec with the vision side)
        from .minicpmv import Spec
    elif t in ("gemma4", "gemma4_text", "gemma3_text"):   # (Gemma 3: gemma4.Spec.from_gemma3)
        from .gemma4 import Spec
    elif t == "bitnet":
        from .bitnet import spec_from_hf as bitnet_spec
        return bitnet_spec(path)
    else:
        from .llama import MODEL_TYPES, spec_from_hf
        if t in MODEL_TYPES:
            return spec_from_hf(path)
        raise ValueError(f"{path}: model type {t!r} is not supported (qwen3, lfm2, qwen3_5 and "
                         f"their MoE variants, gemma4, minicpmv4_7, {', '.join(MODEL_TYPES)})")
    return Spec.from_hf(path)
