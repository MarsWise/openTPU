"""LFM3-VL-2B (LiquidAI, 1.6B text + 0.19B vision) end to end on the device: an image and a question in, the answer's
tokens out, the image's rows from the device's vision tower and projector into the device's LFM3 decoder.

  python tools/lfm3_vl_card.py MODEL_DIR --image dog.jpg [--prompt "..."] [--backend isa|board] [--new 32]

Stages and where they run:
  host    image decode, resize to the processor's pixel budget, rescale / normalize, the patch grouping
          (Qwen2-VL's image processor, transformers' native: the checkpoint's own image_processing_lfm3_vl.py is
          not run); the chat template and tokenizer; the image token expanded to the projector's row count
  device  the vision tower (14 layers: short-conv blocks with a 3x3 depthwise conv, attention blocks with axial
          RoPE) and the multimodal projector (pixel-unshuffle LayerNorm + MLP), through torchdev as
          tools/lfm3_omni_card.py runs them (the LFM3-Omni-2B vision side, the same module and tensor names)
  device  the LFM3 decoder (24 layers: gated short convs, sliding / full GQA with head gates, sandwich norms):
          every prompt position a run (an image position's input row is the projector's row the host
          writes, Engine.step(x=...); a text position's its token's embedding), then the greedy tokens picked on the
          card (generate_card)
Checks (against transformers' native Lfm3VlForConditionalGeneration in fp32 on the host, the checkpoint's tensors
under two renames): the image rows' cosine; the prompt's logits row by row against the fp32 decoder fed the
device's image rows (the decoder's own error) and the last row against the whole fp32 model (end to end); the next
token; the greedy answer's tokens against the fp32 model's greedy answer (prefix that agrees). ECC unchanged over
the run (else NOT TRUSTED). Evidence: ISA SIMULATED (--backend isa) or PHYSICAL FPGA VERIFIED (board).

MODEL_DIR: LiquidAI/LFM3-VL-2B at a pinned revision (config.json, processor_config.json, tokenizer.json,
chat_template.jinja, model.safetensors; LFM Open License v1.0). trust_remote_code is never used."""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

IMAGE_TOKEN = "<|image|>"
TEXT_RENAME = ((".self_attn.gate_proj.", ".self_attn.g_proj."),)


class STWeights:
    """A safetensors checkpoint as a lazy mapping of fp32 numpy arrays (bf16 through torch)."""

    def __init__(self, path):
        from safetensors import safe_open
        self.f = safe_open(str(path), "pt")
        self.names = set(self.f.keys())
        self._cache = {}

    def keys(self):
        return self.names

    def __contains__(self, k):
        return k in self.names

    def __getitem__(self, k):
        if k in self._cache:
            return self._cache[k]
        a = self.f.get_tensor(k).float().numpy()
        if "embed_tokens" in k:
            self._cache[k] = a
        return a

    def get(self, k, default=None):
        return self[k] if k in self else default


def cosine(a, b) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def preprocess(model_dir, image, prompt: str, max_pixels: int):
    """(pixel_values [N, 3 * 2 * 16 * 16], grid_thw [[t, h, w]], ids, n image rows, tokenizer)."""
    import torch
    from PIL import Image
    from transformers import AutoTokenizer
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
    pc = json.loads((Path(model_dir) / "processor_config.json").read_text())["image_processor"]
    kw = {k: v for k, v in pc.items() if k not in ("auto_map", "image_processor_type")}
    kw["size"] = {"shortest_edge": min(kw["size"]["shortest_edge"], max_pixels), "longest_edge": max_pixels}
    ip = Qwen2VLImageProcessorPil(**kw)
    img = Image.open(image).convert("RGB") if isinstance(image, (str, Path)) else image
    out = ip(images=[img], return_tensors="pt")
    px, g = out["pixel_values"].float(), out["image_grid_thw"]
    n = int(g[0].prod()) // kw["merge_size"] ** 2
    tok = AutoTokenizer.from_pretrained(model_dir)
    tmpl = (Path(model_dir) / "chat_template.jinja").read_text()
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = tok.apply_chat_template(msgs, chat_template=tmpl, add_generation_prompt=True, tokenize=False)
    if text.count(IMAGE_TOKEN) != 1:
        raise ValueError(f"the chat template gave {text.count(IMAGE_TOKEN)} image tokens")
    ids = tok(text.replace(IMAGE_TOKEN, IMAGE_TOKEN * n), add_special_tokens=False)["input_ids"]
    return px, torch.as_tensor(g), ids, n, tok


def reference_model(model_dir):
    """transformers' native Lfm3VlForConditionalGeneration in fp32 with the checkpoint's tensors."""
    import torch
    from safetensors import safe_open
    from transformers.models.lfm3_vl import configuration_lfm3_vl as C
    from transformers.models.lfm3_vl import modeling_lfm3_vl as M
    from lfm3_omni_card import KEY_RENAME
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    c = C.Lfm3VlConfig(**{k: v for k, v in cfg.items() if k not in ("auto_map", "architectures",
                                                                     "transformers_version", "dtype")})
    m = M.Lfm3VlForConditionalGeneration(c).float().eval()
    sd = {}
    with safe_open(str(Path(model_dir) / "model.safetensors"), "pt") as f:
        for k in f.keys():
            n = k
            if k.startswith("model.vision_tower."):
                for a, b in KEY_RENAME:
                    n = n.replace(a, b)
            for a, b in TEXT_RENAME:
                n = n.replace(a, b)
            sd[n] = f.get_tensor(k).float()
    r = m.load_state_dict(sd, strict=False)
    missing = [k for k in r.missing_keys if k != "lm_head.weight"]
    if missing or r.unexpected_keys:
        raise SystemExit(f"checkpoint keys do not match transformers' module: {missing[:5]} {r.unexpected_keys[:5]}")
    m.tie_weights()
    return m, c


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model")
    ap.add_argument("--image", required=True)
    ap.add_argument("--prompt", default="Describe this image in one sentence.")
    ap.add_argument("--backend", default="board", choices=("isa", "board"))
    ap.add_argument("--new", type=int, default=32)
    ap.add_argument("--cap", type=int, default=512)
    ap.add_argument("--max-pixels", type=int, default=256 * 256,
                    help="the image's pixel budget (65536: 16 x 16 patches, 64 image rows)")
    ap.add_argument("--wformat", default="int8")
    ap.add_argument("--cos", type=float, default=0.98, help="the prompt rows' bar against the fp32 decoder")
    ap.add_argument("--dev", default="/dev/xdma0")
    from opentpu import strict as ST
    ST.add_args(ap)
    a = ap.parse_args(argv)
    PL = ST.Placement.from_args("lfm3_vl_card", a)
    import torch
    from opentpu import torchdev as TD
    from opentpu.llm import lfm3 as L3
    from opentpu.llm.qwen3 import Engine
    from lfm3_omni_card import load_vision
    from vit_card import placement_from
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"CHECK {'PASS' if ok else 'FAIL'}: {what}" + (f" ({detail})" if detail else ""), flush=True)
        fails += 0 if ok else 1

    PL.host("image decode, resize, rescale / normalize, patch grouping (Qwen2-VL image processor)", "io",
            "input preparation before the tower")
    PL.host("chat template, tokenizer, the image token expanded to the projector's rows", "text")
    PL.host("fp32 reference model (a check)", "check", "not part of the run")
    px, grid, ids, n_img, tok = preprocess(a.model, a.image, a.prompt, a.max_pixels)
    img_pos = [i for i, t in enumerate(ids) if t == tok.convert_tokens_to_ids(IMAGE_TOKEN)]
    print(f"image: grid {grid.tolist()}, {px.shape[0]} patches, {n_img} image rows; prompt {len(ids)} tokens",
          flush=True)
    if len(img_pos) != n_img:
        raise SystemExit(f"{len(img_pos)} image positions for {n_img} rows")

    # ---- the fp32 reference: image rows, prompt logits, greedy answer
    t0 = time.time()
    ref, _ = reference_model(a.model)
    with torch.no_grad():
        ii = torch.tensor([ids])
        feats_ref = ref.model.get_image_features(pixel_values=px, image_grid_thw=grid)
        feats_ref = torch.cat(list(feats_ref.pooler_output if hasattr(feats_ref, "pooler_output") else feats_ref))
        lg_ref = ref(input_ids=ii, pixel_values=px, image_grid_thw=grid).logits[0].float().numpy()
        gen = ref.generate(input_ids=ii, pixel_values=px, image_grid_thw=grid, max_new_tokens=a.new,
                           do_sample=False, attention_mask=torch.ones_like(ii))
    ans_ref = gen[0, len(ids):].tolist()
    print(f"reference (fp32, host): {time.time() - t0:.1f} s; answer {tok.decode(ans_ref)!r}", flush=True)
    del ref

    # ---- the device: vision tower + projector
    board = ecc0 = None
    if a.backend == "isa":
        from opentpu.isasim import board_config, lean_config
        runner = TD.Runner("isa", cfg=lean_config(DRAM_BYTES=1 << 30))
        cfg_llm, backend = board_config(DRAM_BYTES=1 << 32), None
    else:
        from opentpu.host import memcal
        from opentpu.host.board import Board, BoardBackend, XdmaTransport, device_config
        board = Board(XdmaTransport(a.dev), check=False)
        info = board.info()
        ecc0 = memcal.ecc(board.t)
        print(f"card: build {info.get('build_id') or 0:08x}, ECC {ecc0}", flush=True)
        runner = TD.Runner("board", cfg=device_config(info), board=board)
        cfg_llm = device_config(info)

        def backend(c, imgs):
            return BoardBackend(c, imgs, transport=XdmaTransport(a.dev), model="lfm3-vl-2b")
    tower, proj, _ = load_vision(a.model)
    cov = TD.Coverage()
    moved = 0
    for m in (tower, proj):
        moved += TD.to_device(m, runner, cov, rows=True, embeds=True)
        TD.hf_attention(m, TD.DeviceAttention(runner, cov, 1, 1))
    restore = TD.patch_lfm_causal_conv(runner, cov)
    t0 = time.time()
    try:
        with contextlib.ExitStack() as st, torch.no_grad():
            st.enter_context(TD.host_counter(cov))
            st.enter_context(TD.device_ops(runner, cov, min_elems=1))
            feats = proj(tower(px, grid_thw=grid).last_hidden_state).float().numpy()
    finally:
        restore()
    t_vis = time.time() - t0
    print(f"vision on the device: {moved} modules, {t_vis:.1f} s", flush=True)
    print(cov.report(), flush=True)
    placement_from(cov, PL)
    c_img = cosine(feats, feats_ref.numpy())
    check(c_img > 0.98, "image rows (tower + projector) on the device close to fp32", f"cos {c_img:.5f}")
    if board is not None:
        board.close()

    # ---- the device: the LFM3 decoder, image rows in place of their tokens
    spec = L3.Spec.from_hf(a.model)
    W = STWeights(Path(a.model) / "model.safetensors")
    kw = dict(cap=a.cap, rows=1, cfg=cfg_llm, wformat=a.wformat)
    if backend is not None:
        kw["backend"] = backend
    t0 = time.time()
    eng = Engine(L3.device_spec(spec), L3.DeviceWeights(W, spec.prefix), resident=True, **kw)
    print(f"decoder engine: {time.time() - t0:.1f} s, cap {a.cap}, {a.wformat}", flush=True)
    rows = {p: feats[j] for j, p in enumerate(img_pos)}
    try:
        t0 = time.time()
        dev = np.stack([np.asarray(eng.step(t, x=rows.get(i)), np.float32).reshape(-1) for i, t in enumerate(ids)])
        t_pre = time.time() - t0
        PL.device(f"prompt: {len(ids)} runs ({n_img} with the projector's row as input)", len(ids))
        own = np.asarray(L3.reference_logits(spec, W, ids, embeds=rows), np.float32)
        cr = [cosine(x, y) for x, y in zip(dev, own)]
        check(min(cr) > a.cos, f"prompt logits ({len(ids)} rows) close to the fp32 decoder fed the device's image rows",
              f"min {min(cr):.4f} mean {np.mean(cr):.4f}; {len(ids) / t_pre:.2f} rows/s")
        c_end = cosine(dev[-1], lg_ref[-1])
        check(c_end > 0.95, "last prompt row close to the whole fp32 model (end to end)", f"cos {c_end:.4f}")
        got, want = int(dev[-1].argmax()), int(lg_ref[-1].argmax())
        check(got == want, "the answer's first token is the fp32 model's",
              f"{tok.decode([got])!r}" + ("" if got == want else f", reference {tok.decode([want])!r}"))
        t0 = time.time()
        PL.device("greedy answer, the token picked on the card (generate_card)", a.new - 1)
        ans = [got] + list(eng.generate_card(got, a.new - 1, stop_ids=[]))
        dt = time.time() - t0
        agree = next((i for i, (x, y) in enumerate(zip(ans, ans_ref)) if x != y), min(len(ans), len(ans_ref)))
        print(f"answer (device): {tok.decode(ans)!r}\nanswer (fp32):   {tok.decode(ans_ref)!r}", flush=True)
        check(agree >= min(8, len(ans_ref)), "the greedy answer agrees with the fp32 model's (first 8 tokens at least)",
              f"{agree} of {len(ans_ref)} tokens agree; {(a.new - 1) / dt:.2f} tok/s")
        if board is not None:
            from opentpu.host import memcal
            e1 = memcal.ecc(eng.backend.board.t)
            PL.ecc = e1
            from opentpu.host.memcal import ECC_CHECK as _ECC_CHECK, ecc_ok as _ecc_ok
            check(_ecc_ok(ecc0, e1), _ECC_CHECK, f"{ecc0} -> {e1}")
    finally:
        close = getattr(getattr(eng, "backend", None), "close", None)
        if close is not None:
            close()
    print(PL.report(), flush=True)
    ST.audit_print(PL, "LFM3-VL-2B (image + question -> answer)", cycles=runner.cycles,
                   reference="transformers native Lfm3VlForConditionalGeneration, fp32")
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    from opentpu import strict as _ST
    sys.exit(_ST.guard(main))
