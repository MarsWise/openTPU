"""FLUX.2 [klein] 4B text-to-image on the device: diffusers' Flux2KleinPipeline with every model operation on the card.

  python tools/flux2_card.py FLUX2_DIR [--prompt "..."] [--size 256] [--steps 4] [--seed 0] [--backend isa|board]

opentpu/flux2.py: the Qwen3-4B text encoder (hidden states of layers 9 / 18 / 27; its LM head not computed), the 4B
transformer's denoising steps (guidance 1: the distilled model's one evaluation a step), the Euler steps and the VAE
decoder run under torchdev; weights beyond DRAM stream from the host with each call (Runner.stream: the 4B models are
~4 GB each in int8). Host: the tokenizer and embedding rows, the seed's noise, the schedule's constants and the RoPE /
timestep tables (input steps), the image's PNG.
Checks: the device's prompt embeddings vs the fp32 host's (cos > 0.99), the device image vs the fp32 pipeline's from the
same noise (cos > 0.9 of the centred pixels, PSNR printed), ECC unchanged. Evidence: PHYSICAL FPGA VERIFIED or ISA."""
from __future__ import annotations

import argparse
import contextlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("flux2")
    ap.add_argument("--prompt", default="A red fox sitting in the snow, photograph")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-seq", type=int, default=512)
    ap.add_argument("--backend", default="board", choices=("isa", "board"))
    ap.add_argument("--dev", default="/dev/xdma0")
    ap.add_argument("--out", default="flux2_fpga.png")
    from opentpu import strict as ST
    ST.add_args(ap)
    a = ap.parse_args(argv)
    PL = ST.Placement.from_args("flux2_card", a)
    import torch
    from diffusers import Flux2KleinPipeline
    from PIL import Image
    from opentpu import flux2 as F2
    from opentpu import torchdev as TD
    from vit_card import placement_from
    fails = 0

    def check(ok, what, detail=""):
        nonlocal fails
        print(f"CHECK {'PASS' if ok else 'FAIL'}: {what}" + (f" ({detail})" if detail else ""), flush=True)
        fails += 0 if ok else 1
    PL.host("tokenizer, embedding rows, the seed's noise, schedule constants, RoPE / timestep tables", "io", "inputs")
    PL.host("the PNG", "io", "output")
    t0 = time.time()
    pipe = Flux2KleinPipeline.from_pretrained(a.flux2, torch_dtype=torch.float32)
    pipe.set_progress_bar_config(disable=True)
    F2.no_lm_head(pipe.text_encoder)
    memos = F2.memo_tables(pipe.transformer, pipe.text_encoder)
    kw = dict(height=a.size, width=a.size, num_inference_steps=a.steps, guidance_scale=1.0, output_type="np",
              max_sequence_length=a.max_seq)
    gen = lambda: torch.Generator().manual_seed(a.seed)      # noqa: E731
    with torch.no_grad():
        emb_ref, _ = pipe.encode_prompt(prompt=a.prompt, device=torch.device("cpu"), max_sequence_length=a.max_seq)
        t1 = time.time()
        ref = pipe(prompt_embeds=emb_ref, generator=gen(), **kw).images[0]
    print(f"reference (fp32, host): load+text {t1 - t0:.0f} s, image {time.time() - t1:.0f} s", flush=True)
    Image.fromarray((np.clip(ref, 0, 1) * 255).round().astype(np.uint8)).save(Path(a.out).with_suffix(".ref.png"))
    for m in memos:
        m.frozen = True
    board = ecc0 = None
    if a.backend == "isa":
        from opentpu.isasim import lean_config
        runner = TD.Runner("isa", cfg=lean_config(DRAM_BYTES=1 << 32))
    else:
        from opentpu.host import memcal
        from opentpu.host.board import Board, XdmaTransport, device_config
        board = Board(XdmaTransport(a.dev), check=False)
        info = board.info()
        ecc0 = memcal.ecc(board.t)
        print(f"card: build {info.get('build_id') or 0:08x}, ECC {ecc0}", flush=True)
        runner = TD.Runner("board", cfg=device_config(info), board=board)
    runner.stream = True
    runner.MIN_CALL_BYTES = 512 << 20
    cov = TD.Coverage()
    F2.text_encoder_to_device(pipe.text_encoder, runner, cov)
    t1 = time.time()
    with torch.no_grad(), TD.host_counter(cov), TD.device_ops(runner, cov, min_elems=1):
        emb, _ = pipe.encode_prompt(prompt=a.prompt, device=torch.device("cpu"), max_sequence_length=a.max_seq)
    c = F2.image_cos(emb.numpy(), emb_ref.numpy())
    check(c > 0.99, "prompt embeddings (Qwen3-4B layers 9 / 18 / 27) close to fp32",
          f"cos {c:.5f}; {time.time() - t1:.0f} s, {runner.streamed} weight uploads streamed")
    runner.release()
    F2.transformer_to_device(pipe.transformer, runner, cov)
    F2.vae_to_device(pipe.vae, runner, cov)
    t1 = time.time()
    with torch.no_grad(), TD.host_counter(cov), TD.device_ops(runner, cov, min_elems=1):
        img = pipe(prompt_embeds=emb, generator=gen(), **kw).images[0]
    dt = time.time() - t1
    Image.fromarray((np.clip(img, 0, 1) * 255).round().astype(np.uint8)).save(a.out)
    c2, p2 = F2.image_cos(img - 0.5, ref - 0.5), F2.psnr(np.clip(img, 0, 1), np.clip(ref, 0, 1))
    check(c2 > 0.9, "image close to the fp32 pipeline's (same noise)",
          f"cos {c2:.4f}, PSNR {p2:.1f} dB; {a.steps} steps + VAE in {dt:.0f} s; {runner.streamed} streamed uploads")
    print(cov.report(), flush=True)
    placement_from(cov, PL)
    if board is not None:
        e1 = memcal.ecc(board.t)
        PL.ecc = e1
        from opentpu.host.memcal import ECC_CHECK as _ECC_CHECK, ecc_ok as _ecc_ok
        check(_ecc_ok(ecc0, e1), _ECC_CHECK, f"{ecc0} -> {e1}")
    print(PL.report(), flush=True)
    ST.audit_print(PL, "FLUX.2 [klein] 4B text-to-image", cycles=runner.cycles,
                   reference=f"fp32 pipeline: embeddings cos {c:.5f}, image cos {c2:.4f} PSNR {p2:.1f} dB")
    print(f"RESULT: {'PASS' if not fails else 'FAIL'} ({fails} failed)", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    from opentpu import strict as _ST
    sys.exit(_ST.guard(main))
