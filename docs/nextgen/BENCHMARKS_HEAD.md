# Benchmarks (YPCB-00338, XC7K480T, 133.33 MHz, D=128 m8)

Headline numbers, each from a PHYSICAL FPGA row of `VERIFIED_RESULTS.csv` (the full list is below, generated).
Builds differ between rows: **lean 46a18fc1** (2026-11-23, CFG add73610) and **lean 16b4564a** (CFG 81dc3958, 2026-11-29: the
build on the card now). Greedy, one stream, `--strict-fpga` on the chat tool. ECC 0 / 0 unless a row says otherwise; with the
DDR3 preset `drv40_nom40` where a row says so. Decode is DDR-bound (91-96 % of the port) for the LLMs: tokens/s ~ bandwidth / bytes a token.

| Model (format) | Decode tok/s | Prefill / TTFT | Build | Source |
|---|---|---|---|---|
| Qwen3-0.6B int8 / fp4 | 25.6 / 37.5 | - | lean 46a18fc1 | MODEL_COMPATIBILITY |
| Qwen3.5-0.8B int8 / fp4 | 20.1 / 28.0 | - | lean 46a18fc1 | MODEL_COMPATIBILITY |
| Qwen3.5-2B int8 | 8.4 | - | lean 46a18fc1 | MODEL_COMPATIBILITY |
| LFM2.5-230M int8 / fp4 | 66.9 / 96.7 | - | lean 46a18fc1 | MODEL_COMPATIBILITY |
| BitNet b1.58 2B4T (TMM, vLLM 4 slots) | 17.7 | - | lean 46a18fc1 | MODEL_COMPATIBILITY |
| Bonsai 2 4B (GRQ QUAD) | 10.13 | - | lean ed482f26 | MODEL_COMPATIBILITY |
| Bonsai 2 2B (TGSC) | 14.5 | - | 16b4564a | PROGRESS 2026-11-29 |
| Bonsai 1-bit (MLX, via TGSC, cos 0.9999) | 2.04 | - | 16b4564a | PROGRESS 2026-11-29 |
| LFM2.5-8B-A1B (nvfp4, experts streamed, 96.9 % hits) | 13.24 (10.07 Mcycles/token) | TTFT 1.40 s | 16b4564a, drv40_nom40 | VERIFIED_RESULTS |
| MiniCPM-V 4.7 35B-A3B (image, fp4 experts streamed) | 5.09 (26.5 Mcycles/token) | prefill 5.36 tok/s, TTFT 17.85 s | 16b4564a, drv40_nom40 | VERIFIED_RESULTS |
| Cactus Needle 3 121M (tool calling) | 170.1 Mcycles/token | - | 16b4564a | VERIFIED_RESULTS |
| SD 1.5 LCM-LoRA 4 steps + TAESD, 512 px | 5.90 Gcycles = 44.2 s per image | - | 16b4564a, drv40_nom40 | VERIFIED_RESULTS |
| SD 1.5 LCM-LoRA 4 steps + TAESD, 256 px | 1.09 Gcycles = 8.2 s | - | 16b4564a | VERIFIED_RESULTS |
| SD 1.5 DDIM 20 steps, 256 px | 10.48 Gcycles = 78.6 s | - | lean | VERIFIED_RESULTS |
| YOLOX-Nano strict FPGA-only (COCO-500 mAP50-95 0.283) | 0.22 s/image (r5) | - | r5 45b1c1d3 | r8_coco |

Not in the table: no number was measured for YOLO26n yet (`r8_yolo26.cmd`), Kokoro (`r8_kokoro.cmd`, `r8_media_profile.cmd`) or
the DMA / DDR microbenchmarks on this build (`r8_bench.cmd` runs them all). A tokens/s figure is not a quality figure: see
`VERIFIED_RESULTS.csv` for each row's numerical check and `MODEL_COMPATIBILITY.md` for the level.

