# FINAL_STATUS: requirement by requirement (2026-11-30, HEAD at the time: b31d429c)

> Обновлено 2026-12-01: актуальный сводный статус в `STATUS_2026-12-01_RU.md` (этот файл устарел по YOLO26n, ResNet/ViT, аудиту и микробенчмаркам).

Sources: the 24-part project master prompt, the r8 FPGA-native master task of 2026-11-30, TZ_RESTORE_2026-11-29_RU.md,
MODEL_CHECK_2026-11-29_RU.md, VERIFIED_RESULTS.csv and the card logs of 29-30.11. Status words: DONE, PARTIAL, FAILED,
NOT RUN, BLOCKED, RTL REQUIRED (none is assigned yet: see RTL_GAP_ANALYSIS.md). "DONE" never means "physically verified"
unless the evidence column says PHYS. Earlier results are historical until rerun on the current HEAD.

## A. Process and repository (master prompt parts 1-3, 17, 21, 22)
| Requirement | Status | Evidence / reason |
|---|---|---|
| Recover state from handoff, logs, docs | DONE | TZ_RESTORE_2026-11-29_RU.md |
| Publish only to MarsWise/openTPU, never upstream/main, no force, PR #1 draft | DONE | pushes to feature/r7-fpga only; PR #1 open, draft, unmerged (checked 2026-11-30) |
| Branch named in the prompt (feature/nextgen-hardware-first-vla-bitnet-vllm) | PARTIAL | work is on feature/r7-fpga; the user has not confirmed which branch is canonical |
| Upstream FeSens check, record SHAs, selective integration | BLOCKED | no access to FeSens from the sessions; d84db557 deferred (60 conflicts); today's upstream HEAD NOT CHECKED |
| Full pytest + RTL regression on current HEAD | PARTIAL | last full run: tree 7f376a78, 2308 passed / 1 failed / 159 skipped / 1 xfailed (RTL SIMULATED). The failure is a Python-level SystemError in re, rerun alone NOT RUN. 76 skips = no torch in the WSL venv. HEAD NOT RUN |
| Docs kept current (PROGRESS, VERIFIED_RESULTS, ...) | PARTIAL | PROGRESS and VERIFIED_RESULTS updated today; MODEL_SUPPORT_MATRIX, BENCHMARKS.csv, OPTIMIZATION_REPORT, ARCHITECTURE_REPORT, RTL_NEXTGEN_SPEC not written |

## B. Hardware connectivity and safety (parts 4, 5, 16)
| Requirement | Status | Evidence / reason |
|---|---|---|
| Read-only JTAG and Linux PCIe discovery | PARTIAL | card in daily use over XDMA from the Linux host (build 16b4564a, ECC 0/0); a fresh read-only JTAG/lspci discovery this session NOT RUN (the host runs are launched by the user) |
| No programming, reset, rescan, MRS, Vivado without separate approval | DONE | none performed |
| DDR3 reliability | PARTIAL | preset drv40_nom40 applied per run (ECC 0/0 in every run today); root cause on channel 0 not removed in the build; long stress and temperature tests NOT RUN |
| Timing/CDC/utilization evidence for r8 | PARTIAL | build 16b4564a-lean WNS +0.015 / WHS +0.028 (ROUTE+PHYS, historical); CDC sign-off needs Vivado, user only |

## C. Strict FPGA-only and audit (master task section 3-4)
| Requirement | Status | Evidence / reason |
|---|---|---|
| --strict-fpga / --strict-fpga-only in every tool | DONE | the six remaining scripts have it (host_audit.py: 0 missing); SOFTWARE VERIFIED |
| Per-model audit block (operators, fallback, coverage, ECC, result) with negative tests | PARTIAL | strict.audit/audit_print + tests; wired to yolo26_card, sd_card, kokoro_card. NOT yet llm_card, paddleocr_card, needle*, vLLM |
| Every completed model has HOST COMPUTE = 0 | FAILED for YOLO26n | card run 34a341a6: 43 host compute operators of 232 (81.5 % by operators). Other models: not audited with the new block |

## D. Models (master task section 6)
| Model / family | Status | Evidence / reason |
|---|---|---|
| Qwen3/3.5, LFM2/2.5-230M, Granite, Dory, Ouro, BitNet 2B4T, Bonsai 2 (2B/4B/1-bit), LFM2.5-8B-A1B, Needle 26M / 3 | DONE (PHYS, ECC 0/0, historical) | VERIFIED_RESULTS.csv, BENCHMARKS.md; not rerun on the current HEAD; host picks/embeddings per placement reports |
| Gemma 3/4, Llama, MiniCPM5, ReasonLite, FunctionGemma, Huihui NVFP4 | PARTIAL | tests/ISA; thresholds missed by huihui nvfp4 (0.9669 vs 0.97) and FunctionGemma (0.9664 vs 0.98); no card runs recorded here |
| Maple MoE, Cactus CQ1-CQ4 | PARTIAL | ISA/test level (11 and 9+5 passed); card runs not recorded this session |
| YOLOX-Nano | DONE (PHYS, strict, COCO-500 mAP 0.283, historical) | VERIFIED_RESULTS.csv |
| YOLO26n | PARTIAL | convs 102/102 on the card, cos >= 0.9996 per conv; 5-image COCO: mAP50-95 0.4383 vs onnxruntime 0.4435 (PHYS, 34a341a6); 43 host compute operators remain; ~28 s/image; resident-weights path (b85afbfb) ISA-verified only; COCO-100/500/full NOT RUN |
| ResNet, ViT | NOT RUN | no checkpoint selected in the records |
| MiniCPM-V 35B-A3B | PARTIAL | image-conditioned run 5.09 tok/s PHYS; HF reference comparison NOT RUN (REF=1) |
| PaddleOCR-VL | PARTIAL | text == reference by history; throughput NOT MEASURED; 2 tests passed this session |
| LFM3-Omni | PARTIAL | text decoder only (8.26 tok/s PHYS); audio encoder, vision, depth decoder, speech: PLANNED |
| Stable Diffusion 1.5 LCM-LoRA + TAESD 512 px | PARTIAL | PHYS pass, 43.8 s, 5.84 G cycles, ECC 0/0, strict audit 43,187 programs; diffusers reference NOT RUN; cache-hit crash fixed (SOFTWARE VERIFIED, card NOT RUN); 256/768/1024 px, other steps/seeds NOT RUN |
| Kokoro 82M | DONE (PHYS, ECC 0/0; historical, not rerun on the current HEAD) | whole graph A+B on the card (every model operation on the device; host: phonemes to ids, voice row, rounding of the durations, seed): durations equal to hexgrad's modules, F0/N cos 0.99999, log-mel cos 0.9945 / 0.9931 (2 phrases), RTF 1.65 on a plan-cache miss, 2.5 s for 1.52 s audio on a hit (ebfd5770, 16b4564a-lean); the new audit block has NOT been printed by a card run yet; FINAL_STATUS before this edit wrongly said the graph was not verified |
| Woof | PARTIAL | prefix pass 8 blocks ISA cos 0.99977; frame loop, flow head, SEANet decoder NOT DONE |
| MusicGen-small | PARTIAL | one decoder layer ISA cos 0.99999; T5, 4-codebook delay pattern, CFG, sampling, EnCodec NOT DONE (CC-BY-NC licence noted) |
| Cactus Whistle, Mirage | BLOCKED | weights only; no reference implementation source |
| Ivonar | PARTIAL | one Mamba step vs their RecurrentMixer FRAMEWORK VERIFIED (random weights); checkpoint not loaded |
| SmolVLA 450M, Diffusion Policy 262.7M | PARTIAL | PHYS: DP 100 steps 3.8 s vs CPU 14.07 s; SmolVLA 10.14 s vs CPU 1.13 s (slower than CPU); closed-loop simulation NOT RUN |
| Native vLLM platform | PARTIAL | plugin, BitNet 4 slots verified earlier; device sampling/RNG/logprobs and lifecycle gaps per R7_GAP_MATRIX |

## E. Optimization and measurement (master task sections 5, 8-10, 13-14)
| Requirement | Status | Evidence / reason |
|---|---|---|
| Resident runtime / program and weight cache | PARTIAL | YOLO26n conv weights resident and programs cached (ISA); SD plan cache exists; no general graph-resident runtime for every model |
| Compiler: fusion, arena reuse, chaining | PARTIAL | reuse_arena (-47 % on a small UNet, ISA); SiLU epilogue fusion; memplan.py (SOFTWARE VERIFIED, an estimate) |
| Device-side ARGMAX/sampling | PARTIAL | argmax_rows ISA; wired in needle3_card; llm_card non-resident models keep the pick on the host |
| MXU/VPU/DDR/PCIe microbenchmarks | NOT RUN | no launcher written for the full list yet |
| Model benchmarks (TTFT, p50/p95/p99, contexts 32..32768, batch 1..16) | PARTIAL | BENCHMARKS.md from CSV; r8_bench.cmd NOT RUN on this build |
| Power / energy | BLOCKED | no board power meter; Vivado estimates are not measurements |
| Platform comparison (RK3588, RTX 4060, ...) | NOT RUN | no equal-condition runs |
| One test launcher with resume, inventory, ECC gate | PARTIAL | r8_*.cmd launchers per model; no single resume-capable launcher |

## F. Documents requested by the r8 master task
RTL_GAP_ANALYSIS.md: PARTIAL (YOLO26n and the audio list; no resource estimates, none synthesized).
FINAL_STATUS.md: this file. MODEL_SUPPORT_MATRIX.md, BENCHMARKS.csv, OPTIMIZATION_REPORT.md, ARCHITECTURE_REPORT.md,
RTL_NEXTGEN_SPEC.md: NOT WRITTEN.

## G. Contradictions found while reconciling the two specifications
1. The project master prompt names branch feature/nextgen-hardware-first-vla-bitnet-vllm; the work is on feature/r7-fpga.
2. The r8 task requires "HOST COMPUTE = 0" for a finished model, while the first prompt allows documented host operations.
   Resolved here by the audit: any host compute operator means NOT FPGA-NATIVE; documented does not mean native.
3. The prompts say not to quantize CQ/binary/ternary to INT8 without need; the YOLO path is int8 by design (CNN) and is labelled so.
4. The password line in the project description is a credential in a shared document: it is not used here and should be removed from it.
5. The IP in that line (.192) differs from the host in the prompt (.156) and from the one the scripts use (.157): unverified.

## H. Order of work from here
(1) YOLO26n host ops onto the device (Add, Mul, MaxPool, Resize, MatMul/Softmax, TopK; Concat/Slice as arena stores) with the audit
as the gate; (2) audit in llm/ocr/needle; (3) microbenchmark launcher; (4) MODEL_SUPPORT_MATRIX from the logs; (5) Kokoro graph.
Needs the user: card runs, WSL regression with torch, upstream check, branch decision, Whistle/Mirage sources.
