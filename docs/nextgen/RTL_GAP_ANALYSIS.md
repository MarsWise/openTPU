# RTL gap analysis (started 2026-11-30)

Scope of this first version: what keeps a model from running strictly FPGA-only on the **current** bitstream
(build 16b4564a-lean, CFG 81dc3958, XC7K480T, m8, 133.33 MHz). Evidence classes as in PROGRESS.md.
No LUT/FF/DSP/BRAM or timing figure is given for any proposed block: none was synthesized (NOT RUN), and
this file must not be read as a resource claim. The decision rule is the master task's: an operation needs
new RTL only if the existing ISA cannot do it at an acceptable cost; otherwise it is compiler / runtime work.

## 1. YOLO26n (HF export, 640x640): the host steps of the 2026-11-30 card run (SOURCE: card log, 5-image run)

Device: 94 MXU conv2d + 8 VPU depthwise2d launches, SiLU fused in 87 (all 102 convolutions, 2.68 GMAC).
Host (`onnx_cnn.run`, numpy) per frame, with the nodes counted in the graph:

| Host op (count) | Kind | Existing device capability (source) | Verdict |
|---|---|---|---|
| Add (23), Sub (3), Mul (3), Div (3) | compute | VPU ADD/SUB/MUL exist; Div needs reciprocal (VPU table functions exist per OPERATOR_COVERAGE) | compiler / runtime wiring; no RTL known to be missing |
| MaxPool (3, SPP-style) | compute | `maxpool2d` on VPU (kernels/conv.py, YOLOX: 5/9/13) | wiring in `onnx_device` |
| Resize (2), Tile (2) | movement | `upsample2x` nearest on VPU (YOLOX) | wiring; Resize mode must be checked to be nearest x2 |
| Concat (23), Slice (18), Split (4), Reshape (12), Squeeze (4), Unsqueeze (5), Transpose (6), GatherElements (2) | movement | Concat = stores into channel slices (documented as "not yet wired"); Transpose/Gather via DMA stride / GATHER | layout planning in the compiler (arena offsets), Transpose and GatherElements need an acceptance test; possible DMA-stride gap |
| MatMul (4), Softmax (2) | compute | MXU matmul; attention softmax exists in LLM kernels | wiring (attention block of the C2PSA layer) |
| ReduceMax (1), TopK (1) | compute / pick | VPU REDUCE, bitonic sort (CSWP) and device TopK/NMS (r6) exist | wiring; TopK over 300x80 scores needs its own test |

Conclusion (SOURCE INSPECTION, not run): every host op in this graph has an existing ISA/kernel counterpart
in the repository; the remaining work is **onnx_device wiring and an arena plan**, not new RTL. Two items may
need RTL or ISA change and must be measured before deciding: arbitrary Transpose/GatherElements (DMA stride
or a gather pass) and Resize with a non-nearest mode if the graph uses one.

The 100x gap (0.251 s of kernel time vs ~30 s per frame) is **launch / host-side**: 510 launches per frame
(program load + weight write per conv). That is runtime work (resident weights, a chained program, a
compile cache), see PROGRESS.md; none of it needs RTL.

## 2. Stable Diffusion 1.5 (LCM-LoRA, TAESD, 512 px): 43,187 programs, all tensor ops on the device
Host: tokenizer (text), schedule scalars (control), seed (control), image I/O. No RTL gap found for the
512 px TAESD path; reference check against diffusers NOT RUN (environment, not RTL). Bottleneck data (5.84 G
cycles, 55.8 M instructions) says instruction-bound/launch-bound before compute-bound: needs profiling
(r8_profile) before any RTL proposal.

## 3. Audio and music models (SOURCE: docs/nextgen/AUDIO_VISION_MODELS_INVENTORY.md, MODEL_CHECK_2026-11-29)
| Model | State | Candidate gaps (each to be confirmed by a failing strict run, not assumed) |
|---|---|---|
| Kokoro 82M | weights present, graph not built | iSTFT / vocoder (FFT, complex arithmetic), duration-driven length expansion, F0 predictor; FFT/iSTFT likely needs a VPU butterfly pass (a `bfly` kernel/test exists in tests/test_bfly.py: check it covers real FFT sizes before proposing RTL) |
| Woof 31.7 MB | 8 blocks on ISA, cosine 0.99977 | frame loop, flow head, SEANet decoder (transposed convolution, ELU/snake activations) |
| MusicGen-small | 1 decoder layer on ISA, cosine 0.99999 | T5 encoder, cross-attention, 4-codebook delay pattern, EnCodec decoder (transposed conv) |
| Whistle / Mirage | BLOCKED: no verifiable reference | n/a until a reference exists |

Transposed convolution: no dedicated kernel is documented; as zero-insertion + conv it costs K/stride^2
extra MACs on the MXU. Decide only after an operator-level cycle count (NOT RUN).

## 4. Candidate extensions asked for by the master task, with the evidence still missing
FFT/STFT/iSTFT, complex arithmetic, recurrent/scan, Mamba/SSM selective scan, sparse matrix engine, hardware
MoE routing, segmented reductions, autonomous generation controller, programmable graph sequencer, hardware
queues, vocoder ops, audio resampling, fused attention, extended DMA, new quant formats. For each, the entry
criteria are: (a) a model in the supported list that fails a strict run because of it, (b) the cycle cost of the
existing-ISA sequence measured on the ISA simulator, (c) an XC7K480T resource estimate from synthesis (needs
Vivado permission). None of the three exists yet for any item here, so none is proposed for RTL.

Existing pieces already in the tree that cover part of this list (SOURCE INSPECTION): device TopK/NMS and
bitonic sort (r6), device ARGMAX/sampling (llm resident path), VRAND RNG, penalty-table kernel, GSC/GRQ/TMM
ternary, BIN (r6), upsample/maxpool/depthwise on VPU.

## 5. Next-generation (BCU1525 / VU9P) list
Kept separate from XC7K480T by design; nothing is claimed for it. Candidates to evaluate there once a target
exists: URAM-backed KV/state storage, wider MXU, more DDR channels. NOT STARTED.

## 6. Priority (by measured bottleneck, not by instruction count)
1. YOLO26n: resident weights + chained program (runtime), then wire the 10 host op types above.
2. SD: profile the 43k programs; chain/fuse before any RTL.
3. Kokoro: build the graph, find the first op that a strict run refuses (likely iSTFT/FFT).
4. MusicGen / Woof: complete the graphs, same rule.
