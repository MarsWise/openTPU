# MODEL_SUPPORT_MATRIX (generated from FINAL_STATUS.md section D; 2026-11-30)

Status words follow FINAL_STATUS.md. FPGA-native means the strict audit block reports HOST COMPUTE OPERATORS = 0 with ECC 0/0 on a card run;
no model below is declared FPGA-native unless a card log with that audit block is recorded. YOLO26n: device placement changed in commit d0d648b5
(229 of 234 graph operators on device kernels by static placement, ISA SIMULATED per-operator checks); its card run with the new placement is NOT RUN.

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
