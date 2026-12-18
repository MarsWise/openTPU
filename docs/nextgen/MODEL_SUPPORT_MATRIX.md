# MODEL_SUPPORT_MATRIX (from FINAL_STATUS.md section D, 2026-11-30; rows added 2026-12-18)

Status words follow FINAL_STATUS.md. FPGA-native means the strict audit block reports HOST COMPUTE OPERATORS = 0 with ECC 0/0 on a card run;
no model below is declared FPGA-native unless a card log with that audit block is recorded. YOLO26n: device placement changed in commit d0d648b5
(229 of 234 graph operators on device kernels by static placement, ISA SIMULATED per-operator checks); its card run with the new placement was done 2026-11-30 (238/238 operators, see below).

| Model / family | Status | Evidence / reason |
|---|---|---|
| Qwen3/3.5, LFM2/2.5-230M, Granite, Dory, Ouro, BitNet 2B4T, Bonsai 2 (2B/4B/1-bit), LFM2.5-8B-A1B, Needle 26M / 3 | DONE (PHYS, ECC 0/0, historical) | VERIFIED_RESULTS.csv, BENCHMARKS.md; not rerun on the current HEAD; host picks/embeddings per placement reports |
| Gemma 3/4, Llama, MiniCPM5, ReasonLite, FunctionGemma, Huihui NVFP4 | PARTIAL | tests/ISA; thresholds missed by huihui nvfp4 (0.9669 vs 0.97) and FunctionGemma (0.9664 vs 0.98); no card runs recorded here; MiniCPM5 and Granite need a card run with the new audit block |
| Maple MoE, Cactus CQ1-CQ4 | PARTIAL | ISA/test level (11 and 9+5 passed); card runs not recorded this session |
| YOLOX-Nano | DONE (PHYS, strict, COCO-500 mAP 0.283, historical) | VERIFIED_RESULTS.csv |
| YOLO26n | DONE (PHYS, ECC 0/0) | 238/238 graph operators on device kernels, HOST COMPUTE OPERATORS 0, CPU FALLBACK 0; 5-image COCO: mAP50-95 0.4377 vs onnxruntime 0.4435 (card build ed482f26); 3.42 s/frame (includes 9.1 s program assembly in the first frame, per-frame timing of frames 2..N is being added); COCO-100/500/full NOT RUN |
| ResNet-18 | DONE (PHYS, ECC 0/0) | FPGA-native on the card (build ed482f26), record in VERIFIED_RESULTS.csv |
| ViT (google/vit-base-patch16-224) | PARTIAL | torchdev path ISA-verified on random weights; real checkpoint run NOT RUN |
| MiniCPM-V 35B-A3B | PARTIAL | image-conditioned run 5.09 tok/s PHYS; HF reference comparison NOT RUN (REF=1) |
| PaddleOCR-VL | PARTIAL | text == reference by history; throughput NOT MEASURED; 2 tests passed this session |
| LFM3-Omni | PARTIAL | text decoder only (8.26 tok/s PHYS); audio encoder, vision, depth decoder, speech: PLANNED |
| Stable Diffusion 1.5 LCM-LoRA + TAESD 512 px | PARTIAL | PHYS pass, 43.8 s, 5.84 G cycles, ECC 0/0, strict audit 43,187 programs; diffusers reference NOT RUN; cache-hit crash fixed (SOFTWARE VERIFIED, card NOT RUN); 256/768/1024 px, other steps/seeds NOT RUN |
| Kokoro 82M | DONE (PHYS, ECC 0/0; historical, not rerun on the current HEAD) | whole graph A+B on the card (every model operation on the device; host: phonemes to ids, voice row, rounding of the durations, seed): durations equal to hexgrad's modules, F0/N cos 0.99999, log-mel cos 0.9945 / 0.9931 (2 phrases), RTF 1.65 on a plan-cache miss, 2.5 s for 1.52 s audio on a hit (ebfd5770, 16b4564a-lean); the new audit block has NOT been printed by a card run yet; FINAL_STATUS before this edit wrongly said the graph was not verified |
| Woof | PARTIAL | prefix pass 8 blocks ISA cos 0.99977; frame loop, flow head, SEANet decoder NOT DONE |
| MusicGen-small | DONE (PHYS, strict FPGA-native, ECC 0/0) | teacher-forced logits cos >= 0.9996, EnCodec 0.9987, strict audit PASS (host: lookups and scalar bookkeeping only), 65 s for 50 frames (2026-12-19) |
| LFM3-VL-2B | DONE (PHYS, ECC 0/0, 2026-12-18) | tools/lfm3_vl_card.py: image rows cos 0.998, 75 prompt rows >= 0.9975 to the fp32 decoder, 32 / 32 greedy tokens = transformers fp32, 8.29 tok/s, strict FPGA-only, FPGA-NATIVE |
| Ternary Bonsai 1.7B, Decider-2B, Ling-mini-2.0, Qwen3.5-35B-A3B | DONE (PHYS, ECC 0/0, 2026-12-17/18) | VERIFIED_RESULTS.csv; Bonsai 1.7B 13.63 tok/s with the TGSC GRQ layout (was 2.01); the two MoEs stream experts (0.02 - 0.10 tok/s) |
| Tacit-1.7B, Qwen3-Coder-30B-A3B, MiniCPM5-15B-A2.5B | PARTIAL (PHYS) | greedy tokens = fp32, one prompt row under the cos threshold (BOS row 0.9864 / 0.8435; 0.9278) |
| Nanbeige 4.3 3B | DONE (PHYS, strict FPGA-native, ECC 0/0) | int8 with an int8 embedding table: cos 0.9883-0.9996, next token = fp32, 2.04 tok/s (2026-12-18) |
| Whisper large-v3-turbo | PARTIAL (PHYS, strict FPGA-native, ECC 0/0) | transcript = fp32 (17/17), encoder 120-200 s; only the encoder cos threshold fails: 0.977 over the speech rows (< 0.98; bf16 on the host 0.989) |
| LFM3-Omni-2B text-to-speech, end to end | DONE (PHYS, strict FPGA-native, ECC 0/0, 2026-12-18) | tools/lfm3_omni_speech.py: backbone + depth decoder + Liquid Codec on the card; Whisper hears the prompt word for word; 3.36 s of speech in 21.7 s |
| Liquid Codec (LFM3-Omni speech out) | DONE (PHYS, strict FPGA-native, ECC 0/0) | decode cos 0.99962 to fp32, log-mel 0.9883 to the recording, 11.1 s for 2 s audio |
| Cactus Whistle (ASR) | DONE (PHYS, strict FPGA-native, ECC 0/0, 2026-12-19) | opentpu/llm/whistle.py + tools/whistle_card.py: transcript = fp32 21/21 tokens, encoder cos 0.9997; slow decode: ~30 s a token, ~5600 small device calls (fused mHC gates did not change it; fused decoder blocks next) |
| IBM Granite 3.1 2B Instruct | DONE (PHYS, strict FPGA-native, ECC 0/0, 2026-12-19) | multipliers folded into the weights (llama.GraniteWeights): cos 0.9992-0.9999, next token = fp32, 4.77 tok/s; Galena-2B (a Granite fine-tune) queued |
| Qwen3-Embedding-0.6B | DONE (PHYS, strict FPGA-native, ECC 0/0, 2026-12-19) | tools/embed_card.py: embeddings cos 0.997 to fp32, retrieval order = fp32 |
| vllm-sr/d3-edge (Decision 3.0) | DONE (PHYS, strict FPGA-native, ECC 0/0, 2026-12-19) | opentpu/d3.py + tools/d3_card.py: non-causal Qwen3.5-0.8B + readout; option logits cos >= 0.9998, 4/4 answers = fp32, ~35 s a question |
| FLUX.2 [klein] 4B | IMPLEMENTING (ISA on tiny random components) | opentpu/flux2.py + tools/flux2_card.py: diffusers pipeline under torchdev, weights streamed past DRAM; download and card run queued |
| Inkling 2 Mini (26B MoE, looped) | NOT STARTED | estimate 4-6 weeks (NEW_MODELS_PROGRESS_2026-12-15) |
| Cactus Mirage | BLOCKED | weights only; no reference implementation source |
| Ivonar | PARTIAL | one Mamba step vs their RecurrentMixer FRAMEWORK VERIFIED (random weights); checkpoint not loaded |
| SmolVLA 450M, Diffusion Policy 262.7M | PARTIAL | PHYS: DP 100 steps 3.8 s vs CPU 14.07 s; SmolVLA 10.14 s vs CPU 1.13 s (slower than CPU); closed-loop simulation NOT RUN |
| Native vLLM platform | PARTIAL | plugin, BitNet 4 slots verified earlier; device sampling/RNG/logprobs and lifecycle gaps per R7_GAP_MATRIX |
| LFM3-Omni-2B (LiquidAI, 2.17B) | IMPLEMENTING | weights downloaded 2026-12-01 (LFM Open License v1.0, not in the repository); tools/lfm3_omni_card.py (no trust_remote_code; native transformers lfm3_vl / lfm2 / lfm3 modules with the checkpoint's tensors): vision tower + projector (cos 0.992 / 0.998), audio downsampler + encoder + projector (0.99998 / 0.9973 / 0.9997 with the reference encoder output; end-to-end projector 0.930, see VERIFIED_RESULTS.csv) and depth decoder (0.9996), each ISA SIMULATED, strict FPGA-only PASS (HOST COMPUTE 0); card run 2026-12-01 PHYSICAL FPGA VERIFIED for these three parts (vision 0.99875/0.99930, audio 0.99998/0.99679/0.99967, end-to-end audio projector 0.93869, depth 0.99974; 286/286 operators on the device, HOST COMPUTE 0, ECC 0/0, RESULT FPGA-NATIVE); LiquidCodec decoder, the 1.73B backbone inside the omni graph (text/image/audio merge, generation loop, MaskGIT schedule), the audio sliding window beyond 32 tokens: NOT RUN |
