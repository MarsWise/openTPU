# Ivonar Nano on openTPU: study of the runtime and the mapping (2026-11-29)

Source studied read-only: github.com/LuisOezdem/ivonar-inference, commit `b685c2f`, Apache-2.0
(files: `config.py`, `model.py`, `layers.py`, `quantization.py`, `recurrent.py`, `attention.py`,
`loader.py`). **No checkpoint was downloaded or loaded; no code of that repository was run here.**
`packed_inference_checkpoint.pt` is a pickle container: their loader reads it with
`torch.load(..., weights_only=True)` and validates the packed buffers (uint8, no reserved code 3,
fp16 positive finite scales); ours must do the same and never `pickle`/`weights_only=False`.

## Contract (config.py `_REQUIRED_CONTRACT`)

`ivonar_native_ternary` v1, storage `q2_g128`, activations `int8_per_token`, tied ternary
embedding/output head, `decoupled_direct_rope`, `ivonar_mamba3_conv_et_mimo`, no MoE.
Nano (from the project's notes): 349M parameters, 24 layers (Mamba x3 then MLA, repeated),
hidden 768, 12 heads, state 16, conv width 4, MLA latent 192, dense 4480, vocab 65536.

## Operator map

| Ivonar operator | openTPU | Status |
|---|---|---|
| q2_g128 linear (all projections, tied head, embedding rows) | TMM GSC: ternary symbols + fp32 scale per 128 inputs (`quant.pack_ternary_gsc`), QACT int8 per row. Conversion `opentpu/ivonar.py to_gsc` is lossless; K = 192 (MLA latent) is zero-padded to 256 | SOFTWARE VERIFIED (conversion, `tests/test_ivonar.py`); not lowered |
| RMSNorm with clip 8 | VPU (as for the LLM path) | existing kernels; clip not checked |
| Gated FFN (SiLU(gate) * up, down) | existing gated MLP on TMM | existing |
| Mamba mixer: in_proj, causal depthwise conv (k = 4) + SiLU, bc_dt_proj, out_proj | linears: TMM; conv k = 4 per channel: VPU (a ring of 3 previous values) | not lowered |
| **Mamba recurrence** (complex diagonal state, trapezoidal force, `Re(sum_s c a carry)`) | **DSTEP does not cover it** (see below). VPU elementwise (complex multiply-add on [S, head_dim] tiles with per-row scalars) and a reduction over s | numpy step written (`ivonar.Mamba.step`); **not yet compared with the runtime's module (needs `IVONAR_SRC`) and not lowered** |
| MLA (q_proj, kv_down 192, k_nope_up, k_rope, v_up, RoPE on 32 of 64 dims, causal SDPA) | Decode with the standard prefix KV cache: K = [k_nope_up(latent) | RoPE(k_rope)] and V = v_up(latent) are computed once when a token is appended (a position-independent linear), so attention is ordinary 12-head MHA over a K/V cache: existing `sdpa` / attention + KV 4/6-bit kernels. The runtime's latent cache is a memory saving, not a requirement | not lowered |
| Rotary scaling (linear / yarn_like) | host-computed cos/sin table | not written |
| Top-k sampling | existing `generate_card` | existing |

## Why DSTEP is not enough

DSTEP is one Gated DeltaNet head step: `St = St * e + ((v - (St k) e) * beta) k^T`, `o = St q`
(a rank-1 delta-rule update). Ivonar's mixer is a **diagonal** state-space recurrence: per head,
per state index s a complex scalar `a[s] = exp(dt * -softplus(log_decay)) * exp(i dt theta)`
multiplies a complex state row `H[s, :]` (64 channels), plus a rank-1 input `b[s] u[:]`, and the output reduces over s with
c[s]. Elementwise gate-and-add per state element with no `S k` read-back. The STREAM engine's
`MAP U = S*G + D*B` form has the gate-and-add, but the complex coupling (re/im cross terms) needs two coupled rows, so the first lowering uses VPU
ops; a dedicated step is a candidate only if the profile shows it. State per layer: 12 x 16 x 64 x 2 fp32 = 96 KiB, 18 Mamba layers 1.7 MiB: DRAM resident, read and written once per token.

## Resource and speed (SOURCE ESTIMATE, nothing measured)

Weights: about 349M ternary values at 2 bits + fp16 scale per 128 = about 90 MB (fp32 scales on the card: about 100 MB),
well inside the 4 GiB of DDR3. Decode is DDR-bound like the other ternary models on the card (Bonsai 2 4B: 10 tok/s), so Ivonar Nano should
decode well above that; an estimate only, until a graph runs.

## Next steps (in order)

1. Run `IVONAR_SRC=<clone>/src pytest tests/test_ivonar.py` after reading that repository: compares
   `Mamba.step` with their `RecurrentMixer` (random weights, 6 tokens with state).
2. Obtain the checkpoint (user's download; verify hash), write a `weights_only` loader that checks the same invariants.
3. Lower: Mamba step on the VPU (ISA simulator vs `Mamba.step`), MLA with the K/V cache, full model on the ISA vs the runtime's CPU decoder on a few tokens.
