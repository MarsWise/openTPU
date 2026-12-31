# 2-D LD / ST (rows x stride in one instruction): design note

Status: RTL SIMULATED (2026-12-31; build and card NOT RUN). PLANNED 2026-12-25. Evidence below is PHYSICAL FPGA VERIFIED (61eee804) unless marked.

## Why

`tools/cnn_op_profile.py --trace` on YOLO26n's `/model.2/m.0/cv2` (3x3/1, 8 -> 16 channels, 160x160,
inside a concatenation) on the card: in the first 2649 instructions, 1066 ST and 1082 LD, DMA busy
74 %, MXU 38 %. The concatenation's channel slice puts pixels `Ctot` words apart, so the compiler's
`_dma` emits one LD / ST per pixel (`by_row`). An ST of one pixel (16-64 words) costs ~20 cycles of
DMA busy plus its wait for the DRAM's write acknowledgement (`ackw`, per instruction). The same
pattern is behind the plan's pixel-row copies (10 % of YOLO26's op cycles) and part of every
strided view.

## ISA (backward compatible)

LD and ST use w1 (DRAM byte address), w2 (TMEM word address), w3 (words). w4..w6 are zero in every
program today. Proposal:

- w4 = rows (0 or 1: today's 1-D transfer), w5 = DRAM row stride in bytes, w6 = TMEM row stride in
  words. Row r moves w3 words between DRAM `w1 + r * w5` and TMEM `w2 + r * w6`.
- CAPS2 bit (new) `DMA2D`; the compiler emits 2-D only on a card that reports it (`board_config`),
  else today's row-by-row instructions.
- The ISA simulator, the wait-entry footprints (`waits.py`: a 2-D range per instruction) and the
  disassembler follow.

## RTL (rtl/dma/otpu_dma.sv)

LD / ST today: one contiguous DRAM word range [dw, de); the TMEM side cut into W-word segments
aligned in DRAM (sw, so, sm, sleft); the DRAM side in D-byte chunks (ic, cleft), requested in order.

- **ST, the hard part.** Gathered chunks go into the chunk buffer with their word masks; the write
  side issues them in runs of SRUN at consecutive addresses from `ic`. With rows apart in DRAM a
  chunk's address is no longer implicit: the buffer needs an address per chunk (a small FIFO beside
  `lb` / `lm`), the run must break where addresses stop being consecutive, and `in_rng` / the masks
  must be per row. At the end of a row's segments (sleft 0) the TMEM side reloads sw / so / sm /
  sleft for the next row instead of entering `ackw`; `ackw` once, after the last row.
- **LD.** The request side (ic, cleft) runs ahead of the delivery side (sw, so, sleft): both need
  their own row counters and per-row reloads; the chunk buffer already tags nothing by address, so
  the delivery must know where each row's chunks start (a row-boundary FIFO).
- LDX already gathers rows (indexed, rows on D-byte chunks): it covers strided loads whose base and
  stride are D-aligned (pixel stride a multiple of 128 B), not the general case or stores.

Risk: the module's paths are timing-tuned (TMEM input stage, adv prediction, replicated selects;
the r150 builds). New per-row reload logic sits on those paths. Every change needs the Verilator
co-simulation against the ISA simulator (tests/test_ldx.py's harness; Verilator 5.054 works in the
container with OTPU_VERILATOR_COMPILER=gcc) and a Vivado build by the user.

## Plan

1. ISA + simulator + compiler (2-D emitted behind the CAPS2 bit), tests on the ISA simulator.
2. RTL ST 2-D (address FIFO, row reload, one `ackw`), co-simulation vs ISA incl. random stalls.
3. RTL LD 2-D (row-boundary FIFO), co-simulation.
4. Build (user), timing report, card: YOLO26 per-op profile and graph, regression.

Expected (estimate): the strided ST / LD of small-channel convolutions from ~20+ cycles to ~4-6 a
row; YOLO26 311 ms -> roughly 200-250 ms a frame. Effort: several days of RTL and verification.

## Implemented (2026-12-31)

Not the address-FIFO design above: the rows go one after another through the unchanged 1-D
machinery. When a row ends -- an LD's last segment delivered (`ld_last`), an ST's last chunk issued
to port B (`st_fin`, the write buffer empty) -- `otpu_dma` loads the next row's dw / de / sw / so /
sm / sleft / ic / cleft as a start computes them, from `r2_ba` / `r2_nt` (the next row's DRAM byte
and TMEM word addresses, registers a row ahead), instead of ending. An ST waits for the DRAM's
acknowledgements (`ackw`) once, after its last row. What this saves per row: the instruction issue
and, for ST, the write-acknowledgement wait; what it does not: a row's gather and its write run do
not overlap the next row's (the full design's address FIFO would). The sequencer's footprints
(`otpu_pkg` fp_ops / fp_ranges) span the rows as LDX's do. `HAS_DMA2D` (default 1) gates the
logic; CAPS2 bit22 (the board's `DMA2D`, `OTPU_DMA2D=1` in the build) reports it.

Evidence: `tests/test_dma2d.py::test_dma2d_rtl_matches_isa` (random 2-D LD / ST at any alignment,
1-D reads of rows back, a VOP between, DRAM stalls 0-40): RTL equals the ISA simulator; with
`HAS_DMA2D` 0 the same test fails (4867 words). RTL regression on the host: 296 passed, 2 skipped.
Build: `tools/nextgen/card_runs/r8/r8_build_dma2d.cmd` (expected CFG_HASH 213882a2).
