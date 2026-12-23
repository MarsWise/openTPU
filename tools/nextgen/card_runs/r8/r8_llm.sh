#!/bin/bash
# Claude: a real LLM that ran on the ISA simulator only, on the card: tools/llm_card.py
# (r8_llm.sh lfm3 | lfm3-fp4 | minicpm5 | granite | maple | ouro | dory | bonsai2-2b). The prompt's logits against the fp32 reference (host CPU,
# a check), greedy tokens, tok/s, ECC before / after. Zeros over DRAM first (scrub). The weights
# come with the .cmd (~/llm_card/<model>). No bitstream load, no rescan, no calibration change.
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; m=${1:-lfm3}; W=$HOME/llm_card/$m
cd "$R" || exit 1
git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature \
  || { echo "SYNC FAILED (host tree: $(git log --oneline -1))"; exit 1; }
echo "== $(date +%H:%M:%S) $(git log --oneline -1 | cut -c1-90)"
P=$HOME/hfref/bin/python; "$P" -c 'import tokenizers, numpy' 2>/dev/null || P=$R/.venv/bin/python
export PYTHONPATH=$R OTPU_MM_K0_REPORT=1
# DDR3 termination: drive 40 ohm / RTT_NOM 40 (tools/ddr_odt_apply.py) was the only sweep setting without ECC events
# under load in both sweeps of 2026-11-29; MiniCPM-V ran clean with it. ODT=none leaves the build's values; the
# preset is volatile and put back when this script ends.
ODT=${ODT:-none}   # 2026-12-19: on 61eee804-ddrfloor drv40_nom40 made ch1 read corrected words in every calibration; the build values run clean (ODT=drv40_nom40 to apply it)
if [ "$ODT" != none ]; then
  echo "== $(date +%H:%M:%S) DDR3 preset $ODT"
  "$P" tools/ddr_odt_apply.py "$ODT" || { echo "== the preset failed; restored"; exit 1; }
  trap '"$P" tools/ddr_odt_apply.py --restore' EXIT
fi
# the host's program / image caches (r8_ttft: TTFT 30 s cold -> 0.35-0.6 s warm; the same programs)
export OTPU_PROG_CACHE=$HOME/otpu-cache/prog OTPU_IMG_CACHE=$HOME/otpu-cache/img
export OTPU_PROG_CACHE_FREE_GB=5 OTPU_IMG_CACHE_FREE_GB=5; mkdir -p "$OTPU_PROG_CACHE" "$OTPU_IMG_CACHE"
"$R/.venv/bin/python" -c "
from opentpu.host.board import Board, XdmaTransport
from opentpu.host import memcal
b = Board(XdmaTransport('/dev/xdma0'), check=False); b.scrub(force=True); i = b.info()
print('   scrubbed; build', hex(i.get('build_id') or 0), 'ECC', memcal.ecc(b.t), 'temp', i.get('temp_c'))"
case "$m" in
  lfm3)     set -- lfm3 "$W" ;;
  lfm3-fp4) W=$HOME/llm_card/lfm3; set -- lfm3 "$W" --wformat fp4 --cos 0.9 ;;   # (4-bit layers)
  minicpm5) set -- gguf "$W/MiniCPM5-2B-Q4_K_M.gguf" --cos 0.998 ;;
  maple)    W=$HOME/openTPU_BitNET/models/maple-preview   # (r8_fetch_models: the TQ2_0 GGUF)
            set -- maple "$W/maple-preview-TQ2_0-head-F16.gguf" --wformat tgsc --head-format int8 \
                   --experts ${EXPERTS:-128} --new ${NEW:-16} --cos 0.95 ;;   # ternary MoE, experts streamed
  ouro)     set -- ouro "$W" --cos 0.94 ;;                       # Ouro-1.4B-Thinking, 4 passes
  dory)     set -- dory "$W/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf" --wformat mix \
                   --formats gateup=fp4 --head-format fp4 --cap 128 --cos 0.95 ;;   # looped nGPT. int8: 4446 MiB, more
            # than a slice's 4096; fp4 down projections: the decode program is 33424 words, more than
            # IMEM's 32768. fp4 gate / up, int8 down at cap 256: 4254 MiB; + fp4 head, cap 128: less (the
            # MemoryError, if any, now lists the parts), the program 29968 words
  bonsai2-2b) set -- bonsai2 "$W/Ternary-Bonsai-2-2B-PTQ1_0.gguf" --wformat ternary_gsc --cap 256 --cos 0.995 ;;
            # PTQ1_0's trits as TMM GSC rows (lean: T5 off); ISA: cos 0.99968+, ' Paris'
  # 2026-12-24: gate / up in nvfp4 made row 0 (no context) KL 1.37 and the greedy text degenerate; down=fp4 alone: KL 0.032,
  # rows cos >= 0.986, 4.68 tok/s (int8 throughout: KL 0.008, 4.56 tok/s; the old gateup=nvfp4,down=fp4: 5.17 tok/s)
  granite)  set -- gguf "$W/granite-4.2-3b-Q4_K_M.gguf" --wformat mix --formats down=fp4 --cos 0.97 ;;
  # 2026-12-02, the expert models (r8_fetch_experts.sh): Hugging Face checkpoints through load_spec
  # (Llama: HamAI-Science; Qwen2 with its q / k / v biases: Qwen2-Math, R1-Distill, DeepScaleR, Qwen2.5-Coder)
  hamai-science-1b|qwen2-math-1.5b|r1-distill-1.5b|deepscaler-1.5b|qwen25-coder-1.5b|qwen25-coder-3b)
            set -- hf "$W" --cos ${COS:-0.99} ;;
  *) if [ -f "$W/config.json" ]; then set -- hf "$W" --cos ${COS:-0.99}   # any other checkpoint of ~/llm_card
     else echo "model: lfm3 | lfm3-fp4 | minicpm5 | granite | maple | ouro | dory | bonsai2-2b | hamai-science-1b |"\
          "qwen2-math-1.5b | r1-distill-1.5b | deepscaler-1.5b | qwen25-coder-1.5b | qwen25-coder-3b | <dir in ~/llm_card>"; exit 2; fi ;;
esac
echo "== $(date +%H:%M:%S) $m: tools/llm_card.py $*"
timeout 7200 "$P" tools/llm_card.py "$@"; rc=$?
echo "== $(date +%H:%M:%S) DONE rc $rc"
exit $rc
