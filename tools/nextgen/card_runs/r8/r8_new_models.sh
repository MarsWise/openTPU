#!/bin/bash
# Claude 2026-12-15: the models of the 2026-12-15 list that the code runs now, on the card (tools/llm_card.py: the prompt's
# logits against the fp32 reference on the host CPU (a check), the next token, greedy tokens picked on the card, ECC):
#   ouro26            ByteDance Ouro-2.6B-Thinking (looped, 4 passes): ~/llm_card/ouro26, copied by r8_new_models.cmd
#                     from C:\ai-models\ouro-2.6b-thinking
#   tbonsai17         PrismML Ternary Bonsai 1.7B (Qwen3, MLX ternary 2-bit, groups of 128): weights + head as TMM GSC
#                     (tgsc, lossless); fetched here (0.48 GB, revision pinned, sha256 checked) at <= 2 MB/s
#   qwen3-coder-30b   Qwen/Qwen3-Coder-30B-A3B-Instruct (qwen3_moe, 128 experts, top 8; llm/qwen3moe.py)
#   tacit17, decider2b  one-pass decision models on backbones the card runs (Tacit-1.7B: Qwen3-1.7B; decider-2b:
#                     Qwen3.5-2B-Base): the backbone's logits against fp32 (the decision is a softmax over the option
#                     labels' logits of that row); ~/llm_card/tacit-1.7b, ~/llm_card/decider-2b from
#                     r8_fetch_experts.cmd fetch tacit-1.7b decider-2b (3.4 / 3.8 GB, ~30 min each at 2 MB/s)
#   qwen35-35b        Qwen/Qwen3.5-35B-A3B (Qwen3.5-MoE, the language model MiniCPM-V 4.7 ran on the card)
#                     the MoEs: ~/llm_card/<name> from r8_fetch_experts.cmd fetch <name> (61 / 70 GB, hours at 2 MB/s); the
#                     experts beyond the DRAM packed by the host as first asked for and streamed into slots (--experts 0:
#                     as many slots as fill the DRAM); their first tokens are slow (packing), not the card's speed
# r8_new_models.sh [name ...] (default: ouro26 tbonsai17). Calibration checked first (tools/ddr_cal_gate.py: a decode until
# ECC 0 / 0); any ECC change during a model: NOT TRUSTED. No bitstream load, no rescan, no mode registers.
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; D=$HOME/llm_card
cd "$R" || exit 1
{ git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature; } \
  || { echo "SYNC FAILED (host tree: $(git log --oneline -1))"; exit 1; }
echo "== $(date +%H:%M:%S) $(git log --oneline -1 | cut -c1-90)"
P=$HOME/hfref/bin/python; "$P" -c 'import tokenizers, numpy, safetensors' 2>/dev/null || P=$R/.venv/bin/python
export PYTHONPATH=$R OTPU_MM_K0_REPORT=1
export OTPU_PROG_CACHE=$HOME/otpu-cache/prog OTPU_IMG_CACHE=$HOME/otpu-cache/img
export OTPU_PROG_CACHE_FREE_GB=5 OTPU_IMG_CACHE_FREE_GB=5; mkdir -p "$OTPU_PROG_CACHE" "$OTPU_IMG_CACHE"
free -g | sed -n 2p | sed 's/^/   host memory (GB): /'; df -h --output=avail "$HOME" | tail -1 | sed 's/^/   host disk free: /'
OTPU_LOAD_KIND=${KIND:-ternary:4} "$R/.venv/bin/python" tools/ddr_cal_gate.py | grep -E "CALGATE|lane|ECC" | tail -6
case ${PIPESTATUS[0]} in 0) ;; 4) echo "   (no calibration passed the check: each model's ECC says whether it can be trusted)" ;;
  *) echo "== calibration failed"; exit 1 ;; esac
card() { "$R/.venv/bin/python" -c "
import sys
from opentpu.host.board import Board, XdmaTransport
from opentpu.host import memcal
b = Board(XdmaTransport('/dev/xdma0'), check=False)
if sys.argv[1] == 'scrub': b.scrub(force=True)
i = b.info()
print('   ' + sys.argv[1] + ': build', hex(i.get('build_id') or 0), 'ECC', memcal.ecc(b.t), 'temp', i.get('temp_c'))" "$1"; }
fetch_tbonsai() {   # PrismML's MLX ternary pack at a pinned revision, sha256 of the LFS files checked
  local M=$D/tbonsai17 REV=5f3e306330f636cfc6c6241b4850fae6711c5985 f
  mkdir -p "$M"
  for f in config.json tokenizer.json tokenizer_config.json model.safetensors; do
    [ -s "$M/$f" ] && ! [ -f "$M/$f.part" ] && continue
    touch "$M/$f.part"; echo "   fetching $f"
    curl -fL --limit-rate 2M --retry 10 --retry-delay 10 -C - -o "$M/$f" \
      "https://huggingface.co/prism-ml/Ternary-Bonsai-1.7B-mlx-2bit/resolve/$REV/$f" && rm -f "$M/$f.part" \
      || { echo "   download failed: $f (run again: it resumes)"; return 1; }
  done
  ( cd "$M" && sha256sum -c --status <<SUMS
1945a52c46cdce6daa921fa292da6a54e466ab55e7e984f5cba8e68ec6b7eeb5  model.safetensors
be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506  tokenizer.json
SUMS
  ) || { echo "== tbonsai17: SHA256 MISMATCH"; return 1; }
}
[ $# -gt 0 ] || set -- ouro26 tbonsai17
declare -A RES
for m in "$@"; do
  W=$D/$m
  case "$m" in
    ouro26)    A=(ouro "$W" --cap 256 --new 16 --cos ${COS:-0.98} ${OX:-}) ;;   # OX="--wformat fp4" if int8 does not fit
    tbonsai17) fetch_tbonsai || { RES[$m]="FETCH FAILED"; continue; }
               A=(hf "$W" --wformat tgsc --head-format tgsc --cap 512 --new 32 --cos ${COS:-0.99}) ;;
    tacit17|decider2b)
               W=$D/$([ $m = tacit17 ] && echo tacit-1.7b || echo decider-2b)
               A=(hf "$W" --cap 512 --new ${NEW:-8} --cos ${COS:-0.99}) ;;
    qwen3-coder-30b|qwen35-35b|minicpm5-15b|ling-mini-2)
               A=(hf "$W" --experts ${EXPERTS:-0} --wformat ${WF:-nvfp4} --head-format int8 --cap 512 --new ${NEW:-16} \
                  --cos ${COS:-0.97}) ;;
    nanbeige43-3b)
               A=(hf "$W" --cap 512 --new ${NEW:-16} --cos ${COS:-0.98} ${OX:-}) ;;
    *) RES[$m]="unknown name (ouro26 | tbonsai17 | tacit17 | decider2b | qwen3-coder-30b | qwen35-35b | minicpm5-15b | ling-mini-2 | nanbeige43-3b)"; continue ;;
  esac
  if [ ! -f "$W/config.json" ]; then RES[$m]="MISSING: no $W/config.json"; continue; fi
  if [[ $m == qwen3-coder-30b || $m == qwen35-35b || $m == tacit17 || $m == decider2b || $m == minicpm5-15b \
        || $m == ling-mini-2 || $m == nanbeige43-3b ]] && [ ! -s "$W/SHA256SUMS" ]; then
    RES[$m]="MISSING or still fetching (r8_fetch_experts.cmd fetch $m)"; continue; fi
  echo; echo "######## $(date +%H:%M:%S) $m: tools/llm_card.py ${A[*]}"
  card scrub
  timeout ${TMO:-10800} "$P" tools/llm_card.py "${A[@]}" 2>&1 | tee "/tmp/r8_new_$m.out"; rc=${PIPESTATUS[0]}
  card after
  RES[$m]="rc $rc; $(grep -E "^CHECK (PASS|FAIL)|STRICT|RESULT" "/tmp/r8_new_$m.out" | sed -E 's/; text .*//' | tr '\n' ' ' | cut -c1-600)"
done
echo; echo "######## $(date +%H:%M:%S) SUMMARY"
for m in "$@"; do echo "--- $m: ${RES[$m]}"; done
