#!/bin/bash
# Claude 2026-12-02: the expert models that are on the host (r8_fetch_experts.sh), one after another on the card through
# r8_llm.sh: the prompt's logits against the fp32 reference, the next token, 32 greedy tokens picked on the card, ECC
# (calibration checked first: tools/ddr_cal_gate.py inside the ODT preset). A model not on the host is listed MISSING.
#   r8_experts.sh [name ...]    (default: all of them)
set -u
exec 9>/tmp/claude_run.lock
flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
export CLAUDE_LOCK_HELD=1
R=$HOME/openTPU_BitNET; C=tools/nextgen/card_runs/r8
want=("$@"); [ ${#want[@]} = 0 ] && want=(hamai-science-1b qwen2-math-1.5b r1-distill-1.5b deepscaler-1.5b qwen25-coder-1.5b qwen25-coder-3b)
cd "$R" || exit 1
declare -A RES
for m in "${want[@]}"; do
  # SHA256SUMS: written when r8_fetch_experts.sh has every file of the model (a half-fetched one is not run)
  if [ ! -s "$HOME/llm_card/$m/SHA256SUMS" ]; then RES[$m]="MISSING or still fetching (r8_fetch_experts.cmd fetch $m)"; continue; fi
  echo; echo "######## $(date +%T) $m"
  bash $C/r8_llm.sh "$m" 2>&1 | tee "/tmp/r8_expert_$m.out"; rc=${PIPESTATUS[0]}
  RES[$m]="rc $rc; $(grep -E "^CHECK (PASS|FAIL)|STRICT FPGA-ONLY|ECC:" "/tmp/r8_expert_$m.out" | sed -E 's/\(rows .*//; s/; text .*//' | tr '\n' ' ' | cut -c1-400)"
done
echo; echo "######## $(date +%T) SUMMARY"
for m in "${want[@]}"; do echo "--- $m: ${RES[$m]}"; done
