#!/bin/bash
# Claude 2026-12-02: which int8 point (weights, MM inputs, K, V) costs Qwen2-Math / R1-Distill their accuracy
# (card 2026-12-02: prompt logits' cosine 0.95-0.998; Qwen2.5-Coder 1.5B >= 0.999 as the control). Host CPU only:
# no card, no lock. tools/quant_ablation.py per model.   r8_quant_ablation.sh [name ...]
set -u
R=$HOME/openTPU_BitNET; P=$HOME/hfref/bin/python
cd "$R" || exit 1
git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature \
  || { echo "SYNC FAILED (host tree: $(git log --oneline -1))"; exit 1; }
echo "== $(date +%T) $(git log --oneline -1 | cut -c1-90); free memory $(free -g | awk '/Mem/ {print $7}') GB"
want=("$@"); [ ${#want[@]} = 0 ] && want=(qwen2-math-1.5b r1-distill-1.5b deepscaler-1.5b qwen25-coder-1.5b)
for m in "${want[@]}"; do
  [ -s "$HOME/llm_card/$m/SHA256SUMS" ] || { echo "== $m: not fetched"; continue; }
  echo; echo "######## $(date +%T) $m"
  PYTHONPATH=$R timeout 3600 "$P" tools/quant_ablation.py "$HOME/llm_card/$m"
done
echo "== $(date +%T) DONE"
