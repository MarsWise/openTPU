#!/bin/bash
# Claude: vllm-sr/d3-edge (Qwen3.5-0.8B non-causal + code readout) with the backbone and the readout as one resident graph
# a question (tools/d3_card.py --graph, opentpu/qwen35_graph.py). Checks: option logits vs fp32, same answers, ECC.
# No bitstream load, no rescan.
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; P=$HOME/claude_venv/bin/python
cd "$R" || exit 1
echo "== $(date +%T) $(git log --oneline -1 | cut -c1-90); d3-edge resident graph"
export PYTHONPATH=$R
timeout 3600 "$P" tools/d3_card.py $HOME/llm_card/d3-edge --graph --strict-fpga "$@" 2>&1 | grep -v -E "^\[transformers\]|Loading weights|^  (device|host) " | tail -60
rc=${PIPESTATUS[0]}
echo "== $(date +%T) DONE rc $rc"
exit $rc
