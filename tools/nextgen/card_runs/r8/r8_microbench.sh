#!/bin/bash
# Claude: microbenchmarks of the card (PCIe DMA, DDR load+store, MXU int8 products, VPU kernels): tools/microbench_card.py --backend board.
# Read-only for the board's configuration: no bitstream load, no reset, no rescan; PCIe points use a scratch DRAM region from 1 GiB up.
#   r8_microbench.sh [--quick]
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; P=$HOME/hfref/bin/python
cd "$R" || exit 1
git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature \
  || { echo "SYNC FAILED (host tree: $(git log --oneline -1))"; exit 1; }
echo "== $(date +%T) $(git log --oneline -1 | cut -c1-90); card microbenchmarks"
export PYTHONPATH=$R
ODT=${ODT:-none}   # 2026-12-19: on 61eee804-ddrfloor drv40_nom40 made ch1 read corrected words in every calibration; the build values run clean (ODT=drv40_nom40 to apply it)
if [ "$ODT" != none ]; then
  echo "== $(date +%H:%M:%S) DDR3 preset $ODT"
  "$P" tools/ddr_odt_apply.py "$ODT" || { echo "== the preset failed; restored"; exit 1; }
  trap '"$P" tools/ddr_odt_apply.py --restore' EXIT
fi
OUT=$R/runs/microbench-$(date +%Y%m%d-%H%M%S); mkdir -p "$OUT"
timeout 3600 "$P" tools/microbench_card.py --backend board --json "$OUT/microbench.json" "$@" 2>&1 | cut -c1-400
rc=${PIPESTATUS[0]}
echo "== $(date +%T) DONE rc $rc (json in $OUT)"
exit $rc
