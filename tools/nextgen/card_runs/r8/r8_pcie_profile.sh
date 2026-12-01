#!/bin/bash
# Claude: where Board.write / Board.read lose the difference between the raw XDMA rate (~3 GB/s) and the microbenchmark's 1.2 GB/s.
# Part A is host CPU only (the de-interleave copies); part B DMAs into the microbenchmark's scratch area (1 GiB), no run, no bitstream load / reset / rescan.
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; P=$HOME/hfref/bin/python
cd "$R" || exit 1
git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature || { echo "SYNC FAILED"; exit 1; }
echo "== $(date +%T) $(git log --oneline -1 | cut -c1-90)"
export PYTHONPATH=$R
echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null); freq MHz: $(awk '/cpu MHz/{s+=$4;n++}END{printf "%.0f avg of %d", s/n, n}' /proc/cpuinfo); model: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
timeout 900 "$P" tools/pcie_path_profile.py --mb 16 --reps 8 2>&1 | tail -70
echo "== $(date +%T) DONE"
