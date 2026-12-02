#!/bin/bash
# Claude: why MTP still reads corrected ECC errors on channel 0 after a fresh calibration (bench_all 2026-12-02: 12 of 12 MTP runs,
# 6-58 corrected, 0 uncorrectable) while r8_ddr_kinds the same day (calibration -> speed -> MTP qwen35) was clean.
# A: calibration -> MTP qwen35 at once.  B: calibration -> speed qwen35 -> MTP qwen35.  C: calibration -> MTP qwen35-2b at once.
# Each case after its own selfcal + loadcal ternary:4. Volatile only: no bitstream load, no rescan, no mode registers. ~30 minutes.
set -u
exec 9>/tmp/claude_run.lock
flock -n 9 || { echo "== another claude run is in progress: not started"; exit 75; }
export CLAUDE_LOCK_HELD=1
R=$HOME/openTPU_BitNET; C=tools/nextgen/card_runs/r8
cd "$R" || exit 1
git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature \
  || { echo "SYNC FAILED (host tree: $(git log --oneline -1))"; exit 1; }
echo "== $(date +%H:%M:%S) $(git log --oneline -1 | cut -c1-90)"
export PYTHONPATH=$R
cal() {
  echo; echo "#### $(date +%H:%M:%S) CASE $1: selfcal + loadcal ternary:4"
  "$R/.venv/bin/python" -m opentpu.host.memcal selfcal 2>&1 | tail -2
  OTPU_LOAD_KIND=ternary:4 "$R/.venv/bin/python" -m opentpu.host.loadcal --min-window 4 --tries 5 2>&1 | grep -E "try 5|narrowest|after calibration" | tail -2
}
F="^######## |after: build|FAILED|NOT TRUSTED|TTFT|Traceback"
cal A; bash $C/r8_mtp.sh qwen35 2>&1 | grep -E "$F" | cut -c1-200
cal B; bash $C/r8_speed.sh qwen35 2>&1 | grep -E "$F" | cut -c1-200
       bash $C/r8_mtp.sh qwen35 2>&1 | grep -E "$F" | cut -c1-200
cal C; bash $C/r8_mtp.sh qwen35-2b 2>&1 | grep -E "$F" | cut -c1-200
echo; echo "== $(date +%H:%M:%S) DONE"
