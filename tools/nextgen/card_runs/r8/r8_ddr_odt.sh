#!/bin/bash
# Claude: DDR3 termination / drive sweep (MR1 drive and RTT_NOM, MR2 RTT_WR), approved by the user 2026-11-29:
# tools/ddr_odt_sweep.py. Per setting the host calibrates both channels with it, zeros the DRAM, runs PaddleOCR-VL's
# vision tower (the load that found the margin) and reads ECC. The mode registers are volatile: at the end the core's
# CPU calibrates both channels again with the build's values (a bitstream load restores them too). No bitstream load,
# no rescan. Not during another run. TRIALS=base,nom120 to run a subset.
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; P=$HOME/hfref/bin/python
cd "$R" || exit 1
git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature \
  || { echo "SYNC FAILED (host tree: $(git log --oneline -1))"; exit 1; }
echo "== $(date +%H:%M:%S) $(git log --oneline -1 | cut -c1-90)"
[ -f "$R/models/PaddleOCR_VL_1.6/model.safetensors" ] || { echo "== no PaddleOCR-VL in models/ (r8_paddleocr.cmd copies it)"; exit 1; }
export PYTHONPATH=$R OTPU_MM_K0_REPORT=1
# LOADCAL=1 (the default now): the read taps centred under the core's load after each calibration, as after a
# bitstream load (2026-11-29's first sweep measured at the idle taps: every trial read errors, drive 40 ohm the fewest)
if [ "${LOADCAL:-1}" = 1 ]; then X="--loadcal"; : "${TRIALS:=base,drv40,drv40_nom120,drv40_nom40,drv40_nomoff,drv40_wroff}"; else X=""; fi
timeout 14400 "$P" tools/ddr_odt_sweep.py $X ${TRIALS:+--trials $TRIALS}
rc=$?
echo; echo "== $(date +%H:%M:%S) DONE rc $rc"
exit $rc
