#!/bin/bash
# Claude: which loadcal kind clears the DDR3 channel-0 ECC errors of r5x lean ed482f26 under the models that showed them
# (bench_all 2026-12-01: llm_speed qwen35 / lfm2 / bitnet and mtp qwen35 had ECC errors on channel 0, with the loadcal of the
# previous section = fp4, 16 rows; ddr_check with ternary:4 was clean). Per kind: the core CPU's selfcal, zeros, loadcal under
# the kind (--min-window 4, up to 5 tries), then r8_speed.sh qwen35 lfm2 bitnet and r8_mtp.sh qwen35. A run with a nonzero
# ECC counter is NOT TRUSTED. Volatile only (the PHY's taps): no bitstream load, no rescan, no mode registers. ~30-40 minutes.
#   KINDS="ternary:4 int8:4 fp4" (default)   REPS=n (default 1: each kind n times)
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
ecc() { "$R/.venv/bin/python" -c "
from opentpu.host.board import Board, XdmaTransport
from opentpu.host import memcal
b = Board(XdmaTransport('/dev/xdma0'), check=False)
b.scrub(force=True)
i = b.info()
print('   build', hex(i.get('build_id') or 0), 'ECC', memcal.ecc(b.t), 'ECC_DED', bool(i['status'] & (1 << 9)), 'temp', i.get('temp_c'))"; }
for k in ${KINDS:-ternary:4 int8:4 fp4}; do
  for r in $(seq 1 "${REPS:-1}"); do
    echo; echo "#### $(date +%H:%M:%S) KIND $k rep $r: selfcal + loadcal"
    "$R/.venv/bin/python" -m opentpu.host.memcal selfcal 2>&1 | tail -2
    OTPU_LOAD_KIND="$k" "$R/.venv/bin/python" -m opentpu.host.loadcal --min-window 4 --tries 5
    case $? in 0) ;; 3) echo "   (a lane stays under 4 taps: its words may be wrong; ECC will say)" ;; *) echo "== KIND $k: calibration failed"; continue ;; esac
    ecc
    echo "#### $(date +%H:%M:%S) KIND $k: speed qwen35 lfm2 bitnet"
    bash $C/r8_speed.sh qwen35 lfm2 bitnet 2>&1 | grep -E "^######## |after: build|FAILED|TTFT|Traceback|ECC_DED" | cut -c1-210
    echo "#### $(date +%H:%M:%S) KIND $k: mtp qwen35"
    bash $C/r8_mtp.sh qwen35 2>&1 | grep -E "^######## |after: build|FAILED|NOT TRUSTED|MTP acceptance|Traceback" | cut -c1-210
  done
done
echo; echo "== $(date +%H:%M:%S) DONE"
