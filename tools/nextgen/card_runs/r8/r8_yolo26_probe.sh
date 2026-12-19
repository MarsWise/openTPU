#!/bin/bash
# Claude: YOLO26n per-convolution probe on the card: every device conv is compared with the host numpy conv on the SAME input
# (cosine, NaN count, zero share); the first N convs (default 12) of one COCO image; --all for all. ECC before / after.
# No bitstream load, no rescan.   r8_yolo26_probe.sh [convs, default 12]
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; P=$HOME/hfref/bin/python; CO=$HOME/coco; N=${1:-12}
M=$HOME/yolo26n/model.onnx
cd "$R" || exit 1
git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature \
  || { echo "SYNC FAILED (host tree: $(git log --oneline -1))"; exit 1; }
echo "== $(date +%T) $(git log --oneline -1 | cut -c1-90); YOLO26n, first $N device convs"
[ -f "$M" ] || { echo "== no $M (r8_yolo26.cmd copies it from C:\\ai-models\\vision\\yolo26n)"; exit 1; }
[ -d "$CO/val2017" ] || { echo "== no COCO in $CO"; exit 1; }
sha256sum "$M" | cut -c1-16 | sed 's/^/   model.onnx sha256 /'
for m in onnx onnxruntime pycocotools; do
  "$P" -c "import $m" 2>/dev/null || { echo "   installing $m into $P's environment"; "${P%/python}/pip" install -q "$m" || echo "   ($m install failed)"; }
done
export PYTHONPATH=$R OTPU_MM_K0_REPORT=1
ODT=${ODT:-none}   # 2026-12-19: on 61eee804-ddrfloor drv40_nom40 made ch1 read corrected words in every calibration; the build values run clean (ODT=drv40_nom40 to apply it)
if [ "$ODT" != none ]; then
  echo "== $(date +%H:%M:%S) DDR3 preset $ODT"
  "$P" tools/ddr_odt_apply.py "$ODT" || { echo "== the preset failed; restored"; exit 1; }
  trap '"$P" tools/ddr_odt_apply.py --restore' EXIT
fi
IMG=$(ls "$CO"/val2017/*.jpg | head -1)
echo; echo "######## $(date +%T) the card probe on $IMG"
if [ "$N" = all ]; then A="--all"; else A="--limit $N"; fi
timeout 7200 "$P" tools/yolo26_probe.py "$M" --image "$IMG" --backend board $A 2>&1 | tail -150
rc=${PIPESTATUS[0]}
echo "== $(date +%T) DONE rc $rc"
exit $rc
