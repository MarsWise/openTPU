#!/bin/bash
# Claude: YOLO26n on the card: every convolution (MXU conv2d / VPU depthwise2d, SiLU fused) is a card program, the rest of the
# graph runs on the HOST (opentpu/onnx_device.py: Concat / Slice / Reshape / MaxPool / Add / MatMul / Softmax / the head), so
# this is NOT a fully FPGA-executed model; the placement report says what ran where. Against onnxruntime per image
# (logits cosine, matched detections), and COCO val2017 mAP for both. ECC before / after. No bitstream load, no rescan.
#   r8_yolo26.sh [images, default 20]
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; P=$HOME/hfref/bin/python; CO=$HOME/coco; N=${1:-20}
M=$HOME/yolo26n/model.onnx
cd "$R" || exit 1
git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature \
  || { echo "SYNC FAILED (host tree: $(git log --oneline -1))"; exit 1; }
echo "== $(date +%T) $(git log --oneline -1 | cut -c1-90); YOLO26n, first $N COCO images"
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
OUT=$R/runs/yolo26-$(date +%Y%m%d-%H%M%S); mkdir -p "$OUT"
echo; echo "######## $(date +%T) the card (onnxruntime on the host as the reference)"
timeout 14400 "$P" tools/yolo26_card.py "$M" "$CO" --backend board --limit "$N" --out "$OUT/dets.json" 2>&1 \
  | grep -vE "^(loading|Done|creating|index created|DONE|Loading|Running per|Evaluate annotation|Accumulating)" | tail -60
rc=${PIPESTATUS[0]}
echo "== $(date +%T) DONE rc $rc (detections in $OUT)"
exit $rc
