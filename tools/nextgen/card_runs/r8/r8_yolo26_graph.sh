#!/bin/bash
# Claude: YOLO26n with its graph up to the six head convolutions resident on the card (tools/yolo26_card.py --graph,
# opentpu/onnx_graph.py): one chained run a frame; the end-to-end head (decode, top-300, row gather) on the device too, --strict-fpga. onnxruntime as the
# reference, COCO val2017 mAP for both. ECC before / after. No bitstream load, no rescan.
#   r8_yolo26_graph.sh [images, default 20]
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; P=$HOME/hfref/bin/python; CO=$HOME/coco; N=${1:-20}
M=$HOME/yolo26n/model.onnx
cd "$R" || exit 1
echo "== $(date +%T) $(git log --oneline -1 | cut -c1-90); YOLO26n resident graph, first $N COCO images"
export PYTHONPATH=$R
timeout 7200 "$P" tools/yolo26_card.py "$M" "$CO" --backend board --graph --strict-fpga --limit "$N" 2>&1 | grep -v Warning | \
  grep -vE "^ Average (Precision|Recall)" | tail -45
rc=${PIPESTATUS[0]}
echo "== $(date +%T) DONE rc $rc"
exit $rc
