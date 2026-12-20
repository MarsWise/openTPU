#!/bin/bash
# Claude: ResNet-18 (torchvision IMAGENET1K_V1) with its whole graph resident on the card (opentpu/onnx_graph.py,
# tools/resnet_graph.py): one chained run a frame, no host operator between input and logits. torch fp32 as the
# reference on COCO photographs (agreement, not ImageNet accuracy). No bitstream load, no rescan.
#   r8_resnet_graph.sh [images, default 20]
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; P=$HOME/hfref/bin/python; CO=$HOME/coco/val2017; N=${1:-20}
CK=$HOME/resnet18/resnet18.pth
cd "$R" || exit 1
echo "== $(date +%T) $(git log --oneline -1 | cut -c1-90); ResNet-18 resident graph, first $N COCO images"
[ -f "$CK" ] || { echo "== no $CK (r8_resnet.sh downloads it)"; exit 1; }
export PYTHONPATH=$R
timeout 3600 "$P" tools/resnet_graph.py "$CK" "$CO" --backend board --limit "$N" 2>&1 | grep -v Warning | tail -40
rc=${PIPESTATUS[0]}
echo "== $(date +%T) DONE rc $rc"
exit $rc
