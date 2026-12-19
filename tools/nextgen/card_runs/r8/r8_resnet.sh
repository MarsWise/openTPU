#!/bin/bash
# Claude: ResNet-18 (torchvision IMAGENET1K_V1) on the card: Conv+Relu, Add, MaxPool, GlobalAveragePool, Gemm on the device kernels
# (opentpu/onnx_device.py, tools/resnet_card.py), torch fp32 as the reference on COCO photographs (agreement, not ImageNet accuracy).
# The checkpoint is downloaded once to ~/resnet18/ (pinned sha256 prefix f37072fd47e89c5e). No bitstream load, no rescan.
#   r8_resnet.sh [images, default 20]
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; P=$HOME/hfref/bin/python; CO=$HOME/coco/val2017; N=${1:-20}
CK=$HOME/resnet18/resnet18.pth
cd "$R" || exit 1
git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature \
  || { echo "SYNC FAILED (host tree: $(git log --oneline -1))"; exit 1; }
echo "== $(date +%T) $(git log --oneline -1 | cut -c1-90); ResNet-18, first $N COCO images"
mkdir -p "$HOME/resnet18"
[ -f "$CK" ] || curl -fsSL -o "$CK" https://download.pytorch.org/models/resnet18-f37072fd.pth || { echo "== no $CK and no download"; exit 1; }
[ -d "$CO" ] || { echo "== no $CO"; exit 1; }
for m in torchvision onnx; do
  "$P" -c "import $m" 2>/dev/null || { echo "   installing $m"; "${P%/python}/pip" install -q "$m" || echo "   ($m install failed)"; }
done
export PYTHONPATH=$R OTPU_MM_K0_REPORT=1
ODT=${ODT:-none}   # 2026-12-19: on 61eee804-ddrfloor drv40_nom40 made ch1 read corrected words in every calibration; the build values run clean (ODT=drv40_nom40 to apply it)
if [ "$ODT" != none ]; then
  echo "== $(date +%H:%M:%S) DDR3 preset $ODT"
  "$P" tools/ddr_odt_apply.py "$ODT" || { echo "== the preset failed; restored"; exit 1; }
  trap '"$P" tools/ddr_odt_apply.py --restore' EXIT
fi
timeout 7200 "$P" tools/resnet_card.py "$CK" "$CO" --backend board --limit "$N" 2>&1 | tail -60
rc=${PIPESTATUS[0]}
echo "== $(date +%T) DONE rc $rc"
exit $rc
