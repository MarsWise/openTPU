#!/bin/bash
# Claude: MiniCPM-V 4.7 (openbmb/MiniCPM-V-4.7-35B-A3B, Apache 2.0; Qwen3.5-35B-A3B's backbone + a NaViT tower) on the
# card (docs/minicpmv.md): an image question, otpu-chat --strict-fpga, greedy; the tower, projector and the language
# model on the card, the routed experts streamed from the pool. Once: the slim checkpoint (every tensor but the routed
# experts, tools/offload/strip_experts.py, ~6 GB) and the expert pool (pack_pool.py, fp4, ~17.5 GB, workers) from the
# whole checkpoint the .cmd copied (70 GB). FULL_DONE=rm removes the whole copy after both are made (default: kept).
# No bitstream load, no rescan.
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET
P=$HOME/hfref/bin/python            # (the .venv has no safetensors)
FULL=$R/models/MiniCPM-V-4.7-35B-A3B-full; SLIM=$R/models/MiniCPM-V-4.7-35B-A3B
cd "$R" || exit 1
git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature \
  || { echo "SYNC FAILED (host tree: $(git log --oneline -1))"; exit 1; }
echo "== $(date +%H:%M:%S) $(git log --oneline -1 | cut -c1-90)"
export PYTHONPATH=$R
# DDR3 termination: the sweep of 2026-11-29 found only drive 40 ohm / RTT_NOM 40 without ECC events under load
# (tools/ddr_odt_sweep.py; one clean run of six, not yet repeated). ODT=none leaves the build's values; the
# preset is volatile and put back when this script ends.
ODT=${ODT:-none}   # 2026-12-19: on 61eee804-ddrfloor drv40_nom40 made ch1 read corrected words in every calibration; the build values run clean (ODT=drv40_nom40 to apply it)
if [ "$ODT" != none ]; then
  echo "== $(date +%H:%M:%S) DDR3 preset $ODT"
  "$P" tools/ddr_odt_apply.py "$ODT" || { echo "== the preset failed; restored"; exit 1; }
  trap '"$P" tools/ddr_odt_apply.py --restore' EXIT
fi
export OTPU_PROG_CACHE=$HOME/otpu-cache/prog OTPU_IMG_CACHE=$HOME/otpu-cache/img
export OTPU_PROG_CACHE_FREE_GB=5 OTPU_IMG_CACHE_FREE_GB=5; mkdir -p "$OTPU_PROG_CACHE" "$OTPU_IMG_CACHE"
df -h "$R/models" | tail -1 | sed 's/^/   disk: /'; free -g | sed -n 2p | sed 's/^/   memory (GB): /'
POOL=$("$P" -c "from opentpu.host.streamed import default_pool; print(default_pool('$SLIM', 'fp4'))")
if [ ! -f "$SLIM/model.safetensors" ]; then
  [ -f "$FULL/.copied" ] || { echo "== no whole checkpoint in $FULL (r8_minicpmv.cmd copies it)"; exit 1; }
  echo "== $(date +%H:%M:%S) the slim checkpoint: $SLIM"
  "$P" tools/offload/strip_experts.py "$FULL" "$SLIM" || exit 1
fi
card() { "$P" -c "
import sys
from opentpu.host.board import Board, XdmaTransport
from opentpu.host import memcal
b = Board(XdmaTransport('/dev/xdma0'), check=False)
if sys.argv[1] == 'scrub': b.scrub(force=True)
i = b.info()
print('   ' + sys.argv[1] + ': build', hex(i.get('build_id') or 0), 'ECC', memcal.ecc(b.t), 'ECC_DED', bool(i['status'] & (1 << 9)))" "$1"; }
IMG=${IMG:-$HOME/yolox_ref/assets/dog.jpg}
[ -f "$IMG" ] || { echo "== no image $IMG"; exit 1; }
chat() { timeout 7200 "$P" -m opentpu.host.chat --model "$SLIM" --pool "$POOL" --backend board --strict-fpga --plain \
  --greedy --max-new 48 --max-slices ${SLICES:-1} --image "$IMG" \
  --prompt "${Q:-What is in this picture? Name the animal and the vehicles.}" 2>&1 | tee /tmp/minicpmv_chat.out
  return ${PIPESTATUS[0]}; }
card scrub
echo; echo "######## $(date +%H:%M:%S) MiniCPM-V 4.7 35B-A3B on the card: $IMG, ${SLICES:-1} slice(s)"
chat; rc=$?
# the chat checks the pool before it builds the image and stops with the commands to pack it: they are run with
# the whole checkpoint as MODEL (the slim one has no experts), by workers
hint=$(grep -o "\(OTPU_FORMATS=[^ ]* \)\?python3 tools/offload/pack_pool.py [^ ]* [^ ]* init --wformat [^ ,]*" /tmp/minicpmv_chat.out | head -1)
if [ $rc -ne 0 ] && [ -n "$hint" ]; then
  [ -f "$FULL/.copied" ] || { echo "== the pool needs packing and there is no whole checkpoint in $FULL (r8_minicpmv.cmd)"; exit 1; }
  env_=$(echo "$hint" | grep -o "^OTPU_FORMATS=[^ ]*"); cmd=${hint#"$env_ "}
  set -- $cmd; wf=$7
  n=$(( $(nproc) / 2 )); [ $n -gt 8 ] && n=8; [ $n -lt 1 ] && n=1
  echo "== $(date +%H:%M:%S) packing the expert pool $POOL from $FULL ($n workers, --wformat $wf $env_)"
  [ -f "$POOL" ] || env $env_ "$P" tools/offload/pack_pool.py "$FULL" "$POOL" init --wformat "$wf" || exit 1
  for i in $(seq 0 $((n - 1))); do env $env_ "$P" tools/offload/pack_pool.py "$FULL" "$POOL" pack $i $n --wformat "$wf" & done; wait
  env $env_ "$P" tools/offload/pack_pool.py "$FULL" "$POOL" info --wformat "$wf" | head -3
  [ "${FULL_DONE:-}" = rm ] && { echo "   removing the whole copy $FULL"; rm -rf "$FULL"; }
  card scrub
  echo; echo "######## $(date +%H:%M:%S) MiniCPM-V 4.7 35B-A3B on the card (pool packed)"
  chat; rc=$?
fi
# REF=1: HF's own greedy reply to the same image and question (tools/minicpmv_hf.py: HF's processor, tower and language model,
# the experts read lazily from the whole checkpoint, on the host CPU, bfloat16 when the host has under 14 GB: slow, ~an hour),
# and the card's reply text compared with it (tools/ref_text_compare.py). A check, not part of the run; needs $FULL.
if [ "${REF:-}" = 1 ] && [ $rc -eq 0 ]; then
  if [ ! -f "$FULL/.copied" ]; then echo "== REF=1 needs the whole checkpoint $FULL (FULL_DONE=rm removed it?): REFERENCE NOT RUN"
  else
    dt=bfloat16; [ "$(free -g | awk 'NR==2{print $2}')" -ge 14 ] && dt=float32
    echo; echo "######## $(date +%H:%M:%S) HF reference ($dt, lazy experts, host CPU)"
    timeout 14400 "$P" tools/minicpmv_hf.py greedy "$FULL" /tmp/minicpmv_ref.json --image "$IMG" \
      --prompt "${Q:-What is in this picture? Name the animal and the vehicles.}" -n 48 --max-slices ${SLICES:-1} --dtype $dt \
      && "$P" -c "import json; print('   HF reply:', json.load(open('/tmp/minicpmv_ref.json'))['text'])" \
      && "$P" tools/ref_text_compare.py /tmp/minicpmv_ref.json /tmp/minicpmv_chat.out || echo "== REFERENCE FAILED or did not match (see above)"
  fi
fi
card after
echo; echo "== $(date +%H:%M:%S) DONE rc $rc"
exit $rc
