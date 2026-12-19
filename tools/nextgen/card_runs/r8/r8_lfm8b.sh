#!/bin/bash
# Claude: LFM2.5-8B-A1B (LiquidAI, LFM Open License; a 8.3B MoE, 1.5B active) on the card with its experts streamed
# from a pool file on the host into slots in the card's DRAM (opentpu/host/streamed.py, docs/host.md): otpu-chat
# --strict-fpga, greedy, 64 new tokens; expert hits and MB streamed a token, ECC before / after. The checkpoint
# (17 GB) is fetched once into models/LFM2.5-8B-A1B at most 2 MB/s (about 2.5 hours), sha256 pinned; the pool is
# packed once by the commands otpu-chat prints when it is missing (4 workers). No bitstream load, no rescan.
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; M=$R/models/LFM2.5-8B-A1B
# the reference environment: the .venv has no safetensors (2026-11-29: otpu-chat stopped at LazyWeights)
P=$HOME/hfref/bin/python
cd "$R" || exit 1
git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature \
  || { echo "SYNC FAILED (host tree: $(git log --oneline -1))"; exit 1; }
echo "== $(date +%H:%M:%S) $(git log --oneline -1 | cut -c1-90)"
mkdir -p "$M"
get() {   # file [sha256]
  if [ -s "$M/$1" ] && { [ -z "${2:-}" ] || echo "$2  $M/$1" | sha256sum -c --status; }; then return 0; fi
  echo "   fetching $1"
  curl -fL --limit-rate 2M -C - --retry 20 --retry-delay 20 -o "$M/$1" "https://huggingface.co/LiquidAI/LFM2.5-8B-A1B/resolve/main/$1" \
    || { echo "   download failed: $1 (run again: it resumes)"; return 1; }
  [ -z "${2:-}" ] || echo "$2  $M/$1" | sha256sum -c --status || { echo "   SHA256 MISMATCH: $1"; mv "$M/$1" "$M/$1.bad"; return 1; }
}
for f in config.json generation_config.json tokenizer_config.json chat_template.jinja LICENSE; do get $f || exit 1; done
get tokenizer.json 695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41 || exit 1
get model.safetensors c9b9e3c4b3be50b576e6da8c02de1b4223614ffe131d812abf92bb84421f6217 || exit 1
export PYTHONPATH=$R
# DDR3 termination: drive 40 ohm / RTT_NOM 40 (tools/ddr_odt_apply.py) was the only sweep setting without ECC events
# under load in both sweeps of 2026-11-29; MiniCPM-V ran clean with it. ODT=none leaves the build's values; the
# preset is volatile and put back when this script ends.
ODT=${ODT:-none}   # 2026-12-19: on 61eee804-ddrfloor drv40_nom40 made ch1 read corrected words in every calibration; the build values run clean (ODT=drv40_nom40 to apply it)
if [ "$ODT" != none ]; then
  echo "== $(date +%H:%M:%S) DDR3 preset $ODT"
  "$P" tools/ddr_odt_apply.py "$ODT" || { echo "== the preset failed; restored"; exit 1; }
  trap '"$P" tools/ddr_odt_apply.py --restore' EXIT
fi
export OTPU_PROG_CACHE=$HOME/otpu-cache/prog OTPU_IMG_CACHE=$HOME/otpu-cache/img
export OTPU_PROG_CACHE_FREE_GB=5 OTPU_IMG_CACHE_FREE_GB=5; mkdir -p "$OTPU_PROG_CACHE" "$OTPU_IMG_CACHE"
card() { "$P" -c "
import sys
from opentpu.host.board import Board, XdmaTransport
from opentpu.host import memcal
b = Board(XdmaTransport('/dev/xdma0'), check=False)
if sys.argv[1] == 'scrub': b.scrub(force=True)
i = b.info()
print('   ' + sys.argv[1] + ': build', hex(i.get('build_id') or 0), 'ECC', memcal.ecc(b.t), 'ECC_DED', bool(i['status'] & (1 << 9)))" "$1"; }
chat() { timeout 7200 "$P" -m opentpu.host.chat --model "$M" --backend board --strict-fpga --wformat auto --cap 1024 \
  --plain --greedy --max-new 64 --prompt "The capital of France is" 2>&1 | tee /tmp/lfm8b_chat.out; return ${PIPESTATUS[0]}; }
card scrub
echo; echo "######## $(date +%H:%M:%S) LFM2.5-8B-A1B, experts streamed"
chat; rc=$?
hint=$(grep -o "\(OTPU_FORMATS=[^ ]* \)\?python3 tools/offload/pack_pool.py [^ ]* [^ ]* init --wformat [^ ,]*" /tmp/lfm8b_chat.out | head -1)
if [ $rc -ne 0 ] && [ -n "$hint" ]; then
  echo "== the pool is missing or stale: packing it (4 workers): $hint"
  env_=$(echo "$hint" | grep -o "^OTPU_FORMATS=[^ ]*"); cmd=${hint#"$env_ "}
  set -- $cmd; model=$3; pool=$4; wf=$7
  env $env_ "$P" tools/offload/pack_pool.py "$model" "$pool" init --wformat "$wf" || exit 1
  for i in 0 1 2 3; do env $env_ "$P" tools/offload/pack_pool.py "$model" "$pool" pack $i 4 --wformat "$wf" & done; wait
  card scrub
  echo; echo "######## $(date +%H:%M:%S) LFM2.5-8B-A1B, experts streamed (pool packed)"
  chat; rc=$?
fi
card after
echo; echo "== $(date +%H:%M:%S) DONE rc $rc"
exit $rc
