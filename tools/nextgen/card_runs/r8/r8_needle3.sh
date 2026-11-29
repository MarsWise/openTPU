#!/bin/bash
# Claude: Cactus Needle 3 (Cactus-Compute/needle3, Apache 2.0; 121M: 20 layers, mHC lanes, engram, Hadamard MLP) on
# the card: tools/needle3_card.py. A tool-calling prompt ("What's the weather like in Tbilisi right now?", tools
# get_weather / set_timer): its logits against the fp32 reference (host CPU), then 48 greedy tokens (the host's argmax
# over the card's row a token), the first 16 against the reference's. The checkpoint is fetched once into
# ~/llm_card/needle3 at most 2 MB/s, sha256 pinned. Zeros over DRAM first; ECC before / after. No bitstream load, no
# rescan, no calibration change.
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; P=$HOME/hfref/bin/python; M=$HOME/llm_card/needle3
cd "$R" || exit 1
git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature \
  || { echo "SYNC FAILED (host tree: $(git log --oneline -1))"; exit 1; }
echo "== $(date +%H:%M:%S) $(git log --oneline -1 | cut -c1-90)"
fetch() {   # file sha256
  mkdir -p "$M/$(dirname $1)"
  if [ -f "$M/$1" ] && echo "$2  $M/$1" | sha256sum -c --status; then return 0; fi
  echo "   fetching $1"
  curl -fL --limit-rate 2M -C - --retry 5 --retry-delay 10 -o "$M/$1" "https://huggingface.co/Cactus-Compute/needle3/resolve/main/$1" \
    && echo "$2  $M/$1" | sha256sum -c --status || { echo "   download / SHA256 failed: $1"; return 1; }
}
fetch checkpoints/needle3.safetensors c234c70dccc7a9115e7c41ac2e41d3655fea3b85c245dd898b46179fb90c6c0c &&
fetch tokenizer/tokenizer.model 97dfd5666620b19875deba9e55953d312364e7763bd08bee428b94f1b9491b25 &&
fetch tokenizer/tokenizer.vocab 7c87aa0da9f19b5d5a97824ec94555d6e73766f2a60e51e7ebe0b7c61ded3b33 || exit 1
export PYTHONPATH=$R
"$R/.venv/bin/python" -c "
from opentpu.host.board import Board, XdmaTransport
from opentpu.host import memcal
b = Board(XdmaTransport('/dev/xdma0'), check=False); b.scrub(force=True); i = b.info()
print('   scrubbed; build', hex(i.get('build_id') or 0), 'ECC', memcal.ecc(b.t), 'temp', i.get('temp_c'))"
echo; echo "######## $(date +%H:%M:%S) Needle 3: tool call on the card, the reference on the host"
timeout 7200 "$P" tools/needle3_card.py --weights "$M" --new ${NEW:-48} --ref \
  --ids 2,4,410,38,8,507,379,300,676,8122,5073,301,344,300,1548,309,850,3405,394,296,3402,301,439,327,350,300,732,301,540,327,8105,529,327,350,300,398,301,344,300,1666,3402,1331,390,498,8105,529,697,379,300,722,8122,2173,301,344,300,1582,296,1493,3080,1933,301,439,327,350,300,732,301,540,327,1024,327,350,300,960,301,344,300,1314,324,1113,1331,390,498,1024,1135,9,38,670,8121,8100,309,3405,975,324,431,8115,357,320,8097,1633,1678,8142,5,38,4,421,38
rc=$?
echo; echo "== $(date +%H:%M:%S) DONE rc $rc"
exit $rc
