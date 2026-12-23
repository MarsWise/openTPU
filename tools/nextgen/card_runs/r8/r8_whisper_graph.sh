#!/bin/bash
# Claude: Whisper large-v3-turbo with the encoder as one resident graph on the card (tools/whisper_card.py --graph,
# opentpu/whisper_graph.py: features written once, one chained run, the output read once), the decoder through torchdev
# as in the bench's whisper section (int8 hi + lo weights, --strict-fpga). Checks: encoder cos vs fp32 over the speech's
# rows, the transcript vs fp32, ECC. No bitstream load, no rescan.
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; P=$HOME/claude_venv/bin/python; M=$HOME/models/whisper-large-v3-turbo
cd "$R" || exit 1
echo "== $(date +%T) $(git log --oneline -1 | cut -c1-90); Whisper encoder graph"
export PYTHONPATH=$R
# 2026-12-24: one int8 pass (no --wsplit hi + lo): encoder 31.5 -> 23.4 s, image 1339 -> 727 MiB; on 4 clips (speech.wav +
# 3 Kokoro clips made on the card) every transcript equals fp32 with and without wsplit, the encoder cosines 0.976-0.988 both
# ways (wsplit not better on 2 of 4). --wsplit as an extra argument restores it.
timeout 7200 "$P" tools/whisper_card.py "$M" --audio "$M/speech.wav" --new 64 --graph --strict-fpga "$@" 2>&1 \
  | grep -v -E "^\[transformers\]|Loading weights|encoder layer|^  (device|host) " | tail -60
rc=${PIPESTATUS[0]}
echo "== $(date +%T) DONE rc $rc"
exit $rc
