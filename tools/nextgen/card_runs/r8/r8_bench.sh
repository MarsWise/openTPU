#!/bin/bash
# Claude: the benchmark suite on the loaded firmware, one run holds the card's lock for all of it. Profiles:
#   quick (default): host<->card DMA (tools/dma_bench.py), the MXU weight stream beside DMA traffic (tools/rw_bench.py card),
#                    LLM decode / prefill / TTFT (r8_speed.sh: qwen3 qwen35 lfm2 bitnet), batched decode (tools/batch_bench.py)
#   full:            quick + TTFT (r8_ttft.sh) + Needle 3 (r8_needle3.sh) + Kokoro (r8_kokoro.sh) + SD 512 px (r8_sd.sh)
#                    + YOLOX COCO-100 (r8_coco.sh 100) + YOLO26n 20 images (r8_yolo26.sh 20)
# Each section prints its own numbers; at the end a SUMMARY lists the lines that carry a measurement (tok/s, TTFT, cycles,
# s/image, mAP, GB/s) and every section's exit code. ECC is read before and after each section by the section itself;
# a section whose ECC changed is NOT TRUSTED (its numbers are printed, not endorsed). No bitstream load, no rescan.
#   r8_bench.sh [quick|full]
set -u
exec 9>/tmp/claude_run.lock
flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
export CLAUDE_LOCK_HELD=1
R=$HOME/openTPU_BitNET; P=$HOME/hfref/bin/python; PROFILE=${1:-quick}; D=/tmp/bench; LOG=/tmp/bench_sections.log
cd "$R" || exit 1
git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature \
  || { echo "SYNC FAILED (host tree: $(git log --oneline -1))"; exit 1; }
echo "== $(date +%T) benchmark suite '$PROFILE' at $(git log --oneline -1 | cut -c1-90)"
export PYTHONPATH=$R OTPU_MM_K0_REPORT=1
: > "$LOG"
section() {   # name, command...
  local n=$1; shift
  echo; echo "######## $(date +%T) BENCH $n"
  "$@" 2>&1 | tee "/tmp/bench_$n.out"
  local rc=${PIPESTATUS[0]}
  echo "== BENCH $n rc $rc" | tee -a "$LOG"
}
child() {     # name, script, args...   (the .sh files are in /tmp, CRLF-stripped copies in $D)
  local n=$1 s=$2; shift 2
  [ -f "$D/$s" ] || { echo "== BENCH $n: $s is not here"; echo "== BENCH $n rc 127" >> "$LOG"; return; }
  section "$n" bash "$D/$s" "$@"
}
section dma "$R/.venv/bin/python" tools/dma_bench.py --json /tmp/bench_dma.json
section rw_stream "$R/.venv/bin/python" tools/rw_bench.py card --modes mm,mm+st,mm+ld,st,ld --mb 8 --json /tmp/bench_rw.json
child llm_speed r8_speed.sh qwen3 qwen35 lfm2 bitnet
section batched_decode "$P" tools/batch_bench.py --model qwen3 --backend board --slots 8
if [ "$PROFILE" = full ]; then
  child ttft r8_ttft.sh
  child needle3 r8_needle3.sh
  child kokoro r8_kokoro.sh
  child sd512 r8_sd.sh
  child yolox_coco100 r8_coco.sh 100
  child yolo26n r8_yolo26.sh 20
fi
echo; echo "######## $(date +%T) SUMMARY (measurement lines of each section; the sections' own CHECK / ECC lines decide trust)"
for f in /tmp/bench_*.out; do
  n=${f#/tmp/bench_}; n=${n%.out}
  echo "--- $n"
  grep -E "tok/s|TTFT|Mcycles|Gcycles|cycles|s/image|mAP|GB/s|MB/s|us\b|latency|ECC|RESULT" "$f" | tail -14
done
echo; echo "######## sections"; cat "$LOG"
echo "== $(date +%T) DONE"
