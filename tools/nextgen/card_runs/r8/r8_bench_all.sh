#!/bin/bash
# Claude: ONE resumable benchmark of every model family on the loaded firmware (strict-FPGA audit in each section's own log).
# State in ~/bench_all: a section that finished with rc 0 is skipped on the next run, so a power cut or a stop costs the running section only.
#   r8_bench_all.sh [--reset] [--only name,name] [--list]
# Sections run in the order of cost (cheap first); each is the model's own launcher (the same CHECK / ECC / audit lines as when run alone;
# a section whose ECC changed is NOT TRUSTED). A model whose weights are not on the host is reported MISSING (run its own .cmd once to fetch them).
# Output: ~/bench_all/<section>.out, ~/bench_all/summary.txt (the measurement lines), ~/bench_all/sections.tsv (name, rc, seconds, ended).
# No bitstream load, no reset, no rescan.
set -u
exec 9>/tmp/claude_run.lock
flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
export CLAUDE_LOCK_HELD=1
R=$HOME/openTPU_BitNET; P=$HOME/hfref/bin/python; S=$HOME/bench_all; mkdir -p "$S"
ONLY=""; RESET=0; LIST=0
while [ $# -gt 0 ]; do case "$1" in --reset) RESET=1;; --only) shift; ONLY=",$1,";; --list) LIST=1;; esac; shift; done
cd "$R" || exit 1
git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature \
  || { echo "SYNC FAILED (host tree: $(git log --oneline -1))"; exit 1; }
C=tools/nextgen/card_runs/r8
export PYTHONPATH=$R OTPU_MM_K0_REPORT=1
[ $RESET = 1 ] && { rm -f "$S"/*.ok "$S"/sections.tsv; echo "== state reset"; }
echo "== $(date +%T) benchmark of all models at $(git log --oneline -1 | cut -c1-90); host governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null)"
# name | timeout seconds | command
SECTIONS=(
"pcie|900|$P tools/pcie_path_profile.py --mb 16 --reps 8"
"microbench|1800|bash $C/r8_microbench.sh"
"llm_speed|7200|bash $C/r8_speed.sh qwen3 qwen35 lfm2 bitnet"
"batched_decode|3600|$P tools/batch_bench.py --model qwen3 --backend board --slots 8"
"ttft|3600|bash $C/r8_ttft.sh"
"yolo26n|7200|bash $C/r8_yolo26.sh 20"
"resnet18|3600|bash $C/r8_resnet.sh 20"
"yolox_coco100|7200|bash $C/r8_coco.sh 100"
"lfm3_omni|7200|bash $C/r8_lfm3_omni.sh"
"llm_lfm3|7200|bash $C/r8_llm.sh lfm3"
"llm_minicpm5|7200|bash $C/r8_llm.sh minicpm5"
"llm_granite|7200|bash $C/r8_llm.sh granite"
"llm_ouro|7200|bash $C/r8_llm.sh ouro"
"llm_dory|7200|bash $C/r8_llm.sh dory"
"llm_maple|7200|bash $C/r8_llm.sh maple"
"llm_bonsai2|7200|bash $C/r8_llm.sh bonsai2-2b"
"more_models|14400|bash $C/r8_more_models.sh"
"lfm25_8b|7200|bash $C/r8_lfm8b.sh"
"mtp|7200|bash $C/r8_mtp.sh"
"bonsai_mtp|7200|bash $C/r8_bonsai_mtp.sh"
"needle|3600|bash $C/r8_needle3.sh"
"kokoro|3600|bash $C/r8_kokoro.sh"
"minicpmv|7200|bash $C/r8_minicpmv.sh"
"paddleocr|7200|bash $C/r8_paddleocr.sh"
"sd512|7200|bash $C/r8_sd.sh"
"smolvla_diffusion_vllm|21600|bash $C/r8_card_tests.sh"
)
# a section's output with an ECC event: a run marked NOT TRUSTED / ECC_DED, or an "after:" / "ECC ... ->" count not 0 / 0
# OTPU_ECC_POLICY (memcal.ecc_policy): corrected (default) -- only an uncorrectable read is an event; strict -- any
eccbad() { grep -vE "^== [0-9:]+ [0-9a-f]{7,} " "$1" | grep -qE "NOT TRUSTED|ECC_DED True|uncorrectable ECC error|ECC nonzero|CHECK FAIL: (ECC|no uncorrectable)" && return 0
  if [ "${OTPU_ECC_POLICY:-corrected}" = strict ]; then
    grep -E "(after|scrub): build 0x[0-9a-f]+ ECC \[" "$1" | grep -E "after:" | grep -qvE "ECC \[\(0, 0\), \(0, 0\)\]"
  else
    grep -E "after: build 0x[0-9a-f]+ ECC \[" "$1" | grep -qE "ECC \[\([0-9]+, [1-9][0-9]*\)|, \([0-9]+, [1-9][0-9]*\)\]"
  fi; }
if [ $LIST = 1 ]; then for e in "${SECTIONS[@]}"; do echo "${e%%|*}"; done; exit 0; fi
for e in "${SECTIONS[@]}"; do
  n=${e%%|*}; rest=${e#*|}; to=${rest%%|*}; cmd=${rest#*|}
  [ -n "$ONLY" ] && [[ "$ONLY" != *",$n,"* ]] && continue
  [ -f "$S/$n.ok" ] && { echo "== skip $n (done: $(cat "$S/$n.ok"))"; continue; }
  echo; echo "######## $(date +%T) BENCH $n"
  t0=$(date +%s)
  # 2026-12-02: DDR3 calibration checked under a model's decode before every section that does not calibrate itself
  # (tools/ddr_cal_gate.py: selfcal + loadcal ternary:4, a 64-token Qwen3.5-2B decode, again until ECC 0 / 0, at most 3
  # times). The sections with the drv40_nom40 preset get the same check inside tools/ddr_odt_apply.py; coco / paddleocr in
  # their scripts. Before this the sections ran on whatever taps the previous one left (bench_all 2026-12-01: llm_speed
  # and mtp read ECC errors on channel 0), and one calibration in four read corrected words under every decode after it.
  case " ${RECAL:-llm_speed batched_decode ttft mtp bonsai_mtp needle kokoro} " in *" $n "*)
    echo "== $(date +%T) calibration before $n (checked)"
    OTPU_LOAD_KIND="${RECAL_KIND:-ternary:4}" "$R/.venv/bin/python" tools/ddr_cal_gate.py 2>&1 | grep -E "CALGATE" ;;
  esac
  timeout "$to" bash -o pipefail -c "$cmd 2>&1 | tee '$S/$n.out'" ; rc=$?
  # a run whose ECC changed is not trusted: calibrate (checked) and run the section once more; the first output stays in .try1.out
  if eccbad "$S/$n.out" && [ "${RETRY:-1}" = 1 ]; then
    mv "$S/$n.out" "$S/$n.try1.out"
    echo "== $(date +%T) $n read ECC events (first output: $n.try1.out): calibration (checked), then $n again"
    OTPU_LOAD_KIND="${RECAL_KIND:-ternary:4}" "$R/.venv/bin/python" tools/ddr_cal_gate.py 2>&1 | grep -E "CALGATE"
    timeout "$to" bash -o pipefail -c "$cmd 2>&1 | tee '$S/$n.out'" ; rc=$?
    echo "== $n second run rc $rc"
  fi
  eccbad "$S/$n.out" && { echo "== $n: ECC events in its runs: NOT TRUSTED (the section stays to do)"; [ $rc = 0 ] && rc=3; }
  dt=$(( $(date +%s) - t0 ))
  miss=""; grep -qiE "not found|missing|no such file|not here|not downloaded|weights" "$S/$n.out" && [ $rc != 0 ] && miss=" (weights/files missing? run its own .cmd once)"
  printf "%s\t%s\t%s\t%s\n" "$n" "$rc" "$dt" "$(date +%F_%T)" >> "$S/sections.tsv"
  [ $rc = 0 ] && echo "rc 0, $dt s, $(date +%F_%T)" > "$S/$n.ok"
  echo "== BENCH $n rc $rc, $dt s$miss"
done
echo; echo "######## $(date +%T) SUMMARY"
{
  for f in "$S"/*.out; do
    case "$f" in *.try1.out) continue;; esac
    n=$(basename "$f" .out); echo "--- $n"
    grep -E "CALGATE (PASS|FAIL)|tok/s|TTFT|ttft|Mcycles|Gcycles|DEVICE CYCLES|s/image|s/frame|frames/s|mAP|GB/s|MB/s|latency|RESULT|STRICT FPGA|HOST COMPUTE OPERATORS|ECC:|CHECK (PASS|FAIL)" "$f" | tail -18
  done
  echo; echo "---- sections (name, rc, seconds, ended)"; cat "$S/sections.tsv" 2>/dev/null
} | tee "$S/summary.txt"
echo "== $(date +%T) DONE; per-section output in $S"
