#!/bin/bash
# Claude: starts r8_bench_all.sh detached on the host (survives a closed ssh / window) or attaches to the one already running, and follows its log.
# r8_bench_all_attach.sh [args of r8_bench_all.sh: --reset | --only a,b | --list]
S=$HOME/bench_all; mkdir -p "$S"
tr -d '\r' < /tmp/r8_bench_all.sh > /tmp/r8_bench_all_exec.sh
if pgrep -f '[r]8_bench_all_exec.sh' >/dev/null; then
  echo "== a benchmark run is already going on this host: attaching to its log"
else
  case " $* " in *" --list "*) bash /tmp/r8_bench_all_exec.sh "$@"; exit 0;; esac
  : > "$S/run.log"
  setsid nohup bash /tmp/r8_bench_all_exec.sh "$@" > "$S/run.log" 2>&1 < /dev/null &
  sleep 3
  echo "== started (detached); the host keeps going if this window closes: run the .cmd again to attach"
fi
tail -n 60 -f "$S/run.log" &
T=$!
while pgrep -f '[r]8_bench_all_exec.sh' >/dev/null; do sleep 20; done
sleep 2; kill $T 2>/dev/null
cd "$S" && tar czf /tmp/r8_bench_all_out.tgz summary.txt sections.tsv run.log *.out 2>/dev/null
echo "== finished"
