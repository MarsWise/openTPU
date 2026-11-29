@echo off
rem Claude: the benchmark suite on the loaded firmware:  r8_bench.cmd [quick|full]
rem quick: host<->card DMA, the MXU weight stream beside DMA, LLM decode/prefill/TTFT, batched decode (about 30-60 min).
rem full: also TTFT, Needle 3, Kokoro, SD 512 px, YOLOX COCO-100, YOLO26n 20 images (hours; needs their models on the host).
rem One run holds the card's lock for all sections. Log: r8_bench.log here. No bitstream load, no rescan.
setlocal
set KH=C:\Users\user\.copilot\session-state\11d00541-3609-4624-ad4e-77febeaa144f\files\linux-host_known_hosts
set H=nvx@192.168.0.157
set O=-o UserKnownHostsFile="%KH%" -o ConnectTimeout=15
set P=%1
if "%P%"=="" set P=quick
ssh %O% %H% "pgrep -f '[c]laude_exec.sh|[r]8_soak_long_exec.sh|[r]8_speed_exec.sh' >/dev/null" && (echo Another run is using the card: wait for it to finish first. & pause & exit /b 1)
if exist "%~dp0sync_next.bundle" (copy /y "%~dp0sync_next.bundle" "%~dp0sync.bundle" >nul & del "%~dp0sync_next.bundle")
ssh %O% %H% "mkdir -p /tmp/bench" || goto fail
scp %O% "%~dp0sync.bundle" "%~dp0r8_bench.sh" %H%:/tmp/ || goto fail
scp %O% "%~dp0r8_speed.sh" "%~dp0r8_ttft.sh" "%~dp0r8_needle3.sh" "%~dp0r8_kokoro.sh" "%~dp0r8_sd.sh" "%~dp0r8_coco.sh" "%~dp0r8_yolo26.sh" %H%:/tmp/bench/ || goto fail
ssh %O% %H% "cd /tmp/bench && for f in *.sh; do tr -d '\r' < $f > $f.x && mv $f.x $f; done; tr -d '\r' < /tmp/r8_bench.sh > /tmp/r8_bench_exec.sh && ODT='%ODT%' bash -o pipefail -c 'bash /tmp/r8_bench_exec.sh %P% 2>&1 | tee /tmp/r8_bench.log'"
set RUNRC=%errorlevel%
scp %O% %H%:/tmp/r8_bench.log "%~dp0." || set RUNRC=1
echo.
echo Log: %~dp0r8_bench.log
pause
exit /b %RUNRC%
:fail
echo FAILED to reach the host or to copy (is it on? ping 192.168.0.157)
pause
exit /b 1
