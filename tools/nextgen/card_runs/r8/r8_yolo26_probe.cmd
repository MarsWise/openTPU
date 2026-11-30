@echo off
rem Claude: YOLO26n on the card (every convolution on the device, the rest of the graph on the host; placement printed) probe: each device conv vs host numpy:  r8_yolo26_probe.cmd [convs or all, default 12]
rem Copies C:\ai-models\vision\yolo26n\model.onnx to the host once. Log: r8_yolo26_probe.log here. No bitstream load, no rescan.
setlocal
set KH=C:\Users\user\.copilot\session-state\11d00541-3609-4624-ad4e-77febeaa144f\files\linux-host_known_hosts
set H=nvx@192.168.0.157
set O=-o UserKnownHostsFile="%KH%" -o ConnectTimeout=15
set SRC=C:\ai-models\vision\yolo26n\model.onnx
if not exist "%SRC%" (echo no %SRC% & pause & exit /b 2)
ssh %O% %H% "pgrep -f '[c]laude_exec.sh|[r]8_soak_long_exec.sh|[r]8_speed_exec.sh' >/dev/null" && (echo Another run is using the card: wait for it to finish first. & pause & exit /b 1)
ssh %O% %H% "mkdir -p ~/yolo26n && test -f ~/yolo26n/model.onnx" || scp %O% "%SRC%" %H%:yolo26n/model.onnx || goto fail
if exist "%~dp0sync_next.bundle" (copy /y "%~dp0sync_next.bundle" "%~dp0sync.bundle" >nul & del "%~dp0sync_next.bundle")
scp %O% "%~dp0sync.bundle" "%~dp0r8_yolo26_probe.sh" %H%:/tmp/ || goto fail
ssh %O% %H% "tr -d '\r' < /tmp/r8_yolo26_probe.sh > /tmp/r8_yolo26_probe_exec.sh && ODT='%ODT%' bash -o pipefail -c 'bash /tmp/r8_yolo26_probe_exec.sh %1 2>&1 | tee /tmp/r8_yolo26_probe.log'"
set RUNRC=%errorlevel%
scp %O% %H%:/tmp/r8_yolo26_probe.log "%~dp0." || set RUNRC=1
echo.
echo Log: %~dp0r8_yolo26_probe.log
pause
exit /b %RUNRC%
:fail
echo FAILED to reach the host or to copy (is it on? ping 192.168.0.157)
pause
exit /b 1
