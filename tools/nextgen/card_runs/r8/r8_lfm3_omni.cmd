@echo off
rem Claude: LFM3-Omni-2B vision tower + projector on the card
rem r8_lfm3_omni.cmd [T H W patch grid, default 1 4 4]. Fetches the 4.3 GB checkpoint onto the host once (resumable).
rem Strict FPGA mode; no bitstream load, no rescan. Log: r8_lfm3_omni.log here.
setlocal
set KH=C:\Users\user\.copilot\session-state\11d00541-3609-4624-ad4e-77febeaa144f\files\linux-host_known_hosts
set H=nvx@192.168.0.157
set O=-o UserKnownHostsFile="%KH%" -o ConnectTimeout=15
ssh %O% %H% "pgrep -f '[c]laude_exec.sh|[r]8_soak_long_exec.sh|[r]8_speed_exec.sh' >/dev/null" && (echo Another run is using the card: wait for it to finish first. & pause & exit /b 1)
if exist "%~dp0sync_next.bundle" (copy /y "%~dp0sync_next.bundle" "%~dp0sync.bundle" >nul & del "%~dp0sync_next.bundle")
scp %O% "%~dp0sync.bundle" "%~dp0r8_lfm3_omni.sh" %H%:/tmp/ || goto fail
ssh %O% %H% "tr -d '\r' < /tmp/r8_lfm3_omni.sh > /tmp/r8_lfm3_omni_exec.sh && ODT='%ODT%' bash -o pipefail -c 'bash /tmp/r8_lfm3_omni_exec.sh %* 2>&1 | tee /tmp/r8_lfm3_omni.log'"
set RUNRC=%errorlevel%
scp %O% %H%:/tmp/r8_lfm3_omni.log "%~dp0." || set RUNRC=1
echo.
echo Log: %~dp0r8_lfm3_omni.log
pause
exit /b %RUNRC%
:fail
echo FAILED to reach the host or to copy (is it on? ping 192.168.0.157)
pause
exit /b 1
