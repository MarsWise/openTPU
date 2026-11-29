@echo off
rem Claude: LFM2.5-8B-A1B on the card, experts streamed: the host fetches 17 GB once (2 MB/s, ~2.5 h; run again to resume), packs the pool once:  r8_lfm8b.cmd
rem Saves r8_lfm8b.log here. No bitstream load, no rescan. Not during another run on the card.
setlocal
set KH=C:\Users\user\.copilot\session-state\11d00541-3609-4624-ad4e-77febeaa144f\files\linux-host_known_hosts
set H=nvx@192.168.0.157
set O=-o UserKnownHostsFile="%KH%" -o ConnectTimeout=15
if exist "%~dp0sync_next.bundle" (copy /y "%~dp0sync_next.bundle" "%~dp0sync.bundle" >nul & del "%~dp0sync_next.bundle")
scp %O% "%~dp0sync.bundle" "%~dp0r8_lfm8b.sh" %H%:/tmp/ || goto fail
ssh %O% %H% "tr -d '\r' < /tmp/r8_lfm8b.sh > /tmp/r8_lfm8b_exec.sh && bash -o pipefail -c 'bash /tmp/r8_lfm8b_exec.sh 2>&1 | tee /tmp/r8_lfm8b.log'"
set RUNRC=%errorlevel%
scp %O% %H%:/tmp/r8_lfm8b.log "%~dp0." || set RUNRC=1
echo.
echo Log: %~dp0r8_lfm8b.log
pause
exit /b %RUNRC%
:fail
echo FAILED to reach the host or to copy (is it on? ping 192.168.0.157)
pause
exit /b 1
