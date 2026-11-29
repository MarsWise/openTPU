@echo off
rem Claude: Cactus Needle 3 (tool calling, 121M) on the card (every model operation on the device):  r8_needle3.cmd
rem The host fetches the checkpoint once (242 MB at 2 MB/s, sha256 pinned). A tool-calling prompt's logits against the
rem fp32 reference on the host CPU, then 48 greedy tokens (the first 16 against the reference's), ECC.
rem Saves r8_needle3.log here. No bitstream load, no rescan. Not during another run on the card.
setlocal
set KH=C:\Users\user\.copilot\session-state\11d00541-3609-4624-ad4e-77febeaa144f\files\linux-host_known_hosts
set H=nvx@192.168.0.157
set O=-o UserKnownHostsFile="%KH%" -o ConnectTimeout=15
if exist "%~dp0sync_next.bundle" (copy /y "%~dp0sync_next.bundle" "%~dp0sync.bundle" >nul & del "%~dp0sync_next.bundle")
scp %O% "%~dp0sync.bundle" "%~dp0r8_needle3.sh" %H%:/tmp/ || goto fail
ssh %O% %H% "tr -d '\r' < /tmp/r8_needle3.sh > /tmp/r8_needle3_exec.sh && bash -o pipefail -c 'bash /tmp/r8_needle3_exec.sh 2>&1 | tee /tmp/r8_needle3.log'"
set RUNRC=%errorlevel%
scp %O% %H%:/tmp/r8_needle3.log "%~dp0." || set RUNRC=1
echo.
echo Log: %~dp0r8_needle3.log
pause
exit /b %RUNRC%
:fail
echo FAILED to reach the host or to copy (is it on? ping 192.168.0.157)
pause
exit /b 1
