@echo off
rem Claude: DDR3 ODT / drive sweep (MR1 / MR2), PaddleOCR-VL as the load, ECC per setting; restores the build's calibration at the end:  r8_ddr_odt.cmd
rem Saves r8_ddr_odt.log here. No bitstream load, no rescan. Not during another run on the card.
setlocal
set KH=C:\Users\user\.copilot\session-state\11d00541-3609-4624-ad4e-77febeaa144f\files\linux-host_known_hosts
set H=nvx@192.168.0.157
set O=-o UserKnownHostsFile="%KH%" -o ConnectTimeout=15
if exist "%~dp0sync_next.bundle" (copy /y "%~dp0sync_next.bundle" "%~dp0sync.bundle" >nul & del "%~dp0sync_next.bundle")
scp %O% "%~dp0sync.bundle" "%~dp0r8_ddr_odt.sh" %H%:/tmp/ || goto fail
ssh %O% %H% "tr -d '\r' < /tmp/r8_ddr_odt.sh > /tmp/r8_ddr_odt_exec.sh && bash -o pipefail -c 'bash /tmp/r8_ddr_odt_exec.sh 2>&1 | tee /tmp/r8_ddr_odt.log'"
set RUNRC=%errorlevel%
scp %O% %H%:/tmp/r8_ddr_odt.log "%~dp0." || set RUNRC=1
echo.
echo Log: %~dp0r8_ddr_odt.log
pause
exit /b %RUNRC%
:fail
echo FAILED to reach the host or to copy (is it on? ping 192.168.0.157)
pause
exit /b 1
