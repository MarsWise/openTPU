@echo off
rem Claude: ONE resumable benchmark of every model family on the loaded firmware (about 12-24 hours; hours of it per section).
rem   r8_bench_all.cmd              runs the sections not done yet (a power cut / closed window loses only the running section: run it again)
rem   r8_bench_all.cmd --list       the section names
rem   r8_bench_all.cmd --only a,b   just those sections        r8_bench_all.cmd --reset   everything again
rem The host side is detached: closing this window does not stop it; running this again attaches to the log. Results are copied to runs\bench_all_<time>\ here.
rem No bitstream load, no reset, no rescan. Before it: the firmware loaded (r8_load.cmd, then r8_restore_pcie.cmd).
setlocal
set KH=C:\Users\user\.copilot\session-state\11d00541-3609-4624-ad4e-77febeaa144f\files\linux-host_known_hosts
set H=nvx@192.168.0.157
set O=-o UserKnownHostsFile="%KH%" -o ConnectTimeout=15 -o ServerAliveInterval=30
ssh %O% %H% "pgrep -f '[c]laude_exec.sh|[r]8_soak_long_exec.sh|[r]8_speed_exec.sh' >/dev/null" && (echo Another run is using the card: wait for it to finish first. & pause & exit /b 1)
if exist "%~dp0sync_next.bundle" (copy /y "%~dp0sync_next.bundle" "%~dp0sync.bundle" >nul & del "%~dp0sync_next.bundle")
scp %O% "%~dp0sync.bundle" "%~dp0r8_bench_all.sh" "%~dp0r8_bench_all_attach.sh" %H%:/tmp/ || goto fail
ssh %O% %H% "bash /tmp/r8_bench_all_attach.sh %*"
for /f %%t in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd-HHmmss"') do set "TS=%%t"
mkdir "%~dp0runs\bench_all_%TS%" 2>nul
scp %O% %H%:/tmp/r8_bench_all_out.tgz "%~dp0runs\bench_all_%TS%\" && echo Results: %~dp0runs\bench_all_%TS%\r8_bench_all_out.tgz
pause
exit /b 0
:fail
echo FAILED to reach the host or to copy (is it on? ping 192.168.0.157)
pause
exit /b 1
