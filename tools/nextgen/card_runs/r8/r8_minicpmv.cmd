@echo off
rem Claude: MiniCPM-V 4.7 35B-A3B on the card (an image question, experts streamed):  r8_minicpmv.cmd
rem Once: copies C:\ai-models\vlm\MiniCPM-V-4.7-35B-A3B (70 GB, ~2 h; file by file, a rerun skips the copied ones) to
rem the host; the host then makes the slim checkpoint (~6 GB) and packs the expert pool (~17.5 GB, an hour or more).
rem The host needs ~100 GB free. Saves r8_minicpmv.log here. No bitstream load, no rescan. Not during another run.
rem Options: set REF=1 (HF reference reply and a text comparison; slow)  set IMG=/path/on/host.jpg  set Q=question  set SLICES=1  set FULL_DONE=rm (remove the 70 GB copy after)
setlocal enabledelayedexpansion
set KH=C:\Users\user\.copilot\session-state\11d00541-3609-4624-ad4e-77febeaa144f\files\linux-host_known_hosts
set H=nvx@192.168.0.157
set O=-o UserKnownHostsFile="%KH%" -o ConnectTimeout=15
set SRC=C:\ai-models\vlm\MiniCPM-V-4.7-35B-A3B
set DST=openTPU_BitNET/models/MiniCPM-V-4.7-35B-A3B-full
if not exist "%SRC%\config.json" (echo no %SRC%\config.json & pause & exit /b 2)
rem the markers were once named .done_<shard>.safetensors: empty files that the readers' *.safetensors glob took for shards
ssh %O% %H% "cd ~/%DST% && for m in .done_*.safetensors; do [ -e \"$m\" ] && mv \"$m\" \"$m.ok\"; done; true"
ssh %O% %H% "test -f ~/%DST%/.copied || test -f ~/openTPU_BitNET/models/MiniCPM-V-4.7-35B-A3B/model.safetensors || { mkdir -p ~/%DST%; a=$(df --output=avail -BG ~/%DST% | tail -1 | tr -dc 0-9); echo host free: ${a} GB; [ ${a} -ge 100 ] || { echo NOT ENOUGH DISK on the host: 100 GB needed; exit 1; }; }" || (pause & exit /b 1)
ssh %O% %H% "test -f ~/%DST%/.copied || test -f ~/openTPU_BitNET/models/MiniCPM-V-4.7-35B-A3B/model.safetensors" && goto run
echo Copying %SRC% to the host once (file by file)...
for %%f in ("%SRC%\*.safetensors" "%SRC%\*.json" "%SRC%\*.jinja") do (
  ssh %O% %H% "test -f ~/%DST%/.done_%%~nxf.ok" || (
    echo   %%~nxf
    scp %O% "%%~f" %H%:%DST%/ || goto fail
    ssh %O% %H% "touch ~/%DST%/.done_%%~nxf.ok" || goto fail
  )
)
ssh %O% %H% "touch ~/%DST%/.copied" || goto fail
:run
if exist "%~dp0sync_next.bundle" (copy /y "%~dp0sync_next.bundle" "%~dp0sync.bundle" >nul & del "%~dp0sync_next.bundle")
scp %O% "%~dp0sync.bundle" "%~dp0r8_minicpmv.sh" %H%:/tmp/ || goto fail
ssh %O% %H% "tr -d '\r' < /tmp/r8_minicpmv.sh > /tmp/r8_minicpmv_exec.sh && ODT='%ODT%' REF='%REF%' IMG='%IMG%' Q='%Q%' SLICES='%SLICES%' FULL_DONE='%FULL_DONE%' bash -o pipefail -c 'bash /tmp/r8_minicpmv_exec.sh 2>&1 | tee /tmp/r8_minicpmv.log'"
set RUNRC=%errorlevel%
scp %O% %H%:/tmp/r8_minicpmv.log "%~dp0." || set RUNRC=1
echo.
echo Log: %~dp0r8_minicpmv.log
pause
exit /b %RUNRC%
:fail
echo FAILED to reach the host or to copy (is it on? ping 192.168.0.157)
pause
exit /b 1
