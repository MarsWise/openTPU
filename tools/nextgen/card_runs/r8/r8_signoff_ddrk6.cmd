@echo off
rem Claude 2026-12-21: finish the 6-column keep-out implementation (r8_impl_ddrk6.cmd) from its last checkpoint.
rem   It reached WNS -0.002 ns (ONE endpoint, userclk1: the PCIe IP's own BRAM path), WHS +0.017 ns, every other clock
rem   +0.140 ns, then Vivado died in signoff_cleanup stage 2's "route_design -nets -delay" (the third crash of
rem   route_design on this machine). This opens pre_signoff_stage2.dcp, skips the delay routes
rem   (OTPU_SIGNOFF_STAGE2_DELAY=0), tries post_place_opt + re-route and phys_opt AggressiveFanoutOpt (each kept only if
rem   better), writes SUMMARY.txt and otpu.bit ONLY if setup and hold pass. About 30-60 min. Nothing is loaded.
setlocal
set "R=C:\myOpenTPU\openTPU-r8"
set "OUT=%R%\build\vivado-r8-m8-133.33-9ed3fdf7-ddrk8"
set "DCP=%OUT%\pre_signoff_stage2.dcp"
if not "%~1"=="" set "DCP=%OUT%\%~1"
rem threads: 4 by default (2026-12-21: Vivado died silently, no hs_err, in report_timing_summary's 12-thread timing
rem update right after opening the checkpoint -- the 4th silent crash in a row on this machine); r8_signoff_ddrk6.cmd [dcp] [threads]
set "THR=4"
if not "%~2"=="" set "THR=%~2"
set OTPU_SIGNOFF_STAGE2_DELAY=0
tasklist /fi "imagename eq vivado.exe" | find /i "vivado.exe" >nul && (echo A Vivado process is running: wait for it first. & pause & exit /b 1)
if exist "%OUT%\otpu.bit" (echo %OUT%\otpu.bit exists already. & pause & exit /b 0)
if not exist "%DCP%" (echo no %DCP% & pause & exit /b 1)
rem the scripts only (signoff_cleanup.tcl / r8_signoff_resume.tcl); the synthesis and placement are the checkpoint's
git -C "%R%" fetch origin feature/r7-fpga || goto :err
git -C "%R%" status --porcelain --untracked-files=no | findstr . >nul && (echo %R% has local changes: not updated & goto :err)
git -C "%R%" merge -q --ff-only origin/feature/r7-fpga || goto :err
findstr /c:"OTPU_SIGNOFF_STAGE2_DELAY" "%R%\boards\ypcb-00338\vivado\signoff_cleanup.tcl" >nul || (echo signoff_cleanup.tcl not updated & goto :err)
git -C "%R%" log --oneline -1
echo === checkpoint %DCP%, %THR% threads
call C:\Xilinx\Vivado\2024.2\bin\vivado.bat -mode batch -nojournal -log "%OUT%\signoff_ddrk6.log" -source "%R%\tools\vivado\r8_signoff_resume.tcl" -tclargs "%OUT%" %THR% "%DCP%"
echo === exit %errorlevel%
if exist "%OUT%\reports\SUMMARY.txt" type "%OUT%\reports\SUMMARY.txt"
if exist "%OUT%\otpu.bit" certutil -hashfile "%OUT%\otpu.bit" SHA256
echo (nothing was loaded into the FPGA)
pause
exit /b 0
:err
echo failed
pause
exit /b 1
