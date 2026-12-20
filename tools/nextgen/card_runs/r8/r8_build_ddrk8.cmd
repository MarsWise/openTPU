@echo off
rem Claude 2026-12-20: r8_build_ddrfloor.cmd (61eee804) with the DDR3 PHY keep-out 8 columns wide instead of 4: the only change.
rem   Why: on 61eee804 (4 columns) the narrowest read window is still 4 taps on both channels, corrected ECC words in most
rem   calibrations and one uncorrectable read (llm_speed, Qwen3.5, 2026-12-19). Wider fabric around the PHY: less core
rem   switching beside the read capture. Risk: the MXU / TMEM lose those slices (timing); the build stops if setup / hold fail.
rem   Then on the card: tools/ddr_cal_gate.py windows and the regression, compared with 61eee804.
rem   otpu_ddr_phy_place.tcl: beside each DDR3 I/O column, OTPU_DDR_PHY_COLS slice columns hold only the PHY's
rem   OSERDES drivers and the read ISERDES's first registers, EXCLUDE_PLACEMENT: no MXU / TMEM / VPU switching there).
rem   Why: the read windows close by 1-2 taps under the core's load (ch0 lane 0, bank 11: a one-tap eye under a
rem   decode, 2026-12-17); the ECC refine and even-window A/Bs on ed482f26 changed nothing (VERIFIED_RESULTS).
rem   First, read-only: ed482f26's placement beside the PHYs (r8_place_report.tcl, ~5 min) into place_r8_ed482f26.
rem   Then the build. Both experiments in one bitstream: BITDLY is inert until OTPU_BIT_DESKEW=1 on the host.
rem   --- the BITDLY part (as r8_build_bitdly.cmd):
rem   (boards/ypcb-00338/vivado/litedram_rtw.tcl: each of the 144 DQ IDELAYE2's CE / LD also gated by
rem   ddrphy_dly_sel_bits, so the host centres each bit of a lane on its own eye: opentpu/host/loadcal.deskew,
rem   OTPU_BIT_DESKEW=1). With the mask at 0xFF (reset; where selfcal and the host leave it) the PHY works as before.
rem   Output build\vivado-r8-m8-133.33-<rev>-ddrk8. A full build, several hours; otpu.bit only if setup / hold pass.
rem   Nothing is loaded.   r8_build_ddrfloor.cmd [parallel | plan | impl]
setlocal
set "R=C:\myOpenTPU\openTPU-r8"
set OTPU_INCR_DCP=
set OTPU_INCR_DIRECTIVE=
set OTPU_VPU_PBLOCK=
set OTPU_DDR_PHY_KEEPOUT=1
set OTPU_DDR_PHY_COLS=8
set OTPU_LITEDRAM_RTW=3
set TRACE_DEPTH=16384
set OTPU_UC2_MARGIN=0.10
set OTPU_SYS_MARGIN=0.10
set OTPU_WR_MARGIN=0.05
set "OTPU_DROP_FEATURES=TBIN TBGSC TD5 TATAN"
set OTPU_MEMCH_WREG=0
set OTPU_MXU_DSP_COLS=
set OTPU_MXU_BRAM_COLS=
set OTPU_MXU_WRAM_COL=
set OTPU_DSP_PROHIBIT_COLS=
set OTPU_BUILD_TAG=ddrk8
set OTPU_LITEDRAM_BITDLY=1
if /i "%~1"=="parallel" (set OTPU_ALLOW_PARALLEL=1) else (tasklist /fi "imagename eq vivado.exe" | find /i "vivado.exe" >nul && (echo A Vivado process is running: wait for it, or run "r8_build_lean.cmd parallel". & pause & exit /b 1))
rem impl reuses this checkout's synthesis: the checkout stays at its commit (no update)
if /i "%~1"=="impl" goto :checks
git -C "%R%" fetch origin feature/r7-fpga || goto :err
git -C "%R%" status --porcelain --untracked-files=no | findstr . >nul && (echo %R% has local changes: not updated & goto :err)
git -C "%R%" checkout -q feature/r7-fpga && git -C "%R%" merge -q --ff-only origin/feature/r7-fpga || goto :err
:checks
findstr /c:"OTPU_UC2_MARGIN" "%R%\tools\build_r5_timing.ps1" >nul || (echo build_r5_timing.ps1 does not pass OTPU_UC2_MARGIN: wrong checkout & goto :err)
findstr /c:"lw_we_q" "%R%\rtl\mxu\otpu_mxu.sv" >nul || (echo the MXU has no replicated LUT write registers: wrong checkout & goto :err)
findstr /c:"cmd_gq4" "%R%\rtl\mxu\otpu_mxu.sv" >nul || (echo the MXU has no GRQ QUAD: wrong checkout & goto :err)
findstr /c:"HAS_T5" "%R%\rtl\mxu\otpu_mxu.sv" >nul || (echo the MXU has no format parameters: wrong checkout & goto :err)
findstr /c:"OTPU_DROP_FEATURES" "%R%\tools\build_r5_timing.ps1" >nul || (echo build_r5_timing.ps1 does not take OTPU_DROP_FEATURES: wrong checkout & goto :err)
findstr /c:"OTPU_LITEDRAM_RTW" "%R%\tools\build_r5_timing.ps1" >nul || (echo build_r5_timing.ps1 does not pass OTPU_LITEDRAM_RTW: wrong checkout & goto :err)
findstr /c:"OTPU_LITEDRAM_BITDLY" "%R%\tools\build_r5_timing.ps1" >nul || (echo build_r5_timing.ps1 does not pass OTPU_LITEDRAM_BITDLY: wrong checkout & goto :err)
findstr /c:"proc litedram_bitdly" "%R%\boards\ypcb-00338\vivado\litedram_rtw.tcl" >nul || (echo litedram_rtw.tcl has no litedram_bitdly: wrong checkout & goto :err)
if not exist "%R%\boards\ypcb-00338\vivado\litedram_rtw.tcl" (echo no litedram_rtw.tcl: wrong checkout & goto :err)
findstr /c:"WREG" "%R%\rtl\shell\otpu_mem_ch.sv" >nul || (echo otpu_mem_ch has no WREG: wrong checkout & goto :err)
findstr /c:"HAS_ATAN" "%R%\rtl\vpu\otpu_se_comp.sv" >nul || (echo otpu_se_comp has no HAS_ATAN gate: wrong checkout & goto :err)
findstr /c:"begin : g_rom" "%R%\rtl\vpu\otpu_se_comp.sv" >nul || (echo otpu_se_comp has no shared TFN ROM: wrong checkout & goto :err)
findstr /c:"parameter int RAND_W = 1" "%R%\rtl\vpu\otpu_vpu.sv" >nul || (echo otpu_vpu has no RAND_W: wrong checkout & goto :err)
findstr /c:"parameter bit PIPE = 1'b1" "%R%\rtl\mxu\otpu_mxu.sv" >nul || (echo otpu_tmm_gsc has no PIPE: wrong checkout & goto :err)
findstr /c:"GQ4_PIPE" "%R%\rtl\mxu\otpu_mxu.sv" >nul || (echo the MXU has no GRQ QUAD drain overlap: wrong checkout & goto :err)
findstr /c:"gq4_run" "%R%\rtl\mxu\otpu_mxu.sv" >nul || (echo the MXU has no GRQ QUAD of 2 rows: wrong checkout & goto :err)
findstr /c:".HAS_TATAN(TATAN)) u_slice" "%R%\rtl\shell\otpu_board.sv" >nul || (echo the board does not pass TATAN to the slices: wrong checkout & goto :err)
findstr /c:"OREG" "%R%\rtl\tech\generic\otpu_tech_ram.sv" >nul && (echo the checkout has the FIFO output register: not r5x's pipeline & goto :err)
findstr /c:"OTPU_BUILD_TAG" "%R%\tools\build_r8_133.ps1" >nul || (echo build_r8_133.ps1 takes no OTPU_BUILD_TAG: wrong checkout & goto :err)
findstr /c:"OTPU_DSP_PROHIBIT_COLS" "%R%\boards\ypcb-00338\constraints\otpu_mxu_place.tcl" >nul || (echo otpu_mxu_place.tcl takes no OTPU_DSP_PROHIBIT_COLS: wrong checkout & goto :err)
findstr /c:"OTPU_DDR_PHY_KEEPOUT" "%R%\boards\ypcb-00338\constraints\otpu_ddr_phy_place.tcl" >nul || (echo otpu_ddr_phy_place.tcl has no keep-out: wrong checkout & goto :err)
if /i not "%~1"=="plan" if not exist "%~dp0place_r8_ed482f26\cells_loc.txt" (
  echo === read-only placement dump of ed482f26 first
  call "C:\Xilinx\Vivado\2024.2\bin\vivado.bat" -mode batch -nojournal -log "%~dp0place_r8_ed482f26.log" -source "%R%\tools\nextgen\card_runs\r8\r8_place_report.tcl" -tclargs "C:/myOpenTPU/openTPU-r8/build/vivado-r8-m8-133.33-ed482f26-lean/reports/signoff.dcp" "C:/myOpenTPU/_claude/r8/place_r8_ed482f26"
)
git -C "%R%" log --oneline -1
echo === expected: hash=81dc3958 (r8 less TBIN TBGSC TD5 TATAN, with TGQ4M)
echo === r5x lean: less BIN / BIN GSC / T5 / atan, TFN ROM a lane pair, one RAND generator, GRQ QUAD 2 rows + drain overlap
echo === + per-bit DQ read IDELAY (OTPU_LITEDRAM_BITDLY=1) + DDR3 PHY keep-out 8 columns (OTPU_DDR_PHY_KEEPOUT=1, OTPU_DDR_PHY_COLS=8)
if /i "%~1"=="plan" (call "%R%\tools\nextgen\windows\r8_build.cmd" Plan) else if /i "%~1"=="impl" (call "%R%\tools\nextgen\windows\r8_build.cmd" Impl) else (call "%R%\tools\nextgen\windows\r8_build.cmd")
exit /b %errorlevel%
:err
echo failed
pause
exit /b 1
