# The LiteDRAM core's read-to-write turnaround (fastmux.py's rtw, docs/litedram.md section 11) for
# an experimental build: OTPU_LITEDRAM_RTW=4 adds one sys cycle between a read and the next write
# (the committed core: rtw 3, "safe for b <= 1 with 0.8 tCK to spare"). The r8 card reads ECC
# errors only where the LM head stores its logits between the MXU's weight reads (r8_ddr_split,
# 2026-11-17); rtw 4 tests whether the PHY's output enables still overlap a read's last beats.
#
# litedram_core_file root out -> the Verilog file to add: the committed one, or (rtw 4) a copy in
# `out` whose two trtwcon counters load 3 instead of 2. That is gen_core.py's output for rtw 4
# line for line: tXXDController(4)'s count is Signal(max=4), the same 2 bits, loaded with
# txxd - 1 = 3 (tests/test_litedram_rtw.py).
# OTPU_LITEDRAM_BITDLY=1 (r8_build_bitdly.cmd): every DQ bit's read IDELAY on its own. The WL7DDRPHY
# core's ddrphy_dly_sel_bits mask (reset 0xFF) gates only the bitslip strobes; with BITDLY it gates
# each IDELAYE2's CE (rdly_dq_inc) and LD (rdly_dq_rst) too, bit dq % 8 of its lane, so the host can
# centre each bit of a lane on its own eye (opentpu/host/loadcal.deskew). With the mask at 0xFF (the
# reset value, where the selfcal CPU and the host leave it) every strobe moves the whole lane as
# before. 144 IDELAYE2 (2 channels x 72 DQ); the edit refuses a core whose blocks differ.
proc litedram_bitdly {txt} {
  set map {}
  for {set p 0} {$p < 2} {incr p} {
    for {set n 0} {$n < 72} {incr n} {
      set l [expr {$n / 8}]
      set b [expr {$n % 8}]
      set ph "wl7ddrphy${p}"
      set old "\t.CE       ((${ph}_dly_sel_storage\[$l\] & ${ph}_rdly_dq_inc_re)),\n\t.IDATAIN  (${ph}_dq_i$n),\n\t.INC      (1'd1),\n\t.LD       (((${ph}_dly_sel_storage\[$l\] & ${ph}_rdly_dq_rst_re) | ${ph}_rst_storage)),"
      set sel "(${ph}_dly_sel_storage\[$l\] & ${ph}_dly_sel_bits_storage\[$b\])"
      set new "\t.CE       (($sel & ${ph}_rdly_dq_inc_re)),\n\t.IDATAIN  (${ph}_dq_i$n),\n\t.INC      (1'd1),\n\t.LD       ((($sel & ${ph}_rdly_dq_rst_re) | ${ph}_rst_storage)),"
      if {[string first $old $txt] < 0} { error "litedram_bitdly: no IDELAYE2 block for ${ph} dq $n" }
      lappend map $old $new
    }
  }
  return [string map $map $txt]
}

proc litedram_core_file {root out} {
  set src $root/boards/ypcb-00338/litedram/otpu_litedram.v
  set rtw [expr {[info exists ::env(OTPU_LITEDRAM_RTW)] ? [string trim $::env(OTPU_LITEDRAM_RTW)] : ""}]
  set bitdly [expr {[info exists ::env(OTPU_LITEDRAM_BITDLY)] ? [string trim $::env(OTPU_LITEDRAM_BITDLY)] : ""}]
  if {$bitdly ne "" && $bitdly ne "0" && $bitdly ne "1"} { error "OTPU_LITEDRAM_BITDLY=$bitdly: 0 or 1" }
  if {($rtw eq "" || $rtw eq "3") && ($bitdly eq "" || $bitdly eq "0")} { return $src }
  if {$rtw ne "" && $rtw ne "3" && $rtw ne "4"} { error "OTPU_LITEDRAM_RTW=$rtw: 3 (the committed core) or 4" }
  set f [open $src r]; set txt [read $f]; close $f
  if {$rtw eq "4"} {
    set n [regsub -all {(litedramcore[01]_trtwcon_count <= )2'd2;} $txt {\12'd3;} txt]
    # (\1 then the literal 2: Tcl's back references are one digit)
    if {$n != 2} { error "litedram_core_file: $n trtwcon loads of 2'd2 in $src, expected 2" }
    puts "LITEDRAM_RTW 4: both channels' trtwcon load 2'd3"
  }
  if {$bitdly eq "1"} {
    set txt [litedram_bitdly $txt]
    puts "LITEDRAM_BITDLY 1: 144 DQ IDELAYE2 CE / LD gated by ddrphy_dly_sel_bits"
  }
  file mkdir $out
  set dst $out/otpu_litedram.v
  set f [open $dst w]; puts -nonewline $f $txt; close $f
  puts "LiteDRAM core: $dst"
  return $dst
}
