"""Calibrate both DDR3 channels with one of tools/ddr_odt_sweep.py's termination presets and leave it in place
(volatile: --restore, or a bitstream load, puts the build's values back). Claude, 2026-11-29: the sweep found
drv40_nom40 (drive 40 ohm, RTT_NOM 40, RTT_WR 60) the only setting without ECC events under PaddleOCR-VL's tower.
Same calls as the sweep (ddrcal.calibrate_channel, loadcal.center); no bitstream load, no rescan.
  python3 tools/ddr_odt_apply.py drv40_nom40      # apply, with the read taps centred under load
  python3 tools/ddr_odt_apply.py --restore        # the core's CPU calibrates with the build's values"""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    import ddr_odt_sweep as S
    from opentpu.host import ddrcal, loadcal, memcal, selfcal
    from opentpu.host.board import Board, XdmaTransport
    b = Board(XdmaTransport("/dev/xdma0"), check=False)
    if arg == "--restore":
        memcal.selfcal_again(b.t)
        b.scrub(force=True)
        print("   ODT restored (build's values); ECC", memcal.ecc(b.t))
        return 0
    if arg not in S.TRIALS:
        print("usage: ddr_odt_apply.py <" + "|".join(S.TRIALS) + "> | --restore")
        return 2
    drive, nom, wr = S.TRIALS[arg]
    mr1, mr2 = S.registers(drive, nom, wr)
    print(f"   ODT {arg}: drive {drive} ohm, RTT_NOM {nom}, RTT_WR {wr} (MR1 {mr1:#05x}, MR2 {mr2:#05x})")
    cfg = S.init_file(memcal.DATA / "sdram_init.py", Path(f"/tmp/odt_{arg}/sdram_init.py"), mr1, mr2)
    c = memcal.csr(b.t)
    if selfcal.present(c):
        selfcal.hold(c)
    cal = {}
    try:
        for ch in (0, 1):
            cal[ch] = ddrcal.calibrate_channel(ddrcal.Chan(c, ch), cfg, log=lambda m: None)
            print("   " + memcal.describe(ch, cal[ch]))
    except ddrcal.CalError as e:
        print(f"   CALIBRATION FAILED: {e}; restoring")
        memcal.selfcal_again(b.t)
        b.scrub(force=True)
        return 1
    b.scrub(force=True)
    memcal._save(b.t, {"time": time.time(), "by": "host", "channels": cal})
    lc = loadcal.center(b, log=lambda m: None)
    print("   loadcal windows ch0", [x["taps"] for x in lc["channels"][0]["lanes"]],
          "ch1", [x["taps"] for x in lc["channels"][1]["lanes"]])
    b.scrub(force=True)
    print("   ECC after", memcal.ecc(b.t))
    return 0


if __name__ == "__main__":
    sys.exit(main())
