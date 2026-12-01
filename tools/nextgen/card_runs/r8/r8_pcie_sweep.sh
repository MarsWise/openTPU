#!/bin/bash
# Claude: where do the 1.0-1.2 GB/s of the microbenchmark's PCIe rows go? The link is Gen2 x8 (5 GT/s, both ends) and docs/host.md measured
# the raw XDMA engine at 3.0 GB/s (h2c, 8 MiB, placed buffers). This runs the raw driver sweep (h2c_sweep --quick) and dma_bench on the same
# card and host, next to the microbenchmark's own PCIe unit (Board.write/read: interleave copies, two channels), so the three rates can be compared.
# Takes the device lock; the card must be idle; DMA only into scratch DRAM, no run, no bitstream load, no reset, no rescan.
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; P=$HOME/hfref/bin/python
cd "$R" || exit 1
export PYTHONPATH=$R
echo "== $(date +%T) host $(hostname), $(git log --oneline -1 | cut -c1-80)"
D=/sys/bus/pci/devices/0000:07:00.0
echo "link: $(cat $D/current_link_speed) x$(cat $D/current_link_width); governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null); cpus: $(nproc); iommu: $(grep -o 'iommu[^ ]*' /proc/cmdline | tr '\n' ' ')"
echo; echo "######## raw XDMA h2c sweep (placed buffers, driver only)"
timeout 900 "$P" tools/h2c_sweep.py --quick 2>&1 | tail -40
echo; echo "######## dma_bench (raw driver, 1 GiB+ scratch)"
timeout 900 "$P" tools/dma_bench.py 2>&1 | tail -30
echo; echo "######## microbench PCIe unit (Board.write / Board.read)"
timeout 900 "$P" tools/microbench_card.py --backend board --units pcie 2>&1 | tail -30
echo "== $(date +%T) DONE"
