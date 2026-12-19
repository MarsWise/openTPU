#!/bin/bash
# Claude: Stable Diffusion 1.5 text to image on the card, every model operation on the device (opentpu/sd_graph.py,
# tools/sd_card.py). Default: LCM-LoRA (merged into the UNet as it is read) with 4 LCMScheduler steps, guidance 1 (one
# UNet evaluation a step), the noise drawn on the device, TAESD's decoder; 512 px (LCM-LoRA at 256 px gives no usable
# picture, in diffusers too), then --ref when diffusers is installed (fp32 on the host CPU, same latent and noise). "ddim" as the first argument: also the 20-step DDIM run
# with guidance 7.5 and the VAE. LCM-LoRA (openrail++) and TAESD (MIT) are fetched once into ~/llm_card at most
# 2 MB/s, sha256 pinned. Zeros over DRAM first; ECC before / after. No bitstream load, no rescan, no calibration change.
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; P=$HOME/hfref/bin/python; S=$HOME/llm_card/sd15
L=$HOME/llm_card/lcm-lora-sdv1-5; T=$HOME/llm_card/taesd
cd "$R" || exit 1
git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature \
  || { echo "SYNC FAILED (host tree: $(git log --oneline -1))"; exit 1; }
echo "== $(date +%H:%M:%S) $(git log --oneline -1 | cut -c1-90)"
rm -f /tmp/sd_*.png

fetch() {   # repo file dir sha256 (or - : a small text file, recorded)
  local f=$3/$2
  mkdir -p "$3"
  if [ -f "$f" ] && { [ "$4" = - ] || echo "$4  $f" | sha256sum -c --status; }; then return 0; fi
  echo "   fetching $1/$2"
  curl -fL --limit-rate 2M -C - --retry 5 --retry-delay 10 -o "$f" "https://huggingface.co/$1/resolve/main/$2" \
    || { echo "   download failed: $1/$2"; return 1; }
  [ "$4" = - ] || echo "$4  $f" | sha256sum -c --status || { echo "   SHA256 MISMATCH: $f"; mv "$f" "$f.bad"; return 1; }
}
fetch latent-consistency/lcm-lora-sdv1-5 pytorch_lora_weights.safetensors "$L" \
  8f90d840e075ff588a58e22c6586e2ae9a6f7922996ee6649a7f01072333afe4 &&
fetch latent-consistency/lcm-lora-sdv1-5 README.md "$L" - &&
fetch madebyollin/taesd diffusion_pytorch_model.safetensors "$T" \
  db169d69145ec4ff064e49d99c95fa05d3eb04ee453de35824a6d0f325513549 &&
fetch madebyollin/taesd config.json "$T" - &&
fetch madebyollin/taesd README.md "$T" - || { echo "== LCM-LoRA / TAESD not available"; exit 1; }

export PYTHONPATH=$R
# DDR3 termination: the sweep of 2026-11-29 found only drive 40 ohm / RTT_NOM 40 without ECC events under load
# (tools/ddr_odt_sweep.py; one clean run of six, not yet repeated). ODT=none leaves the build's values; the
# preset is volatile and put back when this script ends.
ODT=${ODT:-none}   # 2026-12-19: on 61eee804-ddrfloor drv40_nom40 made ch1 read corrected words in every calibration; the build values run clean (ODT=drv40_nom40 to apply it)
if [ "$ODT" != none ]; then
  echo "== $(date +%H:%M:%S) DDR3 preset $ODT"
  "$P" tools/ddr_odt_apply.py "$ODT" || { echo "== the preset failed; restored"; exit 1; }
  trap '"$P" tools/ddr_odt_apply.py --restore' EXIT
fi
# the --ref check needs diffusers in the reference Python (approved by the user 2026-11-29: installed once;
# the host's Python is 3.10: diffusers 0.41.0, the last for it (0.42+ need 3.11); --no-deps: the environment's other packages stay as they are)
"$P" -c "import diffusers" 2>/dev/null || { echo "   installing diffusers 0.41.0 into $P's environment (the --ref check)";
  "${P%/python}/pip" install -q --no-deps "diffusers==0.41.0" || echo "   (diffusers install failed: no --ref check)"; }
# a module diffusers needs and the environment lacks: installed on its own (--no-deps), at most 6 rounds
for _ in 1 2 3 4 5 6; do
  e=$("$P" -c "import diffusers" 2>&1 | tail -3 | tr "\n" " ")
  case "$e" in
    *"No module named"*) m=$(echo "$e" | sed -n "s/.*No module named '\([A-Za-z0-9_]*\).*/\1/p"); pk=$m
      case "$m" in PIL) pk=Pillow;; yaml) pk=pyyaml;; esac
      echo "   diffusers needs $m: installing $pk (no deps)"; "${P%/python}/pip" install -q --no-deps "$pk" || break;;
    *"distribution was not found"*) m=$(echo "$e" | sed -n "s/.*The '\([A-Za-z0-9_.-]*\)' distribution.*/\1/p")
      [ -n "$m" ] || break
      echo "   diffusers needs the package metadata of $m: installing it and its small dependencies (no deps)"
      for pk in "$m" urllib3 idna certifi charset-normalizer; do "${P%/python}/pip" install -q --no-deps "$pk" || true; done;;
    "") break;;
    *) break;;
  esac
done
"$P" -c "import diffusers" 2>&1 | tail -2 | sed 's/^/   diffusers import: /'
"$R/.venv/bin/python" -c "
from opentpu.host.board import Board, XdmaTransport
from opentpu.host import memcal
b = Board(XdmaTransport('/dev/xdma0'), check=False); b.scrub(force=True); i = b.info()
print('   scrubbed; build', hex(i.get('build_id') or 0), 'ECC', memcal.ecc(b.t), 'temp', i.get('temp_c'))"
rc=0
PR="${PROMPT:-a photo of a red fox in the snow}"
echo; echo "######## $(date +%H:%M:%S) ${LCM_SIZE:-512} px, LCM-LoRA ${LCM_STEPS:-4} steps, TAESD, the reference on the host"
timeout 3600 "$P" tools/sd_card.py --sd "$S" --size ${LCM_SIZE:-512} --lcm-lora "$L/pytorch_lora_weights.safetensors" \
  --taesd "$T/diffusion_pytorch_model.safetensors" --steps ${LCM_STEPS:-4} --prompt "$PR" \
  --seed 42 --out /tmp/sd_lcm.png --ref || rc=1
if [ "${1:-}" = ddim ]; then
  echo; echo "######## $(date +%H:%M:%S) 256 px, DDIM 20 steps, VAE, the reference on the host"
  timeout 7200 "$P" tools/sd_card.py --sd "$S" --size 256 --steps ${STEPS:-20} --prompt "$PR" \
    --seed 42 --out /tmp/sd_256.png --ref || rc=1
fi
echo; echo "== $(date +%H:%M:%S) DONE rc $rc"
exit $rc
