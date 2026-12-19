#!/bin/bash
# Claude: LFM3-Omni-2B (LiquidAI) on the card: vision tower + projector, audio downsampler + encoder + projector, depth decoder (12 codebooks)
# weights through torchdev (every linear, the depthwise conv, the attention, the norms and the multiplies are card programs).
# The checkpoint's own Python code is NOT run (no trust_remote_code): the tower is transformers' native lfm3_vl module, so a
# transformers >= 5.24 is put in ~/tf524 (pip --target, the host's other environments are untouched).
# Fetches config.json + model.safetensors (4.3 GB, LFM Open License v1.0) from Hugging Face once, at most 4 MB/s, resumable, sha256 checked.
# The audio encoder, the depth decoder and the 1.73B backbone are separate stages and are not run here.
#   r8_lfm3_omni.sh [grid T H W, default 1 4 4]
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; P=$HOME/hfref/bin/python; MD=$HOME/models/lfm3-omni-2b
GRID=${*:-1 4 4}
cd "$R" || exit 1
git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature \
  || { echo "SYNC FAILED (host tree: $(git log --oneline -1))"; exit 1; }
echo "== $(date +%T) $(git log --oneline -1 | cut -c1-90); LFM3-Omni-2B vision + audio + depth decoder, grid $GRID"
mkdir -p "$MD"
curl -fsSL -m 120 -o "$MD/.tree.json" "https://huggingface.co/api/models/LiquidAI/LFM3-Omni-2B/tree/main" || { echo "no file list from Hugging Face"; exit 1; }
for f in config.json model.safetensors; do
  read -r oid size < <("$P" - "$MD/.tree.json" "$f" <<'PY'
import json, sys
for e in json.load(open(sys.argv[1])):
    if e.get("path") == sys.argv[2]:
        print((e.get("lfs") or {}).get("oid", "-"), e.get("size", 0)); break
else:
    print("missing 0")
PY
)
  [ "$oid" = missing ] && { echo "  $f not in the repository"; exit 1; }
  have=$(stat -c %s "$MD/$f" 2>/dev/null || echo 0)
  if [ "$have" != "$size" ]; then
    echo "== $(date +%T) fetching $f ($size bytes, have $have)"
    curl -fL -C - --limit-rate 4M -o "$MD/$f" "https://huggingface.co/LiquidAI/LFM3-Omni-2B/resolve/main/$f" || { echo "fetch failed (run again: resumable)"; exit 1; }
  fi
  if [ "$oid" != "-" ]; then
    got=$(sha256sum "$MD/$f" | cut -d' ' -f1)
    [ "$got" = "$oid" ] || { echo "  $f: sha256 MISMATCH ($got, wanted $oid): delete it and run again"; exit 1; }
    echo "  $f sha256 ok"
  fi
done
# transformers >= 5.24 needs Python >= 3.11; the host's hfref environment is older, so a separate venv (~/py3x) is built once:
# a system python3.11+ if there is one, else a uv-managed 3.12 (uv itself pip-installed into ~/uvbin). hfref stays untouched.
PYV=$HOME/py3x
if [ ! -x "$PYV/bin/python" ] || ! "$PYV/bin/python" -c "import transformers.models.lfm3_vl, torch, safetensors" 2>/dev/null; then
  SP=""
  for c in python3.13 python3.12 python3.11; do command -v "$c" >/dev/null 2>&1 && { SP=$(command -v "$c"); break; }; done
  if [ -z "$SP" ]; then
    echo "== no python >= 3.11 on the host: installing uv and a managed python 3.12"
    "$P" -m pip install -q --target "$HOME/uvbin" uv || { echo "uv install failed"; exit 1; }
    UV="$HOME/uvbin/bin/uv"
    PYTHONPATH="$HOME/uvbin" "$P" -m uv python install 3.12 || { echo "uv python install failed"; exit 1; }
    SP=$(PYTHONPATH="$HOME/uvbin" "$P" -m uv python find 3.12) || { echo "uv python find failed"; exit 1; }
  fi
  echo "== building $PYV from $SP ($("$SP" --version 2>&1))"
  rm -rf "$PYV"; "$SP" -m venv "$PYV" || { echo "venv failed (python3-venv missing?)"; exit 1; }
  "$PYV/bin/pip" install -q --upgrade pip
  "$PYV/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cpu || { echo "torch install failed"; exit 1; }
  "$PYV/bin/pip" install -q numpy safetensors "transformers==5.24.1" pillow || { echo "transformers install failed"; exit 1; }
  "$PYV/bin/python" -c "import transformers.models.lfm3_vl, torch; print('  py3x ok: transformers', __import__('transformers').__version__, 'torch', torch.__version__)" || exit 1
fi
PC=$PYV/bin/python
export PYTHONPATH=$R OTPU_MM_K0_REPORT=1
ODT=${ODT:-none}   # 2026-12-19: on 61eee804-ddrfloor drv40_nom40 made ch1 read corrected words in every calibration; the build values run clean (ODT=drv40_nom40 to apply it)
if [ "$ODT" != none ]; then
  echo "== $(date +%H:%M:%S) DDR3 preset $ODT"
  "$P" tools/ddr_odt_apply.py "$ODT" || { echo "== the preset failed; restored"; exit 1; }
  trap '"$P" tools/ddr_odt_apply.py --restore' EXIT
fi
echo; echo "######## $(date +%T) the card (transformers lfm3_vl fp32 on the host as the reference)"
timeout 7200 "$PC" tools/lfm3_omni_card.py "$MD" --backend board --part all --grid $GRID --wsplit --strict-fpga 2>&1 | tail -70
rc=${PIPESTATUS[0]}
echo "== $(date +%T) DONE rc $rc"
exit $rc
