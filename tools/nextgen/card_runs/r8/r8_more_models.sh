#!/bin/bash
# Claude: the models that ran on the ISA simulator only, on the card (tools/llm_card.py hf: otpu-chat's loaders):
# "The capital of France is", every row's logits against the family's fp32 reference on the host CPU (a check), the
# next token the reference's, 32 greedy tokens on the card, ECC per model. The weights come
# with r8_more_models.cmd (~/llm_card/<name>: safetensors, config and tokenizer files only, no code).
# r8_more_models.sh [reasonlite lfm25-thinking functiongemma bonsai-1bit qwen35-4b]. Zeros over DRAM before each model.
# No bitstream load, no rescan, no calibration change.
set -u
exec 9>/tmp/claude_run.lock
flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; P=$HOME/hfref/bin/python
cd "$R" || exit 1
git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature \
  || { echo "SYNC FAILED (host tree: $(git log --oneline -1))"; exit 1; }
echo "== $(date +%H:%M:%S) $(git log --oneline -1 | cut -c1-90)"
export PYTHONPATH=$R
# the host's program / image caches (r8_ttft: TTFT 30 s cold -> 0.35-0.6 s warm; the same programs)
export OTPU_PROG_CACHE=$HOME/otpu-cache/prog OTPU_IMG_CACHE=$HOME/otpu-cache/img
export OTPU_PROG_CACHE_FREE_GB=5 OTPU_IMG_CACHE_FREE_GB=5; mkdir -p "$OTPU_PROG_CACHE" "$OTPU_IMG_CACHE"
card() { "$R/.venv/bin/python" -c "
import sys
from opentpu.host.board import Board, XdmaTransport
from opentpu.host import memcal
b = Board(XdmaTransport('/dev/xdma0'), check=False)
if sys.argv[1] == 'scrub': b.scrub(force=True)
i = b.info()
print('   ' + sys.argv[1] + ': build', hex(i.get('build_id') or 0), 'ECC', memcal.ecc(b.t), 'ECC_DED', bool(i['status'] & (1 << 9)), 'temp', i.get('temp_c'))" "$1"; }
[ $# -gt 0 ] || set -- reasonlite lfm25-thinking functiongemma bonsai-1bit   # (qwen35-4b: named only)
rc=0
for m in "$@"; do
  M=$HOME/llm_card/$m; X=""
  case "$m" in
    bonsai-1bit)                             # PrismML Bonsai 1.7B MLX 1-bit (Apache 2.0): every group's bias is
      X="--wformat tgsc --head-format tgsc"  # -scale / 2, so the weights are +-scale / 2: TMM GSC's values, no BIN
      mkdir -p "$M"
      for f in config.json tokenizer.json model.safetensors; do
        [ -s "$M/$f" ] || curl -fsSL --limit-rate 2M --retry 5 -C - -o "$M/$f" \
          "https://huggingface.co/prism-ml/Bonsai-1.7B-mlx-1bit/resolve/main/$f" || echo "   download failed: $f"
      done
      echo "1a311d069f600340421921d25fdf039aa9d1708079149d0a987e42d26250fb19  $M/model.safetensors" | sha256sum -c --status \
        || { echo "== bonsai-1bit: SHA256 MISMATCH"; rc=1; continue; } ;;
    qwen35-4b) X="--wformat fp4" ;;          # the folder's model: 43 layers, hidden 3968, vocab 478656:
                                             # 6894 MiB in fp4 (layers 3989, head 997, tables 1878), > 4096
  esac
  echo; echo "######## $(date +%H:%M:%S) $m ($M) $X"
  [ -f "$M/config.json" ] || { echo "== $m: no $M/config.json (r8_more_models.cmd copies it)"; rc=1; continue; }
  card scrub
  # the prompt's logits against the family's fp32 reference (cosine > 0.98, the same next token), then 32 greedy
  # tokens on the card (tools/llm_card.py hf: CHECK lines, ECC before / after)
  timeout 3600 "$P" tools/llm_card.py hf "$M" --cap 1024 --new 32 --cos ${COS:-0.98} $X \
    || { echo "== $m FAILED (rc $?)"; rc=1; }
  card after
done
echo; echo "== $(date +%H:%M:%S) DONE rc $rc"
exit $rc
