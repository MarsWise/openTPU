#!/bin/bash
# Claude: the models that ran on the ISA simulator only, on the card (tools/llm_card.py hf: otpu-chat's loaders):
# "The capital of France is", every row's logits against the family's fp32 reference on the host CPU (a check), the
# next token the reference's, 32 greedy tokens on the card, ECC per model. The weights come
# with r8_more_models.cmd (~/llm_card/<name>: safetensors, config and tokenizer files only, no code).
# r8_more_models.sh [reasonlite lfm25-thinking functiongemma bonsai-1bit huihui-qwen35-4b qwen35-4b]. Zeros over DRAM before each model.
# No bitstream load, no rescan, no calibration change.
set -u
exec 9>/tmp/claude_run.lock
[ -n "${CLAUDE_LOCK_HELD:-}" ] || flock -n 9 || { echo "== another run is using the card: wait for it"; exit 75; }
R=$HOME/openTPU_BitNET; P=$HOME/hfref/bin/python
cd "$R" || exit 1
git fetch -q /tmp/sync.bundle claude-head:refs/remotes/claude/feature && git merge -q --ff-only refs/remotes/claude/feature \
  || { echo "SYNC FAILED (host tree: $(git log --oneline -1))"; exit 1; }
echo "== $(date +%H:%M:%S) $(git log --oneline -1 | cut -c1-90)"
export PYTHONPATH=$R
# DDR3 termination: drive 40 ohm / RTT_NOM 40 (tools/ddr_odt_apply.py) was the only sweep setting without ECC events
# under load in both sweeps of 2026-11-29; MiniCPM-V ran clean with it. ODT=none leaves the build's values; the
# preset is volatile and put back when this script ends.
ODT=${ODT:-none}   # 2026-12-19: on 61eee804-ddrfloor drv40_nom40 made ch1 read corrected words in every calibration; the build values run clean (ODT=drv40_nom40 to apply it)
if [ "$ODT" != none ]; then
  echo "== $(date +%H:%M:%S) DDR3 preset $ODT"
  "$P" tools/ddr_odt_apply.py "$ODT" || { echo "== the preset failed; restored"; exit 1; }
  trap '"$P" tools/ddr_odt_apply.py --restore' EXIT
fi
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
    huihui-qwen35-4b)                        # huihui-ai/Huihui-Qwen3.5-4B-abliterated (Apache 2.0; Qwen3.5-4B, 32
      X="${HX:---wformat nvfp4 --head-format int8 --cos 0.97}"   # (fp4 everywhere, 16b4564a: rows 0.953-0.992,
                                             # ' Paris', 5.70 tok/s; HX="--wformat fp4 --cos 0.95" for that)
                                             # layers, hidden 2560): the bf16 safetensors (9.1 GB, ~75 min at 2 MB/s,
      mkdir -p "$M"                          # resumes) in otpu-chat's qwen35 path; its GGUF is the same weights
      for f in config.json generation_config.json tokenizer_config.json chat_template.jinja model.safetensors.index.json \
               tokenizer.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
        [ -s "$M/$f" ] && ! [ -f "$M/$f.part" ] && continue
        touch "$M/$f.part"; echo "   fetching $f"
        curl -fL --limit-rate 2M --retry 20 --retry-delay 20 -C - -o "$M/$f" \
          "https://huggingface.co/huihui-ai/Huihui-Qwen3.5-4B-abliterated/resolve/main/$f" && rm -f "$M/$f.part" \
          || echo "   download failed: $f (run again: it resumes)"
      done
      ( cd "$M" && sha256sum -c --status <<SUMS
9d95b71dae3f683f8c7a3fc78c8ff458057dce97d5f99d37d49c0265e594560d  model-00001-of-00002.safetensors
c6e0edcf7c7f454181d7378d8ed7188d24d068022bf42be30d3cbbfc2ae1dd90  model-00002-of-00002.safetensors
87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4  tokenizer.json
SUMS
      ) || { echo "== huihui-qwen35-4b: SHA256 MISMATCH or incomplete (run again)"; rc=1; continue; } ;;
    functiongemma) X="--cos 0.95" ;;         # Gemma 3 270M int8: one prompt row at 0.966 (16b4564a), the next
                                             # token the reference's: int8 activations, not a fault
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
