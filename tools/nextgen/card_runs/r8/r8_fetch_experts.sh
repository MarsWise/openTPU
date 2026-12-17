#!/bin/bash
# Claude 2026-12-02: the "expert" models (WorldRadar list) for the card's host.
#   r8_fetch_experts.sh inspect          configs only (a few KB each): architecture, size, and whether the card's code runs it
#   r8_fetch_experts.sh fetch NAME...    the weights (safetensors only, never .bin / .pt / pickle), at most 2 MB/s, resumable,
#                                        every LFS file checked against Hugging Face's sha256
#   r8_fetch_experts.sh fetch ready      the ones the card runs today (inspect's verdict "ready")
# Into ~/llm_card/<name>. Nothing is run from the files. Gated repos (Gemma: TranslateGemma, MedGemma) need a Hugging Face token on the host
# (huggingface-cli login, or HF_TOKEN) and the licence accepted on huggingface.co with that account; without it they are reported, not fetched.
set -u
D=~/llm_card
RATE=${RATE:-2M}
log() { echo "== $(date +%T) $*"; }
# the token: HF_TOKEN, else the one huggingface-cli login saved on this host (never printed)
[ -z "${HF_TOKEN:-}" ] && [ -f ~/.cache/huggingface/token ] && HF_TOKEN=$(cat ~/.cache/huggingface/token)
AUTH=(); [ -n "${HF_TOKEN:-}" ] && AUTH=(-H "Authorization: Bearer $HF_TOKEN")

# name | repo | why
MODELS=(
"qwen2-math-1.5b|Qwen/Qwen2-Math-1.5B-Instruct|math"
"r1-distill-1.5b|deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B|math, logic"
"deepscaler-1.5b|agentica-org/DeepScaleR-1.5B-Preview|math"
"hamai-science-1b|Haamipromax/HamAI-Science-1b|science Q&A"
"dqnscience-4b|DQN-Labs-Community/dqnScience-v1|science reasoning"
"galena-2b|xJoePec/galena-2b-math-physics|math, physics"
"s1-base-8b|ScienceOne-AI/S1-Base-8B|science (8B)"
"finance-llm-7b|AdaptLLM/finance-LLM|finance"
"saul-7b|Equall/Saul-7B-Instruct-v1|law"
"translategemma-4b|google/translategemma-4b-it|translation (gated)"
"medgemma-4b|google/medgemma-4b-it|medicine (gated)"
"qwen25-coder-1.5b|Qwen/Qwen2.5-Coder-1.5B-Instruct|code"
"qwen25-coder-3b|Qwen/Qwen2.5-Coder-3B-Instruct|code"
"qwen25-coder-7b|Qwen/Qwen2.5-Coder-7B-Instruct|code (7B)"
"granite31-2b|ibm-granite/granite-3.1-2b-instruct|documents, RAG"
"qwen3-embedding-0.6b|Qwen/Qwen3-Embedding-0.6B|embeddings"
"bge-m3|BAAI/bge-m3|embeddings (encoder)"
"granite-embedding-278m|ibm-granite/granite-embedding-278m-multilingual|embeddings (encoder)"
# 2026-12-15 (r8_new_models.sh runs these): the MoEs stream their experts from the host
"qwen3-coder-30b|Qwen/Qwen3-Coder-30B-A3B-Instruct|code (MoE 30B, 3B active)"
"qwen35-35b|Qwen/Qwen3.5-35B-A3B|general (MoE 35B, 3B active)"
"gemma4-e2b|google/gemma-4-E2B-it|general (gated)"
"gemma4-e4b|google/gemma-4-E4B-it|general (gated)"
# 2026-12-16, one-pass decision models (System 1 / Jev family): a backbone the card runs, the decision read from the
# next-token logits over the option labels (Tacit) or the model's readout (decider: Qwen3.5-2B-Base)
"tacit-1.7b|morriszjm/Tacit-1.7B|decisions (Qwen3-1.7B, label logits)"
"decider-2b|Mapika/decider-2b|decisions (Qwen3.5-2B-Base, typed questions)"
"d3-edge|vllm-sr/d3-edge|decisions (Qwen3.5-0.8B + readout head; needs the head)"
# 2026-12-17: the models the code took on that day (r8_new_models.sh runs them)
"nanbeige43-3b|Nanbeige/Nanbeige4.3-3B|general (looped Llama, 22 layers x 2)"
"minicpm5-15b|openbmb/MiniCPM5-15B-A2.5B|general (MoE 15B, 2.5B active)"
"ling-mini-2|inclusionAI/Ling-mini-2.0|general (MoE 16B, 1.4B active)"
)

api() { curl -fsSL "${AUTH[@]}" --limit-rate $RATE -m 120 "$@"; }

verdict() {   # config.json tree.json -> one line: verdict | details
python3 - "$1" "$2" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); tree = json.load(open(sys.argv[2]))
t = c.get("text_config", c)
mt, top = t.get("model_type", "?"), c.get("model_type", "?")
st = sum(e.get("size", 0) for e in tree if e.get("path", "").endswith(".safetensors"))
pkl = [e["path"] for e in tree if e.get("path", "").endswith((".bin", ".pt", ".pth", ".ckpt"))]
dt = {"bfloat16": 2, "float16": 2, "float32": 4}.get(str(c.get("torch_dtype", t.get("torch_dtype", "bfloat16"))), 2)
p = st / dt if st else 0
# the card: one 4 GiB DRAM slice for weights + KV + programs (docs/offload.md); about 3.6 GB left for weights
fp4, int8 = p * 0.53, p * 1.06
fit = "int8 and fp4" if int8 < 3.6e9 else "fp4 only" if fp4 < 3.6e9 else "NO (fp4 %.1f GB > 3.6)" % (fp4 / 1e9)
bias = t.get("attention_bias") or t.get("mlp_bias")
mult = {k: t.get(k) for k in ("embedding_multiplier", "residual_multiplier", "logits_scaling") if t.get(k) not in (None, 1, 1.0)}
moe = t.get("num_experts") or t.get("num_local_experts") or t.get("n_routed_experts")
if not st:
    v = "NO SAFETENSORS" + (f" (only pickle files {pkl[:2]}: not fetched)" if pkl else "")
elif moe and mt in ("qwen3_moe", "qwen3_5_moe", "qwen3_5_moe_text", "lfm2_moe", "gemma4_text"):
    v = "ready (MoE: %d experts streamed from the host into DRAM slots)" % moe
elif mt in ("qwen3",) or mt.startswith("qwen3_5"):
    v = "ready" if not fit.startswith("NO") else "too big"
elif mt in ("llama", "smollm3", "phi3") and not bias:
    v = "ready" if not fit.startswith("NO") else "too big"
elif mt in ("gemma3_text", "gemma3", "gemma4_text"):
    v = ("ready (text only)" if top != mt else "ready") if not fit.startswith("NO") else "too big"
elif mt == "qwen2":
    v = "needs code: Qwen2 q/k/v biases"
elif mt == "granite":
    v = "needs code: Granite multipliers %s" % mult if mult else "ready"
elif mt == "mistral":
    v = "needs code: model type mistral (sliding window %s)" % t.get("sliding_window")
elif mt in ("xlm-roberta", "bert", "roberta", "deberta-v2", "modernbert"):
    v = "needs code: encoder model (bidirectional attention)"
else:
    v = f"unknown type {mt}: not supported"
print(f"{v} | type {top}/{mt}, layers {t.get('num_hidden_layers')}, hidden {t.get('hidden_size')}, "
      f"vocab {t.get('vocab_size')}, ~{p / 1e9:.2f} B params, safetensors {st / 1e9:.1f} GB; on the card: {fit}")
PY
}

inspect() {
  mkdir -p "$D/.inspect"
  printf "%-24s %s\n" "NAME" "VERDICT | DETAILS"
  for e in "${MODELS[@]}"; do
    IFS='|' read -r n repo why <<< "$e"
    local o="$D/.inspect/$n"; mkdir -p "$o"
    if ! api -o "$o/tree.json" "https://huggingface.co/api/models/$repo/tree/main" 2>/dev/null; then
      printf "%-24s %s\n" "$n" "NOT REACHABLE ($repo: gated without HF_TOKEN, or no such repo)"; continue; fi
    if ! api -o "$o/config.json" "https://huggingface.co/$repo/resolve/main/config.json" 2>/dev/null; then
      printf "%-24s %s\n" "$n" "NO config.json in $repo"; continue; fi
    printf "%-24s %s  [%s; %s]\n" "$n" "$(verdict "$o/config.json" "$o/tree.json")" "$why" "$repo"
    [ -d "$D/$n" ] && echo "                         (already here: $(du -sh "$D/$n" | cut -f1) in $D/$n)"
  done
  echo; echo "free space on the host: $(df -h --output=avail "$HOME" | tail -1)"
}

fetch_one() {   # name repo
  local n=$1 repo=$2 dir="$D/$1"; mkdir -p "$dir"
  local tree="$dir/.tree.json"
  api -o "$tree" "https://huggingface.co/api/models/$repo/tree/main" || { echo "  $repo: no file list (gated? HF_TOKEN)"; return 1; }
  api "https://huggingface.co/api/models/$repo/revision/main" | python3 -c "import json,sys; print('$repo', json.load(sys.stdin).get('sha'))" >> "$dir/REVISIONS" || true
  local rc=0 f oid size
  while read -r f oid size; do
    log "$repo/$f ($size bytes)"
    if [ -f "$dir/$f" ] && [ "$(stat -c %s "$dir/$f")" = "$size" ] && { [ "$oid" = - ] || echo "$oid  $dir/$f" | sha256sum -c --status; }; then
      echo "  already here"; continue; fi
    mkdir -p "$(dirname "$dir/$f")"
    curl -fL "${AUTH[@]}" --limit-rate $RATE -C - --retry 5 --retry-delay 10 -o "$dir/$f" "https://huggingface.co/$repo/resolve/main/$f" \
      || { echo "  download failed"; rc=1; continue; }
    if [ "$oid" != - ]; then echo "$oid  $dir/$f" | sha256sum -c --status && echo "  sha256 ok" || { echo "  SHA256 MISMATCH"; rc=1; }; fi
  done < <(python3 - "$tree" <<'PY'
import json, sys
keep = (".safetensors", ".json", "tokenizer.model", "merges.txt", "vocab.txt", ".jinja", "LICENSE", "README.md")
for e in json.load(open(sys.argv[1])):
    p = e.get("path", "")
    if e.get("type") == "file" and (p.endswith(keep) or p.split("/")[-1].startswith("LICENSE")) and "/" not in p:
        print(p, (e.get("lfs") or {}).get("oid", "-"), e.get("size", 0))
PY
)
  (cd "$dir" && sha256sum *.safetensors 2>/dev/null) > "$dir/SHA256SUMS"
  return $rc
}

case "${1:-inspect}" in
  inspect) inspect ;;
  fetch)
    shift; want=("$@")
    if [ "${want[*]:-}" = ready ]; then
      want=(); for e in "${MODELS[@]}"; do IFS='|' read -r n repo why <<< "$e"
        [ -f "$D/.inspect/$n/config.json" ] && verdict "$D/.inspect/$n/config.json" "$D/.inspect/$n/tree.json" | grep -q "^ready" && want+=("$n"); done
      echo "== ready (from the last inspect): ${want[*]:-none: run inspect first}"
    fi
    rc=0
    for w in "${want[@]}"; do
      hit=0; for e in "${MODELS[@]}"; do IFS='|' read -r n repo why <<< "$e"
        [ "$n" = "$w" ] && { hit=1; log "FETCH $n ($repo)"; fetch_one "$n" "$repo" || rc=1; }; done
      [ $hit = 1 ] || { echo "== no model named $w"; rc=1; }
    done
    df -h --output=avail "$HOME" | tail -1 | sed 's/^/free space now: /'
    exit $rc ;;
  *) echo "usage: r8_fetch_experts.sh inspect | fetch NAME... | fetch ready"; exit 2 ;;
esac
