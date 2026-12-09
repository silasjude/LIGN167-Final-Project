#!/usr/bin/env bash
# Retokenized continued pretraining (models A, C, E, G from the proposal),
# each with a pre-training BPB sanity check into results/<name>-init/ and full
# evaluation into results/<name>/.
#
# Safe to re-run (e.g. after a container time-out): finished steps are skipped.
#
#   bash scripts/run_retok.sh                        # all 4 models
#   ONLY=A-smollm2-nl-retok bash scripts/run_retok.sh  # one model
#   RETOK_ARGS="--add-tokens 4096" bash scripts/run_retok.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export PYTHONUNBUFFERED=1

case "${HF_HOME:-}" in
    "$HOME"/*) ;;
    *) export HF_HOME="$HOME/.cache/huggingface" ;;
esac
mkdir -p "$HF_HOME"

if [ -z "${GEMMA_ARGS+set}" ]; then
    gpu_gb=$($PY -c "import torch; print(torch.cuda.get_device_properties(0).total_memory // 2**30)" 2>/dev/null || echo 0)
    if [ "$gpu_gb" -ge 20 ]; then GEMMA_ARGS=""; else GEMMA_ARGS="--grad-checkpointing"; fi
fi
echo "[$(date +%T)] GPU memory ${gpu_gb:-?} GB, Gemma args: '${GEMMA_ARGS}'"
SMOL_ARGS=${SMOL_ARGS:-}
RETOK_ARGS=${RETOK_ARGS:-}
ONLY=${ONLY:-}
mkdir -p logs

[ -f data/corpora/en-news/eval.jsonl ] || $PY scripts/prepare_news_eval.py > logs/prepare_news_eval.log 2>&1 \
    || { echo "FAILED building data/corpora/en-news (see logs/prepare_news_eval.log)"; exit 1; }

if ! err=$($PY -c "from huggingface_hub import hf_hub_download as d; d('google/gemma-3-270m', 'config.json')" 2>&1); then
    echo "[$(date +%T)] FAILED - cannot access google/gemma-3-270m. Log in with: HF_HOME=$HF_HOME .venv/bin/hf auth login"
    echo "$err" | tail -n 3 | sed 's/^/  /'
    exit 1
fi

fail() {
    echo "[$(date +%T)] FAILED - last lines of $1:"
    tr '\r' '\n' < "$1" | grep -v '^\s*$' | tail -n 15
    exit 1
}

evaluate() {  # name model_or_dir [extra eval args]
    local name=$1 model=$2; shift 2
    local mode=""
    grep -q '"device": "cuda"' "results/$name/summary.json" 2>/dev/null && mode="--update"
    $PY scripts/eval_model.py --model "$model" --name "$name" $mode "$@" > "logs/eval-$name.log" 2>&1 || fail "logs/eval-$name.log"
    if ! grep -q "nothing to do" "logs/eval-$name.log"; then
        echo "[$(date +%T)] evaluated $name ${mode:+(added missing results only)}"
        tr '\r' '\n' < "logs/eval-$name.log" | grep -E "^  (BPB|[a-z]{2}/)" || true
    fi
}

check_init_bpb() {  # init_name base_name
    local init_name=$1 base_name=$2
    $PY - "$init_name" "$base_name" <<'EOF'
import json, sys
from pathlib import Path

init_name, base_name = sys.argv[1], sys.argv[2]
init_s = json.loads(Path(f"results/{init_name}/summary.json").read_text())
base_p = Path(f"results/{base_name}/summary.json")
if not base_p.exists():
    print(f"  [warn] {base_p} not found; skipping base en BPB comparison")
    sys.exit(0)
base_s = json.loads(base_p.read_text())
en_init = init_s["bpb"]["en"]["bpb"]
en_base = base_s["bpb"]["en"]["bpb"]
delta = en_init - en_base
print(f"  [init check] {init_name} en BPB={en_init:.4f} vs {base_name}={en_base:.4f} (delta={delta:+.4f})")
if abs(delta) > 0.01:
    raise SystemExit(f"ABORT: |delta| = {abs(delta):.4f} > 0.01; retokenization/init altered English BPB too much")
EOF
}

FAILED=0

run_one() {  # name base_model base_result_name lang [train extra args]
    local name=$1 model=$2 base_name=$3 lang=$4; shift 4
    [ -n "$ONLY" ] && [ "$ONLY" != "$name" ] && return
    local init_dir="checkpoints/${name}-init"
    local init_name="${name}-init"

    if [ ! -f "checkpoints/$name/config.json" ]; then
        if [ -f "results/$name/train_args.json" ]; then
            echo "[$(date +%T)] $name already trained; checkpoint not here, so skipping its evaluation"
            return
        fi
        if [ ! -f "$init_dir/config.json" ]; then
            echo "[$(date +%T)] retokenizing $name ($model -> $lang)"
            $PY scripts/retokenize.py --model "$model" --lang "$lang" --out "$init_dir" $RETOK_ARGS \
                > "logs/retok-$name.log" 2>&1 || fail "logs/retok-$name.log"
            tail -n 4 "logs/retok-$name.log"
        fi
        evaluate "$init_name" "$init_dir" --skip-pairs
        if ! check_init_bpb "$init_name" "$base_name"; then
            echo "[$(date +%T)] SKIPPING $name (init BPB check failed)"
            FAILED=1
            return 0
        fi

        echo "[$(date +%T)] training $name ($init_dir on $lang)"
        $PY scripts/train.py --model "$init_dir" --lang "$lang" --name "$name" "$@" \
            > "logs/train-$name.log" 2>&1 || fail "logs/train-$name.log"
        tail -n 1 "logs/train-$name.log"
    fi
    evaluate "$name" "checkpoints/$name"
}

run_one A-smollm2-nl-retok HuggingFaceTB/SmolLM2-135M base-smollm2 nl $SMOL_ARGS
run_one C-smollm2-tr-retok HuggingFaceTB/SmolLM2-135M base-smollm2 tr $SMOL_ARGS
run_one E-gemma3-nl-retok  google/gemma-3-270m        base-gemma3  nl $GEMMA_ARGS
run_one G-gemma3-tr-retok  google/gemma-3-270m        base-gemma3  tr $GEMMA_ARGS
if [ "$FAILED" -ne 0 ]; then
    echo "[$(date +%T)] finished with one or more skipped models"
    exit 1
fi
echo "[$(date +%T)] all done"
