#!/usr/bin/env bash
# Continued pretraining without retokenization (models B, D, F, H from the proposal),
# each followed by the full evaluation. Also re-evaluates the two base models on this
# machine so every number in the comparison comes from the same hardware.
#
# Safe to re-run (e.g. after a container time-out): finished steps are skipped.
# A model counts as trained once checkpoints/<name>/config.json or results/<name>/train_args.json
# exists (checkpoints may be moved off DSMLP for the 10 GB quota), and as evaluated once
# results/<name>/summary.json was written on a CUDA GPU.
#
#   bash scripts/run_cpt.sh                    # all of it
#   ONLY=B-smollm2-nl bash scripts/run_cpt.sh  # one model
#   GEMMA_ARGS="" bash scripts/run_cpt.sh      # force no activation checkpointing for Gemma
#                                              # (default: on for GPUs under 20 GB, off otherwise)
#   SMOL_ARGS="--grad-checkpointing" bash scripts/run_cpt.sh   # if SmolLM2 runs out of GPU memory
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export PYTHONUNBUFFERED=1  # so logs/*.log show progress live, not in 8 KB chunks
# Keep Hugging Face downloads and the login token in the home directory. DSMLP images point the
# cache inside the container, whose small private disk fills up (pod killed, exit 137) and
# which is wiped with each new container (login lost).
case "${HF_HOME:-}" in
    "$HOME"/*) ;;
    *) export HF_HOME="$HOME/.cache/huggingface" ;;
esac
mkdir -p "$HF_HOME"
if [ -z "${GEMMA_ARGS+set}" ]; then  # not given: pick from GPU memory
    gpu_gb=$($PY -c "import torch; print(torch.cuda.get_device_properties(0).total_memory // 2**30)" 2>/dev/null || echo 0)
    if [ "$gpu_gb" -ge 20 ]; then GEMMA_ARGS=""; else GEMMA_ARGS="--grad-checkpointing"; fi
fi
echo "[$(date +%T)] GPU memory ${gpu_gb:-?} GB, Gemma args: '${GEMMA_ARGS}'"
SMOL_ARGS=${SMOL_ARGS:-}
ONLY=${ONLY:-}
mkdir -p logs
# Second English held-out set (BBC News 2025), see scripts/prepare_news_eval.py
[ -f data/corpora/en-news/eval.jsonl ] || $PY scripts/prepare_news_eval.py > logs/prepare_news_eval.log 2>&1 \
    || { echo "FAILED building data/corpora/en-news (see logs/prepare_news_eval.log)"; exit 1; }

# Fail fast if Gemma (a gated model) is not accessible, rather than hours into the run.
if ! err=$($PY -c "from huggingface_hub import hf_hub_download as d; d('google/gemma-3-270m', 'config.json')" 2>&1); then
    echo "[$(date +%T)] FAILED - cannot access google/gemma-3-270m. Log in with: HF_HOME=$HF_HOME .venv/bin/hf auth login"
    echo "$err" | tail -n 3 | sed 's/^/  /'
    exit 1
fi

fail() {  # log_file: report a failed step loudly in this script's output, then stop
    echo "[$(date +%T)] FAILED - last lines of $1:"
    tr '\r' '\n' < "$1" | grep -v '^\s*$' | tail -n 15
    exit 1
}

evaluate() {  # name model_or_dir
    # Results from another machine (e.g. a laptop) are redone in full on this GPU; results
    # already from a GPU only get whatever is missing (e.g. a newly added held-out set).
    local mode=""
    grep -q '"device": "cuda"' "results/$1/summary.json" 2>/dev/null && mode="--update"
    $PY scripts/eval_model.py --model "$2" --name "$1" $mode > "logs/eval-$1.log" 2>&1 || fail "logs/eval-$1.log"
    if ! grep -q "nothing to do" "logs/eval-$1.log"; then
        echo "[$(date +%T)] evaluated $1 ${mode:+(added missing results only)}"
        tr '\r' '\n' < "logs/eval-$1.log" | grep -E "^  (BPB|[a-z]{2}/)" || true
    fi
}

train() {  # name base_model lang [extra args]
    local name=$1 model=$2 lang=$3; shift 3
    [ -n "$ONLY" ] && [ "$ONLY" != "$name" ] && return
    if [ ! -f "checkpoints/$name/config.json" ]; then
        # train.py writes results/<name>/train_args.json only once training has finished, so the
        # checkpoint was moved off this machine (disk quota): don't retrain, and nothing to evaluate.
        if [ -f "results/$name/train_args.json" ]; then
            echo "[$(date +%T)] $name already trained; checkpoint not here, so skipping its evaluation"
            return
        fi
        echo "[$(date +%T)] training $name ($model on $lang)"
        $PY scripts/train.py --model "$model" --lang "$lang" --name "$name" "$@" > "logs/train-$name.log" 2>&1 \
            || fail "logs/train-$name.log"
        tail -n 1 "logs/train-$name.log"
    fi
    evaluate "$name" "checkpoints/$name"
}

if [ -z "$ONLY" ]; then
    evaluate base-smollm2 HuggingFaceTB/SmolLM2-135M
    evaluate base-gemma3 google/gemma-3-270m
fi
train B-smollm2-nl HuggingFaceTB/SmolLM2-135M nl $SMOL_ARGS
train D-smollm2-tr HuggingFaceTB/SmolLM2-135M tr $SMOL_ARGS
train F-gemma3-nl  google/gemma-3-270m        nl $GEMMA_ARGS
train H-gemma3-tr  google/gemma-3-270m        tr $GEMMA_ARGS
echo "[$(date +%T)] all done"
