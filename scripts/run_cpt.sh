#!/usr/bin/env bash
# Continued pretraining without retokenization (models B, D, F, H from the proposal),
# each followed by the full evaluation. Also re-evaluates the two base models on this
# machine so every number in the comparison comes from the same hardware.
#
# Safe to re-run (e.g. after a container time-out): finished steps are skipped.
# A model counts as trained once checkpoints/<name>/config.json exists, and as
# evaluated once results/<name>/summary.json was written on a CUDA GPU.
#
#   bash scripts/run_cpt.sh                    # all of it
#   ONLY=B-smollm2-nl bash scripts/run_cpt.sh  # one model
#   GEMMA_ARGS="" bash scripts/run_cpt.sh      # force no activation checkpointing for Gemma
#                                              # (default: on for GPUs under 20 GB, off otherwise)
#   SMOL_ARGS="--grad-checkpointing" bash scripts/run_cpt.sh   # if SmolLM2 runs out of GPU memory
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
if [ -z "${GEMMA_ARGS+set}" ]; then  # not given: pick from GPU memory
    gpu_gb=$($PY -c "import torch; print(torch.cuda.get_device_properties(0).total_memory // 2**30)" 2>/dev/null || echo 0)
    if [ "$gpu_gb" -ge 20 ]; then GEMMA_ARGS=""; else GEMMA_ARGS="--grad-checkpointing"; fi
fi
echo "[$(date +%T)] GPU memory ${gpu_gb:-?} GB, Gemma args: '${GEMMA_ARGS}'"
SMOL_ARGS=${SMOL_ARGS:-}
ONLY=${ONLY:-}
mkdir -p logs

# Fail fast if Gemma (a gated model) is not accessible, rather than hours into the run.
if ! $PY -c "from huggingface_hub import hf_hub_download as d; d('google/gemma-3-270m', 'config.json')" >/dev/null 2>&1; then
    echo "[$(date +%T)] FAILED - cannot access google/gemma-3-270m. Log in with: .venv/bin/hf auth login"
    echo "  (token is stored in \${HF_HOME:-~/.cache/huggingface}; HF_HOME here is '${HF_HOME:-unset}')"
    exit 1
fi

fail() {  # log_file: report a failed step loudly in this script's output, then stop
    echo "[$(date +%T)] FAILED - last lines of $1:"
    tr '\r' '\n' < "$1" | grep -v '^\s*$' | tail -n 15
    exit 1
}

evaluate() {  # name model_or_dir
    if ! grep -q '"device": "cuda"' "results/$1/summary.json" 2>/dev/null; then
        echo "[$(date +%T)] evaluating $1"
        $PY scripts/eval_model.py --model "$2" --name "$1" > "logs/eval-$1.log" 2>&1 || fail "logs/eval-$1.log"
        echo "[$(date +%T)] finished $1"
        grep -E "BPB|acc" "logs/eval-$1.log" | sed 's/.*\r//' || true
    fi
}

train() {  # name base_model lang [extra args]
    local name=$1 model=$2 lang=$3; shift 3
    [ -n "$ONLY" ] && [ "$ONLY" != "$name" ] && return
    if [ ! -f "checkpoints/$name/config.json" ]; then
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
