#!/usr/bin/env bash
# One-time setup inside a DSMLP GPU container (see README.md). Safe to re-run.
# Creates a self-contained .venv (not reusing the image's packages, whose old NumPy clashes
# with pyarrow), installs PyTorch, checks the GPU really runs, and rebuilds the data
# (deterministic: same seed + same Wikipedia dump = same files).
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -c 'import sys; assert sys.version_info >= (3, 10), f"Python {sys.version.split()[0]} is too old for transformers 5; use a newer image"'

# An earlier version of this script made a venv on top of the image's packages: rebuild it.
if [ -f .venv/pyvenv.cfg ] && grep -q "include-system-site-packages = true" .venv/pyvenv.cfg; then
    echo "removing old .venv (built on the image's packages)"
    rm -rf .venv
fi
[ -d .venv ] || python3 -m venv .venv
PY=.venv/bin/python
# Keep Hugging Face downloads + login in the home directory (persists across containers);
# scripts/run_cpt.sh sets the same.
case "${HF_HOME:-}" in "$HOME"/*) ;; *) export HF_HOME="$HOME/.cache/huggingface" ;; esac
mkdir -p "$HF_HOME"
$PY -m pip install -q --upgrade pip

# PyTorch's CUDA 12.6 build still has kernels for older GPUs such as the GTX 1080 Ti
# (compute capability 6.1) that DSMLP hands out; the default newest build has dropped them.
$PY -m pip install -q torch --index-url https://download.pytorch.org/whl/cu126
$PY -m pip install -q "datasets>=4" huggingface_hub pyarrow tqdm "transformers>=5" accelerate

$PY - <<'EOF'
import warnings
import torch
assert torch.cuda.is_available(), "No GPU visible: launch the container with a GPU (see README.md)"
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    x = torch.randn(1024, 1024, device="cuda")
    (x @ x).sum().item()  # fails if this PyTorch has no kernels for the GPU
bad = [str(m.message) for m in w if "compatib" in str(m.message) or "kernels" in str(m.message)]
assert not bad, "PyTorch does not support this GPU:\n" + bad[0]
p = torch.cuda.get_device_properties(0)
print(f"OK: torch {torch.__version__}, GPU {p.name} (compute {p.major}.{p.minor}), {p.total_memory / 1e9:.0f} GB")
EOF

if ! $PY -c "from huggingface_hub import whoami; whoami()" >/dev/null 2>&1; then
    echo ">>> Not logged in to Hugging Face (needed for Gemma). Run:  HF_HOME=$HF_HOME .venv/bin/hf auth login"
fi

[ -f data/corpora/manifest.json ] || $PY scripts/prepare_corpora.py
[ -f data/minimal_pairs/manifest.json ] || $PY scripts/prepare_minimal_pairs.py
[ -f data/corpora/en-news/eval.jsonl ] || $PY scripts/prepare_news_eval.py
echo "setup done"
