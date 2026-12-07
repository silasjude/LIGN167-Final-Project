#!/usr/bin/env bash
# One-time setup inside a DSMLP GPU container (see README.md). Safe to re-run.
# Creates .venv on top of the container's own CUDA PyTorch, installs the rest,
# and rebuilds the data (deterministic: same seed + same Wikipedia dump = same files).
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -c 'import sys; assert sys.version_info >= (3, 10), f"Python {sys.version.split()[0]} is too old for transformers 5; use a newer image"'

[ -d .venv ] || python3 -m venv --system-site-packages .venv   # reuse the image's CUDA PyTorch
PY=.venv/bin/python
$PY -m pip install -q --upgrade pip
$PY -m pip install -q "datasets>=4" huggingface_hub pyarrow tqdm "transformers>=5" accelerate

# Upgrade PyTorch only if the image's copy is missing or old.
$PY - <<'EOF' || $PY -m pip install -q --upgrade torch
import torch, sys
ok = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 4)
sys.exit(0 if ok else 1)
EOF

$PY - <<'EOF'
import torch
assert torch.cuda.is_available(), "No GPU visible: launch the container with a GPU (see README.md)"
p = torch.cuda.get_device_properties(0)
print(f"torch {torch.__version__}, GPU {p.name} {p.total_memory / 1e9:.0f} GB")
EOF

if ! $PY -c "from huggingface_hub import whoami; whoami()" >/dev/null 2>&1; then
    echo ">>> Not logged in to Hugging Face (needed for Gemma). Run:  .venv/bin/hf auth login"
fi

[ -f data/corpora/manifest.json ] || $PY scripts/prepare_corpora.py
[ -f data/minimal_pairs/manifest.json ] || $PY scripts/prepare_minimal_pairs.py
echo "setup done"
