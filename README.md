# LIGN 167 Final Project: Cross-lingual transfer in small LMs

Does a model learn a new language better if it already knows many languages, or only English?
We continue pretraining an English model (SmolLM2-135M) and a multilingual model
(Gemma 3 270M) on Dutch (close to English) and Turkish (far from English), with and without
retokenization, and measure the target language, grammar, and English forgetting.

| Model | Base | Language | Retokenized |
|---|---|---|---|
| A / B | SmolLM2-135M | Dutch | yes / no |
| C / D | SmolLM2-135M | Turkish | yes / no |
| E / F | Gemma 3 270M | Dutch | yes / no |
| G / H | Gemma 3 270M | Turkish | yes / no |

## Paper
**[Cross-Lingual Transfer Learning for Small Language Models: Monolinguality vs Multilinguality](LIGN_167_Paper.pdf)**
(PDF). Nayan Bhatnagar, Daniel Du, Leher Gulati, Silas Jude, Ashmina Pimentel-J.

LaTeX source: `paper-draft.tex` and `references.bib`. Figures and tables come from
`scripts/paper_assets.py` (`analysis/paper/`).

## Data
- **Text:** Wikipedia (20231101 dump), sampled uniformly over each wiki; articles under 150 words
  (bot stubs) dropped. 1M training words each for Dutch and Turkish; 200k held-out words each for
  English, Dutch and Turkish. Whole articles go to one split only.
- **Second English held-out set (`en-news`):** 200k words of BBC News from January-June 2025.
  Training on Dutch/Turkish *Wikipedia* also teaches Wikipedia's style, which can make English
  Wikipedia BPB look better and hide forgetting; news is a different style, and 2025 articles
  postdate both models' training data. Compare English forgetting on both sets.
- **Grammar (minimal pairs):** BLiMP (en), BLiMP-NL (nl), TurBLiMP (tr), and MultiBLiMP
  (subject-verb agreement in all three, the one test that is the same across languages).

## Metrics
- **Bits per byte (BPB):** total negative log-likelihood of the held-out text in bits, divided by its
  number of UTF-8 bytes. Unlike perplexity it does not depend on the tokenizer, so it compares
  models with different (or retrained) tokenizers. Lower is better. Compare within a language only.
- **Minimal-pair accuracy:** share of pairs where the model gives the grammatical sentence the
  higher probability. 0.5 is chance.

## Scripts
| Script | What it does |
|---|---|
| `scripts/prepare_corpora.py` | builds `data/corpora/` (deterministic) |
| `scripts/prepare_minimal_pairs.py` | builds `data/minimal_pairs/` |
| `scripts/prepare_news_eval.py` | builds `data/corpora/en-news/` (BBC News 2025) |
| `scripts/eval_model.py` | BPB + minimal pairs for any model → `results/<name>/` (`--update` adds only missing results) |
| `scripts/train.py` | continued pretraining → `checkpoints/<name>/`, `results/<name>/train_log.jsonl` |
| `scripts/retokenize.py` | extends a model's BPE vocabulary with target-language merges → `checkpoints/<name>-init/` |
| `scripts/run_cpt.sh` | trains + evaluates B, D, F, H; re-evaluates the base models |
| `scripts/run_retok.sh` | retokenizes, checks `-init` BPB, trains + evaluates A, C, E, G |
| `scripts/dsmlp_setup.sh` | one-time environment + data setup on DSMLP |
| `scripts/analyze.py` | `results/` → tables, significance tests and figures in `analysis/` (run locally) |
| `scripts/paper_assets.py` | ACL-sized figures + LaTeX tables in `analysis/paper/` (`snippets.tex` shows how to include them) |

`data/` and `checkpoints/` are not in git; `results/` is.

## Running on DSMLP (GPU)
Training needs a GPU (Gemma is ~12+ hours per model on a laptop). On UCSD DSMLP:

```bash
# 1. Log in (UCSD username + password) and start a GPU container in the background
ssh <ucsd-username>@dsmlp-login.ucsd.edu
launch-scipy-ml-gpu.sh -b          # or: launch.sh -g 1 -b ; check `ls /opt/launch-sh/bin/`
kubesh <pod-name>                   # attach; the pod name is printed by the launch command

# 2. First time only
git clone https://github.com/silasjude/LIGN167-Final-Project.git
cd LIGN167-Final-Project
bash scripts/dsmlp_setup.sh         # venv, packages, data (~5 min)
.venv/bin/hf auth login             # Hugging Face read token (Gemma license must be accepted)

# 3. Train + evaluate (each run should take well under the container's 6-hour limit)
mkdir -p logs                       # not in git, so a fresh clone lacks it
nohup bash scripts/run_cpt.sh > logs/run_cpt.out 2>&1 &
tail -f logs/run_cpt.out            # progress; per-model detail in logs/train-*.log
```

If no GPU is free, queue the run instead; it starts by itself when one frees up (any GPU works;
`-v a5000` etc. picks a model). From `dsmlp-login`:
`launch-scipy-ml.sh -g 1 -c 4 -m 32 -B bash /home/$USER/LIGN167-Final-Project/scripts/dsmlp_job.sh`

Containers stop after 6 hours by default. `run_cpt.sh` skips finished work, so if the container
stops, start a new one and run it again. Your home directory (repo, data, checkpoints) persists.

The home directory has a 10 GB quota, and containers fail to start once it is full. The `.venv`
(~5 GB, mostly PyTorch's CUDA libraries) and the checkpoints (~0.55 GB per SmolLM2 model,
~1.1 GB per Gemma model) take most of it. Move evaluated checkpoints to a laptop:
`run_cpt.sh` recognises a trained model by `results/<name>/train_args.json` and won't retrain it.

To update the code on DSMLP, use `bash scripts/dsmlp_pull.sh` instead of `git pull`: results are
made on DSMLP and committed from a laptop, so a plain pull refuses to overwrite DSMLP's newer copy.

To bring results back to your laptop:
`scp -r <ucsd-username>@dsmlp-login.ucsd.edu:LIGN167-Final-Project/results/ .`
or commit and push `results/` from DSMLP.
