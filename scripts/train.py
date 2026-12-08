"""Continued pretraining of a causal LM on one target language.

Data: the first --train-words words of data/corpora/<lang>/train.jsonl (whole articles).
Every model therefore sees exactly the same text, whatever its tokenizer; only the
number of tokens that text becomes differs. Each article becomes [BOS] text [EOS]; the
articles are concatenated and cut into --seq-len token sequences (packing).

Optimizer: AdamW, linear warmup, cosine decay to 10% of --lr, gradient clipping 1.0.

Monitoring (not used for any decision, the full evaluation is scripts/eval_model.py):
every --eval-every optimizer steps, BPB on the first --monitor-docs held-out articles of
the target language and of English, giving learning and forgetting curves.

Usage:
    python scripts/train.py --model HuggingFaceTB/SmolLM2-135M --lang nl --name smollm2-nl
    python scripts/train.py --model google/gemma-3-270m        --lang tr --name gemma3-tr
    python scripts/train.py ... --max-steps 5          # timing / memory test, nothing saved

Writes checkpoints/<name>/ (model + tokenizer) and results/<name>/train_log.jsonl.
On a laptop, run under `caffeinate -i` so the machine does not sleep mid-run.
"""

import argparse
import json
import os
import math
import random
import time
from pathlib import Path


# Transformers otherwise swaps in pre-compiled "hub kernels" (e.g. rotary embeddings) that
# do not support older GPUs such as DSMLP's GTX 1080 Ti, and that make results depend on
# which GPU ran them. The standard PyTorch code path works everywhere.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_with_min_lr_schedule_with_warmup

from eval_model import CORPORA, RESULTS, bos_id, pick_device, score_sequences, sliding_windows

CHECKPOINTS = Path("checkpoints")


def lm_loss(model, x, max_logit_elems=2**26):
    """Mean next-token cross-entropy, same value as model(input_ids=x, labels=x).loss, but
    the output layer runs on chunks of tokens that are recomputed in the backward pass,
    so the full [tokens x vocab] logit matrix (2 GB per 2k tokens for Gemma's 262k vocab)
    never exists at once."""
    head = model.get_output_embeddings()
    softcap = getattr(getattr(model.config, "text_config", model.config), "final_logit_softcapping", None)
    h = model.get_decoder()(input_ids=x).last_hidden_state[:, :-1]
    h, y = h.reshape(-1, h.shape[-1]), x[:, 1:].reshape(-1)
    chunk = max(1, max_logit_elems // head.weight.shape[0])

    def chunk_loss(hc, yc):
        logits = head(hc).float()
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        return F.cross_entropy(logits, yc, reduction="sum")

    total = sum(checkpoint(chunk_loss, h[c : c + chunk], y[c : c + chunk], use_reentrant=False)
                for c in range(0, len(y), chunk))
    return total / len(y)


def load_train_docs(lang, train_words):
    docs, words = [], 0
    for line in open(CORPORA / lang / "train.jsonl", encoding="utf-8"):
        d = json.loads(line)
        docs.append(d["text"])
        words += d["n_words"]
        if words >= train_words:
            break
    if words < train_words:
        raise SystemExit(f"train.jsonl for {lang} has only {words} words; rerun prepare_corpora.py "
                         f"with --train-words {train_words}")
    return docs, words


def pack(tok, docs, seq_len):
    b, e = bos_id(tok), tok.eos_token_id
    stream = []
    for text in docs:
        ids = tok(text, add_special_tokens=False).input_ids
        stream += [b] + ids + ([e] if e is not None and e != b else [])
    if b == e:  # e.g. SmolLM2: one <|endoftext|> both ends a doc and starts the next
        stream.append(e)
    n = len(stream) // seq_len
    return torch.tensor(stream[: n * seq_len]).view(n, seq_len), len(stream)


def monitor_bpb(tok, model, lang, n_docs, device):
    docs = [json.loads(l)["text"] for _, l in zip(range(n_docs), open(CORPORA / lang / "eval.jsonl", encoding="utf-8"))]
    seqs, n_bytes = [], 0
    for text in docs:
        seqs += sliding_windows([bos_id(tok)] + tok(text, add_special_tokens=False).input_ids, 1024, 512)
        n_bytes += len(text.encode("utf-8"))
    model.eval()
    nll = sum(score_sequences(model, seqs, device))
    model.train()
    return nll / math.log(2) / n_bytes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="HF model id or local model dir (e.g. a retokenized model)")
    p.add_argument("--lang", required=True, choices=["nl", "tr", "en"])
    p.add_argument("--name", required=True)
    p.add_argument("--train-words", type=int, default=1_000_000)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=float, default=0.05, help="fraction of steps")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-seqs", type=int, default=16, help="sequences per optimizer step")
    p.add_argument("--micro-batch", type=int, default=2, help="sequences per forward pass (memory)")
    p.add_argument("--eval-every", type=int, default=25, help="optimizer steps between monitor evals")
    p.add_argument("--monitor-docs", type=int, default=20)
    p.add_argument("--grad-checkpointing", action="store_true",
                   help="recompute activations in the backward pass: much less memory, ~30%% slower")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=None, help="stop early (testing); nothing is saved")
    args = p.parse_args()
    assert args.batch_seqs % args.micro_batch == 0

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = pick_device()
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True  # faster fp32 matmuls on Ampere+ GPUs
        torch.backends.cudnn.allow_tf32 = True
        print("GPU:", torch.cuda.get_device_name(), f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB")
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.model_max_length = 10**9  # we tokenize whole articles and chunk them ourselves
    # Gemma 3's model card recommends eager attention for training.
    extra = {"attn_implementation": "eager"} if "gemma" in str(args.model).lower() else {}
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, **extra).to(device)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    model.train()

    docs, words = load_train_docs(args.lang, args.train_words)
    data, n_tokens = pack(tok, docs, args.seq_len)
    steps_per_epoch = len(data) // args.batch_seqs
    total_steps = max(1, round(steps_per_epoch * args.epochs))
    print(f"{args.name}: {len(docs)} docs, {words} words -> {n_tokens} tokens "
          f"({n_tokens / words:.2f}/word), {len(data)} seqs of {args.seq_len}; "
          f"{steps_per_epoch} steps/epoch, {total_steps} steps total, device {device}")

    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))
    sched = get_cosine_with_min_lr_schedule_with_warmup(
        opt, num_warmup_steps=max(1, int(args.warmup * total_steps)), num_training_steps=total_steps, min_lr_rate=0.1)

    log_dir = RESULTS / args.name
    log = None
    if not args.max_steps:
        log_dir.mkdir(parents=True, exist_ok=True)
        log = open(log_dir / "train_log.jsonl", "w")

    def write(rec):
        print(json.dumps(rec))
        if log:
            log.write(json.dumps(rec) + "\n")
            log.flush()

    def monitor(step):
        rec = {"step": step, "tokens_seen": step * args.batch_seqs * args.seq_len}
        for lang in dict.fromkeys([args.lang, "en"]):
            rec[f"bpb_{lang}"] = round(monitor_bpb(tok, model, lang, args.monitor_docs, device), 4)
        write(rec)

    if not args.max_steps:
        monitor(0)
    accum = args.batch_seqs // args.micro_batch
    order, step, t0 = [], 0, time.time()
    while step < total_steps and (not args.max_steps or step < args.max_steps):
        if len(order) < args.batch_seqs:  # next epoch: reshuffle sequences
            order += random.sample(range(len(data)), len(data))
        batch, order = order[: args.batch_seqs], order[args.batch_seqs :]
        loss_sum = 0.0
        for k in range(accum):
            x = data[batch[k * args.micro_batch : (k + 1) * args.micro_batch]].to(device)
            loss = lm_loss(model, x) / accum
            loss.backward()
            loss_sum += loss.item()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        el = time.time() - t0
        rec = {"step": step, "loss": round(loss_sum, 4), "lr": sched.get_last_lr()[0], "grad_norm": round(gnorm, 3),
               "tok_per_s": round(step * args.batch_seqs * args.seq_len / el), "elapsed_s": round(el)}
        if device == "mps":
            rec["gpu_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 1)
        elif device == "cuda":
            rec["gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        write(rec)
        if not args.max_steps and (step % args.eval_every == 0 or step == total_steps):
            monitor(step)

    if args.max_steps:
        eta = (time.time() - t0) / step * total_steps / 60
        print(f"test run done; a full run of {total_steps} steps would take ~{eta:.0f} min at this speed")
        return
    out = CHECKPOINTS / args.name
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "train_args.json").write_text(json.dumps(
        {**vars(args), "docs": len(docs), "words": words, "tokens": n_tokens, "steps": total_steps}, indent=2))
    (log_dir / "train_args.json").write_text((out / "train_args.json").read_text())
    print(f"saved {out}/ in {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
