"""Evaluate a causal LM: bits-per-byte on held-out text + minimal-pair accuracy.

Bits per byte (BPB)
    The model's total negative log-likelihood of the held-out text, in bits, divided by
    the number of UTF-8 bytes in that text:

        BPB = sum_t -log2 p(token_t | context) / total_bytes

    Perplexity is per *token*, so it changes when the tokenizer changes (a model that
    splits text into more, smaller tokens gets a lower per-token loss for free). Bytes
    are fixed by the text alone, so BPB stays comparable across models, tokenizers,
    and retokenized versions of the same model. Lower is better. BPB should be
    compared within a language, not across languages (UTF-8 uses 2 bytes for
    characters like ş, ğ, ë, so byte counts differ for the same content).

    Long documents are scored with a sliding window (--window tokens, advancing by
    --stride), so every token after the first window sees at least window - stride
    tokens of context. Each document starts with the model's BOS token, so its first
    real token is scored too.

Minimal pairs
    For each (grammatical, ungrammatical) pair, the model is correct if
    log p(grammatical) > log p(ungrammatical), summed over all tokens of the sentence.

Usage:
    python scripts/eval_model.py --model HuggingFaceTB/SmolLM2-135M --name smollm2-base
    python scripts/eval_model.py --model google/gemma-3-270m --name gemma3-base
    python scripts/eval_model.py --model checkpoints/B --name B          # a fine-tuned model
    add --quick for a fast smoke test (few docs / pairs)

Writes results/<name>/summary.json; results/<name>/pairs.json.gz: per benchmark,
"index" (line numbers into data/minimal_pairs/<lang>/<benchmark>.jsonl that were scored)
and "logprobs" ([log p(good), log p(bad)] per scored pair); and results/<name>/bpb_docs.json.gz:
per held-out set, per-document "nll_nats" and "bytes" (for confidence intervals).
"""

import argparse
import gzip
import os
import json
import math
import random
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path


# Transformers otherwise swaps in pre-compiled "hub kernels" (e.g. rotary embeddings) that
# do not support older GPUs such as DSMLP's GTX 1080 Ti, and that make results depend on
# which GPU ran them. The standard PyTorch code path works everywhere.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

CORPORA = Path("data/corpora")
PAIRS = Path("data/minimal_pairs")
RESULTS = Path("results")


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(path, device, dtype=torch.float32):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
    return tok, model


def bos_id(tok):
    return tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id


@torch.no_grad()
def score_sequences(model, seqs, device, max_batch_tokens=8192, max_logit_elems=2**27,
                    pad_multiple=16, desc=None):
    """seqs: list of (token_ids, score_from). Returns, per seq, the summed NLL (nats) of
    tokens ids[score_from:], each predicted from all tokens before it in the sequence.

    Memory notes (matter on Apple-silicon MPS, where GPU memory is system RAM): batches are
    padded to a multiple of pad_multiple so few distinct shapes are allocated, and the
    output layer is applied only to scored tokens, in chunks of max_logit_elems / vocab."""
    decoder, head = model.get_decoder(), model.get_output_embeddings()
    vocab = head.weight.shape[0]
    softcap = getattr(getattr(model.config, "text_config", model.config), "final_logit_softcapping", None)
    chunk = max(1, max_logit_elems // vocab)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]), reverse=True)
    out = [0.0] * len(seqs)
    bar = tqdm(total=len(seqs), desc=desc, leave=False, disable=desc is None)
    i = 0
    while i < len(order):
        L = -(-len(seqs[order[i]][0]) // pad_multiple) * pad_multiple
        idx = order[i : i + max(1, max_batch_tokens // L)]
        ids = torch.zeros(len(idx), L, dtype=torch.long)
        attn = torch.zeros(len(idx), L, dtype=torch.long)
        score = torch.zeros(len(idx), L, dtype=torch.bool)
        for r, j in enumerate(idx):
            seq, start = seqs[j]
            ids[r, : len(seq)] = torch.tensor(seq)
            attn[r, : len(seq)] = 1
            score[r, start : len(seq)] = True
        h = decoder(input_ids=ids.to(device), attention_mask=attn.to(device)).last_hidden_state
        # Hidden state at position t predicts token t+1.
        tgt_mask = score[:, 1:]
        rows = tgt_mask.nonzero()[:, 0]
        hs = h[:, :-1][tgt_mask.to(device)]
        targets = ids[:, 1:][tgt_mask].to(device)
        nll = torch.empty(len(targets), device=device)
        for c in range(0, len(targets), chunk):
            logits = head(hs[c : c + chunk]).float()
            if softcap:
                logits = torch.tanh(logits / softcap) * softcap
            nll[c : c + chunk] = F.cross_entropy(logits, targets[c : c + chunk], reduction="none")
        sums = torch.zeros(len(idx), dtype=torch.float64).index_add_(0, rows, nll.cpu().double())
        for r, j in enumerate(idx):
            out[j] = sums[r].item()
        bar.update(len(idx))
        i += len(idx)
    bar.close()
    if device == "mps":
        torch.mps.empty_cache()
    return out


def stratified_subset(pairs, max_pairs, seed=0):
    """Indices of at most max_pairs pairs, spread evenly over paradigms (seeded, so every
    model is scored on the same subset). Returns all indices if under the cap."""
    if not max_pairs or len(pairs) <= max_pairs:
        return list(range(len(pairs)))
    by_par = defaultdict(list)
    for i, p in enumerate(pairs):
        by_par[p["paradigm"]].append(i)
    rng = random.Random(seed)
    for v in by_par.values():
        rng.shuffle(v)
    chosen, k = [], 0
    while len(chosen) < max_pairs:  # round-robin over paradigms
        for v in by_par.values():
            if k < len(v) and len(chosen) < max_pairs:
                chosen.append(v[k])
        k += 1
    return sorted(chosen)


def sliding_windows(ids, window, stride):
    """Split one document (ids[0] is BOS) into (window_ids, score_from) chunks so each token
    after BOS is scored exactly once."""
    chunks, prev_end, begin = [], 1, 0
    while True:
        end = min(begin + window, len(ids))
        chunks.append((ids[begin:end], prev_end - begin))
        if end == len(ids):
            return chunks
        prev_end = end
        begin += stride


def eval_bpb(tok, model, lang, device, args):
    docs = [json.loads(line) for line in open(CORPORA / lang / "eval.jsonl", encoding="utf-8")]
    if args.max_docs:
        docs = docs[: args.max_docs]
    seqs, owner, doc_bytes, n_tokens, n_words = [], [], [], 0, 0
    for i, d in enumerate(docs):
        ids = [bos_id(tok)] + tok(d["text"], add_special_tokens=False).input_ids
        windows = sliding_windows(ids, args.window, args.stride)
        seqs += windows
        owner += [i] * len(windows)
        doc_bytes.append(len(d["text"].encode("utf-8")))
        n_tokens += len(ids) - 1
        n_words += len(d["text"].split())
    window_nll = score_sequences(model, seqs, device, args.max_batch_tokens, args.max_logit_elems,
                                 desc=f"bpb {lang}")
    doc_nll = [0.0] * len(docs)
    for i, x in zip(owner, window_nll):
        doc_nll[i] += x
    nll, n_bytes = sum(doc_nll), sum(doc_bytes)
    # Per-document NLL (nats) and bytes, in eval.jsonl order: lets the analysis bootstrap
    # confidence intervals for BPB differences between models over documents.
    per_doc = {"nll_nats": [round(x, 4) for x in doc_nll], "bytes": doc_bytes}
    return per_doc, {
        "bpb": nll / math.log(2) / n_bytes,
        "nll_nats": nll,
        "bytes": n_bytes,
        "tokens": n_tokens,
        "words": n_words,
        "docs": len(docs),
        "tokens_per_word": n_tokens / n_words,
        "bytes_per_token": n_bytes / n_tokens,
        "token_ppl": math.exp(nll / n_tokens),  # tokenizer-dependent; for reference only
    }


def eval_pairs(tok, model, path, device, args):
    pairs = [json.loads(line) for line in open(path, encoding="utf-8")]
    keep = stratified_subset(pairs, args.max_pairs)
    pairs = [pairs[i] for i in keep]
    b = bos_id(tok)
    sents = [s for p in pairs for s in (p["good"], p["bad"])]
    enc = tok(sents, add_special_tokens=False).input_ids
    nll = score_sequences(model, [([b] + e, 1) for e in enc], device, args.max_batch_tokens,
                          args.max_logit_elems, desc=f"pairs {path.parent.name}/{path.stem}")
    lp = [(-nll[2 * i], -nll[2 * i + 1]) for i in range(len(pairs))]
    correct = [g > bd for g, bd in lp]
    per_phen = defaultdict(list)
    for p, c in zip(pairs, correct):
        per_phen[p["phenomenon"]].append(c)
    summary = {
        "accuracy": sum(correct) / len(correct),
        "n": len(correct),
        "macro_accuracy": sum(sum(v) / len(v) for v in per_phen.values()) / len(per_phen),
        "per_phenomenon": {k: {"accuracy": sum(v) / len(v), "n": len(v)} for k, v in sorted(per_phen.items())},
    }
    return summary, {"index": keep, "logprobs": [[round(g, 3), round(bd, 3)] for g, bd in lp]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="HF model id or local checkpoint dir")
    p.add_argument("--name", required=True, help="results are written to results/<name>/")
    p.add_argument("--langs", nargs="+", default=["en", "nl", "tr"], help="languages for minimal pairs")
    p.add_argument("--bpb-sets", nargs="+", default=None,
                   help="held-out sets for BPB (dirs of data/corpora); default: every dir with an eval.jsonl, "
                        "e.g. en nl tr en-news")
    p.add_argument("--update", action="store_true",
                   help="keep an existing results/<name>/ and compute only the BPB sets and benchmarks it lacks")
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--stride", type=int, default=512)
    p.add_argument("--max-batch-tokens", type=int, default=2048, help="padded tokens per forward pass")
    p.add_argument("--max-logit-elems", type=int, default=2**28,
                   help="output-layer chunk size is this / vocab tokens (memory)")
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--max-pairs", type=int, default=16_000,
                   help="per benchmark, sampled evenly over paradigms; only English BLiMP (67k) "
                        "exceeds the default. 0 = all")
    p.add_argument("--skip-bpb", action="store_true")
    p.add_argument("--skip-pairs", action="store_true")
    p.add_argument("--quick", action="store_true", help="smoke test: 10 docs, 200 pairs per benchmark")
    args = p.parse_args()
    if args.quick:
        args.max_docs, args.max_pairs = args.max_docs or 10, 200

    bpb_sets = args.bpb_sets or sorted(d.name for d in CORPORA.iterdir() if (d / "eval.jsonl").exists())
    out_dir = RESULTS / args.name
    summary = {"name": args.name, "model": str(args.model), "device": pick_device(),
               "date": datetime.now().isoformat(timespec="seconds"),
               "settings": {k: v for k, v in vars(args).items() if k not in ("model", "name")},
               "bpb": {}, "minimal_pairs": {}}
    pair_scores, bpb_docs = {}, {}
    if args.update and (out_dir / "summary.json").exists():
        old = json.loads((out_dir / "summary.json").read_text())
        summary["bpb"], summary["minimal_pairs"] = old.get("bpb", {}), old.get("minimal_pairs", {})
        summary["updated_from"] = {k: old.get(k) for k in ("date", "device", "settings")}
        if (out_dir / "pairs.json.gz").exists():
            with gzip.open(out_dir / "pairs.json.gz", "rt", encoding="utf-8") as f:
                pair_scores = json.load(f)
        if (out_dir / "bpb_docs.json.gz").exists():
            with gzip.open(out_dir / "bpb_docs.json.gz", "rt", encoding="utf-8") as f:
                bpb_docs = json.load(f)
    # A BPB set counts as done only with its per-document scores (older results lack them).
    todo_bpb = [] if args.skip_bpb else [s for s in bpb_sets if s not in summary["bpb"] or s not in bpb_docs]
    todo_pairs = [] if args.skip_pairs else [
        (f"{lang}/{path.stem}", path) for lang in args.langs for path in sorted((PAIRS / lang).glob("*.jsonl"))
        if f"{lang}/{path.stem}" not in summary["minimal_pairs"]]
    if not todo_bpb and not todo_pairs:
        print(f"{args.name}: nothing to do (all results present)")
        return

    device = summary["device"]
    tok, model = load_model(args.model, device)
    print(f"{args.name}: {args.model} on {device}, {sum(p.numel() for p in model.parameters())/1e6:.0f}M params")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    for lang in todo_bpb:
        per_doc, r = eval_bpb(tok, model, lang, device, args)
        summary["bpb"][lang] = r
        bpb_docs[lang] = per_doc
        print(f"  BPB {lang}: {r['bpb']:.4f}  ({r['tokens_per_word']:.2f} tokens/word)")

    for key, path in todo_pairs:
        r, scores = eval_pairs(tok, model, path, device, args)
        summary["minimal_pairs"][key] = r
        pair_scores[key] = scores
        print(f"  {key}: {r['accuracy']:.3f} acc (macro {r['macro_accuracy']:.3f}, n={r['n']})")

    summary["seconds"] = round(time.time() - t0)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    if pair_scores:
        with gzip.open(out_dir / "pairs.json.gz", "wt", encoding="utf-8") as f:
            json.dump(pair_scores, f)
    if bpb_docs:
        with gzip.open(out_dir / "bpb_docs.json.gz", "wt", encoding="utf-8") as f:
            json.dump(bpb_docs, f)
    print(f"done in {summary['seconds']}s -> {out_dir}/")


if __name__ == "__main__":
    main()
