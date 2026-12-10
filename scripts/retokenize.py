"""Extend a causal LM's BPE vocabulary with target-language merges and initialize embeddings.

Keeps the entire base vocabulary and all original BPE merges untouched at their original
priority, then appends new target-language BPE merges learned from data/corpora/<lang>/train.jsonl
to the end of the merge list. Appending largely preserves English tokenization and avoids
orphaned child merges when merges are pruned from the leaves up.

Selection pipeline:
    1. Train a temporary candidate BPE tokenizer on target-language training text
       (cand_vocab_size = max(65_536, base_vocab_size // 2) by default).
    2. Walk candidate merges in order, collecting up to 4 * --add-tokens (32,768) eligible
       merges (a, b) -> ab where a, b are already in the extended vocab and ab is new.
    3. Iterate-and-prune from the leaves up: tokenize the training text with the extended
       tokenizer, drop leaves with count < --min-freq (10), repeat until convergence.
    4. If more than --add-tokens (8,192) survive, iteratively drop the lowest-count leaf
       until --add-tokens remain, then re-tokenize once for exact final counts.
    5. Initialize new embeddings in merge order using span-weighted averaging:
       n_ab = n_a + n_b, E[ab] = (n_a * E[a] + n_b * E[b]) / n_ab (or --init random).

Usage:
    python scripts/retokenize.py --model HuggingFaceTB/SmolLM2-135M --lang nl --out checkpoints/A-smollm2-nl-retok-init
    python scripts/retokenize.py --model google/gemma-3-270m        --lang tr --out checkpoints/G-gemma3-tr-retok-init
"""

import argparse
import heapq
import json
import os
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_model import CORPORA


def load_train_texts(lang: str, train_words: int):
    path = CORPORA / lang / "train.jsonl"
    texts, words = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            texts.append(d["text"])
            words += d["n_words"]
            if words >= train_words:
                break
    if words < train_words:
        raise SystemExit(f"{path} has only {words} words; rerun prepare_corpora.py with --train-words {train_words}")
    return texts, words


def parse_merge(m):
    if isinstance(m, (list, tuple)):
        return m[0], m[1]
    parts = m.split(" ")
    if len(parts) != 2:
        raise ValueError(f"unexpected BPE merge format: {m!r}")
    return parts[0], parts[1]


def build_tok_json(base_json, base_vocab, base_merges, kept_added, start_id, merge_is_list):
    tok_json = json.loads(json.dumps(base_json))
    vocab = dict(base_vocab)
    merges = list(base_merges)
    for idx, (a, b, ab) in enumerate(kept_added):
        vocab[ab] = start_id + idx
        merges.append([a, b] if merge_is_list else f"{a} {b}")
    tok_json["model"]["vocab"] = vocab
    tok_json["model"]["merges"] = merges
    return tok_json


def count_added_tokens(tok_json, texts, start_id, n_added, batch_size=512):
    fast = Tokenizer.from_str(json.dumps(tok_json))
    counts = [0] * n_added
    for i in range(0, len(texts), batch_size):
        encs = fast.encode_batch(texts[i : i + batch_size], add_special_tokens=False)
        for enc in encs:
            for tid in enc.ids:
                if tid >= start_id:
                    counts[tid - start_id] += 1
    return counts


def prune_below_min_freq(kept, counts, min_freq):
    """Drop added tokens with count < min_freq from the leaves up (reverse merge order)."""
    needed = set()
    survivors, surv_counts = [], []
    for (a, b, ab), cnt in reversed(list(zip(kept, counts))):
        if cnt >= min_freq or ab in needed:
            survivors.append((a, b, ab))
            surv_counts.append(cnt)
            needed.add(a)
            needed.add(b)
    survivors.reverse()
    surv_counts.reverse()
    return survivors, surv_counts


def trim_to_cap(kept, counts, cap):
    """Iteratively drop the lowest-count leaf until len(kept) <= cap."""
    n = len(kept)
    if n <= cap:
        return kept
    ab_to_idx = {ab: i for i, (_, _, ab) in enumerate(kept)}
    child_count = [0] * n
    for a, b, _ in kept:
        if a in ab_to_idx:
            child_count[ab_to_idx[a]] += 1
        if b in ab_to_idx:
            child_count[ab_to_idx[b]] += 1

    heap = [(counts[i], -i, i) for i in range(n) if child_count[i] == 0]
    heapq.heapify(heap)
    alive = [True] * n
    n_alive = n
    while n_alive > cap and heap:
        _, _, i = heapq.heappop(heap)
        if not alive[i] or child_count[i] != 0:
            continue
        alive[i] = False
        n_alive -= 1
        a, b, _ = kept[i]
        for parent in (a, b):
            p = ab_to_idx.get(parent)
            if p is not None and alive[p]:
                child_count[p] -= 1
                if child_count[p] == 0:
                    heapq.heappush(heap, (counts[p], -p, p))
    return [kept[i] for i in range(n) if alive[i]]


def english_segmentation_check(base_tok, ext_tok, max_docs=None):
    """Compare base vs extended tokenizer on English eval.jsonl."""
    path = CORPORA / "en" / "eval.jsonl"
    if not path.exists():
        return None
    docs = [json.loads(l)["text"] for l in open(path, encoding="utf-8")]
    if max_docs:
        docs = docs[:max_docs]

    words_seen, words_changed = 0, 0
    toks_before, toks_after = 0, 0
    for text in docs:
        toks_before += len(base_tok(text, add_special_tokens=False).input_ids)
        toks_after += len(ext_tok(text, add_special_tokens=False).input_ids)
        # Check space-prefixed words (how words appear in running English prose)
        words = text.split()
        if not words:
            continue
        spaced = [" " + w for w in words]
        enc_b = base_tok(spaced, add_special_tokens=False).input_ids
        enc_a = ext_tok(spaced, add_special_tokens=False).input_ids
        words_seen += len(words)
        words_changed += sum(1 for a, b in zip(enc_b, enc_a) if a != b)

    return {
        "en_words_checked": words_seen,
        "en_words_changed": words_changed,
        "en_words_changed_frac": words_changed / words_seen if words_seen else 0.0,
        "en_tokens_per_word_before": toks_before / words_seen if words_seen else 0.0,
        "en_tokens_per_word_after": toks_after / words_seen if words_seen else 0.0,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Base HF model id or local dir")
    p.add_argument("--lang", required=True, choices=["nl", "tr"])
    p.add_argument("--out", type=Path, required=True, help="Output dir for retokenized init checkpoint")
    p.add_argument("--add-tokens", type=int, default=8192, help="Max new BPE merges to append")
    p.add_argument("--min-freq", type=int, default=10, help="Min post-graft occurrences in training text")
    p.add_argument("--cand-vocab-size", type=int, default=None,
                   help="Candidate tokenizer vocab size (default: max(65536, base_vocab_size // 2))")
    p.add_argument("--pool-mult", type=int, default=4,
                   help="Collect up to pool_mult * add_tokens candidate merges before pruning")
    p.add_argument("--train-words", type=int, default=1_000_000)
    p.add_argument("--init", choices=["subword-mean", "random"], default="subword-mean")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    base_tok = AutoTokenizer.from_pretrained(args.model)
    base_json = json.loads(base_tok.backend_tokenizer.to_str())
    if base_json.get("model", {}).get("type") != "BPE":
        raise SystemExit(f"expected BPE tokenizer for {args.model}, got {base_json.get('model', {}).get('type')}")

    base_vocab = base_json["model"]["vocab"]
    base_merges = base_json["model"]["merges"]
    merge_is_list = bool(base_merges and isinstance(base_merges[0], list))
    added_ids = [t["id"] for t in base_json.get("added_tokens", [])]
    start_id = max(max(base_vocab.values()), max(added_ids, default=-1)) + 1

    cand_vocab_size = args.cand_vocab_size or max(65_536, len(base_tok) // 2)
    texts, words = load_train_texts(args.lang, args.train_words)
    print(f"Training candidate BPE tokenizer (vocab_size={cand_vocab_size}) on {len(texts)} {args.lang} docs ({words} words)...")
    cand_tok = base_tok.train_new_from_iterator(texts, vocab_size=cand_vocab_size)
    cand_json = json.loads(cand_tok.backend_tokenizer.to_str())

    cand_vocab = cand_json["model"]["vocab"]
    pool_limit = args.pool_mult * args.add_tokens
    vocab = dict(base_vocab)
    candidates = []
    skipped_non_alpha = 0
    for m in cand_json["model"]["merges"]:
        a, b = parse_merge(m)
        ab = a + b
        if a in vocab and b in vocab and ab not in vocab:
            decoded = cand_tok.decode([cand_vocab[ab]], skip_special_tokens=True)
            if "\ufffd" in decoded or not any(c.isalpha() for c in decoded):
                skipped_non_alpha += 1
                continue
            vocab[ab] = start_id + len(candidates)
            candidates.append((a, b, ab))
            if len(candidates) >= pool_limit:
                break
    exhausted_pool = len(candidates) < pool_limit
    print(f"Collected {len(candidates)} eligible candidate merges (skipped_non_alpha={skipped_non_alpha}, "
          f"pool_limit={pool_limit}, exhausted={exhausted_pool})")

    # Iterate-and-prune from leaves up until convergence
    kept = list(candidates)
    pruned_total = 0
    passes = 0
    while kept:
        passes += 1
        tok_json = build_tok_json(base_json, base_vocab, base_merges, kept, start_id, merge_is_list)
        counts = count_added_tokens(tok_json, texts, start_id, len(kept))
        survivors, _ = prune_below_min_freq(kept, counts, args.min_freq)
        dropped = len(kept) - len(survivors)
        pruned_total += dropped
        print(f"  prune pass {passes}: kept={len(survivors)}, dropped={dropped} (< {args.min_freq})")
        kept = survivors
        if dropped == 0:
            break

    if len(kept) > args.add_tokens:
        stop_reason = "cap"
        kept = trim_to_cap(kept, counts, args.add_tokens)
        tok_json = build_tok_json(base_json, base_vocab, base_merges, kept, start_id, merge_is_list)
        counts = count_added_tokens(tok_json, texts, start_id, len(kept))
    else:
        tok_json = build_tok_json(base_json, base_vocab, base_merges, kept, start_id, merge_is_list)
        if kept:
            counts = count_added_tokens(tok_json, texts, start_id, len(kept))
        else:
            counts = []
        stop_reason = "exhausted" if (exhausted_pool and pruned_total == 0) else "floor"

    zero_count_tokens = sum(1 for c in counts if c == 0)
    print(f"Final added tokens: {len(kept)} (stop_reason={stop_reason}, zero_count={zero_count_tokens}, "
          f"min_count={min(counts, default=0)}, median_count={sorted(counts)[len(counts)//2] if counts else 0})")

    # Save extended tokenizer and reload via AutoTokenizer to verify consistency
    args.out.mkdir(parents=True, exist_ok=True)
    base_tok.save_pretrained(args.out)
    (args.out / "tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False), encoding="utf-8")
    ext_tok = AutoTokenizer.from_pretrained(args.out)
    assert ext_tok.bos_token_id == base_tok.bos_token_id
    assert ext_tok.eos_token_id == base_tok.eos_token_id
    expected_vocab_size = start_id + len(kept)
    assert len(ext_tok) == expected_vocab_size, f"len(ext_tok)={len(ext_tok)} != {expected_vocab_size}"
    if kept:
        assert ext_tok.convert_tokens_to_ids(kept[0][2]) == start_id, (
            f"reloaded tokenizer mapped {kept[0][2]!r} to {ext_tok.convert_tokens_to_ids(kept[0][2])}, expected {start_id}"
        )

    # Target-language tokens/word before vs after
    tgt_before = sum(len(base_tok(t, add_special_tokens=False).input_ids) for t in texts) / words
    tgt_after = sum(len(ext_tok(t, add_special_tokens=False).input_ids) for t in texts) / words
    print(f"Target ({args.lang}) tokens/word: {tgt_before:.3f} -> {tgt_after:.3f}")
    if kept:
        assert tgt_after < tgt_before, f"expected {args.lang} tokens/word to drop, got {tgt_before:.3f} -> {tgt_after:.3f}"

    en_check = english_segmentation_check(base_tok, ext_tok)
    if en_check:
        print(f"English check: words_changed={en_check['en_words_changed']}/{en_check['en_words_checked']} "
              f"({en_check['en_words_changed_frac']:.4%}), tokens/word={en_check['en_tokens_per_word_before']:.4f} -> "
              f"{en_check['en_tokens_per_word_after']:.4f}")

    # Load model, verify embedding row count & class, resize, and initialize new rows
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    emb_cls_before = type(model.get_input_embeddings())
    emb_rows_before = model.get_input_embeddings().num_embeddings
    print(f"Base model embedding class={emb_cls_before.__name__}, num_embeddings={emb_rows_before}, start_id={start_id}")
    assert emb_rows_before <= start_id, f"num_embeddings ({emb_rows_before}) > start_id ({start_id}); would overwrite padded rows"

    final_vocab = tok_json["model"]["vocab"]
    new_vocab_size = expected_vocab_size
    model.resize_token_embeddings(new_vocab_size)
    assert type(model.get_input_embeddings()) is emb_cls_before, (
        f"resize changed embedding class from {emb_cls_before.__name__} to {type(model.get_input_embeddings()).__name__}"
    )
    E = model.get_input_embeddings().weight.data

    with torch.no_grad():
        if args.init == "subword-mean":
            span = {tid: 1 for tid in range(start_id)}
            for a, b, ab in kept:
                ia, ib, iab = final_vocab[a], final_vocab[b], final_vocab[ab]
                na, nb = span[ia], span[ib]
                nab = na + nb
                E[iab] = (na * E[ia] + nb * E[ib]) / nab
                span[iab] = nab
        else:
            mean = E[:start_id].mean(dim=0)
            std = E[:start_id].std(dim=0)
            for _, _, ab in kept:
                iab = final_vocab[ab]
                E[iab] = torch.normal(mean, std)

    model.tie_weights()
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight, (
        "output head weight is not tied to input embedding weight after resize"
    )
    model.config.vocab_size = new_vocab_size
    model.save_pretrained(args.out)

    reloaded = AutoModelForCausalLM.from_pretrained(args.out, dtype=torch.float32)
    assert type(reloaded.get_input_embeddings()) is emb_cls_before, (
        f"reloaded embedding class {type(reloaded.get_input_embeddings()).__name__} != {emb_cls_before.__name__}"
    )
    assert reloaded.get_input_embeddings().weight is reloaded.get_output_embeddings().weight, (
        "reloaded output head weight is not tied to input embedding weight"
    )
    del reloaded

    meta = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "cand_vocab_size_used": cand_vocab_size,
        "base_vocab_size": start_id,
        "base_num_embeddings": emb_rows_before,
        "new_vocab_size": new_vocab_size,
        "candidates_collected": len(candidates),
        "pruned_total": pruned_total,
        "added_tokens": len(kept),
        "zero_count_tokens": zero_count_tokens,
        "stop_reason": stop_reason,
        f"{args.lang}_tokens_per_word_before": round(tgt_before, 4),
        f"{args.lang}_tokens_per_word_after": round(tgt_after, 4),
        **(en_check or {}),
    }
    (args.out / "retok_args.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved retokenized init model -> {args.out}/")


if __name__ == "__main__":
    main()
