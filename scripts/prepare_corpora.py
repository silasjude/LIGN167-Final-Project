"""Build train / held-out text corpora for English, Dutch and Turkish from Wikipedia.

Sampling is uniform over the whole wiki: the dump's parquet files are read remotely, one
random row group (1000 consecutive articles) at a time, taking at most --per-group
qualifying articles from each. (Streaming the dataset with a shuffle buffer is NOT
uniform: shards are ordered by article id, so it over-samples the oldest articles.)

Articles are assigned whole to either the eval or the train split, so no article
appears in both. The eval split is filled first, then train.

Train files are written in stream order, so the first N words of train.jsonl are a
random sample too: training on 1M words = read train.jsonl until 1M words. That makes
data-size experiments (1M vs 5M vs 10M words) nested subsets of one pool.

Output (per language):
    data/corpora/<lang>/eval.jsonl    {"id", "title", "text", "n_words"} per line
    data/corpora/<lang>/train.jsonl
    data/corpora/manifest.json        sizes, settings, source

Usage:
    python scripts/prepare_corpora.py                       # defaults below
    python scripts/prepare_corpora.py --train-words 10000000 --langs nl tr
"""

import argparse
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from tqdm import tqdm

WIKI_DUMP = "20231101"
# English is only a held-out language (measures forgetting), so no train data by default.
DEFAULT_TRAIN_WORDS = {"en": 0, "nl": 1_000_000, "tr": 1_000_000}

# Trailing sections that are mostly lists of links / references rather than prose.
TRAILING_SECTIONS = {
    "en": ["See also", "References", "External links", "Further reading", "Notes", "Sources", "Bibliography"],
    "nl": ["Zie ook", "Externe links", "Externe link", "Bronnen", "Bron", "Referenties", "Literatuur", "Noten", "Voetnoten"],
    "tr": ["Ayrıca bakınız", "Kaynakça", "Dış bağlantılar", "Kaynaklar", "Notlar", "Dipnotlar"],
}


def clean(text: str, lang: str) -> str:
    lines = text.split("\n")
    # Cut the article at the first trailing reference-style section heading.
    stop = set(TRAILING_SECTIONS[lang])
    for i, line in enumerate(lines):
        if line.strip() in stop:
            lines = lines[:i]
            break
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def iter_articles(lang, seed, per_group, min_words, max_words, counts):
    """Yield (row, text, n_words) for qualifying articles, sampled across random row groups."""
    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/wikimedia/wikipedia/{WIKI_DUMP}.{lang}/*.parquet"))
    pfs = {f: pq.ParquetFile(fs.open(f)) for f in files}
    groups = [(f, g) for f in files for g in range(pfs[f].num_row_groups)]
    rng = random.Random(seed)
    rng.shuffle(groups)
    for f, g in groups:
        rows = pfs[f].read_row_group(g, columns=["id", "title", "text"]).to_pylist()
        rng.shuffle(rows)
        taken = 0
        for row in rows:
            counts["seen"] += 1
            text = clean(row["text"], lang)
            words = text.split()
            if len(words) < min_words:
                counts["skipped_short"] += 1
                continue
            if len(words) > max_words:
                # Truncate at a paragraph boundary near the limit.
                cut = text[: len(" ".join(words[:max_words]))]
                text = cut.rsplit("\n", 1)[0] if "\n" in cut else cut
                words = text.split()
            yield row, text, len(words)
            taken += 1
            if taken >= per_group:
                break


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--langs", nargs="+", default=["en", "nl", "tr"])
    p.add_argument("--train-words", type=int, default=None,
                   help="train words per target language (nl/tr); default 1M. English always gets 0 unless --train-en")
    p.add_argument("--train-en", action="store_true", help="also build an English train split")
    p.add_argument("--eval-words", type=int, default=200_000, help="held-out words per language")
    p.add_argument("--min-words", type=int, default=150,
                   help="drop articles shorter than this (removes bot-generated stubs, common in nl/tr wikis)")
    p.add_argument("--max-words", type=int, default=5_000,
                   help="truncate very long articles so no single article dominates the sample")
    p.add_argument("--seed", type=int, default=167)
    p.add_argument("--per-group", type=int, default=50,
                   help="max articles taken from each random row group of 1000 consecutive articles")
    p.add_argument("--out", type=Path, default=Path("data/corpora"))
    args = p.parse_args()

    manifest_path = args.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    for lang in args.langs:
        train_target = DEFAULT_TRAIN_WORDS[lang]
        if args.train_words is not None and (lang != "en" or args.train_en):
            train_target = args.train_words
        targets = {"eval": args.eval_words, "train": train_target}

        out_dir = args.out / lang
        out_dir.mkdir(parents=True, exist_ok=True)
        files = {s: open(out_dir / f"{s}.jsonl", "w", encoding="utf-8") for s, t in targets.items() if t > 0}
        stats = {s: {"docs": 0, "words": 0, "bytes": 0} for s in files}
        counts = {"seen": 0, "skipped_short": 0}

        order = [s for s in ("eval", "train") if s in files]
        split_idx = 0
        bar = tqdm(total=sum(targets[s] for s in order), unit="w", unit_scale=True, desc=lang)
        articles = iter_articles(lang, args.seed, args.per_group, args.min_words, args.max_words, counts)
        for row, text, n_words in articles:
            split = order[split_idx]
            rec = {"id": row["id"], "title": row["title"], "text": text, "n_words": n_words}
            files[split].write(json.dumps(rec, ensure_ascii=False) + "\n")
            st = stats[split]
            st["docs"] += 1
            st["words"] += n_words
            st["bytes"] += len(text.encode("utf-8"))
            bar.update(n_words)
            if st["words"] >= targets[split]:
                split_idx += 1
                if split_idx == len(order):
                    break
        bar.close()
        for f in files.values():
            f.close()

        manifest[lang] = {
            "source": f"wikimedia/wikipedia {WIKI_DUMP}.{lang}",
            "seed": args.seed,
            "min_words": args.min_words,
            "max_words": args.max_words,
            "per_group": args.per_group,
            "articles_seen": counts["seen"],
            "articles_skipped_short": counts["skipped_short"],
            **stats,
        }
        print(f"{lang}: {json.dumps(manifest[lang], indent=None)}")

    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
