"""Build a second English held-out set from BBC News articles published January-June 2025.

Why: the main English held-out set is Wikipedia, like the Dutch/Turkish training data. A model
trained on Dutch Wikipedia also learns Wikipedia's style, which can lower English *Wikipedia*
BPB and hide forgetting. News is a different style, and articles from 2025 were written after
both models' training data was collected (Gemma 3's stated knowledge cutoff is August 2024;
SmolLM2 was released November 2024), so neither model can have seen them.

Cleaning: duplicate articles (same link) are removed, and any line that appears in 5 or more
different articles is dropped as site boilerplate ("To play this video you need to enable
JavaScript...", newsletter sign-ups, "Tell us which stories we should cover..."). Articles
under --min-words after cleaning are skipped; the rest are sampled at random (seeded).

Output: data/corpora/en-news/eval.jsonl (same format as the other eval sets), plus an
"en-news" entry in data/corpora/manifest.json. scripts/eval_model.py picks it up automatically.
"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from datasets import concatenate_datasets, load_dataset

MONTHS = ["2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06"]
SOURCE = "RealTimeData/bbc_news_alltime"
EMBED_RE = re.compile(r"This \S+ post cannot be displayed in your browser")
VIDEO_RE = re.compile(r"This video can ?not be played\.?|To play this video you need to enable JavaScript in your browser\.?",
                      re.IGNORECASE)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-words", type=int, default=200_000)
    p.add_argument("--min-words", type=int, default=150)
    p.add_argument("--max-words", type=int, default=5_000)
    p.add_argument("--boilerplate-min-articles", type=int, default=5)
    p.add_argument("--seed", type=int, default=167)
    p.add_argument("--out", type=Path, default=Path("data/corpora"))
    args = p.parse_args()

    ds = concatenate_datasets([load_dataset(SOURCE, m, split="train") for m in MONTHS])
    seen, articles = set(), []
    for r in ds:
        if r["link"] in seen or not r["content"] or not r["published_date"] or r["published_date"] < "2025-01-01":
            continue
        seen.add(r["link"])
        articles.append(r)

    # Lines repeated across many different articles are site furniture, not article text.
    line_counts = Counter(l for r in articles for l in {x.strip() for x in r["content"].split("\n")} if l)
    boilerplate = {l for l, n in line_counts.items() if n >= args.boilerplate_min_articles}

    def clean(text):
        lines = []
        for l in text.split("\n"):
            l = l.strip()
            # Embedded social-media posts: the whole line is consent / cookie text.
            if l in boilerplate or EMBED_RE.match(l):
                continue
            # Video placeholders are glued to a real caption on the same line: keep the caption.
            l = VIDEO_RE.sub("", l).strip()
            if l.startswith("• None"):
                l = l[len("• None"):].strip()
            if l:
                lines.append(l)
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()

    rng = random.Random(args.seed)
    rng.shuffle(articles)
    out_dir = args.out / "en-news"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"docs": 0, "words": 0, "bytes": 0}
    skipped = 0
    with open(out_dir / "eval.jsonl", "w", encoding="utf-8") as f:
        for r in articles:
            text = clean(r["content"])
            words = text.split()
            if len(words) < args.min_words:
                skipped += 1
                continue
            if len(words) > args.max_words:
                text = " ".join(words[: args.max_words])
                words = text.split()
            rec = {"id": r["link"], "title": r["title"], "date": r["published_date"], "text": text,
                   "n_words": len(words)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["docs"] += 1
            stats["words"] += len(words)
            stats["bytes"] += len(text.encode("utf-8"))
            if stats["words"] >= args.eval_words:
                break

    manifest_path = args.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest["en-news"] = {
        "source": f"{SOURCE} {MONTHS[0]}..{MONTHS[-1]}",
        "seed": args.seed, "min_words": args.min_words, "max_words": args.max_words,
        "unique_articles": len(articles), "boilerplate_lines_removed": len(boilerplate),
        "articles_skipped_short": skipped, "eval": stats,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"en-news: {json.dumps(manifest['en-news'])}")


if __name__ == "__main__":
    main()
