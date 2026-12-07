"""Download grammatical minimal-pair benchmarks and convert them to one format.

A model "passes" a pair if it assigns higher probability to the grammatical sentence.

Benchmarks:
    en: BLiMP (nyu-mll/blimp)            67 paradigms x 1000, many phenomena
    nl: BLiMP-NL (jmichaelov/blimp_nl)   84 paradigms x 100, 22 phenomena
    tr: TurBLiMP (juletxara/turblimp)    16 phenomena x 1000
    en/nl/tr: MultiBLiMP 1.0 (jumelet/multiblimp)  subject-verb agreement only, but the
        same task in all three languages, so it is the one directly comparable across them.

Output: data/minimal_pairs/<lang>/<benchmark>.jsonl with
    {"good", "bad", "phenomenon", "paradigm", "benchmark", "lang"}
Pairs where good == bad (present in the TurBLiMP mirror) and exact duplicates are dropped.
"""

import json
from collections import Counter
from pathlib import Path

from datasets import get_dataset_config_names, load_dataset

OUT = Path("data/minimal_pairs")


def configs(name):
    return get_dataset_config_names(name)


def blimp_en():
    for cfg in configs("nyu-mll/blimp"):
        for r in load_dataset("nyu-mll/blimp", cfg, split="train"):
            yield r["sentence_good"], r["sentence_bad"], r["linguistics_term"], cfg


def blimp_nl():
    for cfg in configs("jmichaelov/blimp_nl"):
        phenomenon = cfg.split("__")[0]
        for r in load_dataset("jmichaelov/blimp_nl", cfg, split="test"):
            yield r["sentence_good"], r["sentence_bad"], phenomenon, cfg


def turblimp():
    for cfg in configs("juletxara/turblimp"):
        for r in load_dataset("juletxara/turblimp", cfg, split="train"):
            yield r["sentence_good"], r["sentence_bad"], cfg, cfg


def multiblimp(lang_code):
    def gen():
        for r in load_dataset("jumelet/multiblimp", lang_code, split="train"):
            # e.g. SV-P (person), SV-#  (number), SV-G (gender); paradigm adds the feature swap
            paradigm = f"{r['phenomenon']}:{r['grammatical_feature']}>{r['ungrammatical_feature']}"
            yield r["sen"], r["wrong_sen"], r["phenomenon"], paradigm
    return gen


BENCHMARKS = [
    ("en", "blimp", blimp_en),
    ("nl", "blimp_nl", blimp_nl),
    ("tr", "turblimp", turblimp),
    ("en", "multiblimp", multiblimp("eng")),
    ("nl", "multiblimp", multiblimp("nld")),
    ("tr", "multiblimp", multiblimp("tur")),
]


def main():
    summary = {}
    for lang, bench, gen in BENCHMARKS:
        out = OUT / lang / f"{bench}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        seen, dropped_same, dropped_dup = set(), 0, 0
        per_phen = Counter()
        with open(out, "w", encoding="utf-8") as f:
            for good, bad, phen, paradigm in gen():
                good, bad = good.strip(), bad.strip()
                if good == bad:
                    dropped_same += 1
                    continue
                if (good, bad) in seen:
                    dropped_dup += 1
                    continue
                seen.add((good, bad))
                per_phen[phen] += 1
                rec = {"good": good, "bad": bad, "phenomenon": phen, "paradigm": paradigm,
                       "benchmark": bench, "lang": lang}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        summary[f"{lang}/{bench}"] = {
            "pairs": len(seen), "phenomena": len(per_phen),
            "dropped_identical": dropped_same, "dropped_duplicate": dropped_dup,
            "per_phenomenon": dict(per_phen.most_common()),
        }
        print(f"{lang}/{bench}: {len(seen)} pairs, {len(per_phen)} phenomena "
              f"(dropped {dropped_same} identical, {dropped_dup} duplicate)")
    (OUT / "manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
