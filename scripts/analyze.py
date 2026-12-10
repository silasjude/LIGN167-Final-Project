"""Turn results/ into tables, significance tests and figures for the writeup.

Reads, per model, results/<name>/summary.json, pairs.json.gz, bpb_docs.json.gz (per-document
scores, for confidence intervals), train_log.jsonl and train_args.json. Model names follow the
proposal's letters; anything missing is skipped, so this can be run at any point:

    base-smollm2, base-gemma3                                   untrained baselines
    B-smollm2-nl, D-smollm2-tr, F-gemma3-nl, H-gemma3-tr       continued pretraining (CPT)
    A-smollm2-nl-retok, C-smollm2-tr-retok,
    E-gemma3-nl-retok,  G-gemma3-tr-retok                      retokenized + CPT

Outputs, in analysis/:
    results_bpb.md, results_grammar.md, results.csv    every model's scores
    changes_vs_base.md, changes_vs_base.csv            trained model minus its base model:
        BPB change with a 95% paired bootstrap confidence interval over documents, and
        minimal-pair accuracy change with an exact McNemar test (paired over sentence pairs)
    phenomena_changes.csv                              accuracy change per grammatical phenomenon
    figures/*.png and *.pdf

Usage:  python scripts/analyze.py   [--results results] [--out analysis]
"""

import argparse
import csv
import gzip
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

# ---------------------------------------------------------------- model registry

NAME_RE = re.compile(r"^(?:(?P<letter>[A-H])-(?P<family>smollm2|gemma3)-(?P<lang>nl|tr)(?P<retok>-retok)?"
                     r"|base-(?P<bfamily>smollm2|gemma3))$")
FAMILIES = ["smollm2", "gemma3"]
VARIANTS = ["base", "cpt", "retok"]
LANGS = ["nl", "tr"]
FAMILY_LABEL = {"smollm2": "SmolLM2-135M", "gemma3": "Gemma 3 270M"}
FAMILY_SHORT = {"smollm2": "SmolLM2", "gemma3": "Gemma"}
VARIANT_LABEL = {"base": "Base", "cpt": "CPT", "retok": "Retok + CPT"}
LANG_LABEL = {"nl": "Dutch", "tr": "Turkish", "en": "English (Wikipedia)", "en-news": "English (BBC News 2025)"}
BENCH_LABEL = {"en/blimp": "BLiMP", "en/multiblimp": "MultiBLiMP (en)", "nl/blimp_nl": "BLiMP-NL",
               "nl/multiblimp": "MultiBLiMP (nl)", "tr/turblimp": "TurBLiMP", "tr/multiblimp": "MultiBLiMP (tr)"}

# Hue = model family, shade = condition (an ordered sequence: base -> CPT -> retok + CPT).
# Both ordinal ramps and the cross-family pair at each shade pass the dataviz validator
# (light surface; ordinal checks, CVD and normal-vision separation).
COLORS = {"smollm2": {"base": "#84b9f3", "cpt": "#257de0", "retok": "#0f4a96"},
          "gemma3": {"base": "#f39a68", "cpt": "#dd5d1a", "retok": "#9c3d0e"}}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIVERGING = LinearSegmentedColormap.from_list(  # red = worse, gray = no change, blue = better
    "change", ["#b3261e", "#ec8a8a", "#efefef", "#84b9f3", "#1757ac"])


def parse_name(name):
    m = NAME_RE.match(name)
    if not m:
        return None
    if m["bfamily"]:
        return {"name": name, "family": m["bfamily"], "lang": None, "variant": "base", "letter": None}
    return {"name": name, "family": m["family"], "lang": m["lang"],
            "variant": "retok" if m["retok"] else "cpt", "letter": m["letter"]}


def load_models(results_dir):
    models = {}
    for d in sorted(Path(results_dir).iterdir()):
        info = parse_name(d.name)
        if not info or not (d / "summary.json").exists():
            continue
        info["summary"] = json.loads((d / "summary.json").read_text())
        for key, fname in [("pairs", "pairs.json.gz"), ("docs", "bpb_docs.json.gz")]:
            info[key] = json.load(gzip.open(d / fname, "rt", encoding="utf-8")) if (d / fname).exists() else {}
        log = d / "train_log.jsonl"
        info["log"] = [json.loads(l) for l in open(log)] if log.exists() else []
        args = d / "train_args.json"
        info["train_args"] = json.loads(args.read_text()) if args.exists() else {}
        models[d.name] = info
    return models


def trained(models):
    order = {(f, l, v): i for i, (f, l, v) in enumerate(
        (f, l, v) for f in FAMILIES for l in LANGS for v in ["cpt", "retok"])}
    out = [m for m in models.values() if m["variant"] != "base"]
    return sorted(out, key=lambda m: order[(m["family"], m["lang"], m["variant"])])


def base_of(models, m):
    return models.get(f"base-{m['family']}")


def model_label(m, with_lang=True):
    parts = [FAMILY_SHORT[m["family"]]]
    if with_lang and m["lang"]:
        parts.append(LANG_LABEL[m["lang"]])
    parts.append(VARIANT_LABEL[m["variant"]])
    return " · ".join(parts)


# ---------------------------------------------------------------- statistics

def bootstrap_bpb_delta(base_docs, model_docs, n_boot=2000, seed=0):
    """BPB(model) - BPB(base) on the same documents, with a 95% percentile CI from resampling
    documents (paired: both models are scored on each resampled document)."""
    nb, nm = np.array(base_docs["nll_nats"]), np.array(model_docs["nll_nats"])
    by = np.array(base_docs["bytes"])
    if len(nb) != len(nm) or not np.array_equal(by, np.array(model_docs["bytes"])):
        return None
    diff = (nm - nb) / math.log(2)
    point = diff.sum() / by.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].sum(1) / by[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def binom_two_sided(k, n):
    """Exact two-sided p-value for k successes out of n under p = 0.5 (McNemar exact test)."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    log_terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
                 for i in range(k + 1)]
    mx = max(log_terms)
    tail = math.exp(mx) * sum(math.exp(t - mx) for t in log_terms)
    return min(1.0, 2 * tail)


def paired_pairs(base, model, bench):
    """Correctness of base and model on the minimal pairs both scored, aligned by pair index."""
    if bench not in base["pairs"] or bench not in model["pairs"]:
        return None
    b = dict(zip(base["pairs"][bench]["index"], base["pairs"][bench]["logprobs"]))
    m = dict(zip(model["pairs"][bench]["index"], model["pairs"][bench]["logprobs"]))
    common = sorted(set(b) & set(m))
    return [(b[i][0] > b[i][1], m[i][0] > m[i][1]) for i in common], common


def mcnemar(base, model, bench):
    r = paired_pairs(base, model, bench)
    if not r:
        return None
    pairs, _ = r
    got_worse = sum(1 for bc, mc in pairs if bc and not mc)
    got_better = sum(1 for bc, mc in pairs if mc and not bc)
    n = len(pairs)
    return {"n": n, "base_acc": sum(bc for bc, _ in pairs) / n, "model_acc": sum(mc for _, mc in pairs) / n,
            "better": got_better, "worse": got_worse, "p": binom_two_sided(got_better, got_better + got_worse)}


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


# ---------------------------------------------------------------- tables

def write_tables(models, out):
    bpb_sets = sorted({k for m in models.values() for k in m["summary"]["bpb"]},
                      key=lambda s: ["en", "en-news", "nl", "tr"].index(s) if s in ["en", "en-news", "nl", "tr"] else 9)
    benches = [b for b in BENCH_LABEL if any(b in m["summary"]["minimal_pairs"] for m in models.values())]
    ordered = [models[f"base-{f}"] for f in FAMILIES if f"base-{f}" in models] + trained(models)

    rows = []
    for m in ordered:
        s = m["summary"]
        row = {"model": m["name"], "family": FAMILY_LABEL[m["family"]], "trained_on": LANG_LABEL.get(m["lang"], "-"),
               "variant": VARIANT_LABEL[m["variant"]]}
        for k in bpb_sets:
            if k in s["bpb"]:
                row[f"bpb_{k}"] = round(s["bpb"][k]["bpb"], 4)
                row[f"tokens_per_word_{k}"] = round(s["bpb"][k]["tokens_per_word"], 3)
        for b in benches:
            if b in s["minimal_pairs"]:
                row[f"acc_{b}"] = round(s["minimal_pairs"][b]["accuracy"], 4)
        rows.append(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    def md_table(header, lines):
        return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] +
                         ["| " + " | ".join(l) + " |" for l in lines]) + "\n"

    head = ["Model", "Trained on", "Condition"]
    # format from the unrounded values (rounding the CSV's 4-decimal values again can be off by 0.001)
    lines = [[r["family"], r["trained_on"], r["variant"]] +
             [f"{m['summary']['bpb'][k]['bpb']:.3f}" if k in m["summary"]["bpb"] else "" for k in bpb_sets]
             for r, m in zip(rows, ordered)]
    (out / "results_bpb.md").write_text(
        "Bits per byte on held-out text (lower is better). Compare within a column only.\n\n" +
        md_table(head + [LANG_LABEL[k] for k in bpb_sets], lines))
    lines = [[r["family"], r["trained_on"], r["variant"]] +
             [f"{m['summary']['minimal_pairs'][b]['accuracy']:.3f}" if b in m["summary"]["minimal_pairs"] else ""
              for b in benches] for r, m in zip(rows, ordered)]
    (out / "results_grammar.md").write_text(
        "Minimal-pair accuracy (share of pairs where the grammatical sentence is more probable; "
        "0.5 = chance).\n\n" + md_table(head + [BENCH_LABEL[b] for b in benches], lines))

    # Changes relative to each model's own base model.
    crow, lines = [], []
    for m in trained(models):
        base = base_of(models, m)
        if not base:
            continue
        r = {"model": m["name"], "label": model_label(m)}
        cells = []
        for k in bpb_sets:
            res = None
            if k in base["docs"] and k in m["docs"]:
                res = bootstrap_bpb_delta(base["docs"][k], m["docs"][k])
            if res:
                r[f"dbpb_{k}"], r[f"dbpb_{k}_lo"], r[f"dbpb_{k}_hi"] = (round(x, 4) for x in res)
                cells.append(f"{res[0]:+.3f} [{res[1]:+.3f}, {res[2]:+.3f}]")
            elif k in base["summary"]["bpb"] and k in m["summary"]["bpb"]:
                d = m["summary"]["bpb"][k]["bpb"] - base["summary"]["bpb"][k]["bpb"]
                r[f"dbpb_{k}"] = round(d, 4)
                cells.append(f"{d:+.3f}")
            else:
                cells.append("")
        for b in benches:
            t = mcnemar(base, m, b)
            if t:
                d = t["model_acc"] - t["base_acc"]
                r[f"dacc_{b}"], r[f"p_{b}"] = round(d, 4), t["p"]
                r[f"better_{b}"], r[f"worse_{b}"] = t["better"], t["worse"]
                cells.append(f"{d:+.3f}{stars(t['p'])}")
            else:
                cells.append("")
        crow.append(r)
        lines.append([model_label(m)] + cells)
    if crow:
        fields = list(dict.fromkeys(k for r in crow for k in r))
        with open(out / "changes_vs_base.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(crow)
        (out / "changes_vs_base.md").write_text(
            "Change relative to the same family's base model.\n\n"
            "- BPB: trained minus base (negative = better, positive on English = forgetting), with a 95% "
            "paired bootstrap confidence interval over documents (2000 resamples). An interval that "
            "excludes 0 is a reliable difference.\n"
            "- Grammar: accuracy change; stars from an exact McNemar test on the same sentence pairs "
            "(* p < .05, ** p < .01, *** p < .001), uncorrected for multiple comparisons.\n\n" +
            md_table(["Model"] + [f"ΔBPB {LANG_LABEL[k]}" for k in bpb_sets] +
                     [f"Δ {BENCH_LABEL[b]}" for b in benches], lines))
    return bpb_sets, benches


def write_phenomena(models, out):
    rows = phenomena_rows(models)
    if rows:
        with open(out / "phenomena_changes.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def phenomena_rows(models):
    """Accuracy change vs base per grammatical phenomenon, for every trained model and benchmark."""
    rows = []
    for m in trained(models):
        base = base_of(models, m)
        if not base:
            continue
        for b in BENCH_LABEL:
            r = paired_pairs(base, m, b) if base else None
            if not r:
                continue
            path = Path("data/minimal_pairs") / f"{b}.jsonl"
            if not path.exists():
                continue
            phen = [json.loads(l)["phenomenon"] for l in open(path, encoding="utf-8")]
            pairs, idx = r
            agg = {}
            for (bc, mc), i in zip(pairs, idx):
                a = agg.setdefault(phen[i], [0, 0, 0])
                a[0] += 1
                a[1] += bc
                a[2] += mc
            for p, (n, bc, mc) in sorted(agg.items()):
                rows.append({"model": m["name"], "benchmark": b, "phenomenon": p, "n": n,
                             "base_acc": round(bc / n, 4), "model_acc": round(mc / n, 4),
                             "change": round((mc - bc) / n, 4)})
    return rows


# ---------------------------------------------------------------- figures

def style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 9, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "text.color": INK, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.major.size": 0, "ytick.major.size": 0, "grid.color": GRID, "grid.linewidth": 0.6,
        "legend.frameon": False, "legend.fontsize": 8, "figure.dpi": 100, "savefig.dpi": 200,
        "savefig.bbox": "tight", "figure.facecolor": "white", "axes.facecolor": "white",
    })


def header(fig, title=None, legend_handles=None, ncol=6):
    """Title and/or legend in a fixed band above the panels (in inches, so it does not drift)."""
    h = fig.get_figheight()
    band = (0.32 if title else 0) + (0.3 if legend_handles else 0) + 0.12
    if title:
        fig.suptitle(title, x=0.0, ha="left", y=1 - 0.06 / h, va="top", fontsize=10, fontweight="bold")
    if legend_handles:
        fig.legend(handles=legend_handles, loc="upper left", ncol=ncol, handletextpad=0.5, columnspacing=1.5,
                   bbox_to_anchor=(0, 1 - (0.36 if title else 0.04) / h))
    fig.tight_layout(rect=(0, 0, 1, 1 - band / h), w_pad=2, h_pad=2.5)
    # tight_layout can leave a large gap under the band: pin the panels' top just below it
    # (0.32 in leaves room for the panel titles and their subtitles).
    fig.subplots_adjust(top=1 - (band + 0.32) / h)


def save(fig, out, name, note=None):
    if note:
        fig.text(0.0, -0.02, note, fontsize=7.5, color=INK2, ha="left", va="top", wrap=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / "figures" / f"{name}.{ext}")
    plt.close(fig)
    print(f"  figures/{name}.png")


def fig_target_bpb(models, out):
    """Absolute BPB on the language each model was trained on, base vs CPT vs retok + CPT."""
    present = [l for l in LANGS if any(m["lang"] == l for m in models.values())]
    if not present:
        return
    fig, axes = plt.subplots(1, len(present), figsize=(3.4 * len(present), 3.0), squeeze=False)
    for ax, lang in zip(axes[0], present):
        ticks, labels, x = [], [], 0.0
        for fam in FAMILIES:
            group = [models.get(f"base-{fam}")] + [
                next((m for m in trained(models) if m["family"] == fam and m["lang"] == lang and m["variant"] == v), None)
                for v in ["cpt", "retok"]]
            start = x
            for m in group:
                if not m or lang not in m["summary"]["bpb"]:
                    continue
                v = m["summary"]["bpb"][lang]["bpb"]
                ax.bar(x, v, width=0.8, color=COLORS[fam][m["variant"]], edgecolor="white", linewidth=1.5, zorder=3)
                ax.text(x, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK2)
                ticks.append(x)
                labels.append(VARIANT_LABEL[m["variant"]].replace(" + ", "\n+ "))
                x += 1
            if x > start:
                ax.text((start + x - 1) / 2, -0.21, FAMILY_LABEL[fam], transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=8.5, color=INK)
            x += 0.6
        ax.set_xticks(ticks, labels)
        ax.set_title(f"{LANG_LABEL[lang]} held-out text")
        ax.set_ylabel("Bits per byte (lower is better)")
        ax.yaxis.grid(True, zorder=0)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=2.5)
    save(fig, out, "target_bpb", "Each model on the language it was trained on, against its own base model. "
         "Values also in results_bpb.md.")


def forest(ax, entries, xlabel, zero_note):
    """entries: list of (label, color, point, lo, hi) - one row each, top to bottom."""
    for i, (label, color, point, lo, hi) in enumerate(entries):
        y = len(entries) - 1 - i
        if lo is not None:
            ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round", zorder=3)
        ax.scatter([point], [y], s=40, color=color, edgecolor="white", linewidth=1.5, zorder=4)
    ax.axvline(0, color=AXIS, linewidth=1, zorder=1)
    ax.set_yticks(range(len(entries)), [e[0] for e in reversed(entries)])
    ax.xaxis.grid(True, zorder=0)
    ax.set_xlabel(xlabel)
    ax.text(0.0, 1.0, zero_note, transform=ax.transAxes, fontsize=7.5, color=INK2, ha="left", va="bottom")
    ax.spines["left"].set_visible(False)


def fig_bpb_changes(models, out, sets, name, title, note):
    tr_models = [m for m in trained(models) if base_of(models, m)]
    sets = [s for s in sets if any(s in m["summary"]["bpb"] for m in tr_models)]
    if not tr_models or not sets:
        return
    fig, axes = plt.subplots(1, len(sets), figsize=(3.6 * len(sets) + 1.2, 0.42 * len(tr_models) + 1.4),
                             squeeze=False, sharey=True)
    for ax, s in zip(axes[0], sets):
        entries = []
        for m in tr_models:
            base = base_of(models, m)
            if s not in m["summary"]["bpb"] or s not in base["summary"]["bpb"]:
                continue
            res = bootstrap_bpb_delta(base["docs"][s], m["docs"][s]) if s in base["docs"] and s in m["docs"] else None
            if res:
                point, lo, hi = res
            else:
                point, lo, hi = m["summary"]["bpb"][s]["bpb"] - base["summary"]["bpb"][s]["bpb"], None, None
            entries.append((model_label(m), COLORS[m["family"]][m["variant"]], point, lo, hi))
        forest(ax, entries, "Change in bits per byte vs base", "left of 0 = better, right of 0 = worse")
        ax.set_title(LANG_LABEL[s], pad=14)
    header(fig, title)
    save(fig, out, name, note)


def place_end_labels(ax, ends, min_gap_frac=0.07):
    """Label line ends, nudging labels apart vertically so close lines stay readable."""
    if not ends:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    ends.sort(key=lambda e: e[0])
    ys = [e[0] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    shift = max(0.0, ys[-1] - hi + gap / 2)  # keep the top label inside the axes
    dx = 0.04 * (ax.get_xlim()[1] - ax.get_xlim()[0])
    for (_, x, text), y in zip(ends, ys):
        ax.text(x + dx, y - shift, text, fontsize=7.5, color=INK, va="center", ha="left")


def fig_training_curves(models, out):
    logged = [m for m in trained(models) if any("tokens_seen" in r for r in m["log"])]
    if not logged:
        return
    langs = [l for l in LANGS if any(m["lang"] == l for m in logged)]
    fig, axes = plt.subplots(2, len(langs), figsize=(3.6 * len(langs), 5.2), squeeze=False)
    for col, lang in enumerate(langs):
        for row, metric in enumerate([f"bpb_{lang}", "bpb_en"]):
            ax = axes[row][col]
            ends = []
            for m in [m for m in logged if m["lang"] == lang]:
                pts = [r for r in m["log"] if metric in r]
                ta = m["train_args"]
                total = ta.get("steps") or max(r["step"] for r in pts) or 1
                epochs = ta.get("epochs", 1)
                xs = [r["step"] / total * epochs for r in pts]
                ys = [r[metric] for r in pts]
                color = COLORS[m["family"]][m["variant"]]
                ls = "-" if m["variant"] == "cpt" else (0, (4, 2))
                ax.plot(xs, ys, color=color, linewidth=2, linestyle=ls, zorder=3)
                ax.scatter(xs[-1:], ys[-1:], s=22, color=color, edgecolor="white", linewidth=1.2, zorder=4)
                ends.append([ys[-1], xs[-1], FAMILY_SHORT[m["family"]] + (" retok" if m["variant"] == "retok" else "")])
            place_end_labels(ax, ends)
            ax.yaxis.grid(True, zorder=0)
            ax.set_xlabel("Epochs over the training text")
            ax.set_ylabel("Bits per byte")
            what = f"{LANG_LABEL[lang]} (target)" if row == 0 else "English (forgetting)"
            ax.set_title(f"Training on {LANG_LABEL[lang]}: {what}", fontsize=9)
            ax.margins(x=0.18)
    handles = [Line2D([], [], color=COLORS[f][v], linewidth=2, linestyle="-" if v == "cpt" else (0, (4, 2)),
                      label=f"{FAMILY_LABEL[f]}, {VARIANT_LABEL[v]}")
               for f in FAMILIES for v in ["cpt", "retok"] if any(m["family"] == f and m["variant"] == v for m in logged)]
    header(fig, legend_handles=handles, ncol=2)
    save(fig, out, "training_curves", "Monitored during training on the first 20 held-out articles of each "
         "language (English = Wikipedia); final numbers come from the full held-out sets.")


def dot_panel(ax, rows, chance=0.5):
    """rows: list of (label, [(variant, color, acc, sig_text)], ...) top to bottom."""
    for i, (label, dots) in enumerate(rows):
        y = len(rows) - 1 - i
        xs = [d[2] for d in dots]
        if len(xs) > 1:
            ax.plot([min(xs), max(xs)], [y, y], color=AXIS, linewidth=1.5, zorder=2)
        for variant, color, acc, sig in dots:
            ax.scatter([acc], [y], s=46, color=color, edgecolor="white", linewidth=1.5, zorder=4)
            if sig:
                below = variant == "retok"
                ax.annotate(sig, (acc, y), xytext=(0, -6 if below else 5), textcoords="offset points",
                            ha="center", va="top" if below else "bottom", fontsize=8, color=INK)
    ax.axvline(chance, color=AXIS, linewidth=1, zorder=1)
    ax.text(chance, -0.75, " chance", fontsize=7, color=INK2, va="bottom")
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.set_ylim(-0.8, len(rows) - 0.4)
    ax.xaxis.grid(True, zorder=0)
    ax.spines["left"].set_visible(False)


def fig_grammar(models, out, benches, name, title, rows_for):
    benches = [b for b in benches if any(b in m["summary"]["minimal_pairs"] for m in models.values())]
    if not benches:
        return
    panels = []
    for b in benches:
        rows = []
        for fam, lang in rows_for(b):
            base = models.get(f"base-{fam}")
            if not base or b not in base["summary"]["minimal_pairs"]:
                continue
            dots = [("base", COLORS[fam]["base"], base["summary"]["minimal_pairs"][b]["accuracy"], "")]
            for v in ["cpt", "retok"]:
                m = models.get(next((n for n, x in models.items() if x["family"] == fam and x["lang"] == lang
                                     and x["variant"] == v), ""))
                if m and b in m["summary"]["minimal_pairs"]:
                    t = mcnemar(base, m, b)
                    dots.append((v, COLORS[fam][v], m["summary"]["minimal_pairs"][b]["accuracy"],
                                 stars(t["p"]) if t else ""))
            label = FAMILY_SHORT[fam] + (f", {LANG_LABEL[lang]}-trained" if lang and not b.startswith(lang) else "")
            if len(dots) > 1 or not lang or b.startswith(lang):
                rows.append((label, dots))
        if rows:
            panels.append((b, rows))
    if not panels:
        return
    n_rows = max(len(r) for _, r in panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(2.9 * len(panels) + 0.8, 0.55 * n_rows + 2.1), squeeze=False)
    for ax, (b, rows) in zip(axes[0], panels):
        dot_panel(ax, rows)
        ax.set_title(BENCH_LABEL[b], fontsize=9)
        ax.set_xlabel("Accuracy")
        lo = min(min(d[2] for d in r[1]) for r in rows)
        ax.set_xlim(min(0.45, lo - 0.03), 1.0)
    handles = [Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=COLORS[f][v],
                      markeredgecolor="white", label=f"{FAMILY_SHORT[f]} {VARIANT_LABEL[v]}")
               for f in FAMILIES for v in VARIANTS]
    header(fig, title, handles)
    save(fig, out, name, "Stars: change vs the same family's base model, exact McNemar test "
         "(* p < .05, ** p < .01, *** p < .001); CPT's stars sit above its dot, Retok + CPT's below. "
         "Values in results_grammar.md and changes_vs_base.md.")


def fig_phenomena(rows, out):
    for bench in ["nl/blimp_nl", "tr/turblimp"]:
        sub = [r for r in rows if r["benchmark"] == bench]
        if not sub:
            continue
        lang = bench.split("/")[0]
        cols = list(dict.fromkeys(r["model"] for r in sub))
        cols.sort(key=lambda c: (parse_name(c)["lang"] != lang, FAMILIES.index(parse_name(c)["family"]),
                                 parse_name(c)["variant"]))
        phens = sorted({r["phenomenon"] for r in sub})
        grid = np.full((len(phens), len(cols)), np.nan)
        for r in sub:
            grid[phens.index(r["phenomenon"]), cols.index(r["model"])] = r["change"]
        lim = max(0.05, np.nanmax(np.abs(grid)))
        fig, ax = plt.subplots(figsize=(1.3 * len(cols) + 3.2, 0.24 * len(phens) + 1.4))
        im = ax.imshow(grid, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(cols)), [model_label(parse_name(c)).replace(" · ", "\n") for c in cols])
        ax.set_yticks(range(len(phens)), [p.replace("_", " ") for p in phens])
        ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(phens)), minor=True)
        ax.grid(which="minor", color="white", linewidth=2)
        ax.tick_params(which="minor", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
        cb.set_label("Accuracy change vs base", color=INK2)
        cb.outline.set_visible(False)
        ax.set_title(f"{BENCH_LABEL[bench]}: change per phenomenon")
        fig.tight_layout()
        save(fig, out, f"phenomena_{bench.split('/')[1]}", "Blue = better than base, red = worse. "
             "Per-phenomenon values in phenomena_changes.csv.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("analysis"))
    args = p.parse_args()

    models = load_models(args.results)
    if not models:
        raise SystemExit(f"no results found in {args.results}/")
    print("models:", ", ".join(models))
    (args.out / "figures").mkdir(parents=True, exist_ok=True)
    bpb_sets, benches = write_tables(models, args.out)
    phen_rows = write_phenomena(models, args.out)
    print("tables written to", args.out)

    style()
    fig_target_bpb(models, args.out)
    fig_bpb_changes(models, args.out, [s for s in ["en", "en-news"] if s in bpb_sets], "english_forgetting",
                    "English after training on Dutch or Turkish",
                    "Positive = worse English than the base model (forgetting). Lines: 95% paired bootstrap "
                    "confidence intervals over held-out documents.")
    fig_bpb_changes(models, args.out, [s for s in LANGS if s in bpb_sets], "target_bpb_change",
                    "Bits per byte change on Dutch and Turkish",
                    "Every trained model on both languages: the language it was trained on, and the other one. "
                    "Lines: 95% paired bootstrap confidence intervals.")
    fig_training_curves(models, args.out)
    fig_grammar(models, args.out, ["nl/blimp_nl", "nl/multiblimp", "tr/turblimp", "tr/multiblimp"],
                "grammar_target", "Grammar in the training language",
                lambda b: [(f, b.split("/")[0]) for f in FAMILIES])
    fig_grammar(models, args.out, ["en/blimp", "en/multiblimp"], "grammar_english",
                "English grammar after training on Dutch or Turkish",
                lambda b: [(f, l) for f in FAMILIES for l in LANGS])
    fig_phenomena(phen_rows, args.out)


if __name__ == "__main__":
    main()
