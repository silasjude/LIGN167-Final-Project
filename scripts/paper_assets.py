"""Figures and LaTeX tables for the ACL paper, from results/ (same statistics as analyze.py).

Writes analysis/paper/:
    fig_training_curves.pdf      main text, full width (figure*)
    fig_english_forgetting.pdf   main text, one column
    fig_turblimp_phenomena.pdf   main text, full width (figure*)
    fig_target_bpb_change.pdf    appendix, full width
    fig_blimpnl_phenomena.pdf    appendix, full width
    tab_models.tex               method section: the eight models (proposal letters)
    tab_bpb.tex                  main text, one column
    tab_grammar.tex              main text, full width (table*)
    tab_bpb_changes.tex          appendix: BPB changes with 95% bootstrap CIs
    tab_tokenizer.tex            appendix: tokens per word and the cost of adding tokens
    snippets.tex                 figure environments with draft captions, \\input lines for tables

Figures are drawn at their printed size (ACL: one column 7.7 cm, full width 16 cm) with 7-8 pt
text, no in-figure titles (the LaTeX caption takes that role), and TrueType fonts embedded.
Tables need \\usepackage{booktabs} and \\usepackage{amssymb} (for \\checkmark).

Usage:  python scripts/paper_assets.py   [--results results] [--out analysis/paper]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analyze import (AXIS, BENCH_LABEL, COLORS, DIVERGING, FAMILIES, FAMILY_LABEL, FAMILY_SHORT, GRID, INK,
                     INK2, LANGS, base_of, bootstrap_bpb_delta, load_models, mcnemar, parse_name,
                     phenomena_rows, stars, trained)

COL_W, FULL_W = 3.03, 6.30  # inches
LANG_SHORT = {"nl": "Dutch", "tr": "Turkish"}
SET_LABEL = {"en": "English (Wikipedia)", "en-news": "English (BBC News 2025)", "nl": "Dutch", "tr": "Turkish"}


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType, not Type 3 (PDF checkers flag Type 3)
        "font.size": 7.5, "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 7.5, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "text.color": INK, "axes.titlecolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 2, "ytick.major.pad": 2,
        "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False, "legend.fontsize": 7,
        "savefig.dpi": 300, "figure.facecolor": "white", "axes.facecolor": "white",
    })


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.02)
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"  {name}.pdf  ({w:.2f} x {h:.2f} in)")


def short_label(m):
    return f"({m['letter']}) {FAMILY_SHORT[m['family']]} {m['lang']}" + (", retok" if m["variant"] == "retok" else "")


def bpb_delta(models, m, s):
    base = base_of(models, m)
    if s in base["docs"] and s in m["docs"]:
        return bootstrap_bpb_delta(base["docs"][s], m["docs"][s])
    d = m["summary"]["bpb"][s]["bpb"] - base["summary"]["bpb"][s]["bpb"]
    return d, None, None


# ---------------------------------------------------------------- figures

def fig_training_curves(models, out):
    """One row of four panels: target language (nl, tr), then English, for each training language."""
    logged = [m for m in trained(models) if any("tokens_seen" in r for r in m["log"])]
    panels = [(l, f"bpb_{l}", f"{LANG_SHORT[l]} (target)") for l in LANGS] + \
             [(l, "bpb_en", f"English, after {LANG_SHORT[l]}") for l in LANGS]
    fig, axes = plt.subplots(1, 4, figsize=(FULL_W, 1.85))
    for ax, (lang, metric, title) in zip(axes, panels):
        for m in [m for m in logged if m["lang"] == lang]:
            pts = [r for r in m["log"] if metric in r]
            ta = m["train_args"]
            total = ta.get("steps") or max(r["step"] for r in pts) or 1
            xs = [r["step"] / total * ta.get("epochs", 1) for r in pts]
            ax.plot(xs, [r[metric] for r in pts], color=COLORS[m["family"]][m["variant"]], linewidth=1.4,
                    linestyle="-" if m["variant"] == "cpt" else (0, (3, 1.5)), zorder=3)
        ax.set_title(title, fontsize=7.5)
        ax.yaxis.grid(True, zorder=0)
        ax.set_xlabel("Epochs")
        ax.set_xticks([0, 0.5, 1, 1.5, 2])
    axes[0].set_ylabel("Bits per byte")
    handles = [Line2D([], [], color=COLORS[f][v], linewidth=1.4, linestyle="-" if v == "cpt" else (0, (3, 1.5)),
                      label=f"{FAMILY_SHORT[f]} {'CPT' if v == 'cpt' else 'retok + CPT'}")
               for f in FAMILIES for v in ["cpt", "retok"]]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0), handlelength=2.4,
               columnspacing=1.8)
    fig.tight_layout(w_pad=1.2)
    save(fig, out, "fig_training_curves")


def forest_rows(ax, models, rows, series, xlabel):
    """rows: trained models top to bottom; series: [(bpb_set, marker, filled, label)], drawn per row."""
    n = len(rows)
    offsets = np.linspace(0.16, -0.16, len(series)) if len(series) > 1 else [0.0]
    for i, m in enumerate(rows):
        y = n - 1 - i
        color = COLORS[m["family"]][m["variant"]]
        for (s, marker, filled, _), off in zip(series, offsets):
            point, lo, hi = bpb_delta(models, m, s)
            if lo is not None:
                ax.plot([lo, hi], [y + off] * 2, color=color, linewidth=1.3, solid_capstyle="butt", zorder=3)
            ax.scatter([point], [y + off], s=16, marker=marker, color=color if filled else "white",
                       edgecolor=color, linewidth=0.9, zorder=4)
    for i in range(1, n):  # thin rule between families
        if rows[i]["family"] != rows[i - 1]["family"]:
            ax.axhline(n - 0.5 - i, color=GRID, linewidth=0.6)
    ax.axvline(0, color=AXIS, linewidth=0.8, zorder=1)
    ax.set_yticks(range(n), [short_label(m) for m in reversed(rows)])
    ax.set_ylim(-0.6, n - 0.4)
    ax.xaxis.grid(True, zorder=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel)


def fig_english_forgetting(models, out):
    rows = [m for m in trained(models) if base_of(models, m)]
    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    series = [("en", "o", True, "Wikipedia"), ("en-news", "D", False, "BBC News 2025")]
    forest_rows(ax, models, rows, series, "Change in English BPB vs base (higher = more forgetting)")
    ax.set_xlim(left=0 - 0.004)
    handles = [Line2D([], [], marker=mk, linestyle="", markersize=4, markerfacecolor=INK2 if f else "white",
                      markeredgecolor=INK2, label=lab) for _, mk, f, lab in series]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.3,
              columnspacing=1.2, borderaxespad=0.1)
    fig.tight_layout()
    save(fig, out, "fig_english_forgetting")


def fig_target_bpb_change(models, out):
    rows = [m for m in trained(models) if base_of(models, m)]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.4), sharey=True)
    for ax, s in zip(axes, LANGS):
        forest_rows(ax, models, rows, [(s, "o", True, s)], f"Change in {LANG_SHORT[s]} BPB vs base")
        ax.set_title(f"{LANG_SHORT[s]} held-out text (negative = better)", fontsize=7.5)
    axes[1].tick_params(labelleft=False)
    fig.tight_layout(w_pad=2)
    save(fig, out, "fig_target_bpb_change")


PHEN_FIX = {"npi licensing": "NPI licensing", "binding principle a": "binding (principle A)", "r words": "R-words",
            "wh movement": "wh-movement", "wh movement restrictions": "wh-movement restrictions"}


def phenomenon_label(p):
    p = p.replace("_", " ")
    return PHEN_FIX.get(p, p)


def fig_phenomena(rows, bench, out, name, width=FULL_W):
    sub = [r for r in rows if r["benchmark"] == bench]
    if not sub:
        return
    lang = bench.split("/")[0]
    cols = list(dict.fromkeys(r["model"] for r in sub))
    cols.sort(key=lambda c: (parse_name(c)["lang"] != lang, FAMILIES.index(parse_name(c)["family"]),
                             parse_name(c)["variant"]))
    phens = sorted({r["phenomenon"] for r in sub})
    grid = np.full((len(phens), len(cols)), np.nan)
    for r in sub:
        grid[phens.index(r["phenomenon"]), cols.index(r["model"])] = r["change"]
    grid *= 100  # percentage points
    lim = max(5.0, float(np.nanmax(np.abs(grid))))
    fig, ax = plt.subplots(figsize=(width, 0.165 * len(phens) + 1.0))
    im = ax.imshow(grid, cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(len(phens)):  # print the value in each cell, in points of accuracy
        for j in range(len(cols)):
            v = grid[i, j]
            if np.isnan(v):
                continue
            txt = "0" if not round(v) else f"{v:+.0f}".replace("-", "\u2212")
            ax.text(j, i, txt, ha="center", va="center", fontsize=6,
                    color="white" if abs(v) > 0.55 * lim else INK)
    labels = []
    for c in cols:
        m = parse_name(c)
        labels.append(f"({m['letter']})\n{FAMILY_SHORT[m['family']]}\n{'CPT' if m['variant'] == 'cpt' else 'retok + CPT'}")
    ax.set_xticks(range(len(cols)), labels, fontsize=6.5, linespacing=1.1)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(phens)), [phenomenon_label(p) for p in phens])
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(phens)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    # group headers: models trained on this benchmark's language, then on the other language
    groups = {}
    for j, c in enumerate(cols):
        groups.setdefault(parse_name(c)["lang"], []).append(j)
    for g, js in groups.items():
        ax.annotate(f"trained on {LANG_SHORT[g]}", xy=((min(js) + max(js)) / 2, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(0, 30), textcoords="offset points", ha="center", va="bottom", fontsize=7.5,
                    fontweight="bold", color=INK)
    if len(groups) == 2:
        split = min(groups[[g for g in groups if g != lang][0]]) - 0.5
        ax.axvline(split, color=INK2, linewidth=1.0)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.015, aspect=25)
    cb.set_label("Accuracy change vs base (points)", color=INK2, fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_visible(False)
    fig.tight_layout()
    save(fig, out, name)


# ---------------------------------------------------------------- tables

def ordered_models(models):
    """Per family: base, then each language's CPT and retok + CPT models."""
    out = []
    for f in FAMILIES:
        fam = [m for m in trained(models) if m["family"] == f]
        out.append((f, [models[f"base-{f}"]] + fam if f"base-{f}" in models else fam))
    return out


def row_head(m):
    if m["variant"] == "base":
        return "Base & -- & "
    return f"{m['letter']} & {m['lang']} & {'\\checkmark' if m['variant'] == 'retok' else ''}"


def signed(x, digits=3):
    return f"${x:+.{digits}f}$".replace("+", "{+}").replace("-", "{-}") if x else f"${0:.{digits}f}$"


VOCAB = {"smollm2": 49_152, "gemma3": 262_144}
PRETRAIN = {"smollm2": "English-only", "gemma3": "multilingual"}


def tab_models(models, out):
    """The eight trained models (proposal letters), in the style of BLiMP's Table 1: booktabs rules,
    small-caps group labels, no vertical lines."""
    by_letter = {m["letter"]: m for m in trained(models)}
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4.5pt}",
             r"\begin{tabular}{clcrr}", r"\toprule",
             r"Model & Target & Retok. & Train tokens & Steps \\", r"\midrule"]
    for f in FAMILIES:
        lines.append(rf"\multicolumn{{5}}{{l}}{{\textsc{{{FAMILY_LABEL[f]}}} \,({PRETRAIN[f]}, "
                     rf"{round(VOCAB[f] / 1000)}k vocab.)}} \\")
        letters = sorted(l for l, m in by_letter.items() if m["family"] == f)
        for i, l in enumerate(letters):
            m = by_letter[l]
            if i and m["lang"] != by_letter[letters[i - 1]]["lang"]:
                lines.append(r"\addlinespace[2pt]")
            ta = m["train_args"]
            lines.append(rf"\textbf{{{l}}} & {LANG_SHORT[m['lang']]} & "
                         rf"{r'\checkmark' if m['variant'] == 'retok' else '--'} & "
                         rf"{ta['tokens'] / 1e6:.2f}M & {ta['steps']} \\")
        lines.append(r"\midrule" if f != FAMILIES[-1] else r"\bottomrule")
    lines += [r"\end{tabular}",
              r"\caption{The eight trained models. Each continues pretraining its base model on 1M words of "
              r"Wikipedia in the target language for two epochs; retokenized models (Retok.) first add up to 8,192 "
              r"target-language tokens to the vocabulary. Train tokens: the training text in the model's own "
              r"tokenization, so retokenized models take fewer optimizer steps over the same text.}",
              r"\label{tab:models}", r"\end{table}"]
    (out / "tab_models.tex").write_text("\n".join(lines) + "\n")
    print("  tab_models.tex")


def tab_bpb(models, out):
    sets = ["en", "en-news", "nl", "tr"]
    lines = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
             r"\begin{tabular}{llcrrrr}", r"\toprule",
             r" & & & \multicolumn{2}{c}{English} & & \\ \cmidrule(lr){4-5}",
             r"Model & Data & Retok & Wiki & News & Dutch & Turkish \\"]
    for f, ms in ordered_models(models):
        lines += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\textit{{{FAMILY_LABEL[f]}}}}} \\"]
        for m in ms:
            cells = []
            for s in sets:
                v = f"{m['summary']['bpb'][s]['bpb']:.3f}" if s in m["summary"]["bpb"] else "--"
                cells.append(rf"\textbf{{{v}}}" if s == m["lang"] else v)
            lines.append(row_head(m) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Bits per byte on held-out text (lower is better; compare within a column). "
              r"Bold: the language the model was trained on. Every trained model differs from its base "
              r"model in every column (95\% paired bootstrap CIs exclude 0; Appendix Table~\ref{tab:bpb-changes}).}",
              r"\label{tab:bpb}", r"\end{table}"]
    check_all_cis_exclude_zero(models, sets)
    (out / "tab_bpb.tex").write_text("\n".join(lines) + "\n")
    print("  tab_bpb.tex")


def check_all_cis_exclude_zero(models, sets):
    for m in trained(models):
        for s in sets:
            p, lo, hi = bpb_delta(models, m, s)
            if lo is None or lo <= 0 <= hi:
                print(f"  WARNING: tab_bpb caption says all CIs exclude 0, but {m['name']} {s} does not: edit it")


def tab_grammar(models, out):
    benches = ["en/blimp", "en/multiblimp", "nl/blimp_nl", "nl/multiblimp", "tr/turblimp", "tr/multiblimp"]
    head = {"en/blimp": "BLiMP", "en/multiblimp": "Multi", "nl/blimp_nl": "BLiMP-NL", "nl/multiblimp": "Multi",
            "tr/turblimp": "TurBLiMP", "tr/multiblimp": "Multi"}
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\begin{tabular}{llcrrrrrr}", r"\toprule",
             r" & & & \multicolumn{2}{c}{English} & \multicolumn{2}{c}{Dutch} & \multicolumn{2}{c}{Turkish} \\",
             r"\cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9}",
             "Model & Data & Retok & " + " & ".join(head[b] for b in benches) + r" \\"]
    n = {b: next(m["summary"]["minimal_pairs"][b]["n"] for m in models.values() if b in m["summary"]["minimal_pairs"])
         for b in benches}
    lines.append(r"\textit{Pairs} & & & " + " & ".join(rf"\textit{{{n[b]:,}}}" for b in benches) + r" \\")
    for f, ms in ordered_models(models):
        lines += [r"\midrule", rf"\multicolumn{{9}}{{l}}{{\textit{{{FAMILY_LABEL[f]}}}}} \\"]
        for m in ms:
            cells = []
            for b in benches:
                if b not in m["summary"]["minimal_pairs"]:
                    cells.append("--")
                    continue
                acc = m["summary"]["minimal_pairs"][b]["accuracy"] * 100
                sig = ""
                if m["variant"] != "base":
                    t = mcnemar(base_of(models, m), m, b)
                    sig = stars(t["p"]) if t else ""
                    if sig:
                        better = t["model_acc"] > t["base_acc"]
                        sig = rf"$^{{{sig.replace('*', r'\ast')}}}$" if better else rf"$^{{{sig.replace('*', r'\ast')}}}_{{\downarrow}}$"
                cell = f"{acc:.1f}{sig}"
                cells.append(rf"\textbf{{{acc:.1f}}}{sig}" if m["lang"] and b.startswith(m["lang"]) else cell)
            lines.append(row_head(m) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Minimal-pair accuracy (\%; chance = 50). Multi = MultiBLiMP 1.0 agreement pairs, the only "
              r"benchmark built the same way in all three languages. English BLiMP: a 16,000-pair subset "
              r"stratified over its 67 paradigms. Bold: the model's training language. Stars: change from the "
              r"same family's base model, exact McNemar test ($^{\ast}p<.05$, $^{\ast\ast}p<.01$, "
              r"$^{\ast\ast\ast}p<.001$; uncorrected); $\downarrow$ marks a significant decrease.}",
              r"\label{tab:grammar}", r"\end{table*}"]
    (out / "tab_grammar.tex").write_text("\n".join(lines) + "\n")
    print("  tab_grammar.tex")


def tab_bpb_changes(models, out):
    sets = ["en", "en-news", "nl", "tr"]
    lines = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{5pt}",
             r"\begin{tabular}{llccccc}", r"\toprule",
             r" & & & \multicolumn{2}{c}{English} & & \\ \cmidrule(lr){4-5}",
             r"Model & Data & Retok & Wiki & News & Dutch & Turkish \\"]
    for f, ms in ordered_models(models):
        lines += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\textit{{{FAMILY_LABEL[f]}}}}} \\"]
        for m in ms:
            if m["variant"] == "base":
                continue
            cells = []
            for s in sets:
                p, lo, hi = bpb_delta(models, m, s)
                pt = rf"{{\boldmath{signed(p)}}}" if s == m["lang"] else signed(p)
                ci = rf"\\{{\scriptsize[{signed(lo)}, {signed(hi)}]}}" if lo is not None else ""
                cells.append(rf"\begin{{tabular}}[c]{{@{{}}c@{{}}}}{pt}{ci}\end{{tabular}}")
            lines.append(row_head(m) + " & " + " & ".join(cells) + r" \\ \addlinespace[3pt]")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Change in bits per byte relative to the same family's base model (negative = better; "
              r"positive on English = forgetting), with 95\% confidence intervals from a paired bootstrap over "
              r"held-out documents (2,000 resamples). Bold: the training language.}",
              r"\label{tab:bpb-changes}", r"\end{table*}"]
    (out / "tab_bpb_changes.tex").write_text("\n".join(lines) + "\n")
    print("  tab_bpb_changes.tex")


def tab_tokenizer(models, results_dir, out):
    """Tokens per word for each tokenizer, and target-language BPB before/after adding the new tokens."""
    lines = [r"\begin{table*}[t]", r"\centering", r"\small",
             r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r" & & \multicolumn{3}{c}{Tokens per word} & \multicolumn{4}{c}{Target-language BPB} \\",
             r"\cmidrule(lr){3-5} \cmidrule(lr){6-9}",
             r"Model & Tokenizer & English & Dutch & Turkish & Base & + new tokens & Retok + CPT & CPT only \\"]
    for f in FAMILIES:
        base = models.get(f"base-{f}")
        if not base:
            continue
        lines += [r"\midrule", rf"\multicolumn{{9}}{{l}}{{\textit{{{FAMILY_LABEL[f]}}}}} \\"]
        tpw = lambda s: " & ".join(f"{s['bpb'][k]['tokens_per_word']:.2f}" for k in ["en", "nl", "tr"])
        lines.append(r"-- & original & " + tpw(base["summary"]) + r" & & & & \\")
        for lang in LANGS:
            m = next((x for x in trained(models) if x["family"] == f and x["lang"] == lang and x["variant"] == "retok"), None)
            cpt = next((x for x in trained(models) if x["family"] == f and x["lang"] == lang and x["variant"] == "cpt"), None)
            if not m:
                continue
            init_path = results_dir / f"{m['name']}-init" / "summary.json"
            init = json.loads(init_path.read_text())["bpb"][lang]["bpb"] if init_path.exists() else None
            cells = [f"{base['summary']['bpb'][lang]['bpb']:.3f}", f"{init:.3f}" if init else "--",
                     f"{m['summary']['bpb'][lang]['bpb']:.3f}", f"{cpt['summary']['bpb'][lang]['bpb']:.3f}" if cpt else "--"]
            lines.append(f"{m['letter']} & + {LANG_SHORT[lang]} & " + tpw(m["summary"]) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Retokenization. Tokens per word on the held-out sets for each tokenizer (the extended "
              r"tokenizers add up to 8,192 target-language tokens). Target-language BPB for the base model, after "
              r"adding the new tokens but before training, after training (Retok + CPT), and for the same "
              r"training without new tokens (CPT only).}",
              r"\label{tab:tokenizer}", r"\end{table*}"]
    (out / "tab_tokenizer.tex").write_text("\n".join(lines) + "\n")
    print("  tab_tokenizer.tex")


SNIPPETS = r"""%% Preamble:  \usepackage{booktabs}  \usepackage{amssymb}  \usepackage{graphicx}
%% Copy analysis/paper/ next to the .tex file (or adjust the paths below).

%% ---------- main text
\input{paper/tab_models}   % in the Method section
\input{paper/tab_bpb}
\input{paper/tab_grammar}

\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{paper/fig_training_curves.pdf}
  \caption{Bits per byte during continued pretraining, on the training language (left two panels) and on
  English Wikipedia (right two). Monitored every 25 steps on the first 20 held-out articles of each set;
  final values in Table~\ref{tab:bpb} use the full held-out sets. Retokenized models start higher because
  the new tokens' embeddings are untrained, and do not catch up within two epochs.}
  \label{fig:curves}
\end{figure*}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{paper/fig_english_forgetting.pdf}
  \caption{English forgetting: change in English BPB relative to each family's base model, on Wikipedia
  (filled) and on BBC News from 2025 (open), which is outside the training style and postdates both base models.
  Lines: 95\% paired bootstrap confidence intervals over documents.}
  \label{fig:forgetting}
\end{figure}

\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{paper/fig_turblimp_phenomena.pdf}
  \caption{TurBLiMP accuracy change from the base model per phenomenon, in percentage points (blue = better,
  red = worse), for models trained on Turkish (left) and on Dutch (right).}
  \label{fig:turblimp}
\end{figure*}

%% ---------- appendix
\input{paper/tab_bpb_changes}
\input{paper/tab_tokenizer}

\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{paper/fig_target_bpb_change.pdf}
  \caption{Change in Dutch and Turkish BPB relative to the base model, for every trained model: the language it
  was trained on and the other one. Lines: 95\% paired bootstrap confidence intervals.}
  \label{fig:target-change}
\end{figure*}

\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{paper/fig_blimpnl_phenomena.pdf}
  \caption{BLiMP-NL accuracy change from the base model per phenomenon, in percentage points, for models trained
  on Dutch (left) and on Turkish (right).}
  \label{fig:blimpnl}
\end{figure*}
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("analysis/paper"))
    args = p.parse_args()
    models = load_models(args.results)
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    fig_training_curves(models, args.out)
    fig_english_forgetting(models, args.out)
    fig_target_bpb_change(models, args.out)
    phen = phenomena_rows(models)
    fig_phenomena(phen, "tr/turblimp", args.out, "fig_turblimp_phenomena")
    fig_phenomena(phen, "nl/blimp_nl", args.out, "fig_blimpnl_phenomena")
    tab_models(models, args.out)
    tab_bpb(models, args.out)
    tab_grammar(models, args.out)
    tab_bpb_changes(models, args.out)
    tab_tokenizer(models, args.results, args.out)
    (args.out / "snippets.tex").write_text(SNIPPETS)
    print("  snippets.tex")


if __name__ == "__main__":
    main()
