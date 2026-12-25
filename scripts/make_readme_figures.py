#!/usr/bin/env python3
"""Draw the figures shown in the main README from docs/results.json.

Usage:  python scripts/make_readme_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"
DATA = json.loads((ROOT / "docs" / "results.json").read_text(encoding="utf-8"))

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlesize": 10.5,
    "axes.titlelocation": "left", "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})

MODELS = ["base", "exp1", "exp2", "exp3", "exp4", "exp5", "exp6", "exp7", "exp8", "exp9"]
WITH_MEASURES = ["exp3", "exp4", "exp6", "exp8", "exp9"]
WITHOUT_MEASURES = ["base", "exp1", "exp2", "exp5", "exp7"]


def save(fig, name):
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def benchmark():
    tasks = [("intertass", "Sentiment\nInterTASS, accuracy"), ("wikineural_es", "Entities\nWikiNeural-es, F1"),
             ("paws_x", "Paraphrase\nPAWS-X, accuracy"), ("xnli", "Inference\nXNLI-es, accuracy"),
             ("sts17", "Similarity\nSTS17, Spearman")]
    cols = ["mDeBERTa\nuntouched", "exp1\nMLM only", "exp2\nhuman\nscanpath", "exp3\n+ 4\nmeasures",
            "exp4\n+ 11\nmeasures", "exp5\nexp2,\nbalanced", "exp6\nexp3,\nbalanced", "exp7\nrandom\nscanpath",
            "exp8\nexp3,\nlinear head", "exp9\nexp3,\nsmall head"]
    m = np.array([[DATA["benchmark"][t][k] for k in MODELS] for t, _ in tasks])
    lo, hi = m.min(1, keepdims=True), m.max(1, keepdims=True)
    norm = (m - lo) / (hi - lo)
    cmap = LinearSegmentedColormap.from_list("b", ["#eef5fe", "#9dc8f7", "#338ced", "#1757ac"])
    fig, ax = plt.subplots(figsize=(10.4, 3.9))
    ax.imshow(norm, cmap=cmap, aspect="auto", vmin=0, vmax=1)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.3f}", ha="center", va="center", fontsize=10,
                    color="white" if norm[i, j] > 0.62 else INK,
                    fontweight="bold" if norm[i, j] == 1 else "normal")
    ax.set_xticks(range(len(cols)), cols, fontsize=8.6)
    ax.set_yticks(range(len(tasks)), [t for _, t in tasks], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(.5, len(cols) - 1), minor=True)
    ax.set_yticks(np.arange(.5, len(tasks) - 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.5)
    ax.tick_params(which="minor", length=0)
    ax.spines[:].set_visible(False)
    save(fig, "benchmark.png")


def human_vs_random():
    tasks = [("intertass", "Sentiment"), ("paws_x", "Paraphrase"), ("wikineural_es", "Entities"),
             ("xnli", "Inference"), ("sts17", "Similarity")]
    b = DATA["benchmark"]
    fig, ax = plt.subplots(figsize=(8.6, 3.1))
    for y, (t, _) in enumerate(tasks):
        h, r, base = b[t]["exp2"], b[t]["exp7"], b[t]["exp1"]
        ax.plot([h, r], [y, y], color=GRID, linewidth=3, zorder=1, solid_capstyle="round")
        ax.plot([base, base], [y - .3, y + .3], color=INK2, linewidth=1.6, zorder=2)
        ax.scatter(r, y, s=95, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3)
        ax.scatter(h, y, s=95, color=BLUE, edgecolor="white", linewidth=1.5, zorder=4)
        ax.text(1.045, y, f"{100 * (h - r) + (1e-6 if h > r else -1e-6):+.1f}".replace("-", "−"), ha="right", va="center", fontsize=10)
    ax.text(1.045, -0.75, "human − random\n(points)", ha="right", va="center", fontsize=9, color=INK2)
    ax.set_yticks(range(len(tasks)), [n for _, n in tasks], fontsize=10, color=INK)
    ax.set_ylim(len(tasks) - .5, -1)
    ax.set_xlim(0.38, 1.05)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax.set_xlabel("task metric")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[
        Line2D([], [], marker="o", linestyle="", markersize=9, color=BLUE, label="human scanpaths (exp2)"),
        Line2D([], [], marker="o", linestyle="", markersize=9, color=ORANGE, label="random scanpaths (exp7)"),
        Line2D([], [], marker="|", linestyle="", markersize=13, markeredgewidth=1.6, color=INK2, label="MLM only (exp1)"),
    ], loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, fontsize=9.5, handletextpad=0.3, columnspacing=1.6)
    save(fig, "human_vs_random.png")


GROUP_LEGEND = [Line2D([], [], color=BLUE, linewidth=2, marker="o", markersize=6,
                       label="trained to predict the measures (exp3, 4, 6, 8, 9)"),
                Line2D([], [], color=GRAY, linewidth=2, marker="o", markersize=6,
                       label="not trained to (mDeBERTa, exp1, 2, 5, 7)")]


def probing():
    p = DATA["probing_r2_percent"]
    panels = [("tfd_fixated_words_ms_by_layer", "Original probe: only words the reader fixated", (7, 13)),
              ("tfd_all_words_log_by_layer", "Follow-up: all words, skipped ones included", (34, 40))]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    for ax, (key, title, ylim) in zip(axes, panels):
        for group, colour in ((WITHOUT_MEASURES, GRAY), (WITH_MEASURES, BLUE)):
            for m in group:
                ax.plot(range(13), p[key][m], color=colour, linewidth=1.7, marker="o", markersize=3.6,
                        alpha=0.9, solid_capstyle="round")
        ax.set_title(title, pad=8)
        ax.set_ylim(*ylim)
        ax.set_xticks(range(0, 13, 2))
        ax.set_xlabel("encoder layer")
        ax.grid(axis="y")
    axes[0].set_ylabel("R² for total fixation time (%)")
    fig.legend(handles=GROUP_LEGEND, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=2.5)
    save(fig, "probing.png")


def transfer():
    d = DATA["probing_r2_percent"]["tfd_all_words_log_layer12_fit_on_18_stories"]
    order = WITHOUT_MEASURES + WITH_MEASURES
    fig, ax = plt.subplots(figsize=(8.6, 3.7))
    ys = [i + (0.7 if i >= 5 else 0) for i in range(10)]
    for y, m in zip(ys, order):
        c = BLUE if m in WITH_MEASURES else GRAY
        a, b = d[m]["unseen_stories"], d[m]["training_stories"]
        ax.plot([a, b], [y, y], color=c, linewidth=2, alpha=0.45, zorder=1)
        ax.scatter(b, y, s=70, facecolor="white", edgecolor=c, linewidth=1.8, zorder=2)
        ax.scatter(a, y, s=70, color=c, edgecolor="white", linewidth=1.2, zorder=3)
    ax.set_yticks(ys, ["mDeBERTa" if m == "base" else m for m in order], fontsize=9.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(25, 47)
    ax.set_xticks([25, 30, 35, 40])
    ax.set_xlabel("R² for total fixation time, layer 12, all words (%)")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.text(42.2, ys[2], "not trained to\npredict the measures", va="center", fontsize=9, color=INK2)
    ax.text(42.2, ys[7], "trained to\npredict them", va="center", fontsize=9, color=INK2)
    ax.legend(handles=[
        Line2D([], [], marker="o", linestyle="", markersize=8, color=INK2, label="two unseen stories"),
        Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor="white", markeredgewidth=1.6,
               color=INK2, label="18 training stories")],
        loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, fontsize=9.5, handletextpad=0.3)
    save(fig, "unseen_stories.png")


def data_efficiency():
    e = DATA["data_efficiency"]
    panels = [("intertass", "Sentiment (accuracy)"), ("wikineural_es", "Entities (F1)"), ("paws_x", "Paraphrase (accuracy)")]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.5))
    for ax, (t, title) in zip(axes, panels):
        for m in ("exp2", "exp3", "exp4", "exp7", "exp8", "exp9"):
            ax.plot(e["percent"], e[t][m], color=BLUE, linewidth=1.4, marker="o", markersize=3.6, alpha=0.8)
        for m in ("exp5", "exp6"):
            ax.plot(e["percent"], e[t][m], color=AQUA, linewidth=2, marker="o", markersize=4.4)
        ax.plot(e["percent"], e[t]["exp1"], color=GRAY, linewidth=2, marker="o", markersize=4.4)
        ax.plot(e["percent"], e[t]["base"], color=INK, linewidth=1.6, marker="o", markersize=4, linestyle=(0, (4, 2)))
        ax.set_xscale("log")
        ax.set_xticks(e["percent"], [f"{v}%" for v in e["percent"]])
        ax.minorticks_off()
        ax.set_title(title, pad=8)
        ax.set_xlabel("training data used by the task head")
        ax.grid(axis="y")
    fig.legend(handles=[
        Line2D([], [], color=INK, linewidth=1.6, linestyle=(0, (4, 2)), label="mDeBERTa untouched"),
        Line2D([], [], color=GRAY, linewidth=2, label="MLM only (exp1)"),
        Line2D([], [], color=BLUE, linewidth=2, label="scanpath branch, default weights (exp2, 3, 4, 7, 8, 9)"),
        Line2D([], [], color=AQUA, linewidth=2, label="balanced weights (exp5, 6)"),
    ], loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=4, fontsize=9, columnspacing=1.5, handlelength=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.6)
    save(fig, "data_efficiency.png")


def crosslingual():
    d = DATA["crosslingual_delta_nats_vs_exp1"]
    langs = ["es", "en", "de", "fr", "it", "pt", "nl", "pl", "ru"]
    names = ["Spanish", "English", "German", "French", "Italian", "Portuguese", "Dutch", "Polish", "Russian"]
    fig, ax = plt.subplots(figsize=(9.4, 3.1))
    series = [("exp2", BLUE, "o"), ("exp7", ORANGE, "o"), ("exp3", AQUA, "o"), ("exp8", AQUA, "s"), ("exp9", AQUA, "^")]
    for k, (m, c, mk) in enumerate(series):
        ax.scatter(np.arange(9) + (k - 2) * 0.14, [d[m][l] for l in langs], s=52, color=c, marker=mk,
                   edgecolor="white", linewidth=0.8, zorder=3)
    ax.axhline(0, color=INK2, linewidth=1.2)
    ax.text(8.45, 0.1, "exp1 (MLM only)", ha="right", va="bottom", fontsize=9, color=INK2)
    ax.set_xticks(range(9), names, fontsize=9.5)
    ax.set_ylim(-0.15, 4.1)
    ax.set_yticks(range(5))
    ax.set_ylabel("extra MLM loss (nats)")
    ax.grid(axis="y")
    ax.spines["bottom"].set_visible(False)
    labels = ["exp2, human", "exp7, random", "exp3, 4 measures", "exp8, linear head", "exp9, small head"]
    ax.legend(handles=[Line2D([], [], marker=mk, linestyle="", markersize=7.5, color=c, label=l)
                       for (_, c, mk), l in zip(series, labels)],
              loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=5, fontsize=9, handletextpad=0.2, columnspacing=1.2)
    save(fig, "other_languages.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (benchmark, human_vs_random, probing, transfer, data_efficiency, crosslingual):
        draw()
    print("figures written to", OUT)
