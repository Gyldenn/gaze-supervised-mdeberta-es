"""Genera figuras (PNG) y tablas (Markdown + CSV) para el sprint de resultados.

Lee los tres directorios de salida que viven en la raíz del repo
(result_crosslingual, result_efficiency, result_probing) y escribe, dentro de
cada uno, una subcarpeta `figures/` con:
  - gráficos de calidad de tesis (.png)
  - tablas (.md y .csv)

Es idempotente: se puede re-correr y sobreescribe los artefactos.

Uso:
    python scripts/make_sprint_figures.py
    python scripts/make_sprint_figures.py --root /ruta/a/PLM-GS
"""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.colors import TwoSlopeNorm

# --------------------------------------------------------------------------- #
# Estilo global
# --------------------------------------------------------------------------- #
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 160,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.30,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})

# alias canónico -> (label legible, color, marker)
STYLE = {
    "mdeberta_base_original": ("mDeBERTa base",      "#7f7f7f", "s"),
    "mdeberta_original":      ("mDeBERTa base",      "#7f7f7f", "s"),
    "exp1_baseline":          ("exp1 · MLM baseline", "#1f77b4", "o"),
    "exp2_scanpath":          ("exp2 · gaze real",    "#2ca02c", "D"),
    "exp3_fixprops_4":        ("exp3 · fix-props",    "#ff7f0e", "^"),
    "exp5_balanced_loss":     ("exp5 · balanced loss", "#9467bd", "P"),
    "exp6_fixprops4_balanced": ("exp6 · fixprops bal.", "#8c564b", "X"),
    "exp7_random_scanpath":   ("exp7 · gaze random",  "#d62728", "v"),
}


def style(alias):
    return STYLE.get(alias, (alias, "#333333", "o"))


def lbl(alias):
    return style(alias)[0]


def col(alias):
    return style(alias)[1]


def mrk(alias):
    return style(alias)[2]


LANG_NAMES = {
    "es": "es", "en": "en", "de": "de", "fr": "fr", "it": "it",
    "pt": "pt", "nl": "nl", "pl": "pl", "ru": "ru",
}

TARGET_NAME = {"FFD": "First-Fixation Dur.", "FPRT": "First-Pass RT",
               "TFD": "Total Fixation Dur."}

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def md_table(headers, rows):
    out = "| " + " | ".join(str(h) for h in headers) + " |\n"
    out += "|" + "|".join("---" for _ in headers) + "|\n"
    for r in rows:
        out += "| " + " | ".join(str(c) for c in r) + " |\n"
    return out


def write_csv(path, headers, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def humanize(x):
    """1029 -> '1029', 58735 -> '58.7k', 1338496 -> '1.34M'."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    ax = abs(x)
    if ax < 1000:
        return f"{x:.0f}"
    if ax < 1e6:
        return f"{x/1e3:.1f}k"
    return f"{x/1e6:.2f}M"


def pct_label(p):
    return f"{int(round(p * 100)):03d}pct"


def bold_min(values, fmt, lower_is_better=True):
    """Devuelve lista de strings con el mejor valor en **negrita** (markdown)."""
    arr = [v for v in values if v is not None]
    if not arr:
        return [fmt(v) for v in values]
    best = min(arr) if lower_is_better else max(arr)
    out = []
    for v in values:
        s = fmt(v) if v is not None else "—"
        if v is not None and v == best:
            s = f"**{s}**"
        out.append(s)
    return out


def savefig(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {path}")


# =========================================================================== #
# 1. CROSS-LINGUAL
# =========================================================================== #
def do_crosslingual(cl_dir: Path):
    comp = load_json(cl_dir / "comparison.json")
    res = comp["results"]
    ref = comp.get("reference", "exp1_baseline")
    langs = ["es", "en", "de", "fr", "it", "pt", "nl", "pl", "ru"]
    models = [m for m in ["exp1_baseline", "exp2_scanpath",
                          "exp3_fixprops_4", "exp7_random_scanpath"]
              if m in res]
    gaze_models = [m for m in models if m != ref]

    fig_dir = cl_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    loss = {m: {l: res[m][l]["mlm_loss"] for l in langs} for m in models}
    ppl = {m: {l: res[m][l]["perplexity"] for l in langs} for m in models}
    delta = {m: {l: loss[m][l] - loss[ref][l] for l in langs}
             for m in gaze_models}

    print("[cross-lingual]")

    # ---- Fig C1: heatmap Δloss (nats) vs ref --------------------------------
    mat = np.array([[delta[m][l] for l in langs] for m in gaze_models])
    vmax = float(np.max(np.abs(mat)))
    fig, ax = plt.subplots(figsize=(9, 3.2))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", norm=norm)
    ax.set_xticks(range(len(langs)))
    ax.set_xticklabels([LANG_NAMES[l] for l in langs])
    ax.set_yticks(range(len(gaze_models)))
    ax.set_yticklabels([lbl(m) for m in gaze_models])
    for i in range(len(gaze_models)):
        for j in range(len(langs)):
            ax.text(j, i, f"+{mat[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if mat[i, j] > vmax * 0.45 else "black")
    ax.set_title(f"Cross-lingual MLM · Δ loss (nats) vs {lbl(ref)}\n"
                 "(>0 = peor que el baseline sin gaze)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Δ MLM loss (nats)", fraction=0.025, pad=0.02)
    savefig(fig, fig_dir / "c1_delta_loss_heatmap.png")

    # ---- Fig C2: barras agrupadas loss absoluta (nats) ----------------------
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(langs))
    w = 0.8 / len(models)
    for k, m in enumerate(models):
        ax.bar(x + (k - (len(models) - 1) / 2) * w,
               [loss[m][l] for l in langs], width=w,
               color=col(m), label=lbl(m), edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([LANG_NAMES[l] for l in langs])
    ax.set_ylabel("MLM loss (nats)")
    ax.axhline(math.log(250000), ls=":", c="gray", lw=1)
    ax.set_title("Cross-lingual MLM loss por idioma y modelo\n"
                 "(el baseline sin gaze es el más bajo en todos los idiomas)")
    ax.legend(ncol=4, loc="upper left", fontsize=9)
    savefig(fig, fig_dir / "c2_abs_loss_bars.png")

    # ---- Fig C3: gaze real vs random (exp2 - exp7) --------------------------
    if "exp2_scanpath" in res and "exp7_random_scanpath" in res:
        diff = [loss["exp2_scanpath"][l] - loss["exp7_random_scanpath"][l]
                for l in langs]
        fig, ax = plt.subplots(figsize=(9, 3.6))
        colors = ["#d62728" if d > 0 else "#2ca02c" for d in diff]
        ax.bar(range(len(langs)), diff, color=colors, edgecolor="white")
        ax.axhline(0, c="black", lw=0.8)
        ax.set_xticks(range(len(langs)))
        ax.set_xticklabels([LANG_NAMES[l] for l in langs])
        ax.set_ylabel("Δ loss: exp2 − exp7 (nats)")
        ax.set_title("Gaze real vs. random en MLM cross-lingual\n"
                     "(>0 = gaze real peor que random; |Δ|<0.25 nats ⇒ indistinguibles)")
        savefig(fig, fig_dir / "c3_real_vs_random.png")

    # ---- Tablas -------------------------------------------------------------
    # T_C1: perplexity absoluta
    headers = ["Modelo"] + langs
    rows = []
    for m in models:
        name = f"{lbl(m)} (ref)" if m == ref else lbl(m)
        rows.append([name] + [humanize(ppl[m][l]) for l in langs])
    csv_rows = [[m] + [ppl[m][l] for l in langs] for m in models]

    # T_C2: Δloss vs ref
    rows_d = [[lbl(m)] + [f"+{delta[m][l]:.2f}" for l in langs]
              for m in gaze_models]
    csv_rows_d = [[m] + [delta[m][l] for l in langs] for m in gaze_models]

    # T_C3: resumen Δloss medio (es vs no-es)
    summ = []
    for m in gaze_models:
        es = delta[m]["es"]
        non_es = np.mean([delta[m][l] for l in langs if l != "es"])
        allm = np.mean([delta[m][l] for l in langs])
        summ.append([lbl(m), f"+{es:.2f}", f"+{non_es:.2f}", f"+{allm:.2f}"])

    md = ["# Cross-lingual MLM — tablas\n",
          f"Referencia para los Δ: **{lbl(ref)}** (mDeBERTa fine-tuneado con MLM "
          "estándar, sin gaze). 500 oraciones/idioma de Wikineural.\n",
          "## Perplexity absoluta por modelo × idioma\n",
          md_table(headers, rows),
          "\n> Las ppl absolutas son altísimas fuera del español porque el head "
          "MLM se entrenó sobre un corpus minúsculo (18 textos de literatura en "
          "español) y el encoder base es RTD. El Δ loss (nats) es la vista informativa.\n",
          "\n## Δ MLM loss (nats) vs baseline sin gaze\n",
          "(>0 = peor que el baseline)\n",
          md_table(headers, rows_d),
          "\n## Resumen: Δ loss medio por modelo\n",
          md_table(["Modelo", "Δ es", "Δ medio (no-es)", "Δ medio (9 idiomas)"], summ),
          "\n**Lectura**: el baseline sin gaze gana en todos los idiomas. exp2 "
          "(gaze real) ≈ exp3 ≈ exp7 (random): la penalización es la misma con gaze "
          "real o aleatorio ⇒ el deterioro viene de la rama gaze / presupuesto de "
          "entrenamiento, no de la información cognitiva. No hay prior cognitivo "
          "transferible al MLM cross-lingual.\n"]
    (fig_dir / "TABLAS.md").write_text("".join(md), encoding="utf-8")
    print(f"  ✓ {fig_dir / 'TABLAS.md'}")

    write_csv(fig_dir / "perplexity.csv", ["model"] + langs, csv_rows)
    write_csv(fig_dir / "delta_loss.csv", ["model"] + langs, csv_rows_d)
    print(f"  ✓ {fig_dir / 'perplexity.csv'}  /  delta_loss.csv")


# =========================================================================== #
# 2. SAMPLE EFFICIENCY
# =========================================================================== #
TASK_METRIC = {
    "paws_x": ("eval_accuracy", "Accuracy"),
    "intertass": ("eval_accuracy", "Accuracy"),
    "wikineural_es": ("eval_f1", "F1 (NER)"),
    "xquad": ("eval_f1", "F1 (QA)"),
}
TASK_TITLE = {
    "paws_x": "PAWS-X (paráfrasis)",
    "intertass": "InterTASS (sentimiento)",
    "wikineural_es": "WikiNeural-es (NER)",
    "xquad": "XQuAD (QA)",
}


def _curve(results, task, model, metric_key, pcts):
    xs, ys = [], []
    for p in pcts:
        m = results.get(task, {}).get(model, {}).get(pct_label(p))
        if m and metric_key in m:
            xs.append(p * 100)
            ys.append(m[metric_key])
    return xs, ys


def _dedupe(xs, ys):
    ox, oy = [], []
    for a, b in zip(xs, ys):
        if ox and ox[-1] == a:
            continue
        ox.append(a)
        oy.append(b)
    return ox, oy


def do_efficiency(ef_dir: Path):
    summ = load_json(ef_dir / "summary.json")
    res = summ["results"]
    pcts = summ["pcts"]
    tasks = summ["tasks"]
    models = summ["models"]
    fig_dir = ef_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    print("[efficiency]")

    # ---- Fig E1: curvas 2x2 (métrica primaria) ------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, task in zip(axes.ravel(), tasks):
        mkey, mname = TASK_METRIC[task]
        for m in models:
            xs, ys = _curve(res, task, m, mkey, pcts)
            if xs:
                ax.plot(xs, ys, marker=mrk(m), color=col(m), label=lbl(m),
                        lw=2, ms=6)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25, 100])
        ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.set_xlabel("% del train set (escala log)")
        ax.set_ylabel(mname)
        ax.set_title(TASK_TITLE[task])
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Sample efficiency: métrica primaria vs. tamaño del train set",
                 fontsize=14, fontweight="bold", y=1.0)
    fig.tight_layout()
    savefig(fig, fig_dir / "e1_curves_all_tasks.png")

    # ---- Fig E2: InterTASS focus (accuracy + f1_macro) ----------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, (mkey, mname) in zip(axes, [("eval_accuracy", "Accuracy"),
                                        ("eval_f1_macro", "F1-macro")]):
        for m in models:
            xs, ys = _curve(res, "intertass", m, mkey, pcts)
            if xs:
                ax.plot(xs, ys, marker=mrk(m), color=col(m), label=lbl(m),
                        lw=2.2, ms=7)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25, 100])
        ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
        ax.set_xlabel("% del train set (escala log)")
        ax.set_ylabel(mname)
        ax.set_title(f"InterTASS · {mname}")
        ax.legend(fontsize=9, loc="lower right")
    fig.suptitle("InterTASS — los modelos gaze-aware dominan en todo el rango",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    savefig(fig, fig_dir / "e2_intertass_focus.png")

    # ---- Fig E3: gaze gain en InterTASS (Δ vs exp1 y exp2−exp7) -------------
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    base = "exp1_baseline"
    for m in ["exp2_scanpath", "exp7_random_scanpath"]:
        xs, ys = _curve(res, "intertass", m, "eval_accuracy", pcts)
        _, yb = _curve(res, "intertass", base, "eval_accuracy", pcts)
        d = [a - b for a, b in zip(ys, yb)]
        ax.plot(xs, d, marker=mrk(m), color=col(m), lw=2.2, ms=7,
                label=f"{lbl(m)} − exp1")
    # real vs random
    xs2, y2 = _curve(res, "intertass", "exp2_scanpath", "eval_accuracy", pcts)
    _, y7 = _curve(res, "intertass", "exp7_random_scanpath", "eval_accuracy", pcts)
    ax.plot(xs2, [a - b for a, b in zip(y2, y7)], marker="*", color="black",
            lw=1.6, ms=10, ls="--", label="exp2 − exp7 (real − random)")
    ax.axhline(0, c="gray", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 25, 100])
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.set_xlabel("% del train set (escala log)")
    ax.set_ylabel("Δ accuracy")
    ax.set_title("InterTASS — ventaja del gaze sobre el baseline sin gaze\n"
                 "(exp2−exp7 > 0 en full data ⇒ el gaze real aporta sobre el random)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    savefig(fig, fig_dir / "e3_intertass_gaze_gain.png")

    # ---- Fig E4: dinámica de entrenamiento InterTASS @100pct ----------------
    have_curves = all((ef_dir / "intertass" / m / "100pct" / "curves.json").exists()
                      for m in models)
    if have_curves:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
        for m in models:
            c = load_json(ef_dir / "intertass" / m / "100pct" / "curves.json")
            ep_a = [p[0] for p in c["eval_accuracy"]]
            va = [p[1] for p in c["eval_accuracy"]]
            ep_a, va = _dedupe(ep_a, va)
            ep_l = [p[0] for p in c["eval_loss"]]
            vl = [p[1] for p in c["eval_loss"]]
            ep_l, vl = _dedupe(ep_l, vl)
            axes[0].plot(ep_a, va, marker=mrk(m), color=col(m), label=lbl(m), lw=2)
            axes[1].plot(ep_l, vl, marker=mrk(m), color=col(m), label=lbl(m), lw=2)
        axes[0].set_title("InterTASS @100% · eval accuracy vs época")
        axes[0].set_xlabel("época")
        axes[0].set_ylabel("eval accuracy")
        axes[0].legend(fontsize=8, loc="lower right")
        axes[1].set_title("InterTASS @100% · eval loss vs época")
        axes[1].set_xlabel("época")
        axes[1].set_ylabel("eval loss")
        axes[1].legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        savefig(fig, fig_dir / "e4_intertass_training_dynamics.png")

    # ---- Tablas por task ----------------------------------------------------
    md = ["# Sample efficiency — tablas\n",
          "Métrica primaria por task. Filas = % del train set, "
          "columnas = modelo. **Negrita** = mejor por fila.\n"]
    pct_names = [f"{int(round(p*100))}%" for p in pcts]
    for task in tasks:
        mkey, mname = TASK_METRIC[task]
        headers = ["%"] + [lbl(m) for m in models]
        rows = []
        csv_rows = []
        for p, pn in zip(pcts, pct_names):
            vals = [res[task][m].get(pct_label(p), {}).get(mkey) for m in models]
            cells = bold_min(vals, lambda v: f"{v:.3f}", lower_is_better=False)
            rows.append([pn] + cells)
            csv_rows.append([pn] + [v if v is not None else "" for v in vals])
        md.append(f"\n## {TASK_TITLE[task]} — {mname}\n")
        md.append(md_table(headers, rows))
        write_csv(fig_dir / f"eff_{task}.csv", ["pct"] + models, csv_rows)

    # InterTASS f1_macro extra
    headers = ["%"] + [lbl(m) for m in models]
    rows = []
    for p, pn in zip(pcts, pct_names):
        vals = [res["intertass"][m].get(pct_label(p), {}).get("eval_f1_macro")
                for m in models]
        rows.append([pn] + bold_min(vals, lambda v: f"{v:.3f}", lower_is_better=False))
    md.append("\n## InterTASS — F1-macro (métrica más apropiada para 3 clases)\n")
    md.append(md_table(headers, rows))

    md.append("\n**Lectura**: en InterTASS los modelos gaze-aware (exp2/exp7) "
              "dominan en todo el rango y escalan mejor; en full-data exp2 (gaze "
              "real) supera a exp7 (random) ⇒ inductive bias cognitivo. En PAWS-X "
              "el mDeBERTa base gana en full-data; en WikiNeural (NER) el "
              "fine-tuning con literatura daña la representación y el base domina "
              "en todo el rango; XQuAD satura cerca de chance (head lineal).\n")
    (fig_dir / "TABLAS.md").write_text("".join(md), encoding="utf-8")
    print(f"  ✓ {fig_dir / 'TABLAS.md'}  (+ CSVs por task)")


# =========================================================================== #
# 3. PROBING
# =========================================================================== #
def do_probing(pr_dir: Path):
    comp = load_json(pr_dir / "comparison.json")
    fig_dir = pr_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    print("[probing]")

    models = [m for m in ["mdeberta_base_original", "exp3_fixprops_4",
                          "exp5_balanced_loss", "exp6_fixprops4_balanced",
                          "exp7_random_scanpath"] if m in comp]
    targets = ["FFD", "FPRT", "TFD"]
    target_name = TARGET_NAME
    base = "mdeberta_base_original"
    n_layers = len(comp[base]["mse_by_layer"]["FFD"])
    layers = list(range(n_layers))  # 0 = embeddings

    # ---- Fig P1: MSE por capa (absoluto) ------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, t in zip(axes, targets):
        for m in models:
            ys = comp[m]["mse_by_layer"][t]
            ax.plot(layers, ys, marker=mrk(m), color=col(m), label=lbl(m),
                    lw=1.8, ms=5)
            bi = int(np.argmin(ys))
            ax.scatter([bi], [ys[bi]], s=140, facecolors="none",
                       edgecolors=col(m), linewidths=1.6, zorder=5)
        ax.set_xlabel("capa (0 = embeddings)")
        ax.set_ylabel("MSE (10-fold CV)")
        ax.set_title(f"{t} — {target_name[t]}")
        ax.set_xticks(layers[::2])
        if t == "FFD":
            ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Probing reading-time · MSE por capa "
                 "(○ = mejor capa por modelo). Curvas casi idénticas entre modelos.",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    savefig(fig, fig_dir / "p1_mse_by_layer.png")

    # ---- Fig P2: Δ MSE vs base original (zoom a las diferencias) ------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, t in zip(axes, targets):
        base_arr = np.array(comp[base]["mse_by_layer"][t])
        for m in models:
            if m == base:
                continue
            d = np.array(comp[m]["mse_by_layer"][t]) - base_arr
            ax.plot(layers, d, marker=mrk(m), color=col(m), label=lbl(m),
                    lw=1.8, ms=5)
        ax.axhline(0, c="#7f7f7f", lw=1.2, ls="--", label=lbl(base))
        ax.set_xlabel("capa (0 = embeddings)")
        ax.set_ylabel("Δ MSE vs mDeBERTa base")
        ax.set_title(f"{t} — {target_name[t]}")
        ax.set_xticks(layers[::2])
        if t == "FFD":
            ax.legend(fontsize=8, loc="best")
    fig.suptitle("Δ MSE vs. base original por capa "
                 "(<0 = mejor que el base). Diferencias del orden de ±0.1% del MSE.",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    savefig(fig, fig_dir / "p2_delta_mse_vs_base.png")

    # ---- Fig P3: barras del MSE mínimo (Δ% vs base) -------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, t in zip(axes, targets):
        base_min = min(comp[base]["mse_by_layer"][t])
        names, deltas, colors = [], [], []
        for m in models:
            mn = min(comp[m]["mse_by_layer"][t])
            names.append(lbl(m))
            deltas.append((mn - base_min) / base_min * 100)
            colors.append(col(m))
        ax.bar(range(len(models)), deltas, color=colors, edgecolor="white")
        ax.axhline(0, c="black", lw=0.8)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([n.split(" · ")[0] for n in names], rotation=30,
                           ha="right", fontsize=8)
        ax.set_ylabel("Δ MSE mínimo vs base (%)")
        ax.set_title(f"{t} — {target_name[t]}")
    fig.suptitle("MSE mínimo (mejor capa) relativo al base · diferencias <0.1%",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    savefig(fig, fig_dir / "p3_best_layer_delta.png")

    # ---- Tablas -------------------------------------------------------------
    # T_P1: mejor capa + MSE por modelo × target
    headers = ["Modelo"] + [f"{t} (capa, MSE)" for t in targets]
    rows = []
    csv_rows = []
    # para negrita: mejor (min) MSE por target entre modelos
    best_per_t = {}
    for t in targets:
        best_per_t[t] = min(min(comp[m]["mse_by_layer"][t]) for m in models)
    for m in models:
        cells = [lbl(m)]
        csv_row = [m]
        for t in targets:
            arr = comp[m]["mse_by_layer"][t]
            bi = int(np.argmin(arr))
            mn = arr[bi]
            s = f"L{bi:02d} = {mn:.2f}"
            if abs(mn - best_per_t[t]) < 1e-6:
                s = f"**{s}**"
            cells.append(s)
            csv_row.extend([bi, mn])
        rows.append(cells)
        csv_rows.append(csv_row)

    # T_P2: Δ% vs base
    headers2 = ["Modelo"] + [f"Δ% {t}" for t in targets]
    rows2 = []
    for m in models:
        cells = [lbl(m)]
        for t in targets:
            base_min = min(comp[base]["mse_by_layer"][t])
            mn = min(comp[m]["mse_by_layer"][t])
            d = (mn - base_min) / base_min * 100
            cells.append(f"{d:+.3f}%")
        rows2.append(cells)

    md = ["# Probing reading-time — tablas\n",
          "Ridge regression (α=1.0) sobre los embeddings de cada capa contra FFD, "
          "FPRT y TFD por palabra; 10-fold CV, ~93k observaciones. Capa 0 = "
          "embeddings; capas 1–12 = salidas de los bloques transformer.\n",
          "## Mejor capa y MSE mínimo por modelo × target\n",
          "(**negrita** = mejor MSE por target entre todos los modelos)\n",
          md_table(headers, rows),
          "\n## MSE mínimo relativo al base original\n",
          md_table(headers2, rows2),
          "\n**Lectura**: los MSE son prácticamente idénticos entre todos los "
          "modelos (diferencias <0.25% sobre ~13k de MSE). Las variantes "
          "*balanced loss* (exp5, exp6) son marginalmente las mejores — exp6 "
          "(fixprops4 balanced) gana en los tres targets —, algo por encima de "
          "exp3 (fix-props con loss estándar) y exp7 (random). Es coherente con "
          "el diseño del balanced loss (λ₀=0.1 + freeze warmup fuerza al encoder "
          "a aprender de las ramas cognitivas), pero la magnitud sigue siendo "
          "negligible: el fine-tuning con gaze **no** empuja información de "
          "reading-times al encoder de forma sustantiva — el aprendizaje queda "
          "mayormente en las heads auxiliares (GRU, fixprop_head). Resultado "
          "negativo pero defendible: limita la transferencia downstream del "
          "paradigma actual de gaze supervision.\n",
          "\n**Caveat**: dataset eye-tracked chico (2 textos: \"El almohadón de "
          "plumas\" + \"Wakefield\").\n"]
    (fig_dir / "TABLAS.md").write_text("".join(md), encoding="utf-8")
    print(f"  ✓ {fig_dir / 'TABLAS.md'}")
    write_csv(fig_dir / "best_layer.csv",
              ["model"] + [f"{t}_{x}" for t in targets for x in ("best_layer", "mse")],
              csv_rows)
    print(f"  ✓ {fig_dir / 'best_layer.csv'}")


def probing_comparison_subset(pr_dir: Path, only_models, suffix, subtitle):
    """Gráfico de comparación de probing (MSE por capa) para un subconjunto
    de modelos. No toca la versión completa (p1)."""
    comp = load_json(pr_dir / "comparison.json")
    fig_dir = pr_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    models = [m for m in only_models if m in comp]
    targets = ["FFD", "FPRT", "TFD"]
    n_layers = len(comp[models[0]]["mse_by_layer"]["FFD"])
    layers = list(range(n_layers))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, t in zip(axes, targets):
        for m in models:
            ys = comp[m]["mse_by_layer"][t]
            ax.plot(layers, ys, marker=mrk(m), color=col(m), label=lbl(m),
                    lw=2.0, ms=6)
            bi = int(np.argmin(ys))
            ax.scatter([bi], [ys[bi]], s=150, facecolors="none",
                       edgecolors=col(m), linewidths=1.8, zorder=5)
        ax.set_xlabel("capa (0 = embeddings)")
        ax.set_ylabel("MSE (10-fold CV)")
        ax.set_title(f"{t} — {TARGET_NAME[t]}")
        ax.set_xticks(layers[::2])
        if t == "FFD":
            ax.legend(fontsize=9, loc="upper right")
    fig.suptitle(f"Probing reading-time · MSE por capa (○ = mejor capa)\n{subtitle}",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    savefig(fig, fig_dir / f"p1_mse_by_layer_{suffix}.png")


# =========================================================================== #
# 4. BENCHMARK HEATMAP (v2, con exp7)
# =========================================================================== #
BENCH_PRIMARY = {
    "paws_x": ("eval_accuracy", "accuracy"),
    "xnli": ("eval_accuracy", "accuracy"),
    "intertass": ("eval_accuracy", "accuracy"),
    "sts17": ("eval_spearman", "spearman"),
    "mlqa": ("eval_f1", "f1"),
    "xquad": ("eval_f1", "f1"),
    "wikineural_es": ("eval_f1", "f1"),
}


def do_benchmark_heatmap(bench_dir: Path, out_path: Path):
    """Heatmap primary-metric por (task, model) desde result_benchmark_v2,
    colores normalizados por fila (0=peor, 1=mejor). Incluye exp7."""
    comp = load_json(bench_dir / "comparison.json")["results"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print("[benchmark heatmap]")

    tasks = [t for t in ["paws_x", "xnli", "intertass", "sts17",
                         "mlqa", "xquad", "wikineural_es"] if t in comp]
    models = ["mdeberta_original", "xlmr_original", "exp1_baseline",
              "exp2_scanpath", "exp3_fixprops_4", "exp4_fixprops_11",
              "exp5_balanced_loss", "exp6_fixprops4_balanced",
              "exp7_random_scanpath"]
    models = [m for m in models if any(m in comp[t] for t in tasks)]

    vals = np.full((len(tasks), len(models)), np.nan)
    for i, t in enumerate(tasks):
        mkey, _ = BENCH_PRIMARY[t]
        for j, m in enumerate(models):
            cell = comp[t].get(m)
            if cell and mkey in cell:
                vals[i, j] = cell[mkey]

    # normalización min-max por fila (mayor = mejor para todas las métricas)
    norm = np.zeros_like(vals)
    for i in range(len(tasks)):
        row = vals[i]
        lo, hi = np.nanmin(row), np.nanmax(row)
        norm[i] = (row - lo) / (hi - lo) if hi > lo else 0.5

    fig, ax = plt.subplots(figsize=(1.35 * len(models) + 3.5,
                                    0.95 * len(tasks) + 2.2))
    im = ax.imshow(norm, aspect="auto", cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=25, ha="right")
    ax.set_yticks(range(len(tasks)))
    ax.set_yticklabels([f"{t}\n({BENCH_PRIMARY[t][1]})" for t in tasks])
    for i in range(len(tasks)):
        for j in range(len(models)):
            if np.isnan(vals[i, j]):
                continue
            ax.text(j, i, f"{vals[i, j]:.3f}", ha="center", va="center",
                    fontsize=10,
                    color="white" if norm[i, j] > 0.55 else "black")
    ax.set_title("Benchmark — primary metric por (task, model) — "
                 "colores normalizados por fila")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="ranking relativo por fila (0=peor, 1=mejor)",
                 fraction=0.025, pad=0.02)
    savefig(fig, out_path)


# =========================================================================== #
def main():
    ap = argparse.ArgumentParser()
    default_root = Path(__file__).resolve().parents[2]
    ap.add_argument("--root", default=str(default_root),
                    help="Directorio que contiene result_crosslingual/efficiency/probing")
    args = ap.parse_args()
    root = Path(args.root)

    cl = root / "result_crosslingual"
    ef = root / "result_efficiency"
    pr = root / "result_probing"

    if (cl / "comparison.json").exists():
        do_crosslingual(cl)
    else:
        print(f"[skip] no existe {cl/'comparison.json'}")
    if (ef / "summary.json").exists():
        do_efficiency(ef)
    else:
        print(f"[skip] no existe {ef/'summary.json'}")
    if (pr / "comparison.json").exists():
        do_probing(pr)
        probing_comparison_subset(
            pr,
            ["mdeberta_base_original", "exp5_balanced_loss",
             "exp6_fixprops4_balanced"],
            suffix="base_exp5_exp6",
            subtitle="Subset: mDeBERTa base · exp5 (balanced loss) · "
                     "exp6 (fixprops balanced)")
        probing_comparison_subset(
            pr,
            ["mdeberta_base_original", "exp6_fixprops4_balanced",
             "exp7_random_scanpath"],
            suffix="base_exp6_exp7",
            subtitle="Subset: mDeBERTa base · exp6 (fixprops balanced) · "
                     "exp7 (gaze random)")
        probing_comparison_subset(
            pr,
            ["exp3_fixprops_4", "exp5_balanced_loss",
             "exp6_fixprops4_balanced"],
            suffix="exp3_exp5_exp6",
            subtitle="Subset: exp3 (fix-props) · exp5 (balanced loss) · "
                     "exp6 (fixprops balanced)")
    else:
        print(f"[skip] no existe {pr/'comparison.json'}")

    # Preferir la corrida v3 (todos los exp, últimos checkpoints) si existe
    fig_out_dir = Path(__file__).resolve().parents[1] / "result" / "figures"
    if (root / "result_benchmark_v3" / "comparison.json").exists():
        do_benchmark_heatmap(root / "result_benchmark_v3",
                             fig_out_dir / "benchmark_comparison_all_exps.png")
    elif (root / "result_benchmark_v2" / "comparison.json").exists():
        do_benchmark_heatmap(root / "result_benchmark_v2",
                             fig_out_dir / "benchmark_comparison_v2_with_exp7.png")
    else:
        print("[skip] no hay result_benchmark_v3 ni v2")

    print("\nListo.")


if __name__ == "__main__":
    main()
