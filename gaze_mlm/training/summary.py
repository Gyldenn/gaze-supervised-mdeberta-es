"""Post-training summary: loss curves + summary.txt + best-model info.

At the end of training `write_training_summary` extracts the per-epoch train/val
losses from `trainer.state.log_history`, plots them, and writes a human-readable
summary.txt with config + final metrics + best-checkpoint info.
"""
import json
import os
from dataclasses import asdict
from datetime import datetime
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt


def _extract_curves(log_history: list) -> dict:
    """Pull (epoch, loss) pairs out of the HF Trainer log history.

    Devuelve curvas separadas para train y eval, y para cada módulo
    (standard / scanpath / fixprops) cuando esté disponible.

    Modo nuevo (log_train_eval=True, eval_dataset como dict): el log_history
    contiene `eval_val_loss` y `eval_train_loss` (1 punto por epoch, mismos
    pesos, alineados). Las curvas se construyen desde ahí.

    Modo legacy: si solo hay `eval_loss` (val) y `loss` (train running average),
    se usan esos. La curva de train queda sesgada (promedio acumulado del
    epoch, no eval con pesos finales).
    """
    curves = {
        "train":           [],
        "val":             [],
        "train_mlm_std":   [],
        "train_mlm_sp":    [],
        "train_fixprops":  [],
        "eval_mlm_std":    [],
        "eval_mlm_sp":     [],
        "eval_fixprops":   [],
        "eval_probe":      [],
    }

    has_dict_eval = any("eval_val_loss" in e or "eval_train_loss" in e for e in log_history)

    for entry in log_history:
        epoch = entry.get("epoch")
        if epoch is None:
            continue

        if has_dict_eval:
            # Modo dict: keys son eval_val_* y eval_train_*.
            if "eval_val_loss" in entry:
                curves["val"].append((epoch, entry["eval_val_loss"]))
                if "eval_val_loss_mlm_standard" in entry:
                    curves["eval_mlm_std"].append((epoch, entry["eval_val_loss_mlm_standard"]))
                if "eval_val_loss_mlm_scanpath" in entry:
                    curves["eval_mlm_sp"].append((epoch, entry["eval_val_loss_mlm_scanpath"]))
                if "eval_val_loss_fixprops" in entry:
                    curves["eval_fixprops"].append((epoch, entry["eval_val_loss_fixprops"]))
                if "eval_val_probe_score" in entry:
                    curves["eval_probe"].append((epoch, entry["eval_val_probe_score"]))
            if "eval_train_loss" in entry:
                curves["train"].append((epoch, entry["eval_train_loss"]))
                if "eval_train_loss_mlm_standard" in entry:
                    curves["train_mlm_std"].append((epoch, entry["eval_train_loss_mlm_standard"]))
                if "eval_train_loss_mlm_scanpath" in entry:
                    curves["train_mlm_sp"].append((epoch, entry["eval_train_loss_mlm_scanpath"]))
                if "eval_train_loss_fixprops" in entry:
                    curves["train_fixprops"].append((epoch, entry["eval_train_loss_fixprops"]))
        else:
            # Modo legacy: eval_loss = val; loss = train running avg.
            if "eval_loss" in entry:
                curves["val"].append((epoch, entry["eval_loss"]))
                if "eval_loss_mlm_standard" in entry:
                    curves["eval_mlm_std"].append((epoch, entry["eval_loss_mlm_standard"]))
                if "eval_loss_mlm_scanpath" in entry:
                    curves["eval_mlm_sp"].append((epoch, entry["eval_loss_mlm_scanpath"]))
                if "eval_loss_fixprops" in entry:
                    curves["eval_fixprops"].append((epoch, entry["eval_loss_fixprops"]))
                if "eval_probe_score" in entry:
                    curves["eval_probe"].append((epoch, entry["eval_probe_score"]))
            elif "loss" in entry:
                curves["train"].append((epoch, entry["loss"]))
                if "loss_mlm_standard" in entry:
                    curves["train_mlm_std"].append((epoch, entry["loss_mlm_standard"]))
                if "loss_mlm_scanpath" in entry:
                    curves["train_mlm_sp"].append((epoch, entry["loss_mlm_scanpath"]))
                if "loss_fixprops" in entry:
                    curves["train_fixprops"].append((epoch, entry["loss_fixprops"]))

    return curves


def _drop_nan(points: list) -> tuple:
    """Devuelve (xs, ys) con los pares (epoch, loss) donde loss es finito.

    Filtrar NaN antes de pasar a ax.plot hace que la línea conecte los puntos
    válidos saltando los NaN — evita los 'huecos' visuales que aparecen cuando
    una loss intermedia explotó momentáneamente (común con `L_mlm_scanpath`
    cuando hay un batch con scanpath_lengths=0 o similar).
    """
    if not points:
        return (), ()
    pairs = [(x, y) for x, y in points if y == y]  # y == y descarta NaN
    if not pairs:
        return (), ()
    xs, ys = zip(*pairs)
    return xs, ys


def _plot_curves(curves: dict, output_path: str) -> None:
    """Train/val total + per-component losses, todas en el mismo plot-set."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ax = axes[0, 0]
    xs, ys = _drop_nan(curves["train"])
    if xs:
        ax.plot(xs, ys, label="Train (total)", marker="o", markersize=3, linewidth=1.5)
    xs, ys = _drop_nan(curves["val"])
    if xs:
        ax.plot(xs, ys, label="Validation (total)", marker="s", markersize=5, linewidth=2)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title("Total Train vs Validation (loss compuesta)")
    ax.legend(loc="upper right"); ax.grid(True, alpha=0.3); ax.set_yscale("log")

    # Probe accuracy (criterio de selección de best model) en eje gemelo:
    # permite ver si la loss MLM y la calidad downstream divergen.
    xs, ys = _drop_nan(curves["eval_probe"])
    if xs:
        ax2 = ax.twinx()
        ax2.plot(xs, ys, label="Probe accuracy (selección)", color="tab:red",
                 marker="^", markersize=5, linewidth=1.8)
        ax2.set_ylabel("Probe accuracy", color="tab:red")
        ax2.tick_params(axis="y", labelcolor="tab:red")
        ax2.legend(loc="lower right")

    ax = axes[0, 1]
    plotted = False
    xs, ys = _drop_nan(curves["train_mlm_std"])
    if xs:
        ax.plot(xs, ys, label="Train", marker="o", markersize=3, linewidth=1.5)
        plotted = True
    xs, ys = _drop_nan(curves["eval_mlm_std"])
    if xs:
        ax.plot(xs, ys, label="Eval", marker="s", markersize=5, linewidth=2)
        plotted = True
    if plotted:
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.set_title("L_mlm_standard"); ax.legend()
        ax.grid(True, alpha=0.3); ax.set_yscale("log")
    else:
        ax.axis("off")

    ax = axes[1, 0]
    plotted = False
    xs, ys = _drop_nan(curves["train_mlm_sp"])
    if xs:
        ax.plot(xs, ys, label="Train", marker="o", markersize=3, linewidth=1.5)
        plotted = True
    xs, ys = _drop_nan(curves["eval_mlm_sp"])
    if xs:
        ax.plot(xs, ys, label="Eval", marker="s", markersize=5, linewidth=2)
        plotted = True
    if plotted:
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.set_title("L_mlm_scanpath"); ax.legend()
        ax.grid(True, alpha=0.3); ax.set_yscale("log")
    else:
        ax.axis("off")

    ax = axes[1, 1]
    plotted = False
    xs, ys = _drop_nan(curves["train_fixprops"])
    if xs:
        ax.plot(xs, ys, label="Train", marker="o", markersize=3, linewidth=1.5)
        plotted = True
    xs, ys = _drop_nan(curves["eval_fixprops"])
    if xs:
        ax.plot(xs, ys, label="Eval", marker="s", markersize=5, linewidth=2)
        plotted = True
    if plotted:
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.set_title("L_fixprops"); ax.legend()
        ax.grid(True, alpha=0.3); ax.set_yscale("log")
    else:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def write_training_summary(
    output_dir: str,
    cfg,
    trainer,
    train_metrics: dict,
    val_metrics: dict,
    test_metrics: Optional[dict] = None,
) -> None:
    """Produce training_curves.png, summary.txt and curves.json in output_dir.

    The best model is already saved by the trainer (load_best_model_at_end=True
    saves it to output_dir after training). This function just records metadata
    pointing to it.
    """
    os.makedirs(output_dir, exist_ok=True)

    curves = _extract_curves(trainer.state.log_history)

    plot_path = os.path.join(output_dir, "training_curves.png")
    _plot_curves(curves, plot_path)

    curves_path = os.path.join(output_dir, "curves.json")
    with open(curves_path, "w", encoding="utf-8") as f:
        json.dump(curves, f, indent=2)

    summary_path = os.path.join(output_dir, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("=" * 72 + "\n")
        f.write(" Gaze-Supervised MLM — Training Summary\n")
        f.write("=" * 72 + "\n")
        f.write(f"Generated: {datetime.now().isoformat(timespec='seconds')}\n\n")

        f.write("── Config ──\n")
        for k, v in asdict(cfg).items():
            f.write(f"  {k}: {v}\n")
        f.write("\n")

        f.write("── Train metrics ──\n")
        for k, v in train_metrics.items():
            f.write(f"  {k}: {v}\n")
        f.write("\n")

        f.write("── Validation metrics (best model) ──\n")
        for k, v in val_metrics.items():
            f.write(f"  {k}: {v}\n")
        f.write("\n")

        if test_metrics is not None:
            f.write("── Test metrics (best model) ──\n")
            for k, v in test_metrics.items():
                f.write(f"  {k}: {v}\n")
            f.write("\n")

        f.write("── Best checkpoint ──\n")
        best_metric = trainer.state.best_metric
        best_ckpt = trainer.state.best_model_checkpoint
        f.write(f"  metric_for_best_model: {trainer.args.metric_for_best_model}\n")
        f.write(f"  best_metric_value:     {best_metric}\n")
        f.write(f"  best_checkpoint_path:  {best_ckpt}\n")
        if trainer.args.load_best_model_at_end and best_ckpt:
            f.write(f"  (pesos guardados: mejor checkpoint, load_best_model_at_end=True)\n")
        else:
            f.write(f"  (pesos guardados: último paso de entrenamiento)\n")
        f.write("\n")

        f.write("── Artifacts ──\n")
        f.write(f"  {plot_path}\n")
        f.write(f"  {curves_path}\n")
        f.write(f"  {summary_path}\n")
        f.write(f"  model weights: {output_dir}/model.safetensors (best)\n\n")

        # Aviso interpretativo de las métricas de eval.
        f.write("── Interpretación de las métricas de eval ──\n")
        f.write(
            "  Split por texto entero: train, val y test contienen archivos\n"
            "  COMPLETAMENTE DISJUNTOS. eval_loss y eval_perplexity miden\n"
            "  generalización honesta a textos no vistos durante training.\n\n"
            "  eval_loss      = loss compuesta (suma ponderada de los componentes\n"
            "                   activos: L_mlm_std + λ₁·L_scanpath + λ₂·L_fixprops).\n"
            "                   Métrica principal: usada para early stopping y\n"
            "                   best checkpoint.\n"
            "  eval_perplexity= exp(eval_loss_mlm_standard). Solo del componente\n"
            "                   estándar — la única perplexity con interpretación\n"
            "                   teórica. Diagnóstica, no usada para best checkpoint.\n"
            "  eval_loss_mlm_*= componentes individuales sin ponderar por λ.\n"
        )
