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
    """Pull (epoch, loss) pairs out of the HF Trainer log history."""
    train_points = []   # (epoch, total_loss)
    train_mlm_std = []  # (epoch, loss_mlm_standard)
    train_mlm_sp = []   # (epoch, loss_mlm_scanpath)
    train_fixprops = [] # (epoch, loss_fixprops)
    val_points = []     # (epoch, eval_loss)

    for entry in log_history:
        epoch = entry.get("epoch")
        if epoch is None:
            continue
        if "eval_loss" in entry:
            val_points.append((epoch, entry["eval_loss"]))
        elif "loss" in entry:
            train_points.append((epoch, entry["loss"]))
            if "loss_mlm_standard" in entry:
                train_mlm_std.append((epoch, entry["loss_mlm_standard"]))
            if "loss_mlm_scanpath" in entry:
                train_mlm_sp.append((epoch, entry["loss_mlm_scanpath"]))
            if "loss_fixprops" in entry:
                train_fixprops.append((epoch, entry["loss_fixprops"]))

    return {
        "train": train_points,
        "val": val_points,
        "train_mlm_std": train_mlm_std,
        "train_mlm_sp": train_mlm_sp,
        "train_fixprops": train_fixprops,
    }


def _plot_curves(curves: dict, output_path: str) -> None:
    """Train vs val loss across epochs (log scale)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Panel 1: total train vs val
    ax = axes[0]
    if curves["train"]:
        xs, ys = zip(*curves["train"])
        ax.plot(xs, ys, label="Train (total)", marker="o", markersize=3, linewidth=1.5)
    if curves["val"]:
        xs, ys = zip(*curves["val"])
        ax.plot(xs, ys, label="Validation", marker="s", markersize=5, linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training / Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")

    # Panel 2: componentes de pérdida (solo en train)
    ax = axes[1]
    has_components = False
    for name, key in (("MLM standard", "train_mlm_std"),
                      ("MLM scanpath", "train_mlm_sp"),
                      ("Fixation properties", "train_fixprops")):
        if curves[key]:
            xs, ys = zip(*curves[key])
            ax.plot(xs, ys, label=name, marker="o", markersize=3, linewidth=1.5)
            has_components = True
    if has_components:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Component Losses (train)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale("log")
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

    # 1) Plot
    plot_path = os.path.join(output_dir, "training_curves.png")
    _plot_curves(curves, plot_path)

    # 2) Raw curves as JSON (para graficar después si querés)
    curves_path = os.path.join(output_dir, "curves.json")
    with open(curves_path, "w", encoding="utf-8") as f:
        json.dump(curves, f, indent=2)

    # 3) Summary legible
    summary_path = os.path.join(output_dir, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("=" * 72 + "\n")
        f.write(" Gaze-Supervised MLM — Training Summary\n")
        f.write("=" * 72 + "\n")
        f.write(f"Generated: {datetime.now().isoformat(timespec='seconds')}\n\n")

        # Config
        f.write("── Config ──\n")
        for k, v in asdict(cfg).items():
            f.write(f"  {k}: {v}\n")
        f.write("\n")

        # Train metrics
        f.write("── Train metrics ──\n")
        for k, v in train_metrics.items():
            f.write(f"  {k}: {v}\n")
        f.write("\n")

        # Val metrics (con el best model ya cargado)
        f.write("── Validation metrics (best model) ──\n")
        for k, v in val_metrics.items():
            f.write(f"  {k}: {v}\n")
        f.write("\n")

        # Test metrics (opcional)
        if test_metrics is not None:
            f.write("── Test metrics (best model) ──\n")
            for k, v in test_metrics.items():
                f.write(f"  {k}: {v}\n")
            f.write("\n")

        # Best checkpoint
        f.write("── Best checkpoint ──\n")
        best_metric = trainer.state.best_metric
        best_ckpt = trainer.state.best_model_checkpoint
        f.write(f"  metric_for_best_model: {trainer.args.metric_for_best_model}\n")
        f.write(f"  best_metric_value:     {best_metric}\n")
        f.write(f"  best_checkpoint_path:  {best_ckpt}\n")
        f.write(f"  (saved to output_dir via load_best_model_at_end=True)\n")
        f.write("\n")

        f.write("── Artifacts ──\n")
        f.write(f"  {plot_path}\n")
        f.write(f"  {curves_path}\n")
        f.write(f"  {summary_path}\n")
        f.write(f"  model weights: {output_dir}/model.safetensors (best)\n")
