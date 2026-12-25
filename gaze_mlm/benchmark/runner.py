"""Orquesta los 5 modelos × 5 datasets, agrega resultados y genera reportes."""
import json
import logging
import os
import traceback
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gaze_mlm.benchmark.datasets import TASKS
from gaze_mlm.benchmark.heads import BASE_MODEL_NAME
from gaze_mlm.benchmark.run_one import train_one

logger = logging.getLogger(__name__)


# Modelos por defecto: el base + los 4 experimentos
# `exp1_baseline_OLD_5ep` es el modelo previo (5 epochs MLM), conservado
# para comparación contra el reentreno a 100 epochs (`exp1_baseline`).
DEFAULT_MODELS = [
    ("mdeberta_original", BASE_MODEL_NAME),
    ("exp1_baseline", "result/exp1_baseline"),
    ("exp1_baseline_OLD_5ep", "result/exp1_baseline_OLD_5ep"),
    ("exp2_scanpath", "result/exp2_scanpath"),
    ("exp3_fixprops_4", "result/exp3_fixprops_4"),
    ("exp4_fixprops_11", "result/exp4_fixprops_11"),
    ("exp5_balanced_loss", "result/exp5_balanced_loss"),
    ("exp6_fixprops4_balanced", "result/exp6_fixprops4_balanced"),
]


# mlqa/xquad retiradas 2026-09-01: con cabeza lineal saturan en 5-11% F1 y no
# discriminan entre modelos. Loaders y FrozenEncoderSpanQA siguen disponibles;
# se pueden correr a mano con --tasks mlqa xquad. Ver archive_qa_tasks/README.md.
DEFAULT_TASKS = ("paws_x", "xnli", "intertass", "sts17", "wikineural_es")


def run_benchmark(
    output_dir: str = "result_benchmark",
    models: Optional[list] = None,
    tasks: Optional[list] = None,
    num_epochs: int = 5,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 13,
) -> dict:
    """Loop completo: cada (modelo, task) → train_one(...) → métricas.

    Tolerante a fallos: si un par falla (ej. dataset no descargable), loggea
    el error y continúa con los demás. Outputs van a output_dir/<task>/<model>/.
    """
    models = models or DEFAULT_MODELS
    tasks = list(tasks or DEFAULT_TASKS)

    os.makedirs(output_dir, exist_ok=True)

    results: dict = {}
    failures: dict = {}

    for task_name in tasks:
        if task_name not in TASKS:
            logger.warning(f"task '{task_name}' no existe en TASKS, skip")
            continue
        results[task_name] = {}
        for model_alias, model_dir in models:
            run_dir = os.path.join(output_dir, task_name, model_alias)
            ckpt_metrics = os.path.join(run_dir, "metrics.json")

            # Idempotencia: si ya existe metrics.json, reusamos
            if os.path.isfile(ckpt_metrics):
                logger.info(f"[skip] {task_name}/{model_alias} → ya existe metrics.json")
                with open(ckpt_metrics) as f:
                    results[task_name][model_alias] = json.load(f)
                continue

            logger.info(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
            logger.info(f" {task_name} × {model_alias}")
            logger.info(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")

            if model_dir != BASE_MODEL_NAME and not os.path.isdir(model_dir):
                msg = f"  [skip] {model_dir} no existe"
                logger.warning(msg)
                failures.setdefault(task_name, {})[model_alias] = "model_missing"
                continue

            try:
                m = train_one(
                    model_dir_or_name=model_dir,
                    task_name=task_name,
                    output_dir=run_dir,
                    num_epochs=num_epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    seed=seed,
                )
                results[task_name][model_alias] = m
            except Exception as e:
                err_msg = f"{type(e).__name__}: {str(e)[:200]}"
                logger.error(f"  FAILED — {err_msg}")
                logger.error(traceback.format_exc())
                failures.setdefault(task_name, {})[model_alias] = err_msg

    # ── Guardar comparativa ────────────────────────────────────────────
    _write_comparison(results, failures, output_dir, models, tasks)
    return {"results": results, "failures": failures}


def _write_comparison(
    results: dict,
    failures: dict,
    output_dir: str,
    models: list,
    tasks: list,
) -> None:
    """Escribe comparison.{json, txt, png}."""
    json_path = os.path.join(output_dir, "comparison.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"results": results, "failures": failures}, f, indent=2)
    logger.info(f"Saved {json_path}")

    # Tabla legible
    txt_path = os.path.join(output_dir, "comparison.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 100 + "\n")
        f.write(" Benchmark — Linear-probing-style classification (encoder frozen, 2 hidden layers)\n")
        f.write("=" * 100 + "\n\n")

        for task_name in tasks:
            spec = TASKS.get(task_name)
            if spec is None:
                continue
            f.write(f"── {task_name} ({spec.task_type}, primary={spec.primary_metric}) ──\n")
            metric_keys = [f"eval_{m}" for m in spec.metrics]
            header = f"  {'Model':<22}" + "".join(f"{k.replace('eval_', ''):>14}" for k in metric_keys) + "\n"
            f.write(header)
            f.write("  " + "-" * (22 + 14 * len(metric_keys)) + "\n")

            row_data = []
            for model_alias, _ in models:
                m = results.get(task_name, {}).get(model_alias)
                if m is None:
                    fail_reason = failures.get(task_name, {}).get(model_alias, "missing")
                    line = f"  {model_alias:<22}" + f"{'(' + fail_reason[:12] + ')':>{14 * len(metric_keys)}}"
                    f.write(line + "\n")
                    continue
                vals = [m.get(k, float('nan')) for k in metric_keys]
                row_data.append((model_alias, vals))
                f.write(f"  {model_alias:<22}" + "".join(f"{v:>14.4f}" for v in vals) + "\n")

            # Mejor por primary metric
            primary_key = f"eval_{spec.primary_metric}"
            best = None
            best_val = -float('inf')
            for alias, vals in row_data:
                idx = metric_keys.index(primary_key) if primary_key in metric_keys else 0
                v = vals[idx]
                if isinstance(v, float) and not np.isnan(v) and v > best_val:
                    best_val = v
                    best = alias
            if best:
                f.write(f"  → best ({spec.primary_metric}): {best} ({best_val:.4f})\n")
            f.write("\n")

        if failures:
            f.write("\n── Fallas ──\n")
            for task_name, failed in failures.items():
                for model_alias, reason in failed.items():
                    f.write(f"  {task_name} × {model_alias}: {reason}\n")

    logger.info(f"Saved {txt_path}")

    # Heatmap (solo primary metric por task)
    png_path = os.path.join(output_dir, "comparison.png")
    _plot_heatmap(results, models, tasks, png_path)
    logger.info(f"Saved {png_path}")


def _plot_heatmap(
    results: dict,
    models: list,
    tasks: list,
    output_path: str,
) -> None:
    """Heatmap de la primary metric por (task, model)."""
    valid_tasks = [t for t in tasks if t in TASKS]
    model_aliases = [a for a, _ in models]

    matrix = np.full((len(valid_tasks), len(model_aliases)), np.nan)
    for i, t in enumerate(valid_tasks):
        spec = TASKS[t]
        primary_key = f"eval_{spec.primary_metric}"
        for j, alias in enumerate(model_aliases):
            m = results.get(t, {}).get(alias)
            if m and primary_key in m:
                matrix[i, j] = m[primary_key]

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(model_aliases)))
    ax.set_xticklabels(model_aliases, rotation=30, ha="right")
    ax.set_yticks(range(len(valid_tasks)))
    ax.set_yticklabels([f"{t}\n({TASKS[t].primary_metric})" for t in valid_tasks])
    for i in range(len(valid_tasks)):
        for j in range(len(model_aliases)):
            v = matrix[i, j]
            if np.isnan(v):
                ax.text(j, i, "—", ha="center", va="center", color="white", fontsize=11)
            else:
                ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                        color="white" if v < 0.5 else "black", fontsize=10)
    fig.colorbar(im, ax=ax, label="primary metric")
    ax.set_title("Benchmark — primary metric por (task, model)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
