"""Sample efficiency curves: por cada (modelo, task), entrenar la cabeza con
subsets crecientes del train set y registrar metric vs N.

Si los modelos gaze-aware dominan en regimes de baja data y convergen al
baseline en full data, los priors cognitivos están actuando como inductive
bias / regularizer.

Estructura de salida:
  result_efficiency/
    {task}/
      {model_alias}/
        {pct_label}/   # e.g. 010pct
          metrics.json
          predictions.json (opcional)
    curves.png
    summary.json

Por defecto solo corre los 3 modelos top (exp1_baseline, exp2_scanpath,
exp7_random_scanpath) para acotar costo (3 modelos × 7 tasks × 6 pcts ≈ 126
runs, cada uno ~5-15 min en GPU).
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gaze_mlm.benchmark.datasets import TASKS
from gaze_mlm.benchmark.heads import BASE_MODEL_NAME
from gaze_mlm.benchmark.run_one import train_one

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


DEFAULT_PCTS = (0.01, 0.05, 0.10, 0.25, 0.50, 1.00)
DEFAULT_MODELS_FOR_EFFICIENCY = [
    ("mdeberta_original", BASE_MODEL_NAME),
    ("exp1_baseline", "result/exp1_baseline"),
    ("exp2_scanpath", "result/exp2_scanpath"),
    ("exp7_random_scanpath", "result/exp7_random_scanpath"),
]
DEFAULT_TASKS = ("paws_x", "xnli", "intertass", "sts17",
                 "xquad", "wikineural_es")


def pct_label(p: float) -> str:
    """0.01 → '001pct', 1.0 → '100pct'."""
    return f"{int(round(p * 100)):03d}pct"


def run_sample_efficiency(
    output_dir: str = "result_efficiency",
    models=None,
    tasks=None,
    pcts=None,
    num_epochs: int = 5,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 13,
    train_subset_seed: int = 13,
) -> dict:
    models = list(models or DEFAULT_MODELS_FOR_EFFICIENCY)
    tasks = list(tasks or DEFAULT_TASKS)
    pcts = list(pcts or DEFAULT_PCTS)

    os.makedirs(output_dir, exist_ok=True)
    results: dict = {}
    failures: dict = {}

    for task_name in tasks:
        if task_name not in TASKS:
            logger.warning(f"task {task_name} no existe en TASKS, skip")
            continue
        results[task_name] = {}
        for alias, model_dir in models:
            results[task_name][alias] = {}
            for p in pcts:
                pl = pct_label(p)
                out = os.path.join(output_dir, task_name, alias, pl)
                m_path = os.path.join(out, "metrics.json")
                if os.path.isfile(m_path):
                    logger.info(f"  [skip] {task_name}/{alias}/{pl} ya existe")
                    with open(m_path) as f:
                        results[task_name][alias][pl] = json.load(f)
                    continue

                if model_dir != BASE_MODEL_NAME and not os.path.isdir(model_dir):
                    failures.setdefault(task_name, {}).setdefault(alias, {})[pl] = "model_missing"
                    continue

                logger.info(f"━━ {task_name} × {alias} × {pl} ━━")
                try:
                    m = train_one(
                        model_dir_or_name=model_dir,
                        task_name=task_name,
                        output_dir=out,
                        num_epochs=num_epochs,
                        batch_size=batch_size,
                        learning_rate=learning_rate,
                        seed=seed,
                        train_subset_pct=p,
                        train_subset_seed=train_subset_seed,
                    )
                    results[task_name][alias][pl] = m
                except Exception as e:
                    msg = f"{type(e).__name__}: {str(e)[:200]}"
                    logger.error(f"  FAILED — {msg}")
                    failures.setdefault(task_name, {}).setdefault(alias, {})[pl] = msg

    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"results": results, "failures": failures,
                   "pcts": pcts, "tasks": tasks, "models": [a for a, _ in models]},
                  f, indent=2)
    logger.info(f"saved {summary_path}")

    _plot_curves(results, pcts, [a for a, _ in models], tasks,
                 os.path.join(output_dir, "curves.png"))
    return {"results": results, "failures": failures}


def _plot_curves(results: dict, pcts: list, model_aliases: list,
                 tasks: list, output_path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    valid_tasks = [t for t in tasks if t in results]
    n = len(valid_tasks)
    if n == 0:
        return
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows),
                              squeeze=False)
    for i, task in enumerate(valid_tasks):
        ax = axes[i // ncols][i % ncols]
        spec = TASKS[task]
        pkey = f"eval_{spec.primary_metric}"
        for alias in model_aliases:
            xs, ys = [], []
            for p in pcts:
                pl = pct_label(p)
                m = results.get(task, {}).get(alias, {}).get(pl)
                if m is None or pkey not in m:
                    continue
                xs.append(p)
                ys.append(m[pkey])
            if xs:
                ax.plot(xs, ys, marker="o", label=alias)
        ax.set_xscale("log")
        ax.set_xlabel("% of train set")
        ax.set_ylabel(spec.primary_metric)
        ax.set_title(f"{task} (primary={spec.primary_metric})")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    # Esconder ejes extras
    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output_dir", default="result_efficiency")
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--pcts", nargs="+", type=float, default=None)
    ap.add_argument("--num_epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--learning_rate", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--train_subset_seed", type=int, default=13)
    args = ap.parse_args()

    run_sample_efficiency(
        output_dir=args.output_dir,
        tasks=args.tasks,
        pcts=args.pcts,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        train_subset_seed=args.train_subset_seed,
    )


if __name__ == "__main__":
    main()
