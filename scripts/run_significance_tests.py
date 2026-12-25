"""Corre paired bootstrap + Cohen's d sobre todos los pares (modelo, task)
del benchmark, contra una referencia (default: exp1_baseline).

Asume que cada `result_benchmark/{task}/{model}/predictions.json` existe (lo
genera el `train_one(...)` actualizado).

Salida:
  result_benchmark/significance/{task}.{json,md}
  result_benchmark/significance/comparison.md  (tabla resumen)
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gaze_mlm.benchmark.datasets import TASKS
from gaze_mlm.evaluation.significance import (
    paired_bootstrap, cohens_d,
    per_sample_correct, per_sample_squared_error,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def load_predictions(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_metric_fn(task_type: str, primary_metric: str):
    """Devuelve metric_fn(y_true, preds) compatible con bootstrap."""
    if task_type == "classification":
        if primary_metric == "accuracy":
            return lambda y, p: accuracy_score(y, p)
        elif primary_metric == "f1_binary":
            return lambda y, p: f1_score(y, p, average="binary")
        elif primary_metric == "f1_macro":
            return lambda y, p: f1_score(y, p, average="macro")
        else:
            raise ValueError(f"primary_metric desconocido para clasif: {primary_metric}")
    if task_type == "regression":
        # Spearman: queremos maximizar correlación → mayor mejor
        from scipy.stats import spearmanr
        return lambda y, p: float(spearmanr(np.asarray(p), np.asarray(y))[0])
    if task_type == "token_tagging":
        # predictions.json de token_tagging son flat (1 fila por token con
        # label != -100). Usamos accuracy de token como métrica para bootstrap
        # (proxy razonable cuando la mayoría son "O" pero el orden es estable).
        return lambda y, p: accuracy_score(y, p)
    if task_type == "span_qa":
        # F1 a nivel de posición — usamos overlap simple
        def f1_pos(y, p):
            # y, p: arrays con shape (N, 2) → [start, end]
            ys, ye = y[:, 0], y[:, 1]
            ps, pe = p[:, 0], p[:, 1]
            total = 0.0
            for i in range(len(y)):
                gold = set(range(min(ys[i], ye[i]), max(ys[i], ye[i]) + 1))
                pred = set(range(min(ps[i], pe[i]), max(ps[i], pe[i]) + 1))
                if not gold or not pred:
                    continue
                common = len(gold & pred)
                if common == 0:
                    continue
                prec = common / len(pred)
                rec = common / len(gold)
                total += 2 * prec * rec / (prec + rec)
            return total / max(len(y), 1)
        return f1_pos
    raise ValueError(f"task_type desconocido: {task_type}")


def get_per_sample_fn(task_type: str):
    if task_type == "classification":
        return per_sample_correct
    if task_type == "regression":
        return per_sample_squared_error  # menor es mejor → Δ negativo == A mejor
    if task_type == "token_tagging":
        return per_sample_correct  # 1 si el token tagueó correcto, 0 si no
    if task_type == "span_qa":
        # Por sample: F1 de overlap
        def fn(y, p):
            out = np.zeros(len(y), dtype=np.float64)
            ys, ye = y[:, 0], y[:, 1]
            ps, pe = p[:, 0], p[:, 1]
            for i in range(len(y)):
                gold = set(range(min(ys[i], ye[i]), max(ys[i], ye[i]) + 1))
                pred = set(range(min(ps[i], pe[i]), max(ps[i], pe[i]) + 1))
                if not gold or not pred:
                    continue
                common = len(gold & pred)
                if common == 0:
                    continue
                prec = common / len(pred)
                rec = common / len(gold)
                out[i] = 2 * prec * rec / (prec + rec)
            return out
        return fn
    raise ValueError(f"task_type desconocido: {task_type}")


def to_arrays(pred_obj: dict, task_type: str):
    """Normaliza predictions.json → (y_true, preds) arrays."""
    if task_type == "span_qa":
        y = np.array([[s, e] for s, e in
                      zip(pred_obj["y_true_start"], pred_obj["y_true_end"])])
        p = np.array([[s, e] for s, e in
                      zip(pred_obj["pred_start"], pred_obj["pred_end"])])
        return y, p
    return np.asarray(pred_obj["y_true"]), np.asarray(pred_obj["predictions"])


def run_significance_for_task(
    task_name: str, benchmark_dir: str, reference_model: str,
    n_iter: int = 10_000, seed: int = 42,
) -> dict:
    spec = TASKS[task_name]
    task_dir = os.path.join(benchmark_dir, task_name)
    if not os.path.isdir(task_dir):
        logger.warning(f"  no existe {task_dir}, skip")
        return {}

    model_dirs = sorted(d for d in os.listdir(task_dir)
                        if os.path.isdir(os.path.join(task_dir, d)))

    preds_by_model = {}
    for alias in model_dirs:
        ppath = os.path.join(task_dir, alias, "predictions.json")
        if not os.path.isfile(ppath):
            logger.warning(f"  {alias}: no predictions.json, skip")
            continue
        preds_by_model[alias] = load_predictions(ppath)

    if reference_model not in preds_by_model:
        logger.warning(f"  reference {reference_model} no tiene predictions, skip task")
        return {}

    metric_fn = get_metric_fn(spec.task_type, spec.primary_metric)
    per_sample_fn = get_per_sample_fn(spec.task_type)

    y_ref, p_ref = to_arrays(preds_by_model[reference_model], spec.task_type)
    scores_ref = per_sample_fn(y_ref, p_ref)
    metric_ref = metric_fn(y_ref, p_ref)

    out = {"task": task_name, "task_type": spec.task_type,
           "primary_metric": spec.primary_metric,
           "reference": reference_model,
           "reference_metric": float(metric_ref),
           "n_iter": n_iter, "seed": seed,
           "comparisons": {}}

    for alias, pred in preds_by_model.items():
        if alias == reference_model:
            continue
        y, p = to_arrays(pred, spec.task_type)
        assert np.array_equal(y, y_ref), (
            f"{alias} y_true ≠ {reference_model} en {task_name}"
        )
        metric_a = metric_fn(y, p)
        boot = paired_bootstrap(y_ref, p, p_ref, metric_fn=metric_fn,
                                n_iter=n_iter, seed=seed,
                                alternative="greater")
        scores = per_sample_fn(y, p)
        d = cohens_d(scores, scores_ref)
        out["comparisons"][alias] = {
            "metric": float(metric_a),
            "delta_vs_ref": float(metric_a - metric_ref),
            "bootstrap": boot,
            "cohens_d": d,
        }
        sig = "*" if boot["p_value"] < 0.05 else ""
        logger.info(f"  {alias:25s} m={metric_a:.4f}  Δ={metric_a-metric_ref:+.4f}  "
                    f"p={boot['p_value']:.4f}{sig}  d={d['cohens_d']:+.2f} ({d['interpretation']})")

    return out


def write_markdown_table(all_results: dict, path: str) -> None:
    """Tabla resumen .md, una sección por task."""
    lines = ["# Significance tests — comparativa downstream\n"]
    lines.append("Δ y p-values vs **referencia** (paired bootstrap, 10k iter).\n")
    lines.append("Cohen's d sobre per-sample score (correct/0-1 para clasif, MSE per sample para reg).\n")
    for task_name, r in all_results.items():
        if not r or "comparisons" not in r:
            continue
        lines.append(f"\n## {task_name} ({r['task_type']}, primary={r['primary_metric']})\n")
        lines.append(f"Referencia: `{r['reference']}` ({r['primary_metric']} = {r['reference_metric']:.4f})\n")
        lines.append("\n| Modelo | metric | Δ vs ref | p (bootstrap) | Cohen's d | interp |")
        lines.append("|--------|-------:|---------:|--------------:|----------:|--------|")
        for alias, c in r["comparisons"].items():
            sig = "**" if c["bootstrap"]["p_value"] < 0.05 else ""
            lines.append(
                f"| `{alias}` | {c['metric']:.4f} | "
                f"{sig}{c['delta_vs_ref']:+.4f}{sig} | "
                f"{c['bootstrap']['p_value']:.4f} | "
                f"{c['cohens_d']['cohens_d']:+.3f} | "
                f"{c['cohens_d']['interpretation']} |"
            )
        lines.append("")
        lines.append("Bold Δ = significant at p<0.05.")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark_dir", default="result_benchmark")
    ap.add_argument("--reference", default="exp1_baseline",
                    help="alias del modelo de referencia para todas las comparaciones")
    ap.add_argument("--tasks", nargs="+", default=None,
                    help="Subset de tasks (default: todos los del benchmark_dir)")
    ap.add_argument("--output_dir", default=None,
                    help="default: {benchmark_dir}/significance")
    ap.add_argument("--n_iter", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = args.output_dir or os.path.join(args.benchmark_dir, "significance")
    os.makedirs(out_dir, exist_ok=True)

    if args.tasks:
        tasks = args.tasks
    else:
        tasks = sorted(d for d in os.listdir(args.benchmark_dir)
                       if os.path.isdir(os.path.join(args.benchmark_dir, d))
                       and d != "significance")

    all_results = {}
    for t in tasks:
        if t not in TASKS:
            logger.info(f"[skip] {t} no está en TASKS")
            continue
        logger.info(f"━━━━━ task: {t} ━━━━━")
        r = run_significance_for_task(
            t, args.benchmark_dir, args.reference,
            n_iter=args.n_iter, seed=args.seed,
        )
        all_results[t] = r
        if r:
            with open(os.path.join(out_dir, f"{t}.json"), "w", encoding="utf-8") as f:
                json.dump(r, f, indent=2)

    md_path = os.path.join(out_dir, "comparison.md")
    write_markdown_table(all_results, md_path)
    logger.info(f"saved → {md_path}")

    with open(os.path.join(out_dir, "all_results.json"), "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)


if __name__ == "__main__":
    main()
