"""Corre el benchmark downstream sobre TODOS los experimentos en una sola
corrida consistente, usando los pesos en `result/<exp>` (última versión
disponible de cada modelo).

Modelos (alias -> dir):
  mdeberta_original        -> microsoft/mdeberta-v3-base (HF)
  exp1_baseline            -> result/exp1_baseline
  exp2_scanpath            -> result/exp2_scanpath
  exp3_fixprops_4          -> result/exp3_fixprops_4
  exp4_fixprops_11         -> result/exp4_fixprops_11
  exp5_balanced_loss       -> result/exp5_balanced_loss
  exp6_fixprops4_balanced  -> result/exp6_fixprops4_balanced
  exp7_random_scanpath     -> result/exp7_random_scanpath

Idempotente: saltea (task, model) que ya tengan metrics.json en --output_dir.
Pensado para correr desde la raíz del proyecto (donde vive result/).

Sugerencia (reaprovechar v2):
  cp -r result_benchmark_v2 result_benchmark_v3
  python scripts/run_benchmark_all_exps.py --output_dir result_benchmark_v3
  # solo calcula exp4/exp5/exp6 (los otros 5 ya están en v2)
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gaze_mlm.benchmark.heads import BASE_MODEL_NAME
from gaze_mlm.benchmark.runner import DEFAULT_TASKS, run_benchmark

MODELS = [
    ("mdeberta_original", BASE_MODEL_NAME),
    ("exp1_baseline", "result/exp1_baseline"),
    ("exp2_scanpath", "result/exp2_scanpath"),
    ("exp3_fixprops_4", "result/exp3_fixprops_4"),
    ("exp4_fixprops_11", "result/exp4_fixprops_11"),
    ("exp5_balanced_loss", "result/exp5_balanced_loss"),
    ("exp6_fixprops4_balanced", "result/exp6_fixprops4_balanced"),
    ("exp7_random_scanpath", "result/exp7_random_scanpath"),
    # dic. 2026: exp3 con la cabeza fixprops lineal (exp8) y con un MLP chico (exp9)
    ("exp8_fixprops4_linear", "result/exp8_fixprops4_linear"),
    ("exp9_fixprops4_mlp64", "result/exp9_fixprops4_mlp64"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output_dir", default="result_benchmark_v3")
    ap.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    ap.add_argument("--extra_models", nargs="+", default=None,
                    help="Modelos adicionales 'alias:path' (p.ej. un checkpoint "
                         "fuera de result/, como control de reproducción).")
    ap.add_argument("--only_models", nargs="+", default=None,
                    help="Subset de aliases a correr (default: los 8).")
    ap.add_argument("--num_epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--learning_rate", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    models = list(MODELS)
    if args.extra_models:
        models += [tuple(m.split(":", 1)) for m in args.extra_models]
    if args.only_models:
        models = [(a, p) for a, p in models if a in args.only_models]

    missing = [p for a, p in models
               if p != BASE_MODEL_NAME and not Path(p).is_dir()]
    if missing:
        raise SystemExit(f"Checkpoints faltantes (corré desde la raíz del "
                         f"proyecto): {missing}")

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        level=logging.INFO,
    )

    run_benchmark(
        output_dir=args.output_dir,
        models=models,
        tasks=args.tasks,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
