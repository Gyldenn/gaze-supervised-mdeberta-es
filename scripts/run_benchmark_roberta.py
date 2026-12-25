"""Benchmark downstream (7 tasks, encoder congelado + 2 hidden layers) sobre la
familia XLM-R re-entrenada (result_roberta/), en una sola corrida consistente.

Base = xlm-roberta-base (sin gaze) + los 7 experimentos. La clase del encoder
se resuelve por model_type del checkpoint (get_gaze_model_class), así que no
asume backbone.

Salida: result_benchmark_roberta/  (idempotente; saltea (task, model) hechos).
Después: figuras con scripts/make_sprint_figures.py apuntando a ese dir.
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gaze_mlm.benchmark.heads import BASE_MODEL_NAME
from gaze_mlm.benchmark.runner import DEFAULT_TASKS, run_benchmark

REPO = Path(__file__).resolve().parent.parent  # gaze-supervise-espanol
RES = REPO / "result_roberta"

MODELS = [
    ("xlmr_original", BASE_MODEL_NAME),  # xlm-roberta-base, sin gaze
    ("exp1_baseline", str(RES / "exp1_baseline")),
    ("exp2_scanpath", str(RES / "exp2_scanpath")),
    ("exp3_fixprops_4", str(RES / "exp3_fixprops_4")),
    ("exp4_fixprops_11", str(RES / "exp4_fixprops_11")),
    ("exp5_balanced_loss", str(RES / "exp5_balanced_loss")),
    ("exp6_fixprops4_balanced", str(RES / "exp6_fixprops4_balanced")),
    ("exp7_random_scanpath", str(RES / "exp7_random_scanpath")),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output_dir", default=str(REPO / "result_benchmark_roberta"))
    ap.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    ap.add_argument("--only_models", nargs="+", default=None)
    ap.add_argument("--num_epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--learning_rate", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    models = MODELS
    if args.only_models:
        models = [(a, p) for a, p in MODELS if a in args.only_models]

    missing = [p for a, p in models
               if p != BASE_MODEL_NAME and not Path(p).is_dir()]
    if missing:
        raise SystemExit(f"Checkpoints faltantes: {missing}")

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
