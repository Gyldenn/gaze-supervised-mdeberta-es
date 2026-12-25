"""Entry point: corre el benchmark de 5 modelos × 5 datasets.

Modelos:
  - mdeberta-v3-base (sin pre-train extra)
  - exp1_baseline, exp2_scanpath, exp3_fixprops_4, exp4_fixprops_11

Datasets:
  - PAWS-X (paráfrasis binaria)
  - XNLI/es (NLI 3-clase)
  - InterTASS (sentimiento 3-clase)
  - STS17/es-es (regresión [0, 5])
  - MLQA/es-es (span QA)

Outputs:
  result_benchmark/<task>/<model>/{head.pt, metrics.json, curves.json}
  result_benchmark/comparison.{json, txt, png}

Idempotente: si un (task, model) ya tiene metrics.json, se saltea.
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gaze_mlm.benchmark.runner import DEFAULT_MODELS, DEFAULT_TASKS, run_benchmark


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="result_benchmark")
    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--tasks", nargs="+", default=list(DEFAULT_TASKS),
        help="Subset de tareas a correr.",
    )
    parser.add_argument(
        "--only_models", nargs="+", default=None,
        help="Aliases de modelos a correr (default: todos).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        level=logging.INFO,
    )

    models = DEFAULT_MODELS
    if args.only_models:
        models = [(a, p) for a, p in DEFAULT_MODELS if a in args.only_models]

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
