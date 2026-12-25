"""Entry point: cross-experiment fair comparison on the final eval set.

`--experiments` define el RANKING (modelos directamente comparables).
`--informational` se evalúan sobre el mismo eval set pero NO entran al
ranking — útil para `exp1_baseline` cuando entrenó sobre datos disjuntos.
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gaze_mlm.evaluation import run_final_comparison


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_file", default="data/final_eval.json")
    parser.add_argument("--result_dir", default="result")
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["exp2_scanpath", "exp3_fixprops_4", "exp4_fixprops_11"],
        help="Experimentos que SE COMPARAN (ranking).",
    )
    parser.add_argument(
        "--informational",
        nargs="*",
        default=["exp1_baseline"],
        help="Experimentos a evaluar sobre el mismo eval_file pero "
             "que NO entran al ranking (referencia / informativos).",
    )
    parser.add_argument("--model_name", default="xlm-roberta-base")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        level=logging.INFO,
    )

    run_final_comparison(
        eval_file=args.eval_file,
        result_dir=args.result_dir,
        experiments=args.experiments,
        informational=args.informational,
        model_name=args.model_name,
        batch_size=args.batch_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
