"""Entry point: train a linear probe head on top of a frozen encoder."""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gaze_mlm.downstream import DOWNSTREAM_SEED, TASKS, run_linear_probe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_dir", required=True)
    parser.add_argument("--task", required=True, choices=list(TASKS.keys()))
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=DOWNSTREAM_SEED,
                        help="Seed global (default: 13, igual que el repo de ref)")
    parser.add_argument("--max_train_samples", type=int, default=None,
                        help="Si se setea, cap_dataset baraja con seed=13 y "
                             "toma los primeros N.")
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--intertass_cache_dir",
                        default="data/intertass_cache",
                        help="Donde se cachea el parquet de InterTASS 2020.")
    parser.add_argument("--early_stopping_patience", type=int, default=2)
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        level=logging.INFO,
    )

    run_linear_probe(
        base_model_dir=args.base_model_dir,
        task=args.task,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        intertass_cache_dir=args.intertass_cache_dir,
        early_stopping_patience=args.early_stopping_patience,
    )


if __name__ == "__main__":
    main()
