"""Entry point: carve a fixed subset of test.json as the final eval set."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gaze_mlm.data.prepare_eval import prepare_final_eval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/test.json",
                        help="JSON source to sample from (default: test.json)")
    parser.add_argument("--output", default="data/final_eval.json")
    parser.add_argument("--n_samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=12345,
                        help="Seed distinto al de training para dejar claro "
                             "que este split es independiente")
    args = parser.parse_args()

    prepare_final_eval(
        source=args.source,
        output=args.output,
        n_samples=args.n_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
