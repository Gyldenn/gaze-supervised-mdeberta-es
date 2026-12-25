"""Entry point: split a preprocessed JSON into train/val/test files BY GROUP.

El default es split por `text_name`: 1 texto entero a val, 1 a test, el resto
a train. Los textos en val/test son DISJUNTOS de los de train — esencial para
que la perplexity de eval no esté contaminada por memorización del léxico.

Usage:
    python scripts/split_data.py \\
        --data_path     data/processed_scanpaths.json \\
        --output_dir    data/

    # Con más textos en val/test:
    python scripts/split_data.py \\
        --data_path     data/processed_scanpaths.json \\
        --n_val_texts   2 --n_test_texts 2

    # Agrupar por sujeto en lugar de texto:
    python scripts/split_data.py \\
        --data_path     data/processed_scanpaths.json \\
        --group_field   subject_id
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gaze_mlm.utils import split_data


def main():
    parser = argparse.ArgumentParser(description="Split data into train/val/test by group")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="data/")
    parser.add_argument("--n_val_texts", type=int, default=1,
                        help="Cuántos textos van a val (disjuntos de train).")
    parser.add_argument("--n_test_texts", type=int, default=1,
                        help="Cuántos textos van a test (disjuntos de train y val).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--group_field", type=str, default="text_name",
        help="Campo por el cual agrupar al hacer el split. Default: text_name.",
    )
    args = parser.parse_args()

    split_data(
        data_path=args.data_path,
        output_dir=args.output_dir,
        n_val_texts=args.n_val_texts,
        n_test_texts=args.n_test_texts,
        seed=args.seed,
        group_field=args.group_field,
    )


if __name__ == "__main__":
    main()
