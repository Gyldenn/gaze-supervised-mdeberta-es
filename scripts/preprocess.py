"""Entry point: preprocess raw scanpath data into MLM training JSON.

Usage:
    python scripts/preprocess.py \\
        --texts_dir     ../corpus_raw/texts \\
        --scanpath_dir  ../corpus_raw/scanpaths \\
        --measures_dir  ../corpus_raw/fixations_data/measures \\
        --output_path   data/processed_scanpaths.json

After running this, use scripts/split_data.py to make train/val/test splits.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gaze_mlm.data.preprocess import preprocess_all


def main():
    parser = argparse.ArgumentParser(description="Preprocess real scanpath data for MLM training")
    parser.add_argument("--texts_dir", type=str, default="../corpus_raw/texts")
    parser.add_argument("--scanpath_dir", type=str, default="../corpus_raw/scanpaths")
    parser.add_argument(
        "--measures_dir",
        type=str,
        default="../corpus_raw/fixations_data/measures",
        help="Carpeta con pkl de medidas por (texto, sujeto). Vacío = no adjuntar fixprops.",
    )
    parser.add_argument("--output_path", type=str, default="data/processed_scanpaths.json")
    parser.add_argument("--min_scanpath_len", type=int, default=3)
    parser.add_argument("--min_window_len", type=int, default=3)
    args = parser.parse_args()

    preprocess_all(
        texts_dir=args.texts_dir,
        scanpath_dir=args.scanpath_dir,
        measures_dir=args.measures_dir or None,
        output_path=args.output_path,
        min_scanpath_len=args.min_scanpath_len,
        min_window_len=args.min_window_len,
    )


if __name__ == "__main__":
    main()
