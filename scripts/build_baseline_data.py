"""Generate the text-file split used by the baseline (mode=0).

Dos modos de operación:

  1) Default — split aleatorio independiente (24 train / 3 val / 3 test, seed=42).
     Solo útil para correr el baseline aislado, sin comparación contra los
     modelos scanpath-aware.

  2) `--align_with_scanpath_split <path>` (RECOMENDADO) — leer un JSON de split
     scanpath-aware (e.g. `data/text_split.json`) y reusar EXACTAMENTE sus 3
     splits para el baseline:
       - train baseline = train_groups del scanpath split
       - val   baseline = val_groups   del scanpath split
       - test  baseline = test_groups  del scanpath split
     Garantiza que los 4 experimentos (exp1/2/3/4) entrenen, validen y testeen
     sobre exactamente los mismos archivos de texto. El baseline NO ve textos
     extra que los modelos scanpath-aware no hayan visto.

Output: data/baseline_text_split.json — leído por scripts/train.py --baseline.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gaze_mlm.data import split_texts_by_file


def build_aligned_split(
    texts_dir: str,
    scanpath_split_path: str,
    output_path: str,
    excluded: list,
) -> dict:
    """Build a baseline split that mirrors the scanpath-aware split exactly.

    Reusa los 3 splits del scanpath split (train_groups, val_groups, test_groups)
    tal cual: el baseline entrena, valida y testea sobre EXACTAMENTE los mismos
    archivos de texto que los modos 1/2. Garantiza que los 4 experimentos sean
    comparables 1-a-1 sobre los mismos held-out, y que el baseline no vea más
    textos en train que los modelos scanpath-aware.
    """
    with open(scanpath_split_path, "r", encoding="utf-8") as f:
        sp = json.load(f)
    train_groups = sp["train_groups"]
    val_groups = sp["val_groups"]
    test_groups = sp["test_groups"]

    texts_path = Path(texts_dir)
    all_files = set(
        p.name for p in texts_path.iterdir()
        if p.is_file() and p.name not in (excluded or [])
    )

    used = set(train_groups + val_groups + test_groups)
    missing = used - all_files
    if missing:
        raise FileNotFoundError(
            f"Estos textos del scanpath split no existen en {texts_dir}: {missing}"
        )

    out = {
        "texts_dir": str(texts_dir),
        "aligned_with": str(scanpath_split_path),
        "n_train": len(train_groups),
        "n_val": len(val_groups),
        "n_test": len(test_groups),
        "excluded": excluded,
        "train": sorted(train_groups),
        "val": sorted(val_groups),
        "test": sorted(test_groups),
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"Saved ALIGNED split to {output_path}")
    print(f"  aligned_with: {scanpath_split_path}")
    print(f"  train ({len(train_groups)} archivos): {sorted(train_groups)}")
    print(f"  val   ({len(val_groups)} archivos): {sorted(val_groups)}")
    print(f"  test  ({len(test_groups)} archivos): {sorted(test_groups)}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--texts_dir", type=str, default="../corpus_raw/texts")
    parser.add_argument("--output", type=str, default="data/baseline_text_split.json")
    parser.add_argument(
        "--align_with_scanpath_split", type=str, default=None,
        help="Path al JSON de split scanpath-aware (e.g. data/text_split.json). "
             "Si se setea, el baseline reutiliza esos val/test (ignora n_train/n_val/n_test/seed).",
    )
    parser.add_argument("--n_train", type=int, default=24)
    parser.add_argument("--n_val", type=int, default=3)
    parser.add_argument("--n_test", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--excluded", nargs="*", default=["Test"],
        help="Nombres de archivo a excluir (default: ['Test']).",
    )
    args = parser.parse_args()

    if args.align_with_scanpath_split:
        build_aligned_split(
            texts_dir=args.texts_dir,
            scanpath_split_path=args.align_with_scanpath_split,
            output_path=args.output,
            excluded=args.excluded,
        )
    else:
        split_texts_by_file(
            texts_dir=args.texts_dir,
            output_path=args.output,
            n_train=args.n_train,
            n_val=args.n_val,
            n_test=args.n_test,
            seed=args.seed,
            excluded=args.excluded,
        )


if __name__ == "__main__":
    main()
