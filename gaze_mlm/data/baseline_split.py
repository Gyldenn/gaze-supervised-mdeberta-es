"""Split-by-file utility for the baseline (mode=0).

Unlike `gaze_mlm.utils.split_data` (estratifica MUESTRAS por text_name → un
mismo texto aparece en train/val/test), acá el split es a nivel de **archivo
de texto**: train, val y test contienen archivos completamente disjuntos.

Esto sirve para que el baseline `exp1_baseline` se evalúe sobre textos que
NUNCA vio durante training — un test honesto de generalización.
"""
import json
import os
import random
from pathlib import Path
from typing import Optional


def split_texts_by_file(
    texts_dir: str,
    output_path: str,
    n_train: int = 24,
    n_val: int = 3,
    n_test: int = 3,
    seed: int = 42,
    excluded: Optional[list] = None,
) -> dict:
    """Build train/val/test text-file splits with disjoint files.

    Args:
        texts_dir: carpeta con un archivo plano por texto (e.g. ../corpus_raw/texts/).
        output_path: JSON destino con la lista de archivos por split.
        n_train, n_val, n_test: cantidad de archivos por split.
        seed: shuffle determinístico.
        excluded: nombres de archivo a ignorar (e.g. ["Test"]). Default: ["Test"].

    Returns:
        dict {train: [...], val: [...], test: [...]} con NOMBRES de archivo.

    Side effect: escribe `output_path` con el mismo dict + `seed` y `texts_dir`.
    """
    if excluded is None:
        excluded = ["Test"]

    texts_path = Path(texts_dir)
    all_files = sorted(
        p.name for p in texts_path.iterdir()
        if p.is_file() and p.name not in excluded
    )

    n_total = n_train + n_val + n_test
    if len(all_files) < n_total:
        raise ValueError(
            f"texts_dir tiene {len(all_files)} archivos, "
            f"se piden {n_total} ({n_train}/{n_val}/{n_test})"
        )

    rng = random.Random(seed)
    shuffled = list(all_files)
    rng.shuffle(shuffled)

    split = {
        "train": sorted(shuffled[:n_train]),
        "val":   sorted(shuffled[n_train:n_train + n_val]),
        "test":  sorted(shuffled[n_train + n_val:n_train + n_val + n_test]),
    }

    out = {
        "texts_dir": str(texts_dir),
        "seed": seed,
        "n_train": n_train, "n_val": n_val, "n_test": n_test,
        "excluded": excluded,
        **split,
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"Saved split to {output_path}")
    print(f"  train ({len(split['train'])}): {split['train']}")
    print(f"  val   ({len(split['val'])}):   {split['val']}")
    print(f"  test  ({len(split['test'])}):  {split['test']}")
    return split


def load_baseline_split(path: str) -> dict:
    """Load a previously generated baseline split JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
