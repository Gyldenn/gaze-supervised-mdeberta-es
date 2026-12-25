"""Genera el probe set fijo para selección de best model durante el training.

Toma el split de TRAIN de InterTASS 2020 (mismo parquet + seed 13 + 80/20
estratificado que usan el benchmark y el downstream linear probe) y exporta
N ejemplos balanceados a un JSON plano consumible por
gaze_mlm/training/probe_selection.ProbeEvaluator.

⚠️ Sin leakage: el probe usa SOLO el train split. El eval del benchmark
(gaze_mlm/benchmark/datasets.load_intertass) evalúa sobre el validation split
del MISMO split determinístico (seed 13) → disjunto por construcción.

Uso:
    python scripts/build_probe_data.py                       # default 2000 samples
    python scripts/build_probe_data.py --n_samples 1000
"""
import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gaze_mlm.downstream.linear_probe import (  # noqa: E402
    DOWNSTREAM_SEED,
    load_intertass_2020,
)

logger = logging.getLogger(__name__)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", default="data/probe_intertass.json")
    ap.add_argument("--n_samples", type=int, default=2000,
                    help="Cantidad de ejemplos a exportar (el ProbeEvaluator "
                         "puede sub-samplear con probe_max_samples).")
    ap.add_argument("--seed", type=int, default=DOWNSTREAM_SEED,
                    help="Seed del split 80/20 (default 13 — NO cambiar si se "
                         "quiere mantener la garantía de no-leakage con el "
                         "benchmark).")
    ap.add_argument("--cache_dir", default="data/intertass_cache")
    args = ap.parse_args()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        level=logging.INFO,
    )

    ds = load_intertass_2020(args.cache_dir, seed=args.seed)
    train = ds["train"].shuffle(seed=args.seed)
    n = min(args.n_samples, len(train))
    train = train.select(range(n))

    label_names = train.features["label"].names
    texts = [str(t) for t in train["text"]]
    labels = [int(l) for l in train["label"]]

    out = {
        "task": "intertass",
        "source": "iberbench InterTASS 2020 — TRAIN split (80/20 seed "
                  f"{args.seed}); el benchmark evalúa sobre el otro 20%",
        "label_names": label_names,
        "seed": args.seed,
        "n": n,
        "texts": texts,
        "labels": labels,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)

    from collections import Counter
    logger.info(f"probe set → {out_path}  n={n}  "
                f"clases={dict(Counter(labels))} ({label_names})")


if __name__ == "__main__":
    main()
