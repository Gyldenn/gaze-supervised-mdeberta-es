"""Carva un subset pequeño y fijo de `test.json` como set de evaluación final.

Este set se usa al terminar los 4 entrenamientos para comparar los modelos
finales "bare" (mDeBERTa + MLM head, sin scanpath ni fixprops) entre sí
sobre los mismos datos y con el mismo seed de masking.

El subset se samplea de `test.json` (que ya es held-out de training/val).
Se guarda con el mismo wrapper {fixprop_measures, samples} para poder
cargarse con ScanpathMLMDataset sin cambios.
"""
import argparse
import gzip
import json
import os
import random


def _load_json(path: str):
    if not os.path.exists(path):
        alt = path + ".gz" if not path.endswith(".gz") else path[:-3]
        if os.path.exists(alt):
            path = alt
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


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

    if os.path.exists(args.output):
        print(f"  [skip] {args.output} ya existe, no se regenera "
              f"(borralo si querés re-muestrear)")
        return

    raw = _load_json(args.source)
    if isinstance(raw, dict) and "samples" in raw:
        samples = raw["samples"]
        metadata = {k: v for k, v in raw.items() if k != "samples"}
    else:
        samples = raw
        metadata = {}

    n = min(args.n_samples, len(samples))
    rng = random.Random(args.seed)
    subset = rng.sample(samples, n)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    out_obj = dict(metadata)
    out_obj["samples"] = subset
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False)

    print(f"  Sampled {n} de {len(samples)} samples (source: {args.source})")
    print(f"  Saved to: {args.output}  ({os.path.getsize(args.output)//1024} KB)")


if __name__ == "__main__":
    main()
