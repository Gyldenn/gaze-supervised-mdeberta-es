"""Carve a small fixed subset of `test.json` as the final evaluation set.

This subset is used after all training runs to compare the final "bare"
models (mDeBERTa + MLM head, no scanpath/fixprops) on the same data with
the same masking seed.

Saved with the same wrapper {fixprop_measures, samples} so it loads with
ScanpathMLMDataset unchanged.
"""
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


def prepare_final_eval(
    source: str,
    output: str,
    n_samples: int = 1000,
    seed: int = 12345,
) -> None:
    """Sample `n_samples` from `source` (skip if `output` already exists)."""
    if os.path.exists(output):
        print(f"  [skip] {output} ya existe, no se regenera "
              f"(borralo si querés re-muestrear)")
        return

    raw = _load_json(source)
    if isinstance(raw, dict) and "samples" in raw:
        samples = raw["samples"]
        metadata = {k: v for k, v in raw.items() if k != "samples"}
    else:
        samples = raw
        metadata = {}

    n = min(n_samples, len(samples))
    rng = random.Random(seed)
    subset = rng.sample(samples, n)

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    out_obj = dict(metadata)
    out_obj["samples"] = subset
    with open(output, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False)

    print(f"  Sampled {n} de {len(samples)} samples (source: {source})")
    print(f"  Saved to: {output}  ({os.path.getsize(output)//1024} KB)")
