"""Build random-scanpath dataset (exp7 control).

For each sample in train/val/test, replace the empirical scanpath
(`fixation_indices`) by a sequence of the same length sampled uniformly at
random over the word positions [0, len(original_words)). All other fields
(fixprops, metadata) stay identical.

Rationale: exp7 isolates the contribution of *gaze information* from the
contribution of "having an extra loss branch / regularizer". If exp7 ≈
baseline and exp2 > baseline → the gain comes from gaze. If exp7 ≈ exp2 →
the gain was regularization.

Design choices:
- Length: sampled from the empirical distribution of scanpath lengths in
  the source split (preserves the same load on the scanpath branch).
- Positions: uniform random over word indices with replacement (real
  scanpaths also re-fixate words).
- Seed: 42, fixed for reproducibility.
"""
import argparse
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np


def _open(path: str, mode: str = "rt"):
    return gzip.open(path, mode, encoding="utf-8") if path.endswith(".gz") \
        else open(path, mode, encoding="utf-8")


def _load(path: str):
    if not os.path.exists(path):
        alt = path + ".gz" if not path.endswith(".gz") else path[:-3]
        if os.path.exists(alt):
            path = alt
    with _open(path) as f:
        return json.load(f), path


def randomize_split(in_path: str, out_path: str, seed: int = 42) -> dict:
    raw, in_path = _load(in_path)

    if isinstance(raw, dict) and "samples" in raw:
        samples = raw["samples"]
        meta = {k: v for k, v in raw.items() if k != "samples"}
    else:
        samples = raw
        meta = {}

    rng = np.random.default_rng(seed)
    lengths = np.array([len(s["fixation_indices"]) for s in samples])

    new_samples = []
    drop = 0
    for s in samples:
        n_words = len(s["original_words"])
        if n_words == 0:
            drop += 1
            continue
        sp_len = int(rng.choice(lengths))
        sp_len = max(sp_len, 1)
        new_indices = rng.integers(0, n_words, size=sp_len).tolist()
        new_s = dict(s)
        new_s["fixation_indices"] = new_indices
        new_samples.append(new_s)

    out_obj = dict(meta)
    out_obj["samples"] = new_samples
    out_obj["randomized_from"] = os.path.basename(in_path)
    out_obj["random_seed"] = seed

    with _open(out_path, "wt") as f:
        json.dump(out_obj, f, ensure_ascii=False)

    return {
        "in_path": in_path,
        "out_path": out_path,
        "n_samples_in": len(samples),
        "n_samples_out": len(new_samples),
        "dropped": drop,
        "scanpath_len_mean": float(lengths.mean()),
        "scanpath_len_max": int(lengths.max()),
        "scanpath_len_min": int(lengths.min()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument(
        "--splits", nargs="+", default=["train", "val", "test"],
        help="basename(s) without .json; will read {split}.json and write {split}_random.json"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print(f"data_dir {data_dir} not found", file=sys.stderr)
        sys.exit(1)

    print(f"=== Random scanpath data builder (seed={args.seed}) ===")
    for split in args.splits:
        in_path = str(data_dir / f"{split}.json")
        out_path = str(data_dir / f"{split}_random.json")
        if not os.path.exists(in_path) and not os.path.exists(in_path + ".gz"):
            print(f"[skip] {in_path}: not found")
            continue
        stats = randomize_split(in_path, out_path, seed=args.seed)
        print(f"  [{split}] {stats['n_samples_in']} → {stats['n_samples_out']} samples "
              f"({stats['dropped']} dropped) | sp_len mean={stats['scanpath_len_mean']:.1f} "
              f"min={stats['scanpath_len_min']} max={stats['scanpath_len_max']}")
        print(f"    out: {stats['out_path']}")


if __name__ == "__main__":
    main()
