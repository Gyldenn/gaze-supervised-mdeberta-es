"""Utility helpers for the gaze-supervised MLM pipeline."""
import json
import math
import os
import random
from typing import Optional

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def perplexity_from_loss(loss: float) -> float:
    """perplexity = exp(loss)"""
    try:
        return math.exp(loss)
    except OverflowError:
        return float("inf")


def split_data(
    data_path: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    stratify_field: Optional[str] = "text_id",
) -> None:
    """Split preprocessed data into train/val/test.

    Accepts both the new wrapper format ({fixprop_measures, samples}) and the
    legacy plain-list format. Output files use the same wrapper if present.
    When ``stratify_field`` is provided, the split is performed independently
    within each group so each split sees every group in the same proportions.
    Pass ``None`` for a fully random split.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    with open(data_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict) and "samples" in raw:
        data = raw["samples"]
        metadata = {k: v for k, v in raw.items() if k != "samples"}
    else:
        data = raw
        metadata = {}

    groups: dict = {}
    if stratify_field is None:
        groups["_all"] = data
    else:
        for item in data:
            groups.setdefault(item[stratify_field], []).append(item)

    rng = random.Random(seed)
    train, val, test = [], [], []

    for key in sorted(groups.keys()):
        items = groups[key]
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train.extend(items[:n_train])
        val.extend(items[n_train : n_train + n_val])
        test.extend(items[n_train + n_val :])

    os.makedirs(output_dir, exist_ok=True)
    for split_name, split_items in (("train", train), ("val", val), ("test", test)):
        path = os.path.join(output_dir, f"{split_name}.json")
        with open(path, "w", encoding="utf-8") as f:
            if metadata:
                out = dict(metadata)
                out["samples"] = split_items
                json.dump(out, f, ensure_ascii=False)
            else:
                json.dump(split_items, f, ensure_ascii=False)
        print(f"{split_name}: {len(split_items)} samples -> {path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Split data into train/val/test")
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="data/")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--stratify_field",
        type=str,
        default="text_id",
        help="Field to stratify by. Pass 'none' for a fully random split.",
    )
    args = parser.parse_args()

    strat = None if args.stratify_field.lower() == "none" else args.stratify_field
    split_data(
        args.data_path,
        args.output_dir,
        args.train_ratio,
        args.val_ratio,
        args.test_ratio,
        args.seed,
        strat,
    )
