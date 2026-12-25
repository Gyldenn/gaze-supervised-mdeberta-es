"""Utility helpers: seeding, parameter counting, perplexity, data splitting."""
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
    n_val_texts: int = 1,
    n_test_texts: int = 1,
    seed: int = 42,
    group_field: str = "text_name",
) -> None:
    """Split preprocessed data into train/val/test BY GROUP (e.g. text).

    El comportamiento es: agrupar las muestras por `group_field` (default
    `text_name`), reservar `n_test_texts` grupos para test, `n_val_texts`
    grupos para val, y el resto para train. Los grupos en val/test son
    DISJUNTOS de los de train — fundamental para que la perplexity de eval
    no esté contaminada por memorización del léxico de los textos vistos.

    Accepts both the new wrapper format ({fixprop_measures, samples}) and the
    legacy plain-list format. Output files use the same wrapper if present.

    Args:
        data_path: JSON con todas las muestras preprocesadas.
        output_dir: dónde escribir train/val/test.json.
        n_val_texts: cuántos grupos (textos) van a val. Default 1.
        n_test_texts: cuántos grupos (textos) van a test. Default 1.
        seed: shuffle determinístico para elegir qué grupos van a val/test.
        group_field: campo del sample que define el grupo. Default `text_name`.

    Side effect: escribe `output_dir/{train,val,test}.json` y un archivo
    `output_dir/text_split.json` con la lista de qué textos quedaron en cada
    split (útil para auditoría).
    """
    if n_val_texts < 1 or n_test_texts < 1:
        raise ValueError("n_val_texts y n_test_texts deben ser >= 1")

    with open(data_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict) and "samples" in raw:
        data = raw["samples"]
        metadata = {k: v for k, v in raw.items() if k != "samples"}
    else:
        data = raw
        metadata = {}

    groups: dict = {}
    for item in data:
        if group_field not in item:
            raise KeyError(
                f"item no tiene campo '{group_field}'. "
                f"Campos disponibles: {sorted(item.keys())}"
            )
        groups.setdefault(item[group_field], []).append(item)

    group_keys = sorted(groups.keys())
    n_groups = len(group_keys)
    n_train_groups = n_groups - n_val_texts - n_test_texts
    if n_train_groups < 1:
        raise ValueError(
            f"Quedan {n_train_groups} grupos para train "
            f"({n_groups} totales - {n_val_texts} val - {n_test_texts} test). "
            f"Reducir n_val_texts/n_test_texts."
        )

    rng = random.Random(seed)
    shuffled = list(group_keys)
    rng.shuffle(shuffled)

    test_groups = sorted(shuffled[:n_test_texts])
    val_groups = sorted(shuffled[n_test_texts:n_test_texts + n_val_texts])
    train_groups = sorted(shuffled[n_test_texts + n_val_texts:])

    train_samples: list = []
    val_samples: list = []
    test_samples: list = []
    for g in train_groups:
        train_samples.extend(groups[g])
    for g in val_groups:
        val_samples.extend(groups[g])
    for g in test_groups:
        test_samples.extend(groups[g])

    os.makedirs(output_dir, exist_ok=True)
    for split_name, split_items in (
        ("train", train_samples), ("val", val_samples), ("test", test_samples)
    ):
        path = os.path.join(output_dir, f"{split_name}.json")
        with open(path, "w", encoding="utf-8") as f:
            if metadata:
                out = dict(metadata)
                out["samples"] = split_items
                json.dump(out, f, ensure_ascii=False)
            else:
                json.dump(split_items, f, ensure_ascii=False)
        print(f"{split_name}: {len(split_items)} samples -> {path}")

    # Archivo auxiliar de auditoría
    split_audit = {
        "group_field": group_field,
        "seed": seed,
        "n_train_groups": len(train_groups),
        "n_val_groups": len(val_groups),
        "n_test_groups": len(test_groups),
        "train_groups": train_groups,
        "val_groups": val_groups,
        "test_groups": test_groups,
        "n_train_samples": len(train_samples),
        "n_val_samples": len(val_samples),
        "n_test_samples": len(test_samples),
    }
    audit_path = os.path.join(output_dir, "text_split.json")
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(split_audit, f, ensure_ascii=False, indent=2)
    print(f"\nSplit por '{group_field}':")
    print(f"  train ({len(train_groups)} grupos, {len(train_samples)} samples)")
    print(f"  val   ({len(val_groups)} grupos, {len(val_samples)} samples): {val_groups}")
    print(f"  test  ({len(test_groups)} grupos, {len(test_samples)} samples): {test_groups}")
    print(f"\nSplit audit saved to: {audit_path}")
