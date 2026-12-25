"""Rebuild result_probing/comparison.{json,png} from all per-model results.json.

Lee todos los result_probing/<alias>/results.json y regenera el agregado
comparison.json y la figura comparison.png (reusa plot_comparison del script
de probing). Mantiene un orden canónico de modelos.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent  # PLM-GS/
PROBING_DIR = ROOT / "result_probing"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probing_reading_time import plot_comparison  # noqa: E402

# Orden canónico para que la leyenda quede consistente con el resto del repo.
ORDER = [
    "mdeberta_base_original",
    "exp1_baseline",
    "exp2_scanpath",
    "exp3_fixprops_4",
    "exp4_fixprops_11",
    "exp5_balanced_loss",
    "exp6_fixprops4_balanced",
    "exp7_random_scanpath",
]


def main():
    found = {}
    for d in PROBING_DIR.iterdir():
        rj = d / "results.json"
        if d.is_dir() and rj.is_file():
            found[d.name] = json.loads(rj.read_text(encoding="utf-8"))

    ordered = {a: found[a] for a in ORDER if a in found}
    # Cualquier alias extra no listado, al final.
    for a in sorted(found):
        if a not in ordered:
            ordered[a] = found[a]

    out_json = PROBING_DIR / "comparison.json"
    out_json.write_text(json.dumps(ordered, indent=2), encoding="utf-8")
    print(f"wrote {out_json} with {len(ordered)} models: {list(ordered)}")

    plot_comparison(ordered, str(PROBING_DIR / "comparison.png"))


if __name__ == "__main__":
    main()
