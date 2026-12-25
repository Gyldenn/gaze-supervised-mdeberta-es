"""Curvas de sample efficiency para exp8 y exp9 (dic. 2026).

Mismo config que la corrida de los 8 modelos (`_run_efficiency_exp3456.py`):
tasks PAWS-X, InterTASS y WikiNeural-es (XQuAD quedó retirada), fracciones
1/5/10/25/100 %, 5 épocas, batch 32, lr 1e-3, seed 13, subset seed 13.

Escribe en un directorio propio (`result_efficiency_exp89/`) para no tocar
`result_efficiency/`. Con `--with_exp3` re-corre también exp3 sobre el mismo
directorio, como control de que el pipeline actual reproduce sus valores.
Correr desde la raíz del repo, con GAZE_BASE_MODEL=microsoft/mdeberta-v3-base.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root (gaze_mlm)
sys.path.insert(0, str(Path(__file__).resolve().parent))          # scripts/ (sibling import)
from gaze_mlm.benchmark.heads import BASE_MODEL_NAME
from run_sample_efficiency import run_sample_efficiency

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output_dir", default="result_efficiency_exp89")
    ap.add_argument("--with_exp3", default=None,
                    help="Path al checkpoint de exp3 para re-correrlo como control.")
    args = ap.parse_args()

    print(f"[driver] BASE_MODEL_NAME = {BASE_MODEL_NAME}", flush=True)
    assert "mdeberta" in BASE_MODEL_NAME, (
        f"Tokenizer base es {BASE_MODEL_NAME!r}, no mDeBERTa. "
        "Exportá GAZE_BASE_MODEL=microsoft/mdeberta-v3-base antes de correr."
    )
    models = [
        ("exp8_fixprops4_linear", "result/exp8_fixprops4_linear"),
        ("exp9_fixprops4_mlp64", "result/exp9_fixprops4_mlp64"),
    ]
    if args.with_exp3:
        models.insert(0, ("exp3_fixprops_4", args.with_exp3))
    run_sample_efficiency(
        output_dir=args.output_dir,
        models=models,
        tasks=["paws_x", "intertass", "wikineural_es"],
        pcts=[0.01, 0.05, 0.10, 0.25, 1.00],
        num_epochs=5, batch_size=32, learning_rate=1e-3,
        seed=13, train_subset_seed=13,
    )
