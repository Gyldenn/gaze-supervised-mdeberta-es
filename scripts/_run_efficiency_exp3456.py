"""Completa la tabla de sample efficiency con exp3/exp4/exp5/exp6.

Corre `run_sample_efficiency` con los 8 modelos: los 4 originales
(mdeberta_original, exp1, exp2, exp7) ya tienen metrics.json en disco y se
SALTAN (el chequeo de skip ocurre antes de mirar el path del modelo), así que
sus paths placeholder no se usan; solo se computan exp3/4/5/6.

Mismo config que la corrida original (tasks, pcts, epochs, bs, lr, seed) para
que las celdas sean comparables. Corre desde la raíz del repo en oficina.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root (gaze_mlm)
sys.path.insert(0, str(Path(__file__).resolve().parent))          # scripts/ (sibling import)
from gaze_mlm.benchmark.heads import BASE_MODEL_NAME
from run_sample_efficiency import run_sample_efficiency

CK = "checkpoints"  # dir donde se suben los _v3
MODELS = [
    ("mdeberta_original", BASE_MODEL_NAME),     # skip (metrics existen)
    ("exp1_baseline", "SKIP"),                  # skip
    ("exp2_scanpath", "SKIP"),                  # skip
    ("exp3_fixprops_4", f"{CK}/exp3_fixprops_4_v3"),
    ("exp4_fixprops_11", f"{CK}/exp4_fixprops_11_v3"),
    ("exp5_balanced_loss", f"{CK}/exp5_balanced_loss_v3"),
    ("exp6_fixprops4_balanced", f"{CK}/exp6_fixprops4_balanced_v3"),
    ("exp7_random_scanpath", "SKIP"),           # skip
]

if __name__ == "__main__":
    print(f"[driver] BASE_MODEL_NAME = {BASE_MODEL_NAME}", flush=True)
    assert "mdeberta" in BASE_MODEL_NAME, (
        f"Tokenizer base es {BASE_MODEL_NAME!r}, no mDeBERTa. "
        "Exportá GAZE_BASE_MODEL=microsoft/mdeberta-v3-base antes de correr."
    )
    run_sample_efficiency(
        output_dir="result_efficiency",
        models=MODELS,
        tasks=["paws_x", "intertass", "wikineural_es", "xquad"],
        pcts=[0.01, 0.05, 0.10, 0.25, 1.00],
        num_epochs=5, batch_size=32, learning_rate=1e-3,
        seed=13, train_subset_seed=13,
    )
