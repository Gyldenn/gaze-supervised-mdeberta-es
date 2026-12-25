"""Benchmark module: linear-probing-style evaluation on Spanish NLP datasets.

Setup:
  - Encoder frozen (no_grad).
  - Cabeza nueva por dataset, 2 hidden layers + capa final, dropout 0.1.
  - Activación intermedia: GELU (matchea la del encoder mDeBERTa).
  - Activación final:
      * Clasificación → identidad (CE/BCE aplican softmax/sigmoid internos).
      * Regresión STS → sigmoid templada * 5 (ver heads.py).
      * Span QA → 2 cabezas linear (start, end), sin activación.

Datasets evaluados:
  - PAWS-X (es): paráfrasis binaria.
  - XNLI (es): NLI 3-clase.
  - InterTASS: sentimiento 3-clase.
  - STS17 (es-es): regresión [0, 5].
  - MLQA (es-es): QA span extractivo.

Modelos evaluados:
  - microsoft/mdeberta-v3-base (sin pre-train extra).
  - result/exp1_baseline, exp2_scanpath, exp3_fixprops_4, exp4_fixprops_11.
"""
from gaze_mlm.benchmark.heads import (
    FrozenEncoderClassifier,
    FrozenEncoderRegression,
    FrozenEncoderSpanQA,
)
from gaze_mlm.benchmark.runner import run_benchmark

__all__ = [
    "FrozenEncoderClassifier",
    "FrozenEncoderRegression",
    "FrozenEncoderSpanQA",
    "run_benchmark",
]
