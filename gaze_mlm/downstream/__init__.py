"""Downstream evaluation: linear probing on InterTASS / XNLI-es."""
from gaze_mlm.downstream.linear_probe import (
    DOWNSTREAM_SEED,
    TASKS,
    LinearProbeClassifier,
    ProbeTrainer,
    TaskSpec,
    prepare_dataset,
    run_linear_probe,
)

__all__ = [
    "TASKS",
    "TaskSpec",
    "DOWNSTREAM_SEED",
    "LinearProbeClassifier",
    "ProbeTrainer",
    "prepare_dataset",
    "run_linear_probe",
]
