"""Configuration dataclass for self-supervised gaze-supervised MLM training."""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class GazeMLMConfig:
    """All hyperparameters for MLM pre-training with scanpath supervision."""

    # ── Data ─────────────────────────────────────────────────────────
    train_file: str = "data/train.json"
    val_file: str = "data/val.json"
    test_file: Optional[str] = "data/test.json"
    max_seq_length: int = 128
    max_scanpath_length: int = 200
    mlm_probability: float = 0.15

    # ── Model ────────────────────────────────────────────────────────
    model_name: str = "microsoft/mdeberta-v3-base"
    mode: int = 1  # 1: MLM + scanpath branch. 2: + fixation-property head.
    gru_dropout: float = 0.1
    lambda_scanpath: float = 0.5      # λ₁: weight of L_mlm_scanpath
    lambda_fixprops: float = 0.3      # λ₂: weight of L_fixation_properties
    unfixated_strategy: str = "exclude"  # "exclude" | "append" — how to handle tokens never fixated

    # ── Training ─────────────────────────────────────────────────────
    output_dir: str = "result/mlm_gaze"
    num_epochs: int = 20
    batch_size: int = 32
    eval_batch_size: int = 64
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    fp16: bool = True
    seed: int = 42
    logging_steps: int = 50
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    early_stopping_patience: int = 3

    # ── Fixation properties (mode 2) ─────────────────────────────────
    # Order: [num_fixations (log1p), has_regression]. Our raw data lacks
    # per-fixation durations (fix_dur is always 0), so duration channels
    # are dropped entirely.
    num_fixprops: int = 2
    # Per-property loss weights; has_regression (last) uses BCE, num_fix uses MSE.
    fixprop_weights: tuple = field(default_factory=lambda: (1.0, 1.0))
    normalize_fixprops: bool = True
