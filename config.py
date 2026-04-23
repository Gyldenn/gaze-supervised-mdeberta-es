"""Configuration dataclass for self-supervised gaze-supervised MLM training."""
from dataclasses import dataclass, field
from typing import Optional, Tuple


# Las 11 medidas de eye-tracking del corpus, en orden canónico. `fixprops_used`
# debe ser un subconjunto de estos nombres (cualquier orden permitido).
#   FFD  - First Fixation Duration
#   SFD  - Single Fixation Duration
#   FPRT - First Pass Reading Time / Gaze Duration
#   RPD  - Regression Path Duration
#   TFD  - Total Fixation Duration
#   RRT  - Re-Reading Time (RPD − FPRT)
#   SPRT - Second Pass Reading Time
#   FC   - Fixation Count
#   RC   - Regression Count
#   LS   - Likelihood of Skipping
#   RR   - Regression Rate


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
    # mode 0: baseline MLM puro (sin scanpath, sin fixprops)
    # mode 1: MLM + rama scanpath GRU
    # mode 2: MLM + rama scanpath + cabeza fixprops
    mode: int = 1
    gru_dropout: float = 0.1
    lambda_scanpath: float = 0.5      # λ₁: peso de L_mlm_scanpath
    lambda_fixprops: float = 0.3      # λ₂: peso de L_fixation_properties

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
    # Subconjunto de las 11 medidas del corpus a usar como objetivo de la
    # cabeza fixprops. Default = las 4 del paper original (FFD, TFD, FC, RR).
    # Podés pasar cualquier subset por CLI con `--fixprops_used FFD TFD FC RR`.
    fixprops_used: Tuple[str, ...] = field(
        default_factory=lambda: ("FFD", "TFD", "FC", "RR")
    )
    # Pesos por canal de pérdida (uno por cada medida en fixprops_used).
    # Si es None o longitud 0, se usa peso 1.0 para todos.
    fixprop_weights: Optional[Tuple[float, ...]] = None
    normalize_fixprops: bool = True
