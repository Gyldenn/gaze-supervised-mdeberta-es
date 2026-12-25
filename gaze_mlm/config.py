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
    # Backbone con pre-entrenamiento MLM GENUINO (RoBERTa monolingüe español).
    # mDeBERTa-v3 (RTD/ELECTRA) quedó descartado para los re-runs: no tiene
    # cabeza MLM real ni vio [MASK] en pre-training (ver resultados_sprint.md
    # §6). Sigue soportado vía get_gaze_model_class para cargar checkpoints
    # viejos: --model_name microsoft/mdeberta-v3-base.
    model_name: str = "xlm-roberta-base"
    # mode 0: baseline MLM puro (sin scanpath, sin fixprops)
    # mode 1: MLM + rama scanpath GRU
    # mode 2: MLM + rama scanpath + cabeza fixprops
    mode: int = 1
    gru_dropout: float = 0.1
    lambda_mlm_standard: float = 1.0  # λ₀: peso de L_mlm_standard (1.0 = default histórico)
    lambda_scanpath: float = 0.5      # λ₁: peso de L_mlm_scanpath
    lambda_fixprops: float = 0.5      # λ₂: peso de L_fixation_properties
    # Si > 0, durante los primeros N epochs el encoder (deberta + cls) queda
    # frozen y solo se entrenan sp_encoder + fixprop_head. Útil cuando esas
    # ramas auxiliares arrancan random y sus gradientes ruidosos podrían
    # dañar los pesos pre-entrenados del encoder.
    freeze_encoder_warmup_epochs: int = 0

    # ── Training ─────────────────────────────────────────────────────
    output_dir: str = "result/mlm_gaze"
    num_epochs: int = 20
    batch_size: int = 32
    eval_batch_size: int = 64
    gradient_accumulation_steps: int = 1
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    # Precisión mixta: bf16 preferido (estable; el fp16 produjo overflows/NaN
    # intermitentes en los runs v3). Si la GPU no soporta bf16 (pre-Ampere),
    # train.py cae a fp16 solo si fp16=True; si no, fp32.
    bf16: bool = True
    fp16: bool = False
    seed: int = 42
    logging_steps: int = 50
    logging_strategy: str = "epoch"
    eval_strategy: str = "epoch"
    eval_steps: int = 500     # solo aplica si eval_strategy="steps"
    save_strategy: str = "epoch"
    save_steps: int = 500     # solo aplica si save_strategy="steps"; debe matchear eval_steps si load_best_model_at_end=True
    early_stopping_patience: int = 3
    # Si True, al final de cada epoch se corre evaluate() sobre el train set
    # con los pesos finales del epoch. Produce un "train_loss" real (sin sesgo
    # del promedio acumulado durante el epoch), alineado con eval_loss.
    # Default False desde los re-runs RoBERTa: con evals intra-epoch
    # (eval_strategy=steps) evaluar el train completo en cada eval es
    # prohibitivo (86k muestras × ~10 evals/epoch).
    log_train_eval: bool = False

    # ── Selección de best model por linear probe ─────────────────────
    # Si True, en cada evaluación se computa la accuracy de un probe lineal
    # (LogisticRegression, k-fold CV) sobre embeddings congelados del encoder
    # contra un set fijo etiquetado (probe_data_file, generado por
    # scripts/build_probe_data.py). Esa métrica (`eval_probe_score`) decide
    # best checkpoint y early stopping — en lugar de la loss MLM, que es mal
    # proxy del uso downstream (ver resultados_sprint.md).
    probe_selection: bool = True
    probe_data_file: str = "data/probe_intertass.json"
    probe_max_samples: int = 1000
    probe_cv_folds: int = 5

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
    # Arquitectura de la cabeza fixprops (agregado en dic. 2026 para exp8/exp9):
    #   "mlp"    768→512→256→K (la de exp3/exp4/exp6; default, no cambia nada)
    #   "linear" 768→K, sin capas ocultas (exp8)
    #   "mlp64"  768→64→K, una capa oculta chica (exp9)
    fixprop_head_arch: str = "mlp"

    # ── Selección de pesos finales (agregado en dic. 2026 para exp8/exp9) ──
    # exp1–exp7 terminaron evaluando los pesos del ÚLTIMO paso (el override de
    # _save_checkpoint de entonces no guardaba checkpoints, así que
    # load_best_model_at_end no tenía qué cargar). Con el trainer actual eso ya
    # no pasa: para replicar aquel comportamiento hay que pasar
    # --load_best_model_at_end False --save_strategy no.
    load_best_model_at_end: bool = True
