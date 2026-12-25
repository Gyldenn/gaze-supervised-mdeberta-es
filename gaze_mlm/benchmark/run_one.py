"""Entrena 1 cabeza para 1 (modelo, dataset) y devuelve métricas finales."""
import json
import logging
import os
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from gaze_mlm.benchmark.datasets import TASKS, load_and_tokenize
from gaze_mlm.benchmark.heads import (
    BASE_MODEL_NAME,
    FrozenEncoderClassifier,
    FrozenEncoderRegression,
    FrozenEncoderSpanQA,
    FrozenEncoderTokenTagger,
)
from gaze_mlm.utils import set_seed

logger = logging.getLogger(__name__)


# ── Métricas por tarea ──────────────────────────────────────────────────

def _metrics_classification(num_labels: int) -> Callable:
    def fn(eval_pred):
        preds = np.argmax(eval_pred.predictions, axis=-1)
        labels = eval_pred.label_ids
        out = {"accuracy": float(accuracy_score(labels, preds))}
        if num_labels == 2:
            out["f1_binary"] = float(f1_score(labels, preds, average="binary"))
        else:
            out["f1_macro"] = float(f1_score(labels, preds, average="macro"))
        return out
    return fn


def _metrics_regression(eval_pred) -> dict:
    preds = eval_pred.predictions
    labels = eval_pred.label_ids
    if preds.ndim > 1:
        preds = preds.squeeze(-1)
    pearson_r = float(pearsonr(preds, labels)[0])
    spearman_r = float(spearmanr(preds, labels)[0])
    mse = float(np.mean((preds - labels) ** 2))
    return {"pearson": pearson_r, "spearman": spearman_r, "mse": mse}


def _metrics_token_tagging(label_list: tuple) -> Callable:
    """Métricas a nivel de entidad (seqeval): precision/recall/F1 BIO.

    Ignora posiciones con label=-100 (subwords no-iniciales, padding).
    """
    try:
        from seqeval.metrics import (precision_score, recall_score,
                                      f1_score as seqeval_f1, accuracy_score as seqeval_acc)
    except ImportError as e:
        raise ImportError(
            "seqeval requerido para token_tagging. Instalá con `pip install seqeval`."
        ) from e

    def fn(eval_pred):
        logits = eval_pred.predictions
        labels = eval_pred.label_ids
        preds = np.argmax(logits, axis=-1)
        true_labels, true_preds = [], []
        for p_row, l_row in zip(preds, labels):
            cur_l, cur_p = [], []
            for p, l in zip(p_row, l_row):
                if l == -100:
                    continue
                cur_l.append(label_list[int(l)])
                cur_p.append(label_list[int(p)])
            if cur_l:
                true_labels.append(cur_l)
                true_preds.append(cur_p)
        if not true_labels:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0}
        return {
            "precision": float(precision_score(true_labels, true_preds)),
            "recall": float(recall_score(true_labels, true_preds)),
            "f1": float(seqeval_f1(true_labels, true_preds)),
            "accuracy": float(seqeval_acc(true_labels, true_preds)),
        }
    return fn


def _metrics_qa(eval_pred) -> dict:
    """EM y F1 a nivel token-position (no a nivel string).

    Esto es una aproximación: el EM/F1 oficial de SQuAD/MLQA compara strings
    normalizadas. Acá comparamos posiciones de tokens predichas vs gold.
    Suficiente para ranking entre modelos sobre el mismo dataset.
    """
    start_logits, end_logits = eval_pred.predictions
    start_gold = eval_pred.label_ids[0] if isinstance(eval_pred.label_ids, tuple) else None
    end_gold = eval_pred.label_ids[1] if isinstance(eval_pred.label_ids, tuple) else None
    if start_gold is None:
        # En algunos setups label_ids viene concatenado
        return {"exact_match": 0.0, "f1": 0.0}

    pred_start = np.argmax(start_logits, axis=-1)
    pred_end = np.argmax(end_logits, axis=-1)

    em_count = 0
    f1_total = 0.0
    n = len(start_gold)
    for i in range(n):
        ps, pe = int(pred_start[i]), int(pred_end[i])
        gs, ge = int(start_gold[i]), int(end_gold[i])
        if ps == gs and pe == ge:
            em_count += 1
        # F1 sobre conjunto de posiciones de tokens cubiertas
        pred_tokens = set(range(min(ps, pe), max(ps, pe) + 1))
        gold_tokens = set(range(min(gs, ge), max(gs, ge) + 1))
        if not pred_tokens or not gold_tokens:
            f1_total += 0.0
            continue
        common = len(pred_tokens & gold_tokens)
        if common == 0:
            f1_total += 0.0
            continue
        prec = common / len(pred_tokens)
        rec = common / len(gold_tokens)
        f1_total += 2 * prec * rec / (prec + rec)

    return {
        "exact_match": em_count / max(n, 1),
        "f1": f1_total / max(n, 1),
    }


# ── Persistencia de predicciones para significance testing ─────────────

def _save_predictions(path: str, preds_obj, task_type: str) -> None:
    """Vuelca y_true y predicciones (argmax para clasif, valor crudo para reg).

    Formato JSON serializable. Para span_qa guarda start/end por separado.
    """
    out = {"task_type": task_type}
    if task_type == "classification":
        logits = preds_obj.predictions
        out["y_true"] = preds_obj.label_ids.tolist()
        out["predictions"] = np.argmax(logits, axis=-1).tolist()
        out["logits"] = logits.astype(np.float32).tolist()
    elif task_type == "token_tagging":
        logits = preds_obj.predictions
        labels = preds_obj.label_ids
        preds = np.argmax(logits, axis=-1)
        # Aplanar y conservar solo posiciones con label != -100
        flat_y, flat_p = [], []
        for p_row, l_row in zip(preds, labels):
            for p, l in zip(p_row, l_row):
                if l == -100:
                    continue
                flat_y.append(int(l))
                flat_p.append(int(p))
        out["y_true"] = flat_y
        out["predictions"] = flat_p
    elif task_type == "regression":
        preds = preds_obj.predictions
        if preds.ndim > 1:
            preds = preds.squeeze(-1)
        out["y_true"] = preds_obj.label_ids.tolist()
        out["predictions"] = preds.tolist()
    elif task_type == "span_qa":
        start_logits, end_logits = preds_obj.predictions
        label_ids = preds_obj.label_ids
        start_gold = label_ids[0] if isinstance(label_ids, tuple) else label_ids
        end_gold = label_ids[1] if isinstance(label_ids, tuple) else label_ids
        out["y_true_start"] = np.asarray(start_gold).tolist()
        out["y_true_end"] = np.asarray(end_gold).tolist()
        out["pred_start"] = np.argmax(start_logits, axis=-1).tolist()
        out["pred_end"] = np.argmax(end_logits, axis=-1).tolist()
    else:
        out["raw_preds"] = preds_obj.predictions.tolist() if hasattr(preds_obj.predictions, "tolist") else None
        out["y_true"] = preds_obj.label_ids.tolist() if hasattr(preds_obj.label_ids, "tolist") else None
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)


# ── HeadOnlyTrainer: solo guarda la cabeza, no el encoder enorme ────────

class HeadOnlyTrainer(Trainer):
    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        output_dir = output_dir or self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        # Guardar todo lo que NO sea el encoder
        to_save = {k: v for k, v in self.model.state_dict().items()
                   if not k.startswith("encoder.")}
        torch.save(to_save, os.path.join(output_dir, "head.pt"))


class _TokenTagCollator:
    """Pad input_ids/attention_mask + pad labels con -100 (ignored en loss/eval)."""

    def __init__(self, tokenizer):
        self.pad = DataCollatorWithPadding(tokenizer=tokenizer)

    def __call__(self, features):
        labels = [f["labels"] for f in features]
        max_len = max(len(l) for l in labels)
        # Para que `DataCollatorWithPadding` pad input_ids/attn correctamente:
        feats_clean = [{k: v for k, v in f.items() if k != "labels"}
                       for f in features]
        batch = self.pad(feats_clean)
        padded_labels = []
        for l in labels:
            l_list = l.tolist() if hasattr(l, "tolist") else list(l)
            padded_labels.append(l_list + [-100] * (max_len - len(l_list)))
        # input_ids podría estar pad a una longitud distinta; alineamos.
        in_len = batch["input_ids"].size(1)
        final_labels = []
        for l in padded_labels:
            if len(l) < in_len:
                l = l + [-100] * (in_len - len(l))
            elif len(l) > in_len:
                l = l[:in_len]
            final_labels.append(l)
        batch["labels"] = torch.tensor(final_labels, dtype=torch.long)
        return batch


class QACollator:
    """Collator para span QA: pad input_ids/attention_mask/token_type_ids,
    y mantiene start_positions/end_positions como tensores."""

    def __init__(self, tokenizer):
        self.pad = DataCollatorWithPadding(tokenizer=tokenizer)

    def __call__(self, features):
        starts = torch.tensor([f["start_positions"] for f in features], dtype=torch.long)
        ends = torch.tensor([f["end_positions"] for f in features], dtype=torch.long)
        feats_clean = [{k: v for k, v in f.items()
                        if k not in ("start_positions", "end_positions")}
                       for f in features]
        batch = self.pad(feats_clean)
        batch["start_positions"] = starts
        batch["end_positions"] = ends
        return batch


# ── Entry point ────────────────────────────────────────────────────────

def train_one(
    model_dir_or_name: str,
    task_name: str,
    output_dir: str,
    num_epochs: int = 5,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    seed: int = 13,
    early_stopping_patience: int = 2,
    train_subset_pct: float = 1.0,
    train_subset_seed: int = 13,
) -> dict:
    """Entrena UNA cabeza nueva sobre 1 modelo en 1 dataset, retorna métricas.

    train_subset_pct: si < 1.0, muestrea ese fracción del train (sample
        efficiency curves). El subset es shuffled con `train_subset_seed`
        antes del select, así dos modelos con el mismo seed ven los mismos
        ejemplos (comparación fair).
    """
    set_seed(seed)
    spec = TASKS[task_name]
    logger.info(f"[{task_name} × {os.path.basename(model_dir_or_name.rstrip('/'))}]")
    logger.info(f"  task_type: {spec.task_type}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    train_ds, eval_ds, _ = load_and_tokenize(task_name, tokenizer)
    if train_subset_pct < 1.0:
        n_target = max(1, int(round(len(train_ds) * train_subset_pct)))
        train_ds = train_ds.shuffle(seed=train_subset_seed).select(range(n_target))
        logger.info(f"  [sample efficiency] using {train_subset_pct*100:.1f}% "
                    f"of train → {len(train_ds)} samples (seed={train_subset_seed})")
    logger.info(f"  train: {len(train_ds)}  eval: {len(eval_ds)}")

    # Construir cabeza según tarea
    if spec.task_type == "classification":
        model = FrozenEncoderClassifier(
            model_dir_or_name=model_dir_or_name,
            num_labels=spec.num_labels,
        )
        compute_metrics = _metrics_classification(spec.num_labels)
        collator = DataCollatorWithPadding(tokenizer=tokenizer)
        metric_for_best = spec.primary_metric
        greater_is_better = True
    elif spec.task_type == "regression":
        model = FrozenEncoderRegression(model_dir_or_name=model_dir_or_name)
        compute_metrics = _metrics_regression
        collator = DataCollatorWithPadding(tokenizer=tokenizer)
        metric_for_best = spec.primary_metric  # spearman, mayor es mejor
        greater_is_better = True
    elif spec.task_type == "span_qa":
        model = FrozenEncoderSpanQA(model_dir_or_name=model_dir_or_name)
        compute_metrics = _metrics_qa
        collator = QACollator(tokenizer)
        metric_for_best = spec.primary_metric  # f1, mayor es mejor
        greater_is_better = True
    elif spec.task_type == "token_tagging":
        model = FrozenEncoderTokenTagger(
            model_dir_or_name=model_dir_or_name,
            num_labels=spec.num_labels,
        )
        # CoNLL-2002 es es nuestra única task token_tagging por ahora —
        # podríamos colgar label_list de spec si se generaliza más adelante.
        from gaze_mlm.benchmark.datasets import NER_BIO_LABELS
        compute_metrics = _metrics_token_tagging(NER_BIO_LABELS)
        # Collator estándar pad pero también labels per-token con value -100
        collator = _TokenTagCollator(tokenizer)
        metric_for_best = spec.primary_metric  # f1, mayor es mejor
        greater_is_better = True
    else:
        raise ValueError(f"task_type desconocido: {spec.task_type}")

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    logger.info(f"  trainable: {n_trainable:,}  total: {n_total:,}  "
                f"({n_trainable/n_total*100:.4f}%)")

    # Para span_qa hay 2 label columns; HF necesita saberlo explícitamente
    # para incluirlas en eval_pred.label_ids (sino devuelve None y
    # compute_metrics no recibe los gold labels).
    extra_args = {}
    if spec.task_type == "span_qa":
        extra_args["label_names"] = ["start_positions", "end_positions"]

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.0,
        warmup_ratio=0.1,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model=metric_for_best,
        greater_is_better=greater_is_better,
        logging_steps=50,
        seed=seed,
        report_to="none",
        save_total_limit=1,
        remove_unused_columns=False,  # span_qa necesita start/end_positions
        **extra_args,
    )

    callbacks = []
    if early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=early_stopping_patience))

    trainer = HeadOnlyTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=callbacks,
    )

    logger.info(f"  *** training (head-only) ***")
    trainer.train()

    logger.info(f"  *** final eval ***")
    metrics = trainer.evaluate()

    # ── Predicciones per-sample para significance testing posterior ──
    # Guardamos arrays raw (no agregados) que después consumimos en
    # gaze_mlm.evaluation.significance: paired_bootstrap + Cohen's d.
    preds_obj = trainer.predict(eval_ds)
    pred_path = os.path.join(output_dir, "predictions.json")
    _save_predictions(pred_path, preds_obj, spec.task_type)

    # Guardar todo
    os.makedirs(output_dir, exist_ok=True)
    to_save = {k: v for k, v in model.state_dict().items()
               if not k.startswith("encoder.")}
    torch.save(to_save, os.path.join(output_dir, "head.pt"))
    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # curves
    curves = {}
    for entry in trainer.state.log_history:
        epoch = entry.get("epoch")
        if epoch is None:
            continue
        for k, v in entry.items():
            if k in ("epoch", "step", "learning_rate", "grad_norm"):
                continue
            curves.setdefault(k, []).append((epoch, v))
    with open(os.path.join(output_dir, "curves.json"), "w", encoding="utf-8") as f:
        json.dump(curves, f, indent=2)

    logger.info(f"  saved → {output_dir}")
    return metrics
