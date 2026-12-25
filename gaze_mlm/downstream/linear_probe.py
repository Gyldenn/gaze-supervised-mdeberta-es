"""Linear probing: train only a classification head on top of a FROZEN encoder.

The encoder is NOT modified — only the weights of a random-init `Linear(H, K)`
that consumes the [CLS] embedding are trained. Standard setup to evaluate the
quality of the representations learned during pre-training.

Tasks (datos exactos del repo de referencia):
  - intertass:  parquet de iberbench/iberbench_all (4.797 filas), split
                sintético estratificado 80/20 con seed=13.
  - xnli_es:    `load_dataset("xnli", "es")`, train+validation oficiales.

Reglas comunes:
  - cap_dataset(seed=13): si el split supera --max_*_samples, baraja con
    seed=13 y selecciona range(max_samples).
  - Para downstream, el seed por defecto es 13 (no 42 como en el MLM).
"""
import json
import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoConfig,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from transformers.modeling_outputs import SequenceClassifierOutput

from gaze_mlm.model import get_gaze_model_class
from gaze_mlm.utils import set_seed

logger = logging.getLogger(__name__)

# Base de la familia vigente (RoBERTa-bne). Para checkpoints mDeBERTa viejos:
# GAZE_BASE_MODEL=microsoft/mdeberta-v3-base.
BASE_MODEL_NAME = os.environ.get("GAZE_BASE_MODEL", "xlm-roberta-base")

# Seed por defecto para downstream (distinto del seed=42 del pre-training).
# Coincide con `low_resource_data_seed` y los `seed13` de las corridas
# documentadas del repo de referencia.
DOWNSTREAM_SEED = 13

INTERTASS2020_URL = (
    "https://huggingface.co/datasets/iberbench/iberbench_all/resolve/main/"
    "iberlef-tass-sentiment_analysis-2020-spanish/"
    "train-00000-of-00001.parquet?download=true"
)


@dataclass
class TaskSpec:
    name: str
    text_fields: tuple
    num_labels: int
    max_seq_length: int


TASKS = {
    "intertass": TaskSpec(
        name="intertass",
        text_fields=("text",),
        num_labels=3,
        max_seq_length=128,
    ),
    "xnli_es": TaskSpec(
        name="xnli_es",
        text_fields=("premise", "hypothesis"),
        num_labels=3,
        max_seq_length=256,
    ),
}


def cap_dataset(ds: Dataset, max_samples: Optional[int], seed: int = DOWNSTREAM_SEED) -> Dataset:
    """Shuffle with `seed` and select first `max_samples` (no-op if not exceeded)."""
    if max_samples is None or len(ds) <= max_samples:
        return ds
    return ds.shuffle(seed=seed).select(range(max_samples))


def _ensure_intertass_parquet(cache_dir: str) -> Path:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = cache_dir / "intertass2020_train.parquet"
    if parquet_path.exists():
        logger.info(f"  parquet ya cacheado: {parquet_path}")
        return parquet_path
    logger.info(f"  descargando parquet de InterTASS 2020 → {parquet_path}")
    urllib.request.urlretrieve(INTERTASS2020_URL, str(parquet_path))
    logger.info(f"  descarga OK ({parquet_path.stat().st_size // 1024} KB)")
    return parquet_path


def load_intertass_2020(cache_dir: str, seed: int = DOWNSTREAM_SEED) -> DatasetDict:
    """Reproduce el loader del repo: parquet → DataFrame → split 80/20 estratif."""
    import pandas as pd
    parquet_path = _ensure_intertass_parquet(cache_dir)
    df = pd.read_parquet(parquet_path)
    df = df[["text", "label", "language"]].dropna(
        subset=["text", "label"]
    ).reset_index(drop=True)
    df["label"] = df["label"].astype(str)

    ds = Dataset.from_pandas(df, preserve_index=False)
    ds = ds.class_encode_column("label")
    split = ds.train_test_split(
        test_size=0.2,
        seed=seed,
        stratify_by_column="label",
    )
    return DatasetDict({"train": split["train"], "validation": split["test"]})


def load_xnli_es() -> DatasetDict:
    ds = load_dataset("xnli", "es")
    return DatasetDict({"train": ds["train"], "validation": ds["validation"]})


def load_task_raw(task: str, intertass_cache_dir: str, seed: int) -> DatasetDict:
    if task == "intertass":
        return load_intertass_2020(intertass_cache_dir, seed=seed)
    elif task == "xnli_es":
        return load_xnli_es()
    raise ValueError(f"Unknown task: {task}")


class LinearProbeClassifier(nn.Module):
    """mDeBERTa encoder frozen + Linear(H, num_labels) random-init.

    En forward, el encoder corre dentro de torch.no_grad() — no produce
    gradientes ni guarda activations para backward, lo cual baja MUCHO
    el uso de memoria y permite usar batches grandes incluso en GPUs chicas.
    """

    def __init__(
        self,
        base_model_dir: str,
        num_labels: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        # Config + clase gaze resueltos desde el PROPIO checkpoint (soporta
        # RoBERTa y mDeBERTa indistintamente).
        cfg = AutoConfig.from_pretrained(base_model_dir)
        gaze_cls = get_gaze_model_class(base_model_dir)
        # mode=0 → descarta sp_encoder y fixprop_head limpiamente
        full = gaze_cls.from_pretrained(
            base_model_dir,
            config=cfg,
            mode=0,
            torch_dtype=torch.float32,
        )
        self.encoder = full.encoder_backbone
        del full

        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.encoder.config.hidden_size, num_labels)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def train(self, mode: bool = True):
        """Override: encoder NUNCA pasa a train mode (queda eval)."""
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(
        self,
        input_ids,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
    ):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        with torch.no_grad():
            enc = self.encoder(**kwargs)
        cls_emb = enc.last_hidden_state[:, 0, :]
        cls_emb = self.dropout(cls_emb)
        logits = self.head(cls_emb)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)
        return SequenceClassifierOutput(loss=loss, logits=logits)


def prepare_dataset(
    spec: TaskSpec,
    tokenizer,
    intertass_cache_dir: str,
    max_train_samples: Optional[int],
    max_eval_samples: Optional[int],
    seed: int,
) -> Tuple[Dataset, Dataset]:
    raw = load_task_raw(spec.name, intertass_cache_dir, seed)

    train_ds = cap_dataset(raw["train"], max_train_samples, seed=DOWNSTREAM_SEED)
    eval_ds = cap_dataset(raw["validation"], max_eval_samples, seed=DOWNSTREAM_SEED)

    def tok(batch):
        if len(spec.text_fields) == 1:
            return tokenizer(
                batch[spec.text_fields[0]],
                truncation=True, max_length=spec.max_seq_length, padding=False,
            )
        return tokenizer(
            batch[spec.text_fields[0]],
            batch[spec.text_fields[1]],
            truncation=True, max_length=spec.max_seq_length, padding=False,
        )

    cols_to_remove_train = [c for c in train_ds.column_names if c not in ("label",)]
    cols_to_remove_eval = [c for c in eval_ds.column_names if c not in ("label",)]
    train_ds = train_ds.map(tok, batched=True, remove_columns=cols_to_remove_train)
    eval_ds = eval_ds.map(tok, batched=True, remove_columns=cols_to_remove_eval)

    train_ds = train_ds.rename_column("label", "labels")
    eval_ds = eval_ds.rename_column("label", "labels")

    keep = ["input_ids", "attention_mask", "labels"]
    if "token_type_ids" in train_ds.column_names:
        keep.append("token_type_ids")
    train_ds.set_format(type="torch", columns=keep)
    eval_ds.set_format(type="torch", columns=keep)

    return train_ds, eval_ds


def compute_metrics(eval_pred):
    preds = np.argmax(eval_pred.predictions, axis=-1)
    labels = eval_pred.label_ids
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_macro": float(f1_score(labels, preds, average="macro")),
        "f1_weighted": float(f1_score(labels, preds, average="weighted")),
    }


class ProbeTrainer(Trainer):
    """Trainer estándar pero solo guarda el head (no el encoder enorme)."""
    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        output_dir = output_dir or self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        torch.save(self.model.head.state_dict(),
                   os.path.join(output_dir, "head.pt"))


def run_linear_probe(
    base_model_dir: str,
    task: str,
    output_dir: str,
    num_epochs: int = 5,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    seed: int = DOWNSTREAM_SEED,
    max_train_samples: Optional[int] = None,
    max_eval_samples: Optional[int] = None,
    intertass_cache_dir: str = "data/intertass_cache",
    early_stopping_patience: int = 2,
) -> dict:
    """Run a full linear-probe training; return the final eval metrics."""
    set_seed(seed)
    spec = TASKS[task]
    logger.info(f"Task: {spec.name}")
    logger.info(f"Base model: {base_model_dir}")
    logger.info(f"Seed: {seed}  (cap_dataset usa seed={DOWNSTREAM_SEED})")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    train_ds, eval_ds = prepare_dataset(
        spec, tokenizer,
        intertass_cache_dir=intertass_cache_dir,
        max_train_samples=max_train_samples,
        max_eval_samples=max_eval_samples,
        seed=seed,
    )
    logger.info(f"Train: {len(train_ds)}  Eval: {len(eval_ds)}")

    model = LinearProbeClassifier(
        base_model_dir=base_model_dir,
        num_labels=spec.num_labels,
    )
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable: {n_trainable:,}  Total: {n_total:,}  "
                f"(ratio {n_trainable/n_total*100:.4f}%)")

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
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
        metric_for_best_model="accuracy",
        greater_is_better=True,
        logging_steps=50,
        seed=seed,
        report_to="none",
        save_total_limit=1,
    )

    callbacks = []
    if early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(
            early_stopping_patience=early_stopping_patience))

    trainer = ProbeTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=callbacks,
    )

    logger.info("*** Training (linear probe) ***")
    trainer.train()
    logger.info("*** Final evaluation ***")
    metrics = trainer.evaluate()
    logger.info(f"Final metrics: {metrics}")

    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.head.state_dict(),
               os.path.join(output_dir, "head.pt"))

    with open(os.path.join(output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    curves = {"train_loss": [], "eval_loss": [], "eval_accuracy": [],
              "eval_f1_macro": [], "eval_f1_weighted": []}
    for entry in trainer.state.log_history:
        epoch = entry.get("epoch")
        if epoch is None:
            continue
        if "eval_loss" in entry:
            curves["eval_loss"].append((epoch, entry["eval_loss"]))
            for k in ("eval_accuracy", "eval_f1_macro", "eval_f1_weighted"):
                if k in entry:
                    curves[k].append((epoch, entry[k]))
        elif "loss" in entry:
            curves["train_loss"].append((epoch, entry["loss"]))
    with open(os.path.join(output_dir, "curves.json"), "w") as f:
        json.dump(curves, f, indent=2)

    with open(os.path.join(output_dir, "summary.txt"), "w") as f:
        f.write("=" * 70 + "\n")
        f.write(f" Linear probe — {spec.name}\n")
        f.write("=" * 70 + "\n")
        f.write(f"Base model:           {base_model_dir}\n")
        f.write(f"Train samples:        {len(train_ds)}"
                f"  (max_train_samples={max_train_samples})\n")
        f.write(f"Eval samples:         {len(eval_ds)}"
                f"  (max_eval_samples={max_eval_samples})\n")
        f.write(f"Trainable:            {n_trainable:,}\n")
        f.write(f"Epochs:               {num_epochs}\n")
        f.write(f"Batch:                {batch_size}\n")
        f.write(f"LR:                   {learning_rate}\n")
        f.write(f"Seed (training):      {seed}\n")
        f.write(f"Seed (cap_dataset):   {DOWNSTREAM_SEED}\n\n")
        f.write("── Final metrics (best model) ──\n")
        for k, v in metrics.items():
            f.write(f"  {k}: {v}\n")

    logger.info(f"Saved to {output_dir}/")
    return metrics
