"""Linear-probe scoring para selección de mejor checkpoint durante el training.

Motivación (ver resultados_sprint.md): seleccionar el checkpoint por la loss de
MLM es mal proxy del uso downstream del encoder — con un corpus de fine-tuning
minúsculo (18 textos literarios), minimizar MLM premia la deriva del backbone
(olvido catastrófico, observado en NER/STS). Acá se mide directamente la
calidad de los embeddings congelados con un probe lineal sobre una task
downstream (InterTASS por default) y se usa ese score como
`metric_for_best_model`.

Protocolo (estilo SimCLR/DINO):
  1. Encoder congelado (no_grad, eval mode) → embeddings mean-pooled de N
     textos etiquetados (probe set fijo, pre-generado por
     scripts/build_probe_data.py SOLO desde el train split de la task — sin
     overlap con el eval split del benchmark).
  2. LogisticRegression (sklearn) con k-fold CV estratificado sobre esos
     embeddings → accuracy promedio.
  3. Ese score se loggea como `eval_probe_score` en cada evaluación
     (intra-epoch con eval_strategy=steps) y decide best checkpoint +
     early stopping.

Costo por evaluación: ~N/batch_size forwards del encoder (GPU: segundos para
N=1000) + un fit de LogisticRegression 768-dim (CPU: ~2 s). Despreciable
frente al costo del epoch.
"""
import json
import logging
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


class ProbeEvaluator:
    """Evalúa un linear probe sobre embeddings congelados del modelo en curso."""

    def __init__(
        self,
        probe_data_file: str,
        tokenizer,
        max_samples: int = 1000,
        max_seq_length: int = 128,
        batch_size: int = 64,
        cv_folds: int = 5,
        seed: int = 42,
    ):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.cv_folds = cv_folds
        self.seed = seed

        with open(probe_data_file, encoding="utf-8") as f:
            data = json.load(f)
        texts = data["texts"]
        labels = data["labels"]
        if max_samples and len(texts) > max_samples:
            # El JSON ya viene shuffled (build_probe_data.py); tomar prefijo
            # mantiene el mismo subset entre todas las evaluaciones y modelos.
            texts = texts[:max_samples]
            labels = labels[:max_samples]
        self.texts = texts
        self.labels = np.asarray(labels)
        self.task = data.get("task", "?")
        logger.info(
            f"[probe] {probe_data_file}: task={self.task} n={len(self.texts)} "
            f"folds={cv_folds} (selección de best model por probe accuracy)"
        )

    @torch.no_grad()
    def _embed(self, model) -> np.ndarray:
        """Mean-pooled embeddings (N, H) del encoder congelado, en fp32."""
        encoder = model.encoder_backbone
        device = next(encoder.parameters()).device
        was_training = model.training
        model.eval()

        embs = []
        for i in range(0, len(self.texts), self.batch_size):
            batch = self.texts[i: i + self.batch_size]
            enc = self.tokenizer(
                batch,
                truncation=True,
                max_length=self.max_seq_length,
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()
                   if k in ("input_ids", "attention_mask")}
            out = encoder(**enc, return_dict=True)
            hidden = out.last_hidden_state.float()          # (B, T, H)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            embs.append(pooled.cpu().numpy())

        if was_training:
            model.train()
        return np.concatenate(embs, axis=0)

    def score(self, model) -> float:
        """Accuracy promedio del probe lineal (k-fold CV estratificado)."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        X = self._embed(model)
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=self.seed),
        )
        cv = StratifiedKFold(
            n_splits=self.cv_folds, shuffle=True, random_state=self.seed
        )
        scores = cross_val_score(clf, X, self.labels, cv=cv, scoring="accuracy")
        return float(scores.mean())
