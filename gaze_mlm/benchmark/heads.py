"""Frozen-encoder heads for the benchmark suite.

Comparten una arquitectura base (2 hidden layers + capa final), pero el wrapper
sobre el encoder y la transformación final cambian según la tarea:

  - FrozenEncoderClassifier: pooling [CLS] → MLP → logits sobre num_labels.
  - FrozenEncoderRegression (STS): pooling [CLS] → MLP → 1 logit → sigmoid
    templada · 5 (ver TemperedSigmoid abajo).
  - FrozenEncoderSpanQA: hidden_states ENTEROS (B, T, H) → MLP → 2 cabezas
    linear (start_logits, end_logits) sobre cada token.

En todos los casos:
  - Encoder corre dentro de `torch.no_grad()` y queda en `.eval()`.
  - Hidden layers usan GELU (matchea encoder mDeBERTa).
  - Dropout 0.1 después de cada GELU.
"""
from typing import Optional

import os

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel
from transformers.modeling_outputs import (
    QuestionAnsweringModelOutput,
    SequenceClassifierOutput,
)

from gaze_mlm.model import get_gaze_model_class


# Nombre canónico del modelo base de la familia de experimentos vigente
# (RoBERTa monolingüe español, MLM genuino). Para evaluar los checkpoints de
# la familia vieja: GAZE_BASE_MODEL=microsoft/mdeberta-v3-base.
BASE_MODEL_NAME = os.environ.get("GAZE_BASE_MODEL", "xlm-roberta-base")


def load_encoder_frozen(model_dir_or_name: str) -> nn.Module:
    """Carga un encoder (RoBERTa o mDeBERTa) y lo congela.

    Si `model_dir_or_name` es el nombre del modelo base, usa AutoModel.
    Si es un directorio de un experimento (expN), resuelve la clase gaze por
    el model_type del config.json del checkpoint, carga con mode=0 y extrae
    solo el backbone (`encoder_backbone`).
    """
    if model_dir_or_name == BASE_MODEL_NAME:
        encoder = AutoModel.from_pretrained(model_dir_or_name)
    else:
        # Config propio del checkpoint (no asumir backbone): cada exp guarda
        # su config.json con el model_type original.
        cfg = AutoConfig.from_pretrained(model_dir_or_name)
        gaze_cls = get_gaze_model_class(model_dir_or_name)
        full = gaze_cls.from_pretrained(
            model_dir_or_name, config=cfg, mode=0, torch_dtype=torch.float32,
        )
        encoder = full.encoder_backbone
        del full

    for p in encoder.parameters():
        p.requires_grad = False
    encoder.eval()
    return encoder


class _FrozenEncoderMixin(nn.Module):
    """Mixin: encoder frozen que NUNCA pasa a train mode aunque el wrapper sí."""

    def train(self, mode: bool = True):
        super().train(mode)
        # `self.encoder` se mantiene en eval — sin gradientes, sin dropout, sin BN train.
        if hasattr(self, "encoder"):
            self.encoder.eval()
        return self


def _build_mlp_body(hidden_size: int, dropout: float = 0.1) -> nn.Sequential:
    """MLP base usado por las 3 cabezas: hidden_size → 384 → 192.

    GELU + Dropout(0.1) entre cada Linear. La capa final (que mapea a la dim
    de la tarea) se agrega afuera porque difiere por tarea.
    """
    return nn.Sequential(
        nn.Linear(hidden_size, 384),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(384, 192),
        nn.GELU(),
        nn.Dropout(dropout),
    )


class FrozenEncoderClassifier(_FrozenEncoderMixin):
    """Encoder frozen + MLP + classifier head sobre embedding de [CLS]."""

    def __init__(
        self,
        model_dir_or_name: str,
        num_labels: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = load_encoder_frozen(model_dir_or_name)
        H = self.encoder.config.hidden_size
        self.body = _build_mlp_body(H, dropout=dropout)
        self.classifier = nn.Linear(192, num_labels)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
        self.num_labels = num_labels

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
        h = self.body(cls_emb)
        logits = self.classifier(h)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels.long())

        return SequenceClassifierOutput(loss=loss, logits=logits)


class TemperedSigmoid(nn.Module):
    """Sigmoid escalada con temperatura para regresión en rango acotado.

    Output = scale · sigmoid(x / T)

    La sigmoid normal (T=1) se satura agresivamente: en x=±2 ya produce
    valores ≈ 0.12/0.88, lo que multiplicado por scale=5 da casi extremos
    (0.6 / 4.4) y deja muy poca pendiente en el medio. Si el encoder
    frozen produce logits con escala ~[-3, 3] (típica), el output del
    classifier termina concentrado en 0 o en 5, casi binario.

    Con temperatura T > 1, la curva se "estira" en el eje x:
      - Pendiente máxima (en x=0) = scale / (4·T)  →  más suave a medida
        que T crece.
      - Para producir el mismo cambio de output, el logit necesita
        recorrer T veces más distancia.

    T=2.5 (default): pendiente máxima = 5/(4·2.5) = 0.5 (vs 1.25 con T=1,
    es decir 2.5× más suave). El modelo ya no necesita producir logits
    con precisión extrema para predecir valores intermedios como 2.5,
    3.0, 3.5; cubre cómodamente el rango [0, 5] con logits ≤ ±5.
    """

    def __init__(self, scale: float = 5.0, temperature: float = 2.5):
        super().__init__()
        self.scale = scale
        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * torch.sigmoid(x / self.temperature)


class FrozenEncoderRegression(_FrozenEncoderMixin):
    """Encoder frozen + MLP + 1 logit + sigmoid templada · 5 (para STS [0,5])."""

    def __init__(
        self,
        model_dir_or_name: str,
        scale: float = 5.0,
        temperature: float = 2.5,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = load_encoder_frozen(model_dir_or_name)
        H = self.encoder.config.hidden_size
        self.body = _build_mlp_body(H, dropout=dropout)
        self.head = nn.Linear(192, 1)
        self.activation = TemperedSigmoid(scale=scale, temperature=temperature)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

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
        h = self.body(cls_emb)
        logit = self.head(h).squeeze(-1)
        pred = self.activation(logit)

        loss = None
        if labels is not None:
            loss = nn.MSELoss()(pred, labels.float())

        # Reportamos `logits` = pred (en [0, scale]) para que `compute_metrics`
        # del Trainer tenga acceso directo.
        return SequenceClassifierOutput(loss=loss, logits=pred.unsqueeze(-1))


class FrozenEncoderTokenTagger(_FrozenEncoderMixin):
    """Encoder frozen + MLP por token + classifier per-token (NER, POS).

    A diferencia de Classifier (que usa solo [CLS]) y de SpanQA (que tiene 2
    heads start/end), TokenTagger predice 1 etiqueta por cada token. Labels=-100
    se ignoran en la loss (convención HF para subwords no-iniciales).
    """

    def __init__(
        self,
        model_dir_or_name: str,
        num_labels: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = load_encoder_frozen(model_dir_or_name)
        H = self.encoder.config.hidden_size
        self.body = _build_mlp_body(H, dropout=dropout)
        self.classifier = nn.Linear(192, num_labels)
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)
        self.num_labels = num_labels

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
        h = self.body(enc.last_hidden_state)        # (B, T, 192)
        logits = self.classifier(h)                  # (B, T, K)

        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss(ignore_index=-100)(
                logits.view(-1, self.num_labels),
                labels.view(-1).long(),
            )
        return SequenceClassifierOutput(loss=loss, logits=logits)


class FrozenEncoderSpanQA(_FrozenEncoderMixin):
    """Encoder frozen + MLP compartida + 2 heads (start, end) por token.

    A diferencia de los otros, opera sobre last_hidden_state ENTERO (B, T, H),
    no solo sobre [CLS]. La cabeza compartida ahorra parámetros y matchea
    la práctica estándar en QA (BertForQuestionAnswering).
    """

    def __init__(
        self,
        model_dir_or_name: str,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = load_encoder_frozen(model_dir_or_name)
        H = self.encoder.config.hidden_size
        self.body = _build_mlp_body(H, dropout=dropout)
        self.start_head = nn.Linear(192, 1)
        self.end_head = nn.Linear(192, 1)
        for m in (self.start_head, self.end_head):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(
        self,
        input_ids,
        attention_mask=None,
        token_type_ids=None,
        start_positions: Optional[torch.Tensor] = None,
        end_positions: Optional[torch.Tensor] = None,
    ):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        with torch.no_grad():
            enc = self.encoder(**kwargs)
        h = self.body(enc.last_hidden_state)  # (B, T, 192)
        start_logits = self.start_head(h).squeeze(-1)  # (B, T)
        end_logits = self.end_head(h).squeeze(-1)  # (B, T)

        loss = None
        if start_positions is not None and end_positions is not None:
            T = start_logits.size(1)
            start_positions = start_positions.clamp(0, T - 1)
            end_positions = end_positions.clamp(0, T - 1)
            loss_fct = nn.CrossEntropyLoss()
            loss_start = loss_fct(start_logits, start_positions)
            loss_end = loss_fct(end_logits, end_positions)
            loss = (loss_start + loss_end) / 2.0

        return QuestionAnsweringModelOutput(
            loss=loss,
            start_logits=start_logits,
            end_logits=end_logits,
        )
