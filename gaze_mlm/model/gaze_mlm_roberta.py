"""
Self-supervised gaze-supervised RoBERTa (monolingüe español) for MLM pre-training.

Espejo de `GazeSupervisedMLMDeberta` (gaze_mlm.py) sobre un backbone RoBERTa
con pre-entrenamiento MLM genuino (p. ej. `bertin-project/bertin-roberta-base-spanish`).
A diferencia de mDeBERTa-v3 (RTD/ELECTRA, sin cabeza MLM real), acá:
  - `lm_head` viene PRE-ENTRENADA para reconstruir tokens (warm start real).
  - `<mask>` está en distribución (el modelo lo vio durante pre-training).
  - La loss MLM y su perplexity tienen interpretación teórica limpia.

Architecture (training):
    Input tokens (with 15% masked) -> RoBERTa -> last_hidden_state
    ├── Standard branch: last_hidden_state -> lm_head -> L_mlm_standard
    └── Scanpath branch: reorder last_hidden_state by fixation indices ->
                         GRU -> unreorder -> lm_head -> L_mlm_scanpath
    (Mode 2) Fixation-property head:
             last_hidden_state -> MLP -> K eye-tracking measures -> L_fixprops

    Total loss:
        Mode 1: L = λ₀·L_mlm_standard + λ₁·L_mlm_scanpath
        Mode 2: L = λ₀·L_mlm_standard + λ₁·L_mlm_scanpath + λ₂·L_fixprops

Diferencias deliberadas vs la versión DeBERTa:
  - La cabeza MLM es `RobertaLMHead` (dense→gelu→LN→decoder tied a embeddings);
    se llama `self.lm_head(hidden)` sin pasar word_embeddings.
  - La loss estándar tiene guarda para batches sin labels válidos (todo -100):
    devuelve 0 conectado al grafo en vez de NaN (0/0 del CrossEntropy). La
    versión DeBERTa tenía esta guarda solo en la rama scanpath; su ausencia en
    la estándar envenenaba las curvas de eval (ver resultados_sprint.md §1).

During inference, only the standard branch is used -- the scanpath encoder
and fixation-property head can be discarded.
"""
from typing import Optional

import torch
import torch.nn as nn
from transformers import RobertaModel, RobertaPreTrainedModel
from transformers.models.roberta.modeling_roberta import RobertaLMHead

from gaze_mlm.model.gaze_mlm import GazeMLMOutput
from gaze_mlm.model.scanpath_encoder import ScanpathEncoder, build_scanpath_one_hot


class GazeSupervisedMLMRoberta(RobertaPreTrainedModel):
    """RoBERTa (MLM genuino) with optional gaze-supervised MLM branches."""

    # Tying igual que RobertaForMaskedLM en transformers 5.x: el decoder de la
    # cabeza comparte pesos con los word embeddings del encoder.
    _tied_weights_keys = {
        "lm_head.decoder.weight": "roberta.embeddings.word_embeddings.weight",
        "lm_head.decoder.bias": "lm_head.bias",
    }

    def __init__(
        self,
        config,
        mode: int = 1,
        lambda_mlm_standard: float = 1.0,
        lambda_scanpath: float = 0.5,
        lambda_fixprops: float = 0.3,
        num_fixprops: int = 4,
        fixprop_weights: Optional[tuple] = None,
    ):
        super().__init__(config)
        self.mode = mode
        self.lambda_mlm_standard = lambda_mlm_standard
        self.lambda_scanpath = lambda_scanpath
        self.lambda_fixprops = lambda_fixprops
        self.num_fixprops = num_fixprops
        if fixprop_weights is None or len(fixprop_weights) == 0:
            self.fixprop_weights = tuple(1.0 for _ in range(num_fixprops))
        else:
            assert len(fixprop_weights) == num_fixprops, (
                f"fixprop_weights len ({len(fixprop_weights)}) "
                f"!= num_fixprops ({num_fixprops})"
            )
            self.fixprop_weights = tuple(float(w) for w in fixprop_weights)

        self.roberta = RobertaModel(config, add_pooling_layer=False)
        self.lm_head = RobertaLMHead(config)

        # Added after from_pretrained so base weights load cleanly
        self.sp_encoder: Optional[ScanpathEncoder] = None
        self.fixprop_head: Optional[nn.Module] = None

        self.post_init()

    # ── API de tying (igual que RobertaForMaskedLM) ────────────────────
    def get_output_embeddings(self):
        return self.lm_head.decoder

    def set_output_embeddings(self, new_embeddings):
        self.lm_head.decoder = new_embeddings

    # ── Alias backbone-agnóstico ───────────────────────────────────────
    @property
    def encoder_backbone(self) -> nn.Module:
        """El transformer subyacente, con nombre independiente del backbone."""
        return self.roberta

    def add_scanpath_module(self, dropout: float = 0.1):
        self.sp_encoder = ScanpathEncoder(self.config.hidden_size, dropout=dropout)

    def add_fixprop_head(self):
        """MLP de regresión idéntico al de la versión DeBERTa (ver allí)."""
        H = self.config.hidden_size
        self.fixprop_head = nn.Sequential(
            nn.Linear(H, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, self.num_fixprops),
        )

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        fixation_token_pos: Optional[torch.Tensor] = None,
        scanpath_lengths: Optional[torch.Tensor] = None,
        fixprop_targets: Optional[torch.Tensor] = None,
        fixprop_mask: Optional[torch.Tensor] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ) -> GazeMLMOutput:
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # RoBERTa no usa token_type_ids (type_vocab_size=1); se ignoran si vienen.
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False,
            return_dict=True,
        )
        last_hidden = outputs.last_hidden_state  # (B, seq_len, H)
        B, seq_len, H = last_hidden.shape
        vocab_size = self.config.vocab_size

        # ── Standard MLM branch ──
        mlm_logits = self.lm_head(last_hidden)  # (B, seq_len, V)

        total_loss: Optional[torch.Tensor] = None
        loss_mlm_standard: Optional[torch.Tensor] = None
        loss_mlm_scanpath: Optional[torch.Tensor] = None
        loss_fixprops: Optional[torch.Tensor] = None

        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            # Guarda anti-NaN: un batch sin ningún label válido (todo -100,
            # p.ej. muestras cortas sin tokens enmascarados) produce 0/0 = NaN
            # en CrossEntropyLoss y envenena los promedios de eval.
            if (labels != -100).any():
                loss_mlm_standard = loss_fct(
                    mlm_logits.view(-1, vocab_size), labels.view(-1)
                )
            else:
                loss_mlm_standard = mlm_logits.sum() * 0.0
            total_loss = self.lambda_mlm_standard * loss_mlm_standard

        # ── Scanpath MLM branch ──
        # Corre también en eval para poder reportar L_mlm_scanpath en validación.
        use_sp = (
            self.sp_encoder is not None
            and fixation_token_pos is not None
            and scanpath_lengths is not None
        )

        if use_sp:
            one_hot = build_scanpath_one_hot(
                fixation_token_pos, scanpath_lengths, seq_len, last_hidden.dtype
            )  # (B, sp_len, seq_len)

            reordered = torch.einsum("bsh,bts->bth", last_hidden, one_hot)  # (B, sp_len, H)

            cls_emb = last_hidden[:, 0, :]
            gru_out = self.sp_encoder(reordered, scanpath_lengths, cls_emb)  # (B, sp_len, H)

            # Unreorder: scatter GRU outputs back, averaging if a token was
            # fixated more than once.
            unreordered = torch.einsum(
                "bth,bts->bsh", gru_out.to(one_hot.dtype), one_hot
            )  # (B, seq_len, H)
            counts = one_hot.sum(dim=1)  # (B, seq_len)
            fixated_mask = counts > 0  # (B, seq_len) bool
            unreordered = unreordered / counts.clamp(min=1).unsqueeze(-1)

            sp_logits = self.lm_head(unreordered.to(last_hidden.dtype))  # (B, seq_len, V)

            if labels is not None:
                sp_labels = labels.clone()
                sp_labels[~fixated_mask] = -100
                if (sp_labels != -100).any():
                    loss_mlm_scanpath = loss_fct(
                        sp_logits.view(-1, vocab_size), sp_labels.view(-1)
                    )
                else:
                    loss_mlm_scanpath = sp_logits.sum() * 0.0
                total_loss = total_loss + self.lambda_scanpath * loss_mlm_scanpath

        # ── Fixation-property head (mode 2) ──
        use_fp = (
            self.mode == 2
            and self.fixprop_head is not None
            and fixprop_targets is not None
        )

        if use_fp:
            fp_dtype = next(self.fixprop_head.parameters()).dtype
            fp_pred = self.fixprop_head(last_hidden.to(fp_dtype))  # (B, seq_len, K)
            fp_pred = fp_pred.to(torch.float32)
            fp_targets = fixprop_targets.to(torch.float32)

            if fixprop_mask is None:
                fp_mask = torch.ones_like(fp_pred[..., 0])
            else:
                fp_mask = fixprop_mask.to(torch.float32)

            # Promedio sobre canales (no suma) — ver versión DeBERTa.
            losses = []
            denom = fp_mask.sum().clamp(min=1.0)
            for k in range(self.num_fixprops):
                pred_k = fp_pred[..., k]
                target_k = fp_targets[..., k]
                sq = (pred_k - target_k) ** 2
                loss_k = (sq * fp_mask).sum() / denom
                losses.append(self.fixprop_weights[k] * loss_k)

            loss_fixprops = torch.stack(losses).mean()
            total_loss = total_loss + self.lambda_fixprops * loss_fixprops

        if not return_dict:
            output = (mlm_logits,)
            return ((total_loss,) + output) if total_loss is not None else output

        return GazeMLMOutput(
            loss=total_loss,
            logits=mlm_logits,
            loss_mlm_standard=loss_mlm_standard,
            loss_mlm_scanpath=loss_mlm_scanpath,
            loss_fixprops=loss_fixprops,
        )
