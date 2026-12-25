"""
Self-supervised gaze-supervised BERT (p. ej. BETO) for MLM pre-training.

Espejo de `GazeSupervisedMLMRoberta` sobre backbone BERT con MLM genuino
(`dccuchile/bert-base-spanish-wwm-cased` — BETO, WWM). Mismo forward y mismas
guardas anti-NaN; cambia solo la cabeza (`BertOnlyMLMHead`, llamada
`self.cls(hidden)`) y el atributo del encoder (`self.bert`).

Existe para poder correr la familia de experimentos con BETO como alternativa
al RoBERTa monolingüe (BERTIN) vía --model_name, sin tocar el resto del código.
"""
from typing import Optional

import torch
import torch.nn as nn
from transformers import BertModel, BertPreTrainedModel
from transformers.models.bert.modeling_bert import BertOnlyMLMHead

from gaze_mlm.model.gaze_mlm import GazeMLMOutput
from gaze_mlm.model.scanpath_encoder import ScanpathEncoder, build_scanpath_one_hot


class GazeSupervisedMLMBert(BertPreTrainedModel):
    """BERT (MLM genuino) with optional gaze-supervised MLM branches."""

    _tied_weights_keys = {
        "cls.predictions.decoder.weight": "bert.embeddings.word_embeddings.weight",
        "cls.predictions.decoder.bias": "cls.predictions.bias",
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

        self.bert = BertModel(config, add_pooling_layer=False)
        self.cls = BertOnlyMLMHead(config)

        self.sp_encoder: Optional[ScanpathEncoder] = None
        self.fixprop_head: Optional[nn.Module] = None

        self.post_init()

    def get_output_embeddings(self):
        return self.cls.predictions.decoder

    def set_output_embeddings(self, new_embeddings):
        self.cls.predictions.decoder = new_embeddings

    @property
    def encoder_backbone(self) -> nn.Module:
        """El transformer subyacente, con nombre independiente del backbone."""
        return self.bert

    def add_scanpath_module(self, dropout: float = 0.1):
        self.sp_encoder = ScanpathEncoder(self.config.hidden_size, dropout=dropout)

    def add_fixprop_head(self):
        """MLP de regresión idéntico al de las otras variantes (ver DeBERTa)."""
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

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_hidden_states=False,
            return_dict=True,
        )
        last_hidden = outputs.last_hidden_state  # (B, seq_len, H)
        B, seq_len, H = last_hidden.shape
        vocab_size = self.config.vocab_size

        # ── Standard MLM branch ──
        mlm_logits = self.cls(last_hidden)  # (B, seq_len, V)

        total_loss: Optional[torch.Tensor] = None
        loss_mlm_standard: Optional[torch.Tensor] = None
        loss_mlm_scanpath: Optional[torch.Tensor] = None
        loss_fixprops: Optional[torch.Tensor] = None

        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            # Guarda anti-NaN (ver gaze_mlm_roberta.py).
            if (labels != -100).any():
                loss_mlm_standard = loss_fct(
                    mlm_logits.view(-1, vocab_size), labels.view(-1)
                )
            else:
                loss_mlm_standard = mlm_logits.sum() * 0.0
            total_loss = self.lambda_mlm_standard * loss_mlm_standard

        # ── Scanpath MLM branch ──
        use_sp = (
            self.sp_encoder is not None
            and fixation_token_pos is not None
            and scanpath_lengths is not None
        )

        if use_sp:
            one_hot = build_scanpath_one_hot(
                fixation_token_pos, scanpath_lengths, seq_len, last_hidden.dtype
            )
            reordered = torch.einsum("bsh,bts->bth", last_hidden, one_hot)

            cls_emb = last_hidden[:, 0, :]
            gru_out = self.sp_encoder(reordered, scanpath_lengths, cls_emb)

            unreordered = torch.einsum(
                "bth,bts->bsh", gru_out.to(one_hot.dtype), one_hot
            )
            counts = one_hot.sum(dim=1)
            fixated_mask = counts > 0
            unreordered = unreordered / counts.clamp(min=1).unsqueeze(-1)

            sp_logits = self.cls(unreordered.to(last_hidden.dtype))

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
            fp_pred = self.fixprop_head(last_hidden.to(fp_dtype))
            fp_pred = fp_pred.to(torch.float32)
            fp_targets = fixprop_targets.to(torch.float32)

            if fixprop_mask is None:
                fp_mask = torch.ones_like(fp_pred[..., 0])
            else:
                fp_mask = fixprop_mask.to(torch.float32)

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
