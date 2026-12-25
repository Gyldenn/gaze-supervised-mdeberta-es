"""
Self-supervised gaze-supervised mDeBERTa for MLM pre-training.

Architecture (training):
    Input tokens (with 15% masked) -> mDeBERTa -> last_hidden_state
    ├── Standard branch: last_hidden_state -> MLM head -> L_mlm_standard
    └── Scanpath branch: reorder last_hidden_state by fixation indices ->
                         GRU -> unreorder -> MLM head -> L_mlm_scanpath
    (Mode 2, OWN extension — NOT from Deng et al. 2024) Fixation-property head:
             last_hidden_state -> Linear -> K eye-tracking measures -> L_fixprops

    Total loss:
        Mode 1: L = L_mlm_standard + lambda_1 * L_mlm_scanpath
        Mode 2: L = L_mlm_standard + lambda_1 * L_mlm_scanpath + lambda_2 * L_fixprops

Mode 1 reproduces Deng et al. (2024, ACL) adapted from sentence
classification to MLM. Mode 2 is NOT in that paper — it is an experimental
addition inspired by multi-task learning with per-word gaze features as
auxiliary targets (Klerke et al. 2016; Hollenstein et al. 2019). All
fixation-property channels are treated as continuous targets (MSE). The
selected measures are controlled via the dataset's `fixprops_used`.

During inference, only the standard branch is used -- the scanpath encoder
and fixation-property head can be discarded.
"""
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from transformers import DebertaV2Model, DebertaV2PreTrainedModel
from transformers.models.deberta_v2.modeling_deberta_v2 import DebertaV2OnlyMLMHead
from transformers.modeling_outputs import MaskedLMOutput

from gaze_mlm.model.scanpath_encoder import ScanpathEncoder, build_scanpath_one_hot


@dataclass
class GazeMLMOutput(MaskedLMOutput):
    """Extension of MaskedLMOutput with per-component losses.

    Es necesario un dataclass propio porque MaskedLMOutput en transformers 5
    no acepta setattr post-construcción de campos no declarados.
    """
    loss_mlm_standard: Optional[torch.Tensor] = None
    loss_mlm_scanpath: Optional[torch.Tensor] = None
    loss_fixprops: Optional[torch.Tensor] = None


class GazeSupervisedMLMDeberta(DebertaV2PreTrainedModel):
    """mDeBERTa-v3 with optional gaze-supervised MLM branches."""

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
        # Store as a plain tuple — a register_buffer here gets zeroed by
        # post_init()'s weight init in some transformers versions.
        if fixprop_weights is None or len(fixprop_weights) == 0:
            self.fixprop_weights = tuple(1.0 for _ in range(num_fixprops))
        else:
            assert len(fixprop_weights) == num_fixprops, (
                f"fixprop_weights len ({len(fixprop_weights)}) "
                f"!= num_fixprops ({num_fixprops})"
            )
            self.fixprop_weights = tuple(float(w) for w in fixprop_weights)

        self.deberta = DebertaV2Model(config)
        self.cls = DebertaV2OnlyMLMHead(config)

        # Added after from_pretrained so base weights load cleanly
        self.sp_encoder: Optional[ScanpathEncoder] = None
        self.fixprop_head: Optional[nn.Module] = None

        self.post_init()

    @property
    def encoder_backbone(self) -> nn.Module:
        """El transformer subyacente, con nombre independiente del backbone."""
        return self.deberta

    def add_scanpath_module(self, dropout: float = 0.1):
        self.sp_encoder = ScanpathEncoder(self.config.hidden_size, dropout=dropout)

    def add_fixprop_head(self, arch: str = "mlp", init_seed: Optional[int] = None):
        """Cabeza de regresión de medidas de fijación.

        arch="mlp" (default, exp3/exp4/exp6): MLP con dos hidden layers
        (768 → 512 → 256 → K).
        - GELU para matchear la no-linealidad del encoder mDeBERTa (last_hidden
          fue producido con GELU; misma activación = warm start más rápido).
        - Dropout 0.1 después de cada GELU (consistente con gru_dropout).
        - Última capa sin activación: targets continuos (MSE) y 9 de las 11
          medidas son no acotadas tras `sign(x)·log1p(|x|)`. Sigmoid/ReLU final
          recortarían el rango y dañarían los gradientes.

        arch="linear" (exp8): 768 → K, sin capas ocultas.
        arch="mlp64" (exp9): 768 → 64 → K, GELU + Dropout 0.1.

        Para arch != "mlp" se construye igual el MLP original y se descarta: así
        el generador aleatorio global consume los mismos números que en exp3 y
        lo que viene después (orden de los datos, máscaras del collator) sigue
        la misma secuencia que en exp3, siempre que código y datos coincidan.
        La cabeza nueva se inicializa con un generador aparte (fork_rng), con
        semilla `init_seed`, sin tocar el estado global.
        """
        H = self.config.hidden_size
        mlp = nn.Sequential(
            nn.Linear(H, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, self.num_fixprops),
        )
        if arch == "mlp":
            self.fixprop_head = mlp
            return
        if arch not in ("linear", "mlp64"):
            raise ValueError(f"fixprop_head_arch desconocida: {arch!r}")
        del mlp
        with torch.random.fork_rng(devices=[]):
            if init_seed is not None:
                torch.manual_seed(init_seed)
            if arch == "linear":
                head = nn.Linear(H, self.num_fixprops)
            else:
                head = nn.Sequential(
                    nn.Linear(H, 64),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(64, self.num_fixprops),
                )
        self.fixprop_head = head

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
    ) -> MaskedLMOutput:
        """
        Args:
            input_ids: (B, seq_len) -- token ids with 15% replaced by [MASK]/random.
            attention_mask: (B, seq_len)
            token_type_ids: (B, seq_len) -- optional for mDeBERTa
            labels: (B, seq_len) -- original token ids at masked positions, -100 elsewhere.
            fixation_token_pos: (B, sp_len) -- token-level fixation positions.
            scanpath_lengths: (B,) -- real scanpath lengths.
            fixprop_targets: (B, seq_len, num_fixprops) -- per-token fixation-property targets.
            fixprop_mask: (B, seq_len) -- 1 for positions where fixprop loss should be computed.
        """
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.deberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            output_hidden_states=False,
            return_dict=True,
        )
        last_hidden = outputs.last_hidden_state  # (B, seq_len, H)
        B, seq_len, H = last_hidden.shape
        vocab_size = self.config.vocab_size
        word_embeddings = self.deberta.embeddings.word_embeddings

        # ── Standard MLM branch ──
        mlm_logits = self.cls(last_hidden, word_embeddings)  # (B, seq_len, V)

        total_loss: Optional[torch.Tensor] = None
        loss_mlm_standard: Optional[torch.Tensor] = None
        loss_mlm_scanpath: Optional[torch.Tensor] = None
        loss_fixprops: Optional[torch.Tensor] = None

        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            # Guarda anti-NaN: batch sin labels válidos (todo -100) da 0/0=NaN
            # en CE y envenena los promedios de eval (la rama scanpath ya tenía
            # esta guarda; acá faltaba — ver resultados_sprint.md §1).
            if (labels != -100).any():
                loss_mlm_standard = loss_fct(
                    mlm_logits.view(-1, vocab_size), labels.view(-1)
                )
            else:
                loss_mlm_standard = mlm_logits.sum() * 0.0
            total_loss = self.lambda_mlm_standard * loss_mlm_standard

        # ── Scanpath MLM branch ──
        # Corre también en eval para poder reportar L_mlm_scanpath en validación.
        # El dropout del GRU se desactiva automáticamente cuando model.eval().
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

            sp_logits = self.cls(
                unreordered.to(last_hidden.dtype), word_embeddings
            )  # (B, seq_len, V)

            if labels is not None:
                sp_labels = labels.clone()
                sp_labels[~fixated_mask] = -100
                if (sp_labels != -100).any():
                    loss_mlm_scanpath = loss_fct(
                        sp_logits.view(-1, vocab_size), sp_labels.view(-1)
                    )
                    total_loss = total_loss + self.lambda_scanpath * loss_mlm_scanpath
                else:
                    loss_mlm_scanpath = sp_logits.sum() * 0.0

        # ── Fixation-property head (mode 2) ──
        use_fp = (
            self.mode == 2
            and self.fixprop_head is not None
            and fixprop_targets is not None
        )

        if use_fp:
            # fixprop_head es nn.Sequential; tomamos el dtype del primer Linear
            # (todos los Linear comparten dtype porque from_pretrained los
            # inicializa con torch_dtype consistente).
            fp_dtype = next(self.fixprop_head.parameters()).dtype
            fp_pred = self.fixprop_head(last_hidden.to(fp_dtype))  # (B, seq_len, K)
            fp_pred = fp_pred.to(torch.float32)
            fp_targets = fixprop_targets.to(torch.float32)

            if fixprop_mask is None:
                fp_mask = torch.ones_like(fp_pred[..., 0])
            else:
                fp_mask = fixprop_mask.to(torch.float32)

            # Promedio sobre canales (no suma): mantiene la magnitud del término
            # comparable a las losses de las otras ramas (que también son medias),
            # independiente de cuántas medidas se usen (4 vs 11).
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
