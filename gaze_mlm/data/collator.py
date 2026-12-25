"""Collator that pads features and applies fixated-only Whole-Word MLM masking.

Masking recipe (per sample, independent each epoch):
  1. Candidate pool = words in `fixated_word_ids` (visited by the scanpath).
     Non-fixated words are never masked.
  2. Each candidate word is selected with probability `mlm_probability`.
  3. For each SELECTED word, ONE 80/10/10 decision is sampled and applied
     jointly to all its subword tokens (strict BERT-WWM):
       - 80%: all subwords -> [MASK]
       - 10%: each subword -> independent random token from the vocab
       - 10%: subwords kept unchanged
  4. `labels` = original token id at ALL subwords of every selected word
     (including the 10% unchanged), and -100 everywhere else.

Edge case: if a sample has no fixated words, no tokens are masked and it
contributes no MLM loss at that step.
"""
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import torch
from transformers import PreTrainedTokenizerBase
from transformers.tokenization_utils_base import PaddingStrategy


@dataclass
class ScanpathMLMCollator:
    """Pads features and applies fixated-only WWM MLM masking."""

    tokenizer: PreTrainedTokenizerBase
    mlm_probability: float = 0.15
    padding: Union[bool, str, PaddingStrategy] = True
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        batch_size = len(features)

        lm_features = [
            {"input_ids": f["input_ids"], "attention_mask": f["attention_mask"]}
            for f in features
        ]
        batch = self.tokenizer.pad(
            lm_features,
            padding=self.padding,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        seq_len = batch["input_ids"].shape[1]

        input_ids, labels = self._mask_tokens_wwm_fixated(batch["input_ids"], features)
        batch["input_ids"] = input_ids
        batch["labels"] = labels

        max_sp_len = max(f["scanpath_length"] for f in features)
        max_sp_len = max(max_sp_len, 1)
        fix_pos_padded = np.zeros((batch_size, max_sp_len), dtype=np.int64)
        sp_lengths = np.zeros(batch_size, dtype=np.int64)
        for i, f in enumerate(features):
            sp_len = f["scanpath_length"]
            sp_lengths[i] = sp_len
            positions = [min(p, seq_len - 1) for p in f["fixation_token_pos"][:sp_len]]
            fix_pos_padded[i, :sp_len] = positions

        batch["fixation_token_pos"] = torch.tensor(fix_pos_padded, dtype=torch.long)
        batch["scanpath_lengths"] = torch.tensor(sp_lengths, dtype=torch.long)

        num_fixprops = features[0]["fixprop_targets"].shape[1] if features else 0
        fp_targets = np.zeros((batch_size, seq_len, num_fixprops), dtype=np.float32)
        fp_mask = np.zeros((batch_size, seq_len), dtype=np.float32)
        for i, f in enumerate(features):
            n = min(len(f["fixprop_mask"]), seq_len)
            fp_targets[i, :n] = f["fixprop_targets"][:n]
            fp_mask[i, :n] = f["fixprop_mask"][:n]
        batch["fixprop_targets"] = torch.tensor(fp_targets, dtype=torch.float32)
        batch["fixprop_mask"] = torch.tensor(fp_mask, dtype=torch.float32)

        return batch

    def _mask_tokens_wwm_fixated(
        self,
        input_ids: torch.Tensor,
        features: list[dict],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Whole-word MLM masking, restricted to fixated words per sample."""
        B, seq_len = input_ids.shape
        new_input_ids = input_ids.clone()
        labels = torch.full_like(input_ids, -100)

        mask_id = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)
        vocab_size = len(self.tokenizer)

        for i, feat in enumerate(features):
            fixated = set(feat["fixated_word_ids"])
            if not fixated:
                continue

            word_to_positions: dict[int, list[int]] = {}
            wid_list = feat["word_ids_sample"]
            for pos, wid in enumerate(wid_list):
                if pos >= seq_len:
                    break
                if wid < 0 or wid not in fixated:
                    continue
                word_to_positions.setdefault(wid, []).append(pos)

            if not word_to_positions:
                continue

            for wid, positions in word_to_positions.items():
                if torch.rand(()).item() >= self.mlm_probability:
                    continue

                # Labels = token original en TODAS las posiciones de la palabra,
                # incluso en el 10% unchanged (receta BERT estándar).
                for pos in positions:
                    labels[i, pos] = input_ids[i, pos]

                # Una sola decisión 80/10/10 para todos los subwords (BERT-WWM).
                r = torch.rand(()).item()
                if r < 0.8:
                    for pos in positions:
                        new_input_ids[i, pos] = mask_id
                elif r < 0.9:
                    for pos in positions:
                        new_input_ids[i, pos] = torch.randint(vocab_size, (1,)).item()
                # r >= 0.9 → unchanged

        return new_input_ids, labels
