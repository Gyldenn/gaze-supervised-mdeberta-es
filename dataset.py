"""
Self-supervised MLM dataset with real scanpath supervision.

Handles:
- Loading preprocessed scanpath JSON (wrapper format {fixprop_measures, samples}).
- Per-word eye-tracking measures (FFD, SFD, FPRT, RPD, TFD, RRT, SPRT, FC,
  RC, LS, RR) from 'fixations data/measures/'.
- User-selectable subset of measures via `fixprops_used`.
- Tokenization with mDeBERTa.
- Alignment between word-level scanpaths/properties and subword tokens.
- MLM masking (80/10/10) applied in the collator so masks differ each epoch.
"""
import gzip
import json
import os
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase
from transformers.tokenization_utils_base import PaddingStrategy


# Orden canónico de las 11 medidas del corpus (FIXPROP_MEASURES en
# preprocess_scanpaths.py). El dataset valida que coincida con el JSON.
ALL_FIXPROP_MEASURES = ("FFD", "SFD", "FPRT", "RPD", "TFD", "RRT",
                        "SPRT", "FC", "RC", "LS", "RR")

# Medidas no acotadas: log1p(|x|) con signo para estabilizar escala.
# LS, RR ya vienen en [0, 1] y se dejan tal cual.
LOG1P_MEASURES = frozenset({"FFD", "SFD", "FPRT", "RPD", "TFD", "RRT",
                            "SPRT", "FC", "RC"})


def _normalize_channel(values: np.ndarray, measure: str) -> np.ndarray:
    if measure in LOG1P_MEASURES:
        return np.sign(values) * np.log1p(np.abs(values))
    return values


def _parse_data_file(path: str) -> tuple[list, list]:
    """Load a processed JSON(.gz) and return (samples, measure_order).

    Acepta:
      - Formato wrapper: {"fixprop_measures": [...], "samples": [...]}
      - Formato legacy: lista plana (sin metadata; measure_order=ALL_FIXPROP_MEASURES)
    Si la ruta especificada no existe, prueba con .gz y viceversa.
    """
    # Fallback: si pasaron .json pero solo existe .json.gz (o al revés)
    if not os.path.exists(path):
        alt = path + ".gz" if not path.endswith(".gz") else path[:-3]
        if os.path.exists(alt):
            path = alt
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and "samples" in raw:
        samples = raw["samples"]
        measures = tuple(raw.get("fixprop_measures", ALL_FIXPROP_MEASURES))
    else:
        samples = raw
        measures = ALL_FIXPROP_MEASURES
    return samples, measures


class ScanpathMLMDataset(Dataset):
    """Pairs sentences with real scanpaths for self-supervised MLM training.

    Each sample contains:
      - input_ids, attention_mask (unmasked — masking happens in collator)
      - fixation_token_pos: scanpath as token-level positions
      - fixprop_targets: (seq_len_item, num_fixprops) per-token targets
      - fixprop_mask: (seq_len_item,) 1 for real content tokens with valid fixprops

    `fixprops_used` selects which of the 11 corpus measures to keep as
    targets. Default is all 11 in canonical order. Any subset (as tuple of
    measure names) is valid; the output channel order matches the order of
    `fixprops_used`.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizerBase,
        max_seq_length: int = 128,
        max_scanpath_length: int = 200,
        unfixated_strategy: str = "exclude",
        fixprops_used: Sequence[str] = ALL_FIXPROP_MEASURES,
        normalize_fixprops: bool = True,
    ):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.max_scanpath_length = max_scanpath_length
        assert unfixated_strategy in ("exclude", "append"), unfixated_strategy
        self.unfixated_strategy = unfixated_strategy
        self.normalize_fixprops = normalize_fixprops
        self.fixprops_used = tuple(fixprops_used)

        # Validar nombres
        unknown = set(self.fixprops_used) - set(ALL_FIXPROP_MEASURES)
        if unknown:
            raise ValueError(
                f"Unknown fixprops: {sorted(unknown)}. "
                f"Valid choices: {ALL_FIXPROP_MEASURES}"
            )

        samples_raw, json_measures = _parse_data_file(data_path)

        # Índices de las columnas seleccionadas dentro del JSON
        try:
            self._channel_idx = [json_measures.index(m) for m in self.fixprops_used]
        except ValueError as e:
            raise ValueError(
                f"Measure not found in JSON: {e}. "
                f"JSON has {json_measures}, requested {self.fixprops_used}"
            )

        self.num_fixprops = len(self.fixprops_used)

        self.samples = []
        dropped = 0
        for item in samples_raw:
            sample = self._process_item(item)
            if sample is None:
                dropped += 1
                continue
            self.samples.append(sample)

        print(
            f"  [{os.path.basename(data_path)}] {len(self.samples)} samples "
            f"({dropped} dropped) | fixprops={self.fixprops_used}"
        )

    def _select_fixprops(self, raw_fixprops: Optional[list], num_words: int) -> Optional[np.ndarray]:
        """Select requested channels from the 11-column fixprops list and normalize."""
        if raw_fixprops is None:
            return None
        arr = np.asarray(raw_fixprops, dtype=np.float32)  # (num_words, 11)
        if arr.shape[0] != num_words:
            return None
        arr = arr[:, self._channel_idx]                    # (num_words, K)
        if self.normalize_fixprops:
            for j, measure in enumerate(self.fixprops_used):
                arr[:, j] = _normalize_channel(arr[:, j], measure)
        return arr

    def _process_item(self, item: dict) -> Optional[dict]:
        original_words = item["original_words"]
        fixation_indices = item["fixation_indices"]

        if len(original_words) == 0:
            return None

        # Tokenize (word-level)
        encoded = self.tokenizer(
            original_words,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_seq_length,
            padding=False,
            return_attention_mask=True,
        )
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]
        word_ids = encoded.word_ids()  # may contain None for special tokens

        # Build word -> list of token positions
        word_to_tokens: dict[int, list[int]] = {}
        for tok_idx, wid in enumerate(word_ids):
            if wid is None:
                continue
            word_to_tokens.setdefault(wid, []).append(tok_idx)

        if len(word_to_tokens) == 0:
            return None

        # Per-word fixation-property targets (seleccionadas del JSON)
        fp_word = self._select_fixprops(
            item.get("fixprops"), num_words=len(original_words)
        )

        seq_len_item = len(input_ids)

        # Copy word-level properties to subword tokens
        fp_tok = np.zeros((seq_len_item, self.num_fixprops), dtype=np.float32)
        fp_mask = np.zeros(seq_len_item, dtype=np.float32)
        if fp_word is not None:
            for wid, tok_positions in word_to_tokens.items():
                if wid >= len(original_words):
                    continue
                for tok_idx in tok_positions:
                    fp_tok[tok_idx] = fp_word[wid]
                    fp_mask[tok_idx] = 1.0  # token real con fixprops válidos
        # Si fp_word is None, fp_mask queda en 0 → la rama fixprops no recibe
        # señal para esta muestra.

        # Build the token-level scanpath
        fixation_token_pos: list[int] = []
        max_tok_idx = seq_len_item - 1
        for w in fixation_indices:
            if w is None or w < 0:
                continue
            if w not in word_to_tokens:
                continue
            for t in word_to_tokens[w]:
                fixation_token_pos.append(min(t, max_tok_idx))

        if self.unfixated_strategy == "append":
            fixated_set = set(fixation_token_pos)
            for wid, tok_positions in sorted(word_to_tokens.items()):
                for t in tok_positions:
                    if t not in fixated_set:
                        fixation_token_pos.append(t)

        if len(fixation_token_pos) == 0:
            return None

        if len(fixation_token_pos) > self.max_scanpath_length:
            fixation_token_pos = fixation_token_pos[: self.max_scanpath_length]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "fixation_token_pos": fixation_token_pos,
            "scanpath_length": len(fixation_token_pos),
            "fixprop_targets": fp_tok,
            "fixprop_mask": fp_mask,
        }

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


@dataclass
class ScanpathMLMCollator:
    """Collator that pads everything and applies random MLM masking.

    Masking follows the standard BERT recipe: 15% of non-special tokens
    selected, of which 80% -> [MASK], 10% -> random token, 10% unchanged.
    """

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

        input_ids, labels = self._mask_tokens(batch["input_ids"])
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

        # Pad fixation-property targets to seq_len. K se infiere por muestra.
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

    def _mask_tokens(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Standard 80/10/10 MLM masking."""
        labels = input_ids.clone()

        special_tokens_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for i in range(input_ids.shape[0]):
            ids = input_ids[i].tolist()
            stm = self.tokenizer.get_special_tokens_mask(ids, already_has_special_tokens=True)
            special_tokens_mask[i] = torch.tensor(stm, dtype=torch.bool)

        probability_matrix = torch.full(labels.shape, self.mlm_probability)
        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)
        masked_indices = torch.bernoulli(probability_matrix).bool()
        labels[~masked_indices] = -100

        indices_replaced = (
            torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        )
        input_ids = input_ids.clone()
        input_ids[indices_replaced] = self.tokenizer.convert_tokens_to_ids(
            self.tokenizer.mask_token
        )

        indices_random = (
            torch.bernoulli(torch.full(labels.shape, 0.5)).bool()
            & masked_indices
            & ~indices_replaced
        )
        random_words = torch.randint(
            len(self.tokenizer), labels.shape, dtype=torch.long
        )
        input_ids[indices_random] = random_words[indices_random]

        return input_ids, labels
