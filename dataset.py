"""
Self-supervised MLM dataset with real scanpath supervision.

Handles:
- Loading preprocessed scanpath JSON (wrapper format {fixprop_measures, samples}).
- Per-word eye-tracking measures (FFD, SFD, FPRT, RPD, TFD, RRT, SPRT, FC,
  RC, LS, RR) from 'fixations data/measures/'.
- User-selectable subset of measures via `fixprops_used`.
- Tokenization with mDeBERTa.
- Alignment between word-level scanpaths/properties and subword tokens.
- Whole-Word MLM masking restricted to FIXATED words, applied in the
  collator so masks differ each epoch.

Key invariants (post the fixated-WWM change):
  * Only words that appear in the scanpath are candidates for MLM masking.
  * Masking is at the word level: all subwords of a selected word share a
    single 80/10/10 decision (strict Google BERT-WWM recipe).
  * Non-fixated words never pass through the scanpath branch nor the MLM
    mask — they still appear in the encoder input but don't contribute to
    the MLM losses.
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
      - word_ids_sample: list length seq_len; word index or -1 (special token)
      - fixated_word_ids: sorted list of word indices visited by the scanpath
      - fixation_token_pos: scanpath as token-level positions
      - fixprop_targets: (seq_len_item, num_fixprops) per-token targets
      - fixprop_mask: (seq_len_item,) 1 for real content tokens with valid fixprops
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizerBase,
        max_seq_length: int = 128,
        max_scanpath_length: int = 200,
        fixprops_used: Sequence[str] = ALL_FIXPROP_MEASURES,
        normalize_fixprops: bool = True,
    ):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.max_scanpath_length = max_scanpath_length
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
        if raw_fixprops is None:
            return None
        arr = np.asarray(raw_fixprops, dtype=np.float32)
        if arr.shape[0] != num_words:
            return None
        arr = arr[:, self._channel_idx]
        if self.normalize_fixprops:
            for j, measure in enumerate(self.fixprops_used):
                arr[:, j] = _normalize_channel(arr[:, j], measure)
        return arr

    def _process_item(self, item: dict) -> Optional[dict]:
        original_words = item["original_words"]
        fixation_indices = item["fixation_indices"]

        if len(original_words) == 0:
            return None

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

        fp_word = self._select_fixprops(
            item.get("fixprops"), num_words=len(original_words)
        )

        seq_len_item = len(input_ids)

        # Política de alineamiento word→subword para fixprops: solo el PRIMER
        # subword de cada palabra recibe el target y contribuye a la loss. Los
        # subwords de continuación quedan con fp_mask=0. Esto produce
        # exactamente un término de loss por palabra, evita el sesgo por
        # longitud de palabra que surge de replicar el target, y matchea la
        # práctica estándar en NER con tokenizadores de subword.
        fp_tok = np.zeros((seq_len_item, self.num_fixprops), dtype=np.float32)
        fp_mask = np.zeros(seq_len_item, dtype=np.float32)
        if fp_word is not None:
            for wid, tok_positions in word_to_tokens.items():
                if wid >= len(original_words):
                    continue
                first_tok = tok_positions[0]
                fp_tok[first_tok] = fp_word[wid]
                fp_mask[first_tok] = 1.0

        # ── Scanpath a nivel token: solo palabras fijadas (exclude policy). ──
        # Las palabras no fijadas no entran al GRU.
        fixation_token_pos: list[int] = []
        fixated_word_ids: set = set()
        max_tok_idx = seq_len_item - 1
        for w in fixation_indices:
            if w is None or w < 0:
                continue
            if w not in word_to_tokens:
                # Palabra truncada fuera de la ventana tokenizada
                continue
            fixated_word_ids.add(w)
            for t in word_to_tokens[w]:
                fixation_token_pos.append(min(t, max_tok_idx))

        if len(fixation_token_pos) == 0:
            return None

        if len(fixation_token_pos) > self.max_scanpath_length:
            fixation_token_pos = fixation_token_pos[: self.max_scanpath_length]

        # word_ids como lista de int (-1 para tokens especiales) — usada por
        # el collator para armar el whole-word masking.
        word_ids_int = [-1 if wid is None else int(wid) for wid in word_ids]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "word_ids_sample": word_ids_int,
            "fixated_word_ids": sorted(fixated_word_ids),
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
    """Collator that pads everything and applies whole-word MLM masking
    restricted to fixated words.

    Masking recipe (per sample, independent each epoch):
      1. Candidate pool = words in `fixated_word_ids` (words visited by the
         scanpath). Non-fixated words are never masked.
      2. Each candidate word is selected with probability `mlm_probability`.
      3. For each SELECTED word, one 80/10/10 decision is sampled and applied
         jointly to all its subword tokens (strict BERT-WWM):
           - 80%: all subwords -> [MASK]
           - 10%: each subword -> independent random token from the vocab
           - 10%: subwords kept unchanged
      4. `labels` = original token id at ALL subwords of every selected word
         (including the 10% unchanged), and -100 everywhere else.

    Edge case: if a sample has no fixated words, no tokens are masked and it
    contributes no MLM loss at that step.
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

        # WWM fixated-only masking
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

            # Agrupar posiciones (del input padded) por word_id, solo para las
            # palabras fijadas. Respetar el seq_len del batch (ignorar padding).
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
                # 15% de chance de seleccionar esta palabra fijada
                if torch.rand(()).item() >= self.mlm_probability:
                    continue

                # Labels = token original en TODAS las posiciones de la palabra,
                # incluso en el 10% unchanged (receta BERT estándar).
                for pos in positions:
                    labels[i, pos] = input_ids[i, pos]

                # 80/10/10 a nivel PALABRA (una sola decisión para todos sus subwords)
                r = torch.rand(()).item()
                if r < 0.8:
                    # Todos los subwords → [MASK]
                    for pos in positions:
                        new_input_ids[i, pos] = mask_id
                elif r < 0.9:
                    # Todos random (cada subword recibe un random independiente)
                    for pos in positions:
                        new_input_ids[i, pos] = torch.randint(vocab_size, (1,)).item()
                # r >= 0.9 → unchanged (los subwords quedan como estaban)

        return new_input_ids, labels
