"""
Self-supervised MLM dataset with real scanpath supervision.

Loads preprocessed scanpath JSON (wrapper format {fixprop_measures, samples}),
tokenizes with mDeBERTa, and aligns word-level scanpaths/properties to the
subword tokens. Whole-Word MLM masking restricted to FIXATED words is applied
later, in `gaze_mlm.data.collator.ScanpathMLMCollator`.

Key invariants:
  * Only words that appear in the scanpath are candidates for MLM masking
    (enforced in the collator).
  * Per-word fixation properties are aligned to the FIRST subword of each
    word (`fp_mask=1` only on first subwords) — see arquitectura.md §3.
  * Non-fixated words never enter the GRU scanpath branch.
"""
import gzip
import json
import os
from typing import Optional, Sequence

import numpy as np
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


# Orden canónico de las 11 medidas del corpus (FIXPROP_MEASURES en
# preprocess.py). El dataset valida que coincida con el JSON.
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

        # Política word→subword para fixprops: solo el PRIMER subword de cada
        # palabra recibe el target (fp_mask=1). Los subwords de continuación
        # quedan con fp_mask=0. Esto produce exactamente un término de loss
        # por palabra (matchea la granularidad natural de los measures) y
        # evita el sesgo por longitud de palabra. Ver docs/arquitectura.md §3.
        fp_tok = np.zeros((seq_len_item, self.num_fixprops), dtype=np.float32)
        fp_mask = np.zeros(seq_len_item, dtype=np.float32)
        if fp_word is not None:
            for wid, tok_positions in word_to_tokens.items():
                if wid >= len(original_words):
                    continue
                first_tok = tok_positions[0]
                fp_tok[first_tok] = fp_word[wid]
                fp_mask[first_tok] = 1.0

        # Scanpath a nivel token: solo palabras fijadas (exclude policy).
        fixation_token_pos: list[int] = []
        fixated_word_ids: set = set()
        max_tok_idx = seq_len_item - 1
        for w in fixation_indices:
            if w is None or w < 0:
                continue
            if w not in word_to_tokens:
                continue
            fixated_word_ids.add(w)
            for t in word_to_tokens[w]:
                fixation_token_pos.append(min(t, max_tok_idx))

        if len(fixation_token_pos) == 0:
            return None

        if len(fixation_token_pos) > self.max_scanpath_length:
            fixation_token_pos = fixation_token_pos[: self.max_scanpath_length]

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
