"""
Self-supervised MLM dataset with real scanpath supervision.

Handles:
- Loading preprocessed scanpath JSON (same format as before).
- Computing per-word fixation properties (first/total duration, num fixations,
  regression flag) from the raw scanpath.
- Tokenization with mDeBERTa.
- Alignment between word-level scanpaths/properties and subword tokens.
- MLM masking (80/10/10) applied in the collator so masks differ each epoch.
"""
import json
import os
from dataclasses import dataclass, field
from typing import Optional, Union

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase
from transformers.tokenization_utils_base import PaddingStrategy


# Order of fixation-property channels. Our raw data has fix_dur=0 everywhere,
# so duration-based signals are unusable — we only keep count + regression.
#   0: number of fixations (log1p)
#   1: has_regression (binary)
NUM_FIXPROPS = 2


def compute_word_fixprops(
    fixation_indices: list,
    num_words: int,
    normalize: bool = True,
) -> np.ndarray:
    """Compute per-word fixation-property targets from a raw scanpath.

    Args:
        fixation_indices: word index fixated at each scanpath step.
        num_words: number of words in the original window.
        normalize: apply log1p to counts for a more stable regression target.

    Returns:
        (num_words, NUM_FIXPROPS) float array.
    """
    num_fix = np.zeros(num_words, dtype=np.float32)
    has_reg = np.zeros(num_words, dtype=np.float32)

    max_seen = -1
    for w in fixation_indices:
        if w is None or w < 0 or w >= num_words:
            continue
        num_fix[w] += 1
        if w < max_seen:
            has_reg[w] = 1.0
        if w > max_seen:
            max_seen = w

    if normalize:
        num_fix = np.log1p(num_fix)

    return np.stack([num_fix, has_reg], axis=-1)


class ScanpathMLMDataset(Dataset):
    """Pairs sentences with real scanpaths for self-supervised MLM training.

    Each sample contains:
      - input_ids, attention_mask (unmasked — masking happens in collator)
      - fixation_token_pos: scanpath as token-level positions
      - fixprop_targets: (seq_len_item, NUM_FIXPROPS) per-token targets
      - fixprop_mask: (seq_len_item,) 1 for real content tokens
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizerBase,
        max_seq_length: int = 128,
        max_scanpath_length: int = 200,
        normalize_fixprops: bool = True,
        unfixated_strategy: str = "exclude",
    ):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.max_scanpath_length = max_scanpath_length
        self.normalize_fixprops = normalize_fixprops
        assert unfixated_strategy in ("exclude", "append"), unfixated_strategy
        self.unfixated_strategy = unfixated_strategy

        with open(data_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        self.samples = []
        dropped = 0
        for item in raw_data:
            sample = self._process_item(item)
            if sample is None:
                dropped += 1
                continue
            self.samples.append(sample)

        print(
            f"  [{os.path.basename(data_path)}] {len(self.samples)} samples "
            f"({dropped} dropped)"
        )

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

        # Per-word fixation-property targets
        fp_word = compute_word_fixprops(
            fixation_indices,
            num_words=len(original_words),
            normalize=self.normalize_fixprops,
        )  # (num_words, NUM_FIXPROPS)

        seq_len_item = len(input_ids)

        # Copy word-level properties to subword tokens
        fp_tok = np.zeros((seq_len_item, NUM_FIXPROPS), dtype=np.float32)
        fp_mask = np.zeros(seq_len_item, dtype=np.float32)
        for wid, tok_positions in word_to_tokens.items():
            if wid >= len(original_words):
                continue
            for tok_idx in tok_positions:
                fp_tok[tok_idx] = fp_word[wid]
                fp_mask[tok_idx] = 1.0  # real content token

        # Build the token-level scanpath
        fixation_token_pos: list[int] = []
        max_tok_idx = seq_len_item - 1
        for w in fixation_indices:
            if w is None or w < 0:
                continue
            if w not in word_to_tokens:
                # Word was truncated out of the tokenized sequence
                continue
            # Add all subword tokens for this fixated word
            for t in word_to_tokens[w]:
                fixation_token_pos.append(min(t, max_tok_idx))

        if self.unfixated_strategy == "append":
            # Append content tokens that never appeared in the scanpath
            fixated_set = set(fixation_token_pos)
            for wid, tok_positions in sorted(word_to_tokens.items()):
                for t in tok_positions:
                    if t not in fixated_set:
                        fixation_token_pos.append(t)

        if len(fixation_token_pos) == 0:
            return None

        # Truncate scanpath if needed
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
    Labels are -100 at unmasked positions and the original token id at
    masked positions, so cross-entropy with ignore_index=-100 only penalises
    predictions at masked slots.
    """

    tokenizer: PreTrainedTokenizerBase
    mlm_probability: float = 0.15
    padding: Union[bool, str, PaddingStrategy] = True
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        batch_size = len(features)

        # Pad LM inputs via the tokenizer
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

        # MLM masking
        input_ids, labels = self._mask_tokens(batch["input_ids"])
        batch["input_ids"] = input_ids
        batch["labels"] = labels

        # Pad scanpath (fixation_token_pos, scanpath_lengths)
        max_sp_len = max(f["scanpath_length"] for f in features)
        max_sp_len = max(max_sp_len, 1)
        # Pad with 0 (the [CLS] position) — these get masked out anyway.
        fix_pos_padded = np.zeros((batch_size, max_sp_len), dtype=np.int64)
        sp_lengths = np.zeros(batch_size, dtype=np.int64)
        for i, f in enumerate(features):
            sp_len = f["scanpath_length"]
            sp_lengths[i] = sp_len
            positions = [min(p, seq_len - 1) for p in f["fixation_token_pos"][:sp_len]]
            fix_pos_padded[i, :sp_len] = positions

        batch["fixation_token_pos"] = torch.tensor(fix_pos_padded, dtype=torch.long)
        batch["scanpath_lengths"] = torch.tensor(sp_lengths, dtype=torch.long)

        # Pad fixation-property targets to seq_len
        fp_targets = np.zeros((batch_size, seq_len, NUM_FIXPROPS), dtype=np.float32)
        fp_mask = np.zeros((batch_size, seq_len), dtype=np.float32)
        for i, f in enumerate(features):
            n = min(len(f["fixprop_mask"]), seq_len)
            fp_targets[i, :n] = f["fixprop_targets"][:n]
            fp_mask[i, :n] = f["fixprop_mask"][:n]
        batch["fixprop_targets"] = torch.tensor(fp_targets, dtype=torch.float32)
        batch["fixprop_mask"] = torch.tensor(fp_mask, dtype=torch.float32)

        return batch

    def _mask_tokens(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Standard 80/10/10 MLM masking.

        Returns (masked_input_ids, labels). Labels are -100 except at masked positions.
        """
        labels = input_ids.clone()

        # Build a mask of special tokens so we never select them
        special_tokens_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        for i in range(input_ids.shape[0]):
            ids = input_ids[i].tolist()
            stm = self.tokenizer.get_special_tokens_mask(ids, already_has_special_tokens=True)
            special_tokens_mask[i] = torch.tensor(stm, dtype=torch.bool)

        probability_matrix = torch.full(labels.shape, self.mlm_probability)
        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)
        masked_indices = torch.bernoulli(probability_matrix).bool()
        labels[~masked_indices] = -100  # only compute loss on masked tokens

        # 80% of the time replace with [MASK]
        indices_replaced = (
            torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        )
        input_ids = input_ids.clone()
        input_ids[indices_replaced] = self.tokenizer.convert_tokens_to_ids(
            self.tokenizer.mask_token
        )

        # 10% of the time replace with a random token
        indices_random = (
            torch.bernoulli(torch.full(labels.shape, 0.5)).bool()
            & masked_indices
            & ~indices_replaced
        )
        random_words = torch.randint(
            len(self.tokenizer), labels.shape, dtype=torch.long
        )
        input_ids[indices_random] = random_words[indices_random]

        # The remaining 10% keep the original token unchanged
        return input_ids, labels
