"""Plain-text MLM dataset and collator for the baseline (mode=0).

No scanpath, no fixprops, no fixated-WWM masking. This is the standard BERT-MLM
recipe used as a fair baseline:

  - Each text file is tokenized once and chunked into non-overlapping windows
    of `max_seq_length` tokens (with [CLS]/[SEP] reserved).
  - Each chunk = one sample.
  - The collator applies the classic 15% subword-level 80/10/10 masking on
    every non-special token (no fixation restriction).
  - Train/val/test splits are at the **text-file** level: see
    `gaze_mlm.data.baseline_split.split_texts_by_file`. Files in train are
    completely disjoint from those in val/test.

Use this dataset only with `mode=0`. For modes 1/2 use `ScanpathMLMDataset`.
"""
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase
from transformers.tokenization_utils_base import PaddingStrategy


def _read_text(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


class PlainTextMLMDataset(Dataset):
    """MLM dataset over raw text files, chunked into fixed-length windows.

    Each sample is a dict {input_ids, attention_mask}. No scanpath fields.
    """

    def __init__(
        self,
        texts_dir: str,
        text_files: Sequence[str],
        tokenizer: PreTrainedTokenizerBase,
        max_seq_length: int = 128,
    ):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

        # Tokens reservados: [CLS] al inicio + [SEP] al final.
        # Con `add_special_tokens=True` el chunk efectivo de contenido es
        # max_seq_length - 2.
        chunk_content_len = max_seq_length - 2

        cls_id = tokenizer.cls_token_id
        sep_id = tokenizer.sep_token_id
        if cls_id is None or sep_id is None:
            raise ValueError(
                "El tokenizer no expone cls_token_id/sep_token_id; "
                "no podemos armar el input con special tokens."
            )

        texts_path = Path(texts_dir)
        self.samples: list[dict] = []
        per_file_counts: dict[str, int] = {}

        for fname in text_files:
            fpath = texts_path / fname
            if not fpath.exists():
                raise FileNotFoundError(f"text file not found: {fpath}")

            raw = _read_text(fpath)
            # Tokenizar SIN special tokens y SIN truncar para poder chunkear.
            ids = tokenizer.encode(raw, add_special_tokens=False)

            n_chunks = 0
            for start in range(0, len(ids), chunk_content_len):
                chunk = ids[start:start + chunk_content_len]
                if len(chunk) < 8:
                    # Última ventana muy chica: la descartamos.
                    continue
                input_ids = [cls_id, *chunk, sep_id]
                attention_mask = [1] * len(input_ids)
                self.samples.append({
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                })
                n_chunks += 1
            per_file_counts[fname] = n_chunks

        print(
            f"  [PlainTextMLMDataset] {len(self.samples)} chunks "
            f"de {len(text_files)} archivos (max_seq_len={max_seq_length})"
        )
        for fname, n in per_file_counts.items():
            print(f"    {fname}: {n} chunks")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        return self.samples[idx]


@dataclass
class PlainTextMLMCollator:
    """Standard BERT-MLM collator: 15% subword 80/10/10 masking.

    No fixation restriction, no whole-word masking, no extra tensors. Just
    the classic recipe — used to make the baseline a fair "vanilla MLM"
    reference.
    """

    tokenizer: PreTrainedTokenizerBase
    mlm_probability: float = 0.15
    padding: Union[bool, str, PaddingStrategy] = True
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
        batch = self.tokenizer.pad(
            features,
            padding=self.padding,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        input_ids, labels = self._mask_tokens(batch["input_ids"])
        batch["input_ids"] = input_ids
        batch["labels"] = labels
        return batch

    def _mask_tokens(
        self,
        input_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Classic 15% / 80-10-10 BERT masking on non-special tokens."""
        labels = input_ids.clone()

        # Probabilidad por subword
        prob_matrix = torch.full(labels.shape, self.mlm_probability)

        # Excluir special tokens (CLS, SEP, PAD)
        special_tokens_mask = torch.tensor(
            [
                self.tokenizer.get_special_tokens_mask(seq.tolist(), already_has_special_tokens=True)
                for seq in input_ids
            ],
            dtype=torch.bool,
        )
        prob_matrix.masked_fill_(special_tokens_mask, 0.0)

        # Excluir padding (attention=0): get_special_tokens_mask ya marca PAD
        # en algunos tokenizers, pero por seguridad lo reforzamos.
        pad_id = self.tokenizer.pad_token_id
        if pad_id is not None:
            prob_matrix.masked_fill_(input_ids == pad_id, 0.0)

        masked_indices = torch.bernoulli(prob_matrix).bool()
        labels[~masked_indices] = -100

        # 80% → [MASK]
        replace_mask = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        input_ids = input_ids.clone()
        input_ids[replace_mask] = self.tokenizer.convert_tokens_to_ids(
            self.tokenizer.mask_token
        )

        # 10% → token random (entre los que NO se [MASK]earon)
        random_mask = (
            torch.bernoulli(torch.full(labels.shape, 0.5)).bool()
            & masked_indices
            & ~replace_mask
        )
        random_words = torch.randint(len(self.tokenizer), labels.shape, dtype=torch.long)
        input_ids[random_mask] = random_words[random_mask]

        # 10% restante: queda igual (labels ya tiene el original gracias al clone inicial).

        return input_ids, labels
