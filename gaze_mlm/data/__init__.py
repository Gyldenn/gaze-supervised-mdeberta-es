"""Data module: preprocessing, dataset, and collator for scanpath MLM.

Two pipelines:
  - Scanpath-aware (modes 1 and 2): `ScanpathMLMDataset` + `ScanpathMLMCollator`.
    Loads preprocessed JSON with fixations and applies fixated-only WWM masking.
  - Baseline (mode 0): `PlainTextMLMDataset` + `PlainTextMLMCollator`. Reads
    raw text files directly, with disjoint train/val/test files. Standard
    BERT-MLM masking with no fixation restriction.
"""
from gaze_mlm.data.baseline_dataset import (
    PlainTextMLMCollator,
    PlainTextMLMDataset,
)
from gaze_mlm.data.baseline_split import load_baseline_split, split_texts_by_file
from gaze_mlm.data.collator import ScanpathMLMCollator
from gaze_mlm.data.dataset import (
    ALL_FIXPROP_MEASURES,
    LOG1P_MEASURES,
    ScanpathMLMDataset,
)

__all__ = [
    "ScanpathMLMDataset",
    "ScanpathMLMCollator",
    "PlainTextMLMDataset",
    "PlainTextMLMCollator",
    "split_texts_by_file",
    "load_baseline_split",
    "ALL_FIXPROP_MEASURES",
    "LOG1P_MEASURES",
]
