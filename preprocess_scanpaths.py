"""
Preprocesses raw scanpath data into MLM training format.

Raw data layout:
    texts/<title>                              -- plain text, original reading order
    scanpaths/<title>/sub-XXX.json             -- JSONL, scanpath order per entry
    fixations data/measures/<title>/sub-XXX.pkl  -- pandas DataFrame, per-word eye-tracking
                                                  measures aligned to texts/<title>.split()

For each subject entry we reconstruct which span of the original text it
covers (smallest contiguous window whose normalized words contain every
unique scanpath word), then attach the 11 per-word fixation measures (FFD,
SFD, FPRT, RPD, TFD, RRT, SPRT, FC, RC, LS, RR) from the measures DataFrame,
aligned to `original_words` order (not scanpath order).

Output (single JSON): list of records with
    original_words, fixation_indices, fixprops (num_words, 11),
    text_name, text_id, entry_idx, subject_id, window_start, window_end
"""
import argparse
import json
import os
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# Orden canónico de las 11 medidas de eye-tracking. Se mantiene fijo en todo
# el pipeline (preprocess → dataset → model).
FIXPROP_MEASURES = ("FFD", "SFD", "FPRT", "RPD", "TFD", "RRT",
                    "SPRT", "FC", "RC", "LS", "RR")
NUM_FIXPROPS = len(FIXPROP_MEASURES)


def normalize_word(w: str) -> str:
    """Lowercase, strip accents and punctuation — for matching scanpath <-> original."""
    w = w.lower()
    w = "".join(c for c in unicodedata.normalize("NFD", w) if unicodedata.category(c) != "Mn")
    w = re.sub(r"[^\w\-]", "", w)
    return w


def find_min_window(
    words_norm: list,
    targets: set,
    start: int = 0,
    end: Optional[int] = None,
) -> Optional[tuple]:
    """Smallest contiguous window in `words_norm[start:end]` containing every element of `targets`.

    Returns (left, right) half-open range in the original indexing, or None.
    """
    if end is None:
        end = len(words_norm)
    if not targets:
        return None

    tc = {t: 0 for t in targets}
    left = start
    best = None
    missing = len(targets)

    for right in range(start, end):
        w = words_norm[right]
        if w in tc:
            if tc[w] == 0:
                missing -= 1
            tc[w] += 1
        while missing == 0:
            length = right - left + 1
            if best is None or length < best[0]:
                best = (length, left, right + 1)
            lw = words_norm[left]
            if lw in tc:
                tc[lw] -= 1
                if tc[lw] == 0:
                    missing += 1
            left += 1
    return (best[1], best[2]) if best else None


def align_entry_window(
    orig_norm: list,
    unique_sp: set,
    cursor: int,
    lookback: int = 80,
) -> Optional[tuple]:
    """Find the window matching this scanpath entry with a cursor preference.

    Strategy: try forward from cursor, then allow a bounded lookback, then full reset.
    """
    if not unique_sp:
        return None

    r = find_min_window(orig_norm, unique_sp, start=cursor)
    if r is not None:
        return r

    if cursor > 0:
        r = find_min_window(orig_norm, unique_sp, start=max(0, cursor - lookback))
        if r is not None:
            return r

    return find_min_window(orig_norm, unique_sp, start=0)


def compute_fixation_indices(
    scanpath_words: list,
    window_norm: list,
) -> list:
    """Greedy locality mapping scanpath word -> position inside `window_norm`.

    For each scanpath word pick the occurrence in the window closest to the
    previous fixation position. Words absent from the window become -1 and are
    filtered later.
    """
    positions_by_word = defaultdict(list)
    for i, w in enumerate(window_norm):
        positions_by_word[w].append(i)

    prev_idx = 0
    out = []
    for sp_word in scanpath_words:
        n = normalize_word(sp_word)
        candidates = positions_by_word.get(n)
        if not candidates:
            out.append(-1)
            continue
        best = min(candidates, key=lambda i: abs(i - prev_idx))
        out.append(best)
        prev_idx = best
    return out


def load_original_words(text_path: Path) -> list:
    """Tokenize a text file on whitespace, preserving order across paragraphs."""
    with open(text_path, "r", encoding="utf-8") as f:
        raw = f.read()
    return raw.split()


def load_subject_measures(measures_path: Path) -> Optional[pd.DataFrame]:
    """Load per-word eye-tracking measures for one subject+text, or None if missing."""
    if not measures_path.exists():
        return None
    df = pd.read_pickle(measures_path)
    # Reindex por word_idx para poder slicear por rango luego
    df = df.set_index("word_idx").sort_index()
    return df


def extract_window_fixprops(
    df: Optional[pd.DataFrame],
    window_start: int,
    window_end: int,
    num_words: int,
) -> Optional[list]:
    """Extract (num_words, NUM_FIXPROPS) array for the window, as plain lists.

    Missing / NaN values become 0.0. Returns None if df is None.
    """
    if df is None:
        return None
    # Subset exactamente [window_start, window_end)
    idx_range = range(window_start, window_end)
    try:
        sub = df.loc[list(idx_range), list(FIXPROP_MEASURES)].copy()
    except KeyError:
        # Alguna word_idx no aparece -> rellenar manualmente
        sub = pd.DataFrame(index=list(idx_range), columns=list(FIXPROP_MEASURES), dtype=float)
        for wi in idx_range:
            if wi in df.index:
                sub.loc[wi] = df.loc[wi, list(FIXPROP_MEASURES)].values
    sub = sub.fillna(0.0).astype(float)
    if len(sub) != num_words:
        return None
    return sub.values.tolist()


def preprocess_all(
    texts_dir: str,
    scanpath_dir: str,
    measures_dir: Optional[str],
    output_path: str,
    min_scanpath_len: int = 3,
    min_window_len: int = 3,
) -> list:
    texts_path = Path(texts_dir)
    scanpath_path = Path(scanpath_dir)
    measures_path = Path(measures_dir) if measures_dir else None

    # Index original texts
    originals: dict = {}
    for p in sorted(texts_path.iterdir()):
        if p.is_file():
            originals[p.name] = load_original_words(p)

    processed = []
    stats = {
        "total_entries": 0,
        "emitted": 0,
        "skipped_short_sp": 0,
        "skipped_no_window": 0,
        "skipped_short_window": 0,
        "missing_text": 0,
        "missing_measures": 0,
    }

    text_names = sorted(d.name for d in scanpath_path.iterdir() if d.is_dir())
    for text_idx, text_name in enumerate(text_names):
        if text_name not in originals:
            stats["missing_text"] += 1
            print(f"  [skip] {text_name}: no matching file in texts/")
            continue

        orig_words = originals[text_name]
        orig_norm = [normalize_word(w) for w in orig_words]

        subj_files = sorted((scanpath_path / text_name).glob("sub-*.json"))
        print(f"[{text_idx}] {text_name}: {len(orig_words)} words, {len(subj_files)} subjects")

        for subj_file in subj_files:
            subject_id = subj_file.stem
            with open(subj_file, "r", encoding="utf-8") as f:
                entries = [json.loads(line) for line in f if line.strip()]

            # Cargar medidas del sujeto para este texto (una sola vez por sujeto/texto)
            subj_measures = None
            if measures_path is not None:
                mp = measures_path / text_name / f"{subject_id}.pkl"
                subj_measures = load_subject_measures(mp)
                if subj_measures is None:
                    stats["missing_measures"] += 1

            cursor = 0
            for entry_idx, entry in enumerate(entries):
                stats["total_entries"] += 1
                scanpath_words = entry["text"].split()
                if len(scanpath_words) < min_scanpath_len:
                    stats["skipped_short_sp"] += 1
                    continue

                unique_sp = {normalize_word(w) for w in scanpath_words}
                unique_sp.discard("")
                if not unique_sp:
                    stats["skipped_short_sp"] += 1
                    continue

                window = align_entry_window(orig_norm, unique_sp, cursor)
                if window is None:
                    stats["skipped_no_window"] += 1
                    continue

                left, right = window
                window_words = orig_words[left:right]
                window_norm = orig_norm[left:right]

                if len(window_words) < min_window_len:
                    stats["skipped_short_window"] += 1
                    continue

                fix_indices = compute_fixation_indices(scanpath_words, window_norm)
                valid_indices = [i for i in fix_indices if i >= 0]
                if len(valid_indices) < min_scanpath_len:
                    stats["skipped_short_sp"] += 1
                    continue

                cursor = right

                fixprops = extract_window_fixprops(
                    subj_measures, left, right, num_words=len(window_words)
                )

                processed.append(
                    {
                        "original_words": window_words,
                        "fixation_indices": fix_indices,
                        "fixprops": fixprops,  # list (num_words, 11) o None
                        "text_name": text_name,
                        "text_id": text_idx,
                        "entry_idx": entry_idx,
                        "subject_id": subject_id,
                        "window_start": left,
                        "window_end": right,
                    }
                )
                stats["emitted"] += 1

    print("\nPreprocessing summary:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"  unique texts with scanpaths: {len(text_names) - stats['missing_text']}")
    print(f"  fixprop measures (ordered): {list(FIXPROP_MEASURES)}")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    # Metadatos globales junto con los samples para que dataset.py sepa
    # el orden canónico de las columnas de fixprops.
    output_obj = {
        "fixprop_measures": list(FIXPROP_MEASURES),
        "samples": processed,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_obj, f, ensure_ascii=False)
    print(f"  saved: {output_path} ({len(processed)} samples)")
    return processed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess real scanpath data for MLM training")
    parser.add_argument("--texts_dir", type=str, default="../texts")
    parser.add_argument("--scanpath_dir", type=str, default="../scanpaths")
    parser.add_argument(
        "--measures_dir",
        type=str,
        default="../fixations data/measures",
        help="Carpeta con pkl de medidas por (texto, sujeto). Vacío = no adjuntar fixprops.",
    )
    parser.add_argument("--output_path", type=str, default="data/processed_scanpaths.json")
    parser.add_argument("--min_scanpath_len", type=int, default=3)
    parser.add_argument("--min_window_len", type=int, default=3)
    args = parser.parse_args()

    preprocess_all(
        texts_dir=args.texts_dir,
        scanpath_dir=args.scanpath_dir,
        measures_dir=args.measures_dir or None,
        output_path=args.output_path,
        min_scanpath_len=args.min_scanpath_len,
        min_window_len=args.min_window_len,
    )
