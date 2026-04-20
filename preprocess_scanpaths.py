"""
Preprocesses raw scanpath data into MLM training format.

Raw data layout:
    texts/<title>                   -- plain text, original reading order (paragraph per line)
    scanpaths/<title>/sub-XXX.json  -- JSONL, one entry per scanpath "line/sentence"
        {"text": "words in fixation order", "fix_dur": [...]}  # fix_dur is ALWAYS zero -> ignored

For each subject entry, we reconstruct which span of the original text that
entry covers (smallest contiguous window whose normalized words contain every
unique scanpath word) and emit one training sample per entry.

Output (single JSON): list of records with
    original_words, fixation_indices, text_name, text_id, entry_idx, subject_id
"""
import argparse
import json
import os
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Optional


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


def preprocess_all(
    texts_dir: str,
    scanpath_dir: str,
    output_path: str,
    min_scanpath_len: int = 3,
    min_window_len: int = 3,
) -> list:
    texts_path = Path(texts_dir)
    scanpath_path = Path(scanpath_dir)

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

                processed.append(
                    {
                        "original_words": window_words,
                        "fixation_indices": fix_indices,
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

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(processed, f, ensure_ascii=False)
    print(f"  saved: {output_path} ({len(processed)} samples)")
    return processed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess real scanpath data for MLM training")
    parser.add_argument("--texts_dir", type=str, default="../texts")
    parser.add_argument("--scanpath_dir", type=str, default="../scanpaths")
    parser.add_argument("--output_path", type=str, default="data/processed_scanpaths.json")
    parser.add_argument("--min_scanpath_len", type=int, default=3)
    parser.add_argument("--min_window_len", type=int, default=3)
    args = parser.parse_args()

    preprocess_all(
        texts_dir=args.texts_dir,
        scanpath_dir=args.scanpath_dir,
        output_path=args.output_path,
        min_scanpath_len=args.min_scanpath_len,
        min_window_len=args.min_window_len,
    )
