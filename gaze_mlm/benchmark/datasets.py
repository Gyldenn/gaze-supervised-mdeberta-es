"""Loaders y configs por dataset del benchmark.

Cada dataset expone:
  - `load_<name>()` → DatasetDict {train, eval}
  - `tokenize_<name>()` → función que aplica al DatasetDict
  - `TASK_<name>` → especificación (tipo de tarea, métricas)
"""
import logging
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from datasets import Dataset, DatasetDict, load_dataset

logger = logging.getLogger(__name__)


# ── Especificación de tareas ────────────────────────────────────────────

@dataclass
class TaskSpec:
    name: str
    task_type: str           # "classification" | "regression" | "span_qa"
    num_labels: int = 0       # para classification
    text_fields: tuple = ()   # campos de texto en el dataset
    max_seq_length: int = 128
    primary_metric: str = ""
    metrics: tuple = field(default_factory=tuple)


TASKS = {
    "paws_x": TaskSpec(
        name="paws_x",
        task_type="classification",
        num_labels=2,
        text_fields=("sentence1", "sentence2"),
        max_seq_length=128,
        primary_metric="accuracy",
        metrics=("accuracy", "f1_binary"),
    ),
    "xnli": TaskSpec(
        name="xnli",
        task_type="classification",
        num_labels=3,
        text_fields=("premise", "hypothesis"),
        max_seq_length=256,
        primary_metric="accuracy",
        metrics=("accuracy", "f1_macro"),
    ),
    "intertass": TaskSpec(
        name="intertass",
        task_type="classification",
        num_labels=3,
        text_fields=("text",),
        max_seq_length=128,
        primary_metric="accuracy",
        metrics=("accuracy", "f1_macro"),
    ),
    "sts17": TaskSpec(
        name="sts17",
        task_type="regression",
        text_fields=("sentence1", "sentence2"),
        max_seq_length=128,
        primary_metric="spearman",
        metrics=("pearson", "spearman", "mse"),
    ),
    "mlqa": TaskSpec(
        name="mlqa",
        task_type="span_qa",
        text_fields=("question", "context"),
        max_seq_length=384,
        primary_metric="f1",
        metrics=("exact_match", "f1"),
    ),
    "xquad": TaskSpec(
        name="xquad",
        task_type="span_qa",
        text_fields=("question", "context"),
        max_seq_length=384,
        primary_metric="f1",
        metrics=("exact_match", "f1"),
    ),
    # Wikineural ES: NER multilingüe (silver) con BIO 9-clase. ~80k train,
    # ~9.5k val español. Reemplaza CoNLL-2002 porque su loader en HF requiere
    # script .py (deprecated en datasets>=4.0). Mismo esquema BIO que CoNLL.
    "wikineural_es": TaskSpec(
        name="wikineural_es",
        task_type="token_tagging",
        num_labels=9,
        text_fields=("tokens",),
        max_seq_length=192,
        primary_metric="f1",
        metrics=("precision", "recall", "f1", "accuracy"),
    ),
}


# Labels canónicas BIO (PER/ORG/LOC/MISC). Mismo orden en CoNLL-2002 y Wikineural.
NER_BIO_LABELS = (
    "O", "B-PER", "I-PER", "B-ORG", "I-ORG",
    "B-LOC", "I-LOC", "B-MISC", "I-MISC",
)


# ── Loaders ─────────────────────────────────────────────────────────────

# Seed estándar para downstream (consistente con linear_probe.py).
DOWNSTREAM_SEED = 13


def cap_dataset(ds: Dataset, max_samples: Optional[int], seed: int = DOWNSTREAM_SEED) -> Dataset:
    """Shuffle + select primeros N samples (usado para limitar XNLI principalmente)."""
    if max_samples is None or len(ds) <= max_samples:
        return ds
    return ds.shuffle(seed=seed).select(range(max_samples))


# ── PAWS-X ──

def load_paws_x() -> DatasetDict:
    """PAWS-X (es): paráfrasis binaria. ~50k train, ~2k validation."""
    ds = load_dataset("google-research-datasets/paws-x", "es")
    return DatasetDict({"train": ds["train"], "eval": ds["validation"]})


# ── XNLI ──

def load_xnli_es(max_train: Optional[int] = 20000, max_eval: Optional[int] = 2490) -> DatasetDict:
    """XNLI (es): NLI 3-clase. Cap a 20k train porque el original tiene ~390k."""
    ds = load_dataset("facebook/xnli", "es")
    train = cap_dataset(ds["train"], max_train)
    val = cap_dataset(ds["validation"], max_eval)
    return DatasetDict({"train": train, "eval": val})


# ── InterTASS ──

INTERTASS2020_URL = (
    "https://huggingface.co/datasets/iberbench/iberbench_all/resolve/main/"
    "iberlef-tass-sentiment_analysis-2020-spanish/"
    "train-00000-of-00001.parquet?download=true"
)


def _ensure_intertass_parquet(cache_dir: str) -> Path:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = cache_dir / "intertass2020_train.parquet"
    if parquet_path.exists():
        logger.info(f"  parquet ya cacheado: {parquet_path}")
        return parquet_path
    logger.info(f"  descargando parquet de InterTASS 2020 → {parquet_path}")
    urllib.request.urlretrieve(INTERTASS2020_URL, str(parquet_path))
    logger.info(f"  descarga OK ({parquet_path.stat().st_size // 1024} KB)")
    return parquet_path


def load_intertass(cache_dir: str = "data/intertass_cache",
                   seed: int = DOWNSTREAM_SEED) -> DatasetDict:
    """InterTASS 2020: parquet → split estratificado 80/20."""
    import pandas as pd
    parquet_path = _ensure_intertass_parquet(cache_dir)
    df = pd.read_parquet(parquet_path)
    df = df[["text", "label"]].dropna(subset=["text", "label"]).reset_index(drop=True)
    df["label"] = df["label"].astype(str)

    ds = Dataset.from_pandas(df, preserve_index=False)
    ds = ds.class_encode_column("label")
    split = ds.train_test_split(
        test_size=0.2, seed=seed, stratify_by_column="label",
    )
    return DatasetDict({"train": split["train"], "eval": split["test"]})


# ── STS17 ──

def load_sts17_es() -> DatasetDict:
    """STS17 (es-es): regresión [0, 5].

    El dataset solo tiene split `test` (~250 samples). Lo dividimos
    80/20 con seed para tener train/eval separados.
    """
    ds = load_dataset("mteb/sts17-crosslingual-sts", "es-es")
    base = ds["test"] if "test" in ds else next(iter(ds.values()))
    split = base.train_test_split(test_size=0.2, seed=DOWNSTREAM_SEED)
    # Renombrar `score` a `label` para uniformizar
    train = split["train"].rename_column("score", "label") if "score" in split["train"].column_names else split["train"]
    val = split["test"].rename_column("score", "label") if "score" in split["test"].column_names else split["test"]
    return DatasetDict({"train": train, "eval": val})


# ── MLQA ──

def load_mlqa_es() -> DatasetDict:
    """MLQA (es-es): QA span extractivo.

    MLQA solo provee `validation` (~500 samples) y `test` (~5k). No hay
    train split oficial (es un benchmark de evaluación). Usamos:
      - train  = validation (~500)
      - eval   = test (~5k)
    Este uso es el documentado por los autores para fine-tuning quickstart.

    Loader: `xtreme` (`MLQA.es.es`). El loader original `facebook/mlqa` usa
    scripts .py que ya no son soportados por datasets >= 4.0; `xtreme` provee
    el mismo dataset con features compatibles (id, title, context, question,
    answers).
    """
    ds = load_dataset("xtreme", "MLQA.es.es")
    return DatasetDict({"train": ds["validation"], "eval": ds["test"]})


# ── XQuAD ──

def load_xquad_es(seed: int = DOWNSTREAM_SEED) -> DatasetDict:
    """XQuAD (es): QA span extractivo. Solo 1190 samples, split 80/20.

    XQuAD es benchmark de evaluación zero/few-shot. Hacemos 80/20 sobre el
    único split disponible (validation) para tener train + eval. Comparable
    contra MLQA (mismo task_type, diferente texto de entrenamiento).
    """
    ds = load_dataset("google/xquad", "xquad.es")
    base = ds["validation"] if "validation" in ds else next(iter(ds.values()))
    split = base.train_test_split(test_size=0.2, seed=seed)
    return DatasetDict({"train": split["train"], "eval": split["test"]})


# ── Wikineural ES (NER) ──

def load_wikineural_es() -> DatasetDict:
    """Wikineural ES: NER BIO 9-clase, ~80k train + ~9.5k eval (parquet)."""
    train = load_dataset("Babelscape/wikineural", split="train_es")
    val = load_dataset("Babelscape/wikineural", split="val_es")
    return DatasetDict({"train": train, "eval": val})


# ── Tokenize helpers ────────────────────────────────────────────────────

def tokenize_pair(spec: TaskSpec, tokenizer):
    """Para tasks de pares de oraciones (PAWS-X, XNLI, STS17): tokenize ambos."""
    f1, f2 = spec.text_fields

    def tok(batch):
        return tokenizer(batch[f1], batch[f2],
                         truncation=True, max_length=spec.max_seq_length, padding=False)
    return tok


def tokenize_single(spec: TaskSpec, tokenizer):
    """Para tasks de oración única (InterTASS)."""
    f1 = spec.text_fields[0]

    def tok(batch):
        return tokenizer(batch[f1],
                         truncation=True, max_length=spec.max_seq_length, padding=False)
    return tok


def tokenize_token_tagging(spec: TaskSpec, tokenizer):
    """Para token tagging (NER, POS): tokenize palabras + alineación de labels.

    El label de cada subword:
      - subword inicial de una palabra: etiqueta original
      - subwords de continuación: -100 (ignorado en loss y en eval)
    Esta es la convención de HuggingFace para `token-classification`.
    """
    word_field = spec.text_fields[0]   # "tokens"
    label_field = "ner_tags"           # CoNLL-2002 usa este nombre

    def tok(batch):
        encoded = tokenizer(
            batch[word_field], is_split_into_words=True,
            truncation=True, max_length=spec.max_seq_length, padding=False,
        )
        all_labels = []
        for i, gold in enumerate(batch[label_field]):
            word_ids = encoded.word_ids(i)
            prev_word = None
            new_labels = []
            for wid in word_ids:
                if wid is None:
                    new_labels.append(-100)
                elif wid != prev_word:
                    new_labels.append(int(gold[wid]))
                else:
                    new_labels.append(-100)
                prev_word = wid
            all_labels.append(new_labels)
        encoded["labels"] = all_labels
        return encoded

    return tok


def tokenize_qa(spec: TaskSpec, tokenizer):
    """Para MLQA: (question, context) → input_ids con start/end positions
    en token-space.

    Estrategia simple (sin sliding window): truncar context si excede
    max_seq_length. Pierde respuestas que caen fuera de la ventana, pero es
    suficiente para benchmarking honesto entre modelos.
    """
    qf, cf = spec.text_fields  # ("question", "context")

    def tok(batch):
        questions = batch[qf]
        contexts = batch[cf]
        encoded = tokenizer(
            questions, contexts,
            truncation="only_second",
            max_length=spec.max_seq_length,
            padding=False,
            return_offsets_mapping=True,
        )

        start_positions = []
        end_positions = []
        for i, ans in enumerate(batch["answers"]):
            if not ans or not ans.get("answer_start"):
                start_positions.append(0)
                end_positions.append(0)
                continue
            ans_start = ans["answer_start"][0]
            ans_text = ans["text"][0]
            ans_end = ans_start + len(ans_text)

            offsets = encoded["offset_mapping"][i]
            seq_ids = encoded.sequence_ids(i)
            # Encontrar primer/último token del context (sequence_id == 1)
            ctx_start = next((j for j, s in enumerate(seq_ids) if s == 1), None)
            ctx_end = None
            if ctx_start is not None:
                ctx_end = next(
                    (j for j in range(len(seq_ids) - 1, -1, -1) if seq_ids[j] == 1),
                    None,
                )

            if (ctx_start is None or ctx_end is None
                    or offsets[ctx_start][0] > ans_start
                    or offsets[ctx_end][1] < ans_end):
                # Span fuera de la ventana → marcamos posición 0 (sin respuesta)
                start_positions.append(0)
                end_positions.append(0)
                continue

            # Localizar tokens que cubren la respuesta
            tok_start = ctx_start
            while tok_start <= ctx_end and offsets[tok_start][0] <= ans_start:
                tok_start += 1
            tok_start -= 1

            tok_end = ctx_end
            while tok_end >= ctx_start and offsets[tok_end][1] >= ans_end:
                tok_end -= 1
            tok_end += 1

            start_positions.append(tok_start)
            end_positions.append(tok_end)

        encoded["start_positions"] = start_positions
        encoded["end_positions"] = end_positions
        encoded.pop("offset_mapping")
        return encoded

    return tok


# ── Loader unificado ────────────────────────────────────────────────────

LOADERS: dict[str, Callable[[], DatasetDict]] = {
    "paws_x": load_paws_x,
    "xnli": load_xnli_es,
    "intertass": load_intertass,
    "sts17": load_sts17_es,
    "mlqa": load_mlqa_es,
    "xquad": load_xquad_es,
    "wikineural_es": load_wikineural_es,
}


def load_and_tokenize(task_name: str, tokenizer):
    """Devuelve (train_ds, eval_ds, spec) listos para Trainer."""
    spec = TASKS[task_name]
    raw = LOADERS[task_name]()

    if spec.task_type == "span_qa":
        tok_fn = tokenize_qa(spec, tokenizer)
        cols_to_keep = ("input_ids", "attention_mask", "start_positions", "end_positions")
        if "token_type_ids" in tokenizer.model_input_names:
            cols_to_keep = cols_to_keep + ("token_type_ids",)
    elif spec.task_type == "token_tagging":
        tok_fn = tokenize_token_tagging(spec, tokenizer)
        cols_to_keep = ("input_ids", "attention_mask", "labels")
        if "token_type_ids" in tokenizer.model_input_names:
            cols_to_keep = cols_to_keep + ("token_type_ids",)
    elif len(spec.text_fields) == 2:
        tok_fn = tokenize_pair(spec, tokenizer)
        cols_to_keep = ("input_ids", "attention_mask", "labels")
        if "token_type_ids" in tokenizer.model_input_names:
            cols_to_keep = cols_to_keep + ("token_type_ids",)
    else:
        tok_fn = tokenize_single(spec, tokenizer)
        cols_to_keep = ("input_ids", "attention_mask", "labels")
        if "token_type_ids" in tokenizer.model_input_names:
            cols_to_keep = cols_to_keep + ("token_type_ids",)

    def prep(ds: Dataset) -> Dataset:
        # IMPORTANTE: NO borrar la columna de labels durante el map.
        # En clasificación/regresión preservamos `label` (renombrada después).
        # En QA preservamos `answers` para que tokenize_qa pueda construir
        # start/end_positions desde el offset_mapping.
        # En token_tagging preservamos `ner_tags` para alinear con subwords.
        keep_during_map = {"label", "answers", "ner_tags"}
        cols_to_remove = [c for c in ds.column_names if c not in keep_during_map]
        ds = ds.map(tok_fn, batched=True, remove_columns=cols_to_remove)
        if spec.task_type == "span_qa":
            if "answers" in ds.column_names:
                ds = ds.remove_columns(["answers"])
        elif spec.task_type == "token_tagging":
            if "ner_tags" in ds.column_names:
                ds = ds.remove_columns(["ner_tags"])
        else:
            if "label" in ds.column_names:
                ds = ds.rename_column("label", "labels")
        keep = [c for c in cols_to_keep if c in ds.column_names]
        ds.set_format(type="torch", columns=keep)
        return ds

    train_ds = prep(raw["train"])
    eval_ds = prep(raw["eval"])
    return train_ds, eval_ds, spec
