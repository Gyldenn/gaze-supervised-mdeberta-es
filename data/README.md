# `data/` — División de datos

Carpeta con todos los archivos derivados del corpus que consume el código.
**Los raw inputs viven en `../corpus_raw/`** (texts, scanpaths, fixations_data);
esta carpeta contiene los productos del preprocesamiento.

---

## Archivos

### Producto del preprocesamiento (`scripts/preprocess.py`)

| Archivo | Tamaño aprox | Contenido |
|---|---|---|
| `processed_scanpaths.json` | ~180 MB | TODAS las muestras preprocesadas en un único JSON. Wrapper: `{"fixprop_measures": [...11], "samples": [...]}`. Es el output bruto, antes de splitear. **Solo en oficina** — local lo regenera o se omite. |

### Splits scanpath-aware (modos 1 y 2) — generados por `scripts/split_data.py`

| Archivo | Samples | Contenido |
|---|---|---|
| `train.json` | 79–86k | Muestras de entrenamiento (también puede estar comprimido como `train.json.gz`) |
| `val.json` | 6–10k | Muestras de validación |
| `test.json` | 6–10k | Muestras de test |
| `text_split.json` | (audit) | Auditoría del split: qué textos quedaron en cada grupo, seed, contadores |
| `*_tiny.json` | 60 c/u | Versiones mini para sanity testing (60 samples cada uno) |

**Política de split**: agrupado por `text_name`, grupos DISJUNTOS entre splits. Default actual: `n_val_texts=1, n_test_texts=1` → 18/1/1 sobre los 20 textos con scanpaths.

### Splits del baseline (modo 0) — generados por `scripts/build_baseline_data.py`

| Archivo | Contenido |
|---|---|
| `baseline_text_split.json` | Lista de archivos de texto en cada split (train/val/test), alineada con `text_split.json` via `--align_with_scanpath_split` |
| `baseline_text_split.OLD.json` | Backup de versión anterior del split del baseline (histórico) |

El baseline lee directamente los .txt de `corpus_raw/texts/` según este JSON. No usa scanpaths.

### Eval cross-experiment — generado por `scripts/prepare_final_eval.py`

| Archivo | Samples | Contenido |
|---|---|---|
| `final_eval.json` | 1000 | Subset estable muestreado de `test.json` (seed fija) para `evaluate_final.py`. Garantiza que los 4 experimentos se evalúen sobre exactamente las mismas 1000 muestras. |

### Caches externos

| Carpeta/Archivo | Contenido |
|---|---|
| `intertass_cache/` | Cache local del parquet de InterTASS 2020 (descargado por `run_benchmark.py` la primera vez) |

---

## Estructura de un sample (en `train.json`, `val.json`, `test.json`)

```python
{
    "original_words":   [...],          # palabras del texto en orden ORIGINAL (no de fijación)
    "fixation_indices": [2, 3, 7, 3,...],# índices dentro de original_words; un mismo índice puede repetirse
    "fixprops":         [[...11 vals...], ...],  # (num_words, 11) o null si no hay measures
    "text_name":        "El almohadón de plumas",
    "text_id":          12,
    "entry_idx":        5,                # n-ésima entrada del scanpath del sujeto sobre este texto
    "subject_id":       "sub-109",
    "window_start":     142,              # offset en original_words del texto entero
    "window_end":       168,
}
```

Las 11 medidas de fixprops están en orden canónico:
`FFD, SFD, FPRT, RPD, TFD, RRT, SPRT, FC, RC, LS, RR`.

---

## Flujo de regeneración

```
corpus_raw/texts/         ─┐
corpus_raw/scanpaths/      ├─►  scripts/preprocess.py  ─►  data/processed_scanpaths.json
corpus_raw/fixations_data/ ─┘                                  │
                                                               ▼
                                        scripts/split_data.py  ─►  train.json + val.json + test.json
                                                               +  text_split.json (audit)
                                                               ▼
                                        scripts/prepare_final_eval.py  ─►  final_eval.json

corpus_raw/texts/                                              ▼
text_split.json (del paso anterior)  ─►  scripts/build_baseline_data.py
                                         --align_with_scanpath_split
                                                               ▼
                                                  baseline_text_split.json
```

---

## Estado actual en local vs oficina

- **Local**: tiene `train.json.gz`, `val.json`, `test.json` (versión Abril 22 — anterior al split 18/1/1). No tiene `processed_scanpaths.json` ni los splits actuales. Para regenerar todo, correr el flujo completo.
- **Oficina** (`/home/tomi/lauti/experimentos/gaze-supervise-espanol/data/`): tiene la versión actual (Mayo 5) con el split 18/1/1. val = `El almohadón de plumas`, test = `Wakefield`. Es el split que usaron los modelos vigentes.

Para cualquier cambio futuro al split, modificar los args de `scripts/split_data.py` (`--n_val_texts`, `--n_test_texts`, `--seed`) o `scripts/build_baseline_data.py` (`--align_with_scanpath_split` o `--n_train/--n_val/--n_test`).
