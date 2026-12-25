# Módulo `data`

Pipeline de datos completo. Soporta **dos pipelines paralelos** según el modo:

- **Scanpath-aware** (modes 1 y 2): scanpaths reales + fixprops, masking WWM fixated-only.
- **Baseline plain-text** (mode 0): solo texto plano de archivos, masking BERT-clásico.

**Split unificado**: los 3 modos entrenan, validan y testean sobre **exactamente los mismos archivos de texto** (train/val/test disjuntos por `text_name`). El último run usó `n_val=1, n_test=1` sobre los 20 textos con scanpaths, dando **18/1/1**. El baseline (modo 0) **reusa** esos splits via `--align_with_scanpath_split` — no introduce textos extra en train.

## Archivos

### Pipeline scanpath-aware (modes 1, 2)

| Archivo | Responsabilidad |
|---|---|
| `preprocess.py` | Toma `corpus_raw/{texts,scanpaths,fixations_data/measures}/` (raw del corpus) y genera un único JSON con muestras alineadas. |
| `dataset.py` | `ScanpathMLMDataset`: carga el JSON preprocesado, tokeniza con mDeBERTa, alinea word↔subword. **No** aplica masking (eso lo hace el collator). |
| `collator.py` | `ScanpathMLMCollator`: paddea, aplica Whole-Word Masking restringido a palabras fijadas, y arma los tensores extra (`fixation_token_pos`, `scanpath_lengths`, `fixprop_targets`, `fixprop_mask`). |
| `prepare_eval.py` | Carva un subset fijo de `test.json` como set de evaluación final compartido para la comparación cross-experiment. |

### Pipeline baseline (mode 0)

| Archivo | Responsabilidad |
|---|---|
| `baseline_split.py` | `split_texts_by_file()` — split a nivel **archivo** (no muestra). Modo standalone: división aleatoria seed=42. En el flujo `run_all_experiments.sh` se usa el modo "aligned" de `scripts/build_baseline_data.py --align_with_scanpath_split` que reusa exactamente los `train_groups`/`val_groups`/`test_groups` del split scanpath. |
| `baseline_dataset.py` | `PlainTextMLMDataset` (lee texto plano y troza en chunks de `max_seq_length` tokens) + `PlainTextMLMCollator` (masking BERT-clásico 15% / 80-10-10 a nivel subword). |

## Flujo de datos

```
corpus_raw/texts/<title>                ─┐
corpus_raw/scanpaths/<title>/sub-XXX     ├─►  preprocess.py  ─►  data/processed_scanpaths.json
corpus_raw/fixations_data/measures/...  ─┘                          │
                                                         │  split_data agrupa por
                                                         │  text_name → grupos DISJUNTOS
                                                         ▼
                                          data/{train,val,test}.json
                                          data/text_split.json (auditoría)
                                                         │
                                                         ▼
                                       ScanpathMLMDataset (en runtime)
                                          - tokeniza con mDeBERTa
                                          - alinea word↔subword
                                          - guarda fixated_word_ids
                                                         │
                                                         ▼
                                       ScanpathMLMCollator (cada batch)
                                          - padding
                                          - WWM masking fixated-only
                                          - tensores de scanpath + fixprops

  data/text_split.json   ──► build_baseline_data.py ──► data/baseline_text_split.json
       (auditoría modes 1/2)    --align_with_scanpath_split    (mismas listas train/val/test)
                                                         │
                                                         ▼
                                       PlainTextMLMDataset + Collator (mode 0)
```

## Formato del JSON preprocesado

Wrapper con metadata global:

```json
{
  "fixprop_measures": ["FFD", "SFD", "FPRT", "RPD", "TFD", "RRT", "SPRT", "FC", "RC", "LS", "RR"],
  "samples": [
    {
      "original_words": ["...", "..."],          // ventana en orden de lectura
      "fixation_indices": [2, 3, 7, 3, 4, ...],  // índices dentro de original_words (puede repetir)
      "fixprops": [[...11 valores...], ...],      // (num_words, 11) o null si no hay measures
      "text_name": "string", "text_id": int,
      "entry_idx": int, "subject_id": "sub-XXX",
      "window_start": int, "window_end": int
    },
    ...
  ]
}
```

También acepta el formato legacy (lista plana sin metadata): se asume el orden canónico de las 11 medidas.

## Decisiones de implementación

### 1. Alineamiento word↔subword: política "primer subword"

El tokenizer de mDeBERTa parte palabras en múltiples subwords (ej. `volvía → vol·vía`). Decisión: **solo el primer subword de cada palabra recibe el target de fixprops** (`fp_mask=1`); los subwords de continuación quedan con `fp_mask=0`.

**Por qué**:
- Evita el sesgo por longitud de palabra (palabras con más subwords pesarían más en el MSE sin justificación semántica).
- Produce exactamente un término de loss por palabra → matchea la granularidad natural de los measures.
- Es la práctica estándar en NER/token-classification con tokenizadores subword.

Verificado empíricamente sobre `val_tiny.json`: `count(fp_mask=1) == count(palabras de contenido)` exacto, 0 violaciones. Ver `docs/CHANGES.md` (2026-04-23).

### 2. MLM masking: Whole-Word Masking restringido a palabras fijadas

En lugar del masking estándar de BERT (15% de cualquier subword), acá:

1. **Pool de candidatos = solo palabras fijadas** (las que aparecen en el scanpath del lector).
2. **15% de probabilidad por palabra** (no por subword).
3. **Una sola decisión 80/10/10 por palabra**, aplicada a todos sus subwords (BERT-WWM estricto):
   - 80% → todos los subwords a `[MASK]`
   - 10% → todos a tokens random independientes
   - 10% → sin cambios
4. `labels` = token original en TODOS los subwords seleccionados (incluso el 10% unchanged).

**Por qué fixated-only**: hace que `L_mlm_standard` y `L_mlm_scanpath` tengan exactamente el mismo conjunto de posiciones supervisadas. Sin esta restricción, la rama scanpath solo aportaba en la intersección {masked} ∩ {fixated}, lo cual podía ser muy chico.

**Edge case**: muestras sin palabras fijadas no enmascaran nada y no aportan loss MLM ese paso. Tolerable porque las `fixation_indices` siempre son no-vacías al pasar el filtro de `_process_item`.

Ver `docs/CHANGES.md` (2026-04-22) para el listado completo de las 6 decisiones discutidas.

### 3. Normalización de fixprops

Las medidas de duración y conteo (FFD, SFD, FPRT, RPD, TFD, RRT, SPRT, FC, RC) son no acotadas y de escalas muy distintas. Se aplica `sign(x)·log1p(|x|)` por canal para estabilizar.

`LS` y `RR` ya están en `[0, 1]` (likelihood, rate) y se dejan tal cual.

### 4. Truncamiento de scanpaths

Si un scanpath tiene más de `max_scanpath_length=200` fijaciones (raro), se trunca a las primeras 200. No hay padding hasta el collator.

### 5. Tokens especiales

`[CLS]`, `[SEP]`, `[PAD]` reciben `word_id = -1` en `word_ids_sample` y nunca entran al pool de masking ni al GRU.

### 6. Soporte `.gz`

`_parse_data_file` acepta paths con o sin `.gz`; si el path original no existe prueba el alterno automáticamente. Útil porque `train.json` está comprimido en el repo.

## Split unificado por texto (los 3 modos)

### Política

`gaze_mlm.utils.split_data` agrupa las muestras preprocesadas por `text_name` y reserva grupos COMPLETOS para val/test (default `n_val_texts=1, n_test_texts=1`). Los textos en val/test son **disjuntos** de los de train: ningún modelo ve en eval un texto que vio en training. Esto previene memorización del léxico/nombres propios y mide generalización real.

El último run (registrado en `data/text_split.json`) tiene **18 train / 1 val / 1 test** sobre los 20 textos con scanpaths disponibles:

- val: `El almohadón de plumas`
- test: `Wakefield`

### Baseline (mode 0): alineado al scanpath split

`scripts/build_baseline_data.py --align_with_scanpath_split data/text_split.json` reusa **exactamente** los 3 splits del scanpath: train = los mismos 18 textos, val = `El almohadón de plumas`, test = `Wakefield`. Output: `data/baseline_text_split.json`.

Esto garantiza dos propiedades importantes:

1. **El baseline no ve textos extra**. En versiones anteriores el baseline entrenaba sobre los 28 textos restantes de `texts/` (los 20 con scanpaths + 10 sin scanpaths). Ahora se restringe a los mismos 18 — comparación honesta de capacidad de modelado.
2. **Held-out idéntico para los 4 experimentos**. `final_comparison` rankea los 4 modelos sobre los mismos textos no vistos.

Modo standalone (sin `--align_with_scanpath_split`): split aleatorio independiente 24/3/3 con seed=42, sin garantía de alineamiento. Solo útil para correr el baseline aislado.

### Comparación con modes 1/2

| | modes 1, 2 | mode 0 (baseline) |
|---|---|---|
| **Fuente** | `data/{train,val,test}.json` (preprocesado, ventanas de scanpath) | `texts/<archivos>` (raw) |
| **Unidad de muestra** | Una ventana de scanpath (~10-30 palabras) | Una ventana de 128 tokens del texto |
| **Split** | Por `text_name`, grupos disjuntos (18/1/1) | Por archivo, **mismos** archivos que modos 1/2 (18/1/1) via `--align_with_scanpath_split` |
| **Pool de candidatos a maskear** | Solo palabras fijadas | Todos los subwords no-especiales |
| **Receta de masking** | WWM 80/10/10 a nivel palabra | BERT clásico 80/10/10 a nivel subword |
| **Tensores extra** | `fixation_token_pos`, `scanpath_lengths`, `fixprop_targets`, `fixprop_mask` | Ninguno (`input_ids`, `attention_mask`, `labels`) |

### Implicancia en la comparación final

Como los 4 modelos vieron exactamente los mismos textos en train y se evalúan sobre los mismos textos held-out, su perplexity es **directamente comparable**. `evaluate_final.py` puede rankear los 4 sobre `data/final_eval.json` sin asteriscos. Ver `gaze_mlm/evaluation/README.md`.

## Cómo extender

- **Cambiar el set de medidas**: pasar `fixprops_used=("FFD","TFD",...)` al dataset. El JSON tiene siempre las 11; el dataset valida nombres y reordena columnas.
- **Cambiar la política word→subword**: editar el bucle en `dataset.py::_process_item` (sección "Política word→subword").
- **Cambiar la receta de masking**: `collator.py::_mask_tokens_wwm_fixated`. Mantener el contrato: devuelve `(input_ids, labels)` con `labels=-100` donde no hay supervisión.
