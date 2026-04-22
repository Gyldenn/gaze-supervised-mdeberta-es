# Historial de cambios de implementación

## 2026-04-22 — Whole-Word Masking restringido a palabras fijadas

### Qué cambió

Hasta este commit, el MLM masking era **estándar BERT**: el 15% de todos los tokens no-especiales de cada oración se seleccionaba aleatoriamente y se aplicaba el 80/10/10 a nivel **subword**. Cualquier token era candidato.

A partir de este commit, el masking usa dos restricciones nuevas:

1. **Solo palabras fijadas son candidatas.** Una palabra es candidata a enmascarar si y solo si al menos un subword de esa palabra aparece en el scanpath del lector. Las palabras no fijadas nunca entran al pool.
2. **Whole-Word Masking estricto (BERT-WWM).** Cuando una palabra es seleccionada, todos sus subwords reciben la misma decisión 80/10/10 aplicada a nivel palabra:
   - 80%: todos los subwords → `[MASK]`
   - 10%: todos los subwords → tokens aleatorios (cada subword sortea uno independiente del vocabulario)
   - 10%: todos los subwords sin cambios
3. Eliminación de `unfixated_strategy`. Antes se podía elegir entre `exclude` (no meter palabras no-fijadas al GRU) y `append` (meterlas al final). La opción `append` era incompatible con el nuevo masking (haría que toda palabra sea candidata) y se removió por completo. Siempre se usa el comportamiento `exclude`.

### Motivación

Las pérdidas `L_mlm_standard` y `L_mlm_scanpath` ahora comparten el mismo conjunto de posiciones enmascaradas. Antes, `L_mlm_scanpath` solo aportaba en posiciones que eran simultáneamente enmascaradas Y fijadas (intersección), y esa intersección podía ser pequeña si la máscara caía mayormente en palabras no-fijadas. Al restringir el masking a palabras fijadas, **por construcción todas las posiciones enmascaradas son fijadas**, así que las dos pérdidas tienen igual "ancho de banda" y el GRU recibe señal MLM completa en cada paso.

### Decisiones tomadas

(Ver `CHANGES.md` para el detalle completo; resumen de 6 decisiones discutidas antes de implementar.)

| # | Decisión | Elegido |
|---|----------|---------|
| 1 | Denominador del 15% | **A** — 15% de las palabras fijadas |
| 2 | Aplicación del 80/10/10 | **A** — WWM estricto, una decisión por palabra |
| 3 | Cómputo de `labels` | **A** — en todos los subwords enmascarados (incluido el 10% unchanged) |
| 4 | Si no hay palabras fijadas | **A** — no enmascarar nada, sample no aporta MLM loss |
| 5 | `unfixated_strategy` | **removido** — siempre comportamiento exclude |
| 6 | "Palabra fijada" | **A** — al menos un subword aparece en el scanpath |

### Archivos tocados

- **`dataset.py`**
  - `ScanpathMLMDataset._process_item`: agrega `word_ids_sample` (lista `int`) y `fixated_word_ids` (lista ordenada) al dict de cada muestra. Remueve la rama `unfixated_strategy == "append"`.
  - `ScanpathMLMDataset.__init__`: elimina el parámetro `unfixated_strategy`.
  - `ScanpathMLMCollator`: el masking se reescribe en `_mask_tokens_wwm_fixated(input_ids, features)`. El método recibe ahora la lista de features (no solo input_ids) para acceder a `word_ids_sample` y `fixated_word_ids` por muestra.
  - Se eliminó el método `_mask_tokens` antiguo.

- **`config.py`**
  - Se quitó el campo `unfixated_strategy` del dataclass.

- **`train.py`**
  - Se quitó `unfixated_strategy` del `ds_kwargs`.

- **`run_train.sh`**
  - Se quitó la línea `--unfixated_strategy exclude`.

### Archivos NO tocados

- **`model.py`**: el forward de la rama scanpath ya enmascaraba `sp_labels[~fixated_mask] = -100`, que con el nuevo masking se vuelve un no-op (porque por construcción todas las posiciones con `label != -100` están en `fixated_mask`). Se dejó la línea por seguridad y compatibilidad — no cambia semántica pero cuesta O(seq_len) bool ops.
- **Formato de los JSON de `data/`**: sin cambios. Los nuevos campos `word_ids_sample` y `fixated_word_ids` se derivan en runtime al cargar el dataset, desde los campos ya existentes `original_words` y `fixation_indices`.

### Verificación empírica

Smoke test con `val_tiny.json` y `mlm_probability=0.5` (para forzar selecciones visibles):

- ✓ 0 palabras no-fijadas fueron enmascaradas
- ✓ 0 palabras con WWM inconsistente (todos los subwords se enmascaran juntos)
- ✓ Forward + backward mode 2 con 3 pérdidas: `std=22.5`, `sp=18.3`, `fp=31.1`, gradientes propagados a todos los módulos.
- ✓ 0/60 muestras sin palabras fijadas en `val_tiny.json` (edge case poco frecuente).

### Efectos esperados en entrenamiento

1. **Menos posiciones enmascaradas por muestra.** Depende del cubrimiento de los scanpaths — típicamente los lectores fijan ~60-80% de las palabras de contenido. Con 15% sobre ese subset, se enmascaran ~9-12% del total de palabras del texto, vs ~15% antes.
2. **Señal MLM más "humana".** Solo se entrena a predecir palabras que un lector humano realmente miró, lo cual puede alinear las representaciones con las rutas de procesamiento cognitivo.
3. **Cada palabra enmascarada cuenta varios términos de loss** (uno por subword), como antes — pero ahora están todos coherentemente ligados a una misma decisión 80/10/10.

### Rollback

Si se quiere volver al masking anterior para experimentos A/B, la referencia está en el commit inmediatamente previo (`3e1e724`). Basta con hacer checkout de `dataset.py` y `config.py` de ese commit.
