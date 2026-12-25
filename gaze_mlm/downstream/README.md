# Módulo `downstream`

Linear probing: entrena solo una cabeza de clasificación sobre el encoder **congelado** de un modelo pre-entrenado. Estándar para evaluar la calidad de las representaciones aprendidas en pre-training.

## Archivos

| Archivo | Responsabilidad |
|---|---|
| `linear_probe.py` | `LinearProbeClassifier` (encoder frozen + Linear head), `ProbeTrainer`, `prepare_dataset`, y `run_linear_probe()` para entrenar end-to-end. Define los `TaskSpec` para InterTASS y XNLI-es. |

## Tasks soportadas

| Task | Dataset | Train / Eval | Labels |
|---|---|---|---|
| `intertass` | InterTASS 2020 (parquet de `iberbench/iberbench_all`) | 4.797 → 80/20 estratificado seed=13 | 3 (negative/neutral/positive) |
| `xnli_es` | `load_dataset("xnli", "es")` train+val oficiales | 392k / 2490 | 3 (entailment/neutral/contradiction) |

## Configuraciones predefinidas (`run_downstream.sh`)

| `CONFIG` | XNLI train/eval | InterTASS train/eval |
|---|---|---|
| `intermedio` (default) | 20.000 / 2.490 | 3.837 / 960 |
| `low_resource_k1000` | 1.000 / 1.000 | 1.000 / 960 |
| `full` | sin caps (lento) | sin caps |

## Decisiones de implementación

### 1. Encoder congelado, no fine-tuning

```python
for p in self.encoder.parameters():
    p.requires_grad = False
self.encoder.eval()
```

Y en `forward`:

```python
with torch.no_grad():
    enc = self.encoder(**kwargs)
```

**Por qué**:
- **Honesto**: el linear probe mide la calidad de las representaciones, no la capacidad del encoder de adaptarse a la tarea.
- **Mucho más rápido**: ~5 segundos por epoch vs ~5 minutos con fine-tuning completo.
- **Mucho menos memoria**: `no_grad()` no guarda activaciones para backward → batches de 64+ caben en GPUs chicas (4GB).
- **Comparable**: las 4 corridas comparten el mismo "techo" de capacidad, por lo que las diferencias en accuracy reflejan diferencias en las representaciones, no en hiperparámetros del fine-tuning.

### 2. Override de `train()` para mantener encoder en eval

```python
def train(self, mode: bool = True):
    super().train(mode)
    self.encoder.eval()    # ← incluso cuando el wrapper pasa a train mode
    return self
```

**Por qué**: sin esto, el `Trainer` de HF llama `model.train()` al inicio del training y el encoder activaría dropout. Como el encoder está congelado el dropout no afectaría gradientes pero sí daría representaciones distintas a las que se obtienen en eval — métricas inconsistentes entre training-time y eval-time.

### 3. Carga del modelo pre-entrenado con `mode=0`

```python
full = GazeSupervisedMLMDeberta.from_pretrained(base_model_dir, config=cfg, mode=0, ...)
self.encoder = full.deberta
del full
```

**Por qué**: el checkpoint incluye `sp_encoder` y `fixprop_head` (si fueron entrenados). Cargar con `mode=0` y sin llamar a `add_scanpath_module`/`add_fixprop_head` hace que esos keys queden como "unexpected" y `from_pretrained` los ignore silenciosamente. Solo se rescata `.deberta` (el encoder mDeBERTa puro).

Esto garantiza que el linear probe es **fair**: solo usa los pesos del encoder, no la lógica de las ramas auxiliares (que no estarían disponibles en una tarea downstream típica).

### 4. Seed=13 para downstream, no 42

```python
DOWNSTREAM_SEED = 13
```

**Por qué**: matchea el seed del repo de referencia (Deng et al. 2024 / iberbench). Importante para reproducibilidad de:
- el split estratificado de InterTASS (train_test_split con `seed=13`)
- el `cap_dataset(seed=13)` cuando el split supera el `max_*_samples`
- el shuffling del `Trainer`

El seed del **pre-training** (gaze MLM) sigue siendo 42; son fases independientes.

### 5. `ProbeTrainer._save` solo guarda el head

```python
torch.save(self.model.head.state_dict(), os.path.join(output_dir, "head.pt"))
```

**Por qué**: el encoder está congelado y nunca cambia. Guardar el modelo entero (~700MB) por cada checkpoint sería un waste — el head son ~12KB.

Para reconstruir el classifier completo: cargar el encoder pre-entrenado original + cargar `head.pt` en `LinearProbeClassifier.head`.

### 6. CLS pooling, no mean pooling

```python
cls_emb = enc.last_hidden_state[:, 0, :]
```

**Por qué**: convención del paper original. mDeBERTa fue pre-entrenado con tareas que usan el `[CLS]` para clasificación, así que ese embedding ya está calibrado como "representación de la oración". Mean pooling sería más simétrico pero requeriría `attention_mask`-aware mean (no trivial con padding) y no hay razón para preferirlo.

## Outputs por corrida

`output_dir/`:

| Archivo | Contenido |
|---|---|
| `head.pt` | state_dict de la `Linear(H, num_labels)` (~12 KB) |
| `metrics.json` | `eval_accuracy`, `eval_f1_macro`, `eval_f1_weighted`, `eval_loss` (best model) |
| `curves.json` | curvas train_loss / eval_loss / eval_accuracy / eval_f1_* por epoch |
| `summary.txt` | resumen legible (config + métricas finales) |

## Cómo extender

- **Agregar una task nueva**: agregar entrada al dict `TASKS` con `TaskSpec(name, text_fields, num_labels, max_seq_length)` + un loader en `load_task_raw()`. Ajustar `prepare_dataset` si los campos no son string puros.
- **Cambiar a fine-tuning completo**: borrar el bucle que setea `requires_grad=False` y el `with torch.no_grad()` en `forward`. Probablemente bajar el LR a 2e-5 y subir epochs.
- **Cambiar pooling**: editar `forward` de `LinearProbeClassifier`. Para mean pooling con attention_mask, ver `transformers.modeling_outputs.SequenceClassifierOutput` y la implementación standard de `AutoModelForSequenceClassification`.
