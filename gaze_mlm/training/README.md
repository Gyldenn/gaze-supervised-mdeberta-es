# Módulo `training`

`Trainer` de HuggingFace extendido para soportar inputs de scanpath y losses por componente, más generación del summary post-training.

## Archivos

| Archivo | Responsabilidad |
|---|---|
| `trainer.py` | `GazeMLMTrainer`: subclase de `transformers.Trainer` que rutea `fixation_token_pos`, `scanpath_lengths`, `fixprop_targets`, `fixprop_mask` al modelo y trackea losses por componente en train + eval. |
| `summary.py` | `write_training_summary`: extrae curvas del `log_history` del trainer y emite `training_curves.png`, `curves.json` y `summary.txt`. |

## Por qué subclase y no `Trainer` estándar

El `Trainer` default no sabe qué hacer con keys que no son inputs de `forward()` del modelo (los rechaza con `remove_unused_columns=True` o los pasa-todo con `False`). Acá necesitamos:

1. **Pasar los inputs de scanpath al modelo** sin que el HF arg-parser los descarte.
2. **Reportar losses por componente** (standard, scanpath, fixprops) en cada `log_step` y al final de cada epoch de eval — no solo el total.
3. **Que `eval_loss` (y por lo tanto perplexity) sea SOLO `L_mlm_standard`**, no la loss compuesta. La perplexity de la loss total sería una métrica sin sentido en MLM.
4. **Guardar SOLO el mejor checkpoint** (no uno por epoch — son ~700MB cada uno).

## Decisiones de implementación

### 1. `compute_loss` + `prediction_step` simétricos

Ambos métodos:
- Hacen `pop` de `labels` y de los 4 keys de scanpath antes de pasar `inputs` al forward.
- Llaman al modelo con kwargs explícitos (`input_ids=..., labels=..., **sp_inputs`).
- Acumulan losses por componente en buffers separados (`_train_loss_sums`, `_eval_loss_sums`).

**Por qué `pop`**: si los keys quedan en `inputs` y se pasan con `**inputs`, el `forward()` del modelo los recibe duplicados o como kwargs no esperados según versión de transformers.

### 2. `prediction_step` retorna `loss_mlm_standard`, no `outputs.loss`

```python
standard_loss = outputs.loss_mlm_standard
return (standard_loss, outputs.logits, labels)
```

**Por qué**: HF computa `eval_loss = mean(prediction_step.loss)` y luego `eval_perplexity = exp(eval_loss)`. Si devolviéramos `outputs.loss` (compuesta), la perplexity sería de una cantidad que no es realmente un cross-entropy y no compararía contra otros MLM benchmarks. Devolviendo solo la standard, perplexity se mantiene interpretable.

Las losses scanpath y fixprops se reportan por separado vía `metrics["eval_loss_mlm_scanpath"]`, etc.

### 3. Acumuladores running para losses de componentes

```python
self._train_loss_sums = {}      # name -> running sum
self._train_loss_counts = {}    # name -> running count
```

Se vacían en cada `log()` (train) o cada `evaluate()` (eval). Inyectados en el dict `logs` justo antes de pasar a `super().log()` para que aparezcan junto a `loss` y `learning_rate` en los logs.

### 4. `_save_checkpoint` solo guarda el mejor

Override completo del método del `Trainer` base. En lugar de guardar un checkpoint por epoch, solo escribe a `output_dir/` cuando la métrica mejora. Para una corrida de 20 epochs con `mDeBERTa-v3-base` esto ahorra ~14GB.

`load_best_model_at_end=True` en `TrainingArguments` carga el último guardado al terminar — que es el mejor por construcción.

### 5. Perplexity computada en `evaluate`, no como `compute_metrics`

```python
metrics[f"{prefix}_perplexity"] = math.exp(metrics[f"{prefix}_loss"])
```

**Por qué no `compute_metrics`**: `compute_metrics` recibe `(logits, labels)` y haría falta recomputar la loss desde los logits, que ya está calculada. Más simple agregarla post-hoc desde `metrics["eval_loss"]`.

## Outputs del summary

`write_training_summary(output_dir, cfg, trainer, train_metrics, val_metrics, test_metrics)` produce en `output_dir/`:

| Archivo | Contenido |
|---|---|
| `training_curves.png` | 4 paneles: total train vs val + cada componente train vs eval (yscale=log) |
| `curves.json` | Pares (epoch, loss) en bruto, por si querés re-plotear |
| `summary.txt` | Config + métricas finales + ruta del mejor checkpoint, formato legible |
| `model.safetensors` | (escrito por el trainer) Mejor modelo |

## Cómo extender

- **Agregar otra loss**: agregar el nombre a `COMPONENT_LOSS_NAMES`. El trainer la trackeará automáticamente si el modelo la expone como atributo del output.
- **Cambiar la métrica de "best model"**: en `train.py` cambiar `metric_for_best_model=...` y `greater_is_better=...`. El `_save_checkpoint` la respeta.
- **Reactivar guardar todos los checkpoints**: borrar el override `_save_checkpoint` y dejar que el `Trainer` base maneje. Cuidado con el espacio en disco.
