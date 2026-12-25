# Módulo `evaluation`

Comparación cross-experiment fair: carga los mejores checkpoints, **descarta los módulos extra** (scanpath GRU, fixprops head) y evalúa el MLM loss estándar sobre el set de evaluación final compartido.

## Archivos

| Archivo | Responsabilidad |
|---|---|
| `final_eval.py` | `load_as_baseline()` (strip de extras), `evaluate_one()` (MLM loss + perplexity sobre eval set), `run_final_comparison()` (loop sobre N experimentos + outputs comparativos). |

## Por qué "strip de extras"

Después de entrenar 4 experimentos (`exp1_baseline`, `exp2_scanpath`, `exp3_fixprops_4`, `exp4_fixprops_11`), todos sus checkpoints tienen pesos del **encoder mDeBERTa** (eso es lo que importa downstream), pero los modelos del 2 al 4 además tienen `sp_encoder` y `fixprop_head` entrenados.

Si compararamos los MLM losses con esos módulos activos, la comparación sería injusta: los modelos con scanpath+fixprops podrían "trampear" usando información del scanpath durante la eval, que no estaría disponible en una task downstream típica donde no tenés eye-tracking.

**Solución**: cargar los 4 con `mode=0` y `sp_encoder=None`, `fixprop_head=None`. Quedan todos como "bare mDeBERTa + MLM head", y la única diferencia entre ellos son los pesos del encoder (que sí se conformaron por la supervisión gaze durante el training).

## Eval set compartido

`data/final_eval.json` — subset de 1000 muestras de `test.json`, fijo (`seed=12345`), generado por `gaze_mlm.data.prepare_eval.prepare_final_eval()`.

**Mismo masking seed (`seed=42`) para los 4 experimentos** → todos ven los mismos `[MASK]` en las mismas posiciones. La única variable es el modelo.

## Decisiones de implementación

### 1. `load_as_baseline` setea `mode = 0` después de cargar

```python
model = GazeSupervisedMLMDeberta.from_pretrained(exp_dir, config=cfg, mode=0, ...)
model.sp_encoder = None
model.fixprop_head = None
model.mode = 0
```

**Por qué**: cargar con `mode=0` directamente hace que `from_pretrained` ignore los keys de los extras (los marca como "unexpected"). Setear `sp_encoder=None` y `fixprop_head=None` después es por claridad explícita — el forward chequea estos atributos y skipea las ramas si son None, así que la rama scanpath y la fixprop head efectivamente no se ejecutan.

### 2. Re-seed antes de cada `evaluate()`

```python
set_seed(seed)
metrics = trainer.evaluate()
```

**Por qué**: el masking aleatorio del collator depende del estado del PRNG global de torch. Sin re-seed, los modelos posteriores en el loop verían máscaras distintas a los anteriores. Re-seedeando antes de cada `evaluate` se garantiza que los 4 ven exactamente las mismas posiciones masked.

### 3. Dataset con `fixprops_used=("FFD","TFD","FC","RR")` — fijo, no importa

```python
ds = ScanpathMLMDataset(..., fixprops_used=("FFD","TFD","FC","RR"))
```

**Por qué este valor**: el dataset necesita un `fixprops_used` válido para no crashear (lo usa para columnar las medidas). Pero como cargamos los modelos en `mode=0`, los inputs `fixprop_targets` y `fixprop_mask` se ignoran en el forward. El valor exacto da igual mientras sea válido.

### 4. `experiments` vs `informational`: dos listas distintas

`run_final_comparison(experiments=[...], informational=[...])` separa:

- **`experiments`** — los modelos que entran al **ranking**. Se evalúan sobre `eval_file`, se ordenan por `eval_loss`, se marca el mejor en la tabla y se grafican en color en el plot.
- **`informational`** — modelos que también se evalúan sobre el mismo `eval_file`, pero NO entran al ranking. Aparecen en gris en el plot, en una sección aparte ("Informativos") en la tabla, y separados en `final_comparison.json` bajo la key `"informational"`.

**Por qué la separación**: `exp1_baseline` usa un pipeline de datos distinto (textos completamente disjuntos del corpus de scanpath). Al evaluarlo sobre `data/final_eval.json` (que sí está dentro del dominio de los modelos scanpath-aware) las comparaciones serían injustas en ambas direcciones:

- A favor del baseline: `final_eval.json` puede contener fragmentos de los textos que el baseline tampoco vio en training (por azar del split).
- En contra del baseline: el baseline fue entrenado para generalizar; los otros 3 vieron exactamente los textos de eval durante training.

Mantener su métrica visible pero fuera del ranking es la forma honesta: el lector del reporte ve el número, sabe por qué no se compara directamente.

### 5. Escribe a `/tmp` el output_dir del Trainer

```python
args = TrainingArguments(output_dir="/tmp/final_eval_" + os.path.basename(exp_dir), ...)
```

**Por qué**: solo evaluamos, no entrenamos, pero `Trainer` exige un `output_dir`. Lo enviamos a `/tmp` para no contaminar el directorio del experimento con archivos basura del HF Trainer.

## Outputs

`result/`:

| Archivo | Contenido |
|---|---|
| `final_comparison.json` | dict `{eval_file, seed, results: {exp_name: metrics}}` |
| `final_comparison.png` | Bar chart con MLM loss + perplexity por experimento |
| `final_comparison.txt` | Tabla legible ordenada por loss, marcando el mejor |

## Cómo extender

- **Comparar sobre otro eval set**: pasar `--eval_file ...` a `scripts/evaluate_final.py`. Tiene que ser un JSON con el wrapper `{fixprop_measures, samples}` o lista plana, mismo formato que `data/test.json`.
- **Comparar más métricas**: agregar al dict que devuelve `evaluate_one()`. Las losses por componente (`eval_loss_mlm_scanpath`, etc.) ya están en metrics si los modelos las exponen — agregarlas a la tabla y al plot.
- **Cambiar la "fairness policy"**: si querés comparar con scanpath activo (no fair pero informativo), llamar `add_scanpath_module()` después de `load_as_baseline()`. Cuidado: el resultado no es comparable con un modelo downstream sin gaze.
