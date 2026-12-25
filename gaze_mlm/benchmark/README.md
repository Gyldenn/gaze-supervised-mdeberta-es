# Módulo `benchmark`

Evalúa la calidad de las representaciones aprendidas por cada modelo entrenado mediante **linear-probing-style** sobre 5 datasets de NLP en español. El encoder se **congela** y solo se entrena una cabeza nueva por (modelo, dataset).

## Archivos

| Archivo | Responsabilidad |
|---|---|
| `heads.py` | `FrozenEncoderClassifier`, `FrozenEncoderRegression`, `FrozenEncoderSpanQA` + `TemperedSigmoid` (sigmoid suavizada para regresión). |
| `datasets.py` | `TASKS` (specs por dataset) + loaders: PAWS-X, XNLI, InterTASS, STS17, WikiNeural-es + funciones de tokenización. Los loaders de MLQA/XQuAD siguen presentes pero fuera de `DEFAULT_TASKS`. |
| `run_one.py` | `train_one(model, task, output_dir)`: entrena UNA cabeza, devuelve métricas. Métricas y collator por tipo de tarea. |
| `runner.py` | `run_benchmark()`: loop 5×5, tolerante a fallos, agrega resultados, genera `comparison.{json,txt,png}`. |

## Datasets evaluados

| Dataset | Tipo | Métricas | Activación final |
|---|---|---|---|
| **PAWS-X (es)** | Clasificación binaria (paráfrasis) | accuracy, F1 | identidad (CE aplica softmax interno) |
| **XNLI (es)** | Clasificación 3-clase (NLI) | accuracy, F1 macro | identidad |
| **InterTASS** | Clasificación 3-clase (sentimiento) | accuracy, F1 macro | identidad |
| **STS17 (es-es)** | Regresión [0, 5] (similaridad) | Pearson, Spearman, MSE | **TemperedSigmoid · 5** (T=2.5) |

## Arquitectura común de las cabezas

Sobre el embedding de salida del encoder frozen:

```
Linear(768 → 384) → GELU → Dropout(0.1)
Linear(384 → 192) → GELU → Dropout(0.1)
Linear(192 → output_dim)
```

Donde `output_dim` depende de la tarea (num_labels para clasificación, 1 para regresión, 1+1 para span QA).

### Decisiones

#### GELU intermedio (todas las tareas)

Matchea la no-linealidad nativa del encoder mDeBERTa-v3 (que también usa GELU). Esto da warm-start más rápido a la cabeza: las features que el encoder produce ya están en una distribución que GELU procesa naturalmente. ReLU dropearía negativos y SiLU es muy similar pero menos estándar.

En clasificación de oración con encoder frozen + 2 hidden layers, la diferencia entre GELU/ReLU/SiLU es ≤ 0.5pp en accuracy. **GELU es la decisión más defendible** para todos.

#### Sigmoid templada · 5 para regresión STS

Targets de STS17 son scores [0, 5]. Si dejáramos la última capa lineal el modelo podría predecir valores fuera del rango (ej. -2 o 7), y en algunos casos sí mejora MSE pero produce predicciones inválidas que rompen Spearman/Pearson. Si usáramos `5 · sigmoid(x)` (sin temperatura), la curva satura en valores extremos: con `x=±2` ya está en `0.6` o `4.4`, y entre 1 y 4 hay muy poca pendiente. El modelo termina prediciendo casi binario.

**Solución**: `TemperedSigmoid(scale=5, T=2.5)`:

```python
output = 5 * sigmoid(x / 2.5)
```

Características clave:
- En `x=0` → output = 2.5 (centro del rango).
- Pendiente máxima en x=0: `5/(4·T) = 0.5` (vs 1.25 con T=1, **2.5× más suave**).
- Cubre cómodamente el rango [0, 5] con logits ∈ [-7, 7] sin saturar.
- Modelo ya no necesita producir logits con precisión extrema para predecir 2.5, 3.0, 3.5 (valores intermedios típicos en STS).

Ver `heads.py::TemperedSigmoid` para el detalle.

#### QA extractiva (MLQA / XQuAD) — retirada del benchmark

Salieron de `DEFAULT_TASKS` el 2026-09-01. Con cabeza lineal sobre encoder congelado
saturaban entre **5 % y 11 % de F1** para los 8 modelos —cerca del azar y sin separación
entre ellos—, así que no aportaban señal para rankear encoders. El problema es la cabeza,
no los modelos: QA extractiva necesita una cabeza no lineal para ser informativa.

El código sigue intacto (`FrozenEncoderSpanQA` en `heads.py`, loaders en `datasets.py`) y
se pueden correr a mano con `--tasks mlqa xquad`. Los resultados viejos están completos en
`archive_qa_tasks/` — ver su `README.md`.

## Modelos evaluados

5 en total:
- `microsoft/mdeberta-v3-base` — referencia sin pre-train extra.
- `result/exp1_baseline` — mode 0, plain-text MLM.
- `result/exp2_scanpath` — mode 1, scanpath GRU.
- `result/exp3_fixprops_4` — mode 2, K=4 fixprops.
- `result/exp4_fixprops_11` — mode 2, K=11 fixprops.

## Cómo se entrenan las cabezas

Hyperparámetros default:
- 5 epochs
- batch 32, eval batch 32
- learning rate 1e-3
- weight_decay 0.0
- warmup_ratio 0.1
- seed 13 (consistente con downstream)
- early_stopping_patience 2 (sobre la primary metric)
- fp16 si hay CUDA

El encoder corre dentro de `torch.no_grad()` y queda permanentemente en `eval()` (override de `train()` para que el wrapper no lo despierte).

Hyperparámetros configurables por CLI (`scripts/run_benchmark.py --num_epochs --batch_size --learning_rate`).

## Outputs

```
result_benchmark/
├── paws_x/
│   ├── mdeberta_original/{head.pt, metrics.json, curves.json}
│   ├── exp1_baseline/...
│   └── ...
├── xnli/...
├── intertass/...
├── sts17/...
├── wikineural_es/...
├── comparison.json     # results + failures por (task, model)
├── comparison.txt      # tabla legible
└── comparison.png      # heatmap de la primary metric
```

## Idempotencia

`run_benchmark` saltea cualquier (task, model) que ya tenga `metrics.json`. Útil para:
- Reanudar después de un crash sin re-correr lo que ya funcionó.
- Comparar runs con/sin un cambio: borrá selectivamente las carpetas que querés re-correr.

## Tolerancia a fallos

Cada (task, model) está envuelto en try/except. Si uno falla (ej. dataset no descargable, OOM, network down), el error se loggea en `failures` y el loop continúa con los demás. La `comparison.txt` muestra explícitamente qué pares fallaron y por qué.

## Cómo extender

- **Agregar dataset**: agregar entrada al dict `TASKS` en `datasets.py` con su `TaskSpec`, agregar loader en `LOADERS`, ajustar `tokenize_*` si la estructura es distinta.
- **Cambiar arquitectura de cabeza**: editar `_build_mlp_body` en `heads.py`. Mantener output_dim consistente con cada subclass.
- **Cambiar activación intermedia**: `_build_mlp_body` ahora hardcodea GELU. Para diferenciar por tarea, agregar parámetro `activation` y pasarlo desde `train_one` según la `TaskSpec`.
- **Cambiar la sigmoid templada**: `TemperedSigmoid` acepta `scale` y `temperature`. Podés instanciar con T distinto si STS resulta sub-saturada.
