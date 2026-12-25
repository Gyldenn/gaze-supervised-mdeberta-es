# Módulo `model`

`mDeBERTa-v3-base` extendido con dos ramas opcionales de supervisión gaze: scanpath GRU y cabeza de propiedades de fijación.

## Archivos

| Archivo | Responsabilidad |
|---|---|
| `gaze_mlm.py` | `GazeSupervisedMLMDeberta`: clase principal, encoder + 3 ramas + cómputo de loss compuesta. `GazeMLMOutput` extiende `MaskedLMOutput` con losses por componente. |
| `scanpath_encoder.py` | `ScanpathEncoder` (GRU sobre embeddings reordenados) + `build_scanpath_one_hot` (matriz one-hot diferenciable scanpath↔tokens). |

## Arquitectura

```
Tokens (15% maskeados, orden de lectura)
            │
            ▼
     mDeBERTa-v3 encoder
            │
     last_hidden_state  (B, T, 768)
     ┌──────┼──────────────┐
     │      │              │
     ▼      ▼              ▼
 Standard  Scanpath        Fixprop head (mode 2)
 MLM head  (one-hot reorder           │
     │      → GRU                     ▼
     │      → unreorder)        Linear(H, K)
     │      → MLM head shared        │
     ▼          │                    ▼
 L_mlm_std      ▼              MSE per channel
            L_mlm_scanpath           │
                                     ▼
                                L_fixprops

  L_total = λ₀·L_mlm_std + λ₁·L_mlm_scanpath (+ λ₂·L_fixprops si mode=2)
  con λ₀ + λ₁ + λ₂ = 1  (pesos convexos)
```

## Modos

Pesos **convexos** (normalizados a sumar 1); en el código viven sin normalizar
(`1.0 / 0.5 / 0.5`), lo que es equivalente salvo por una constante que absorbe AdamW.

| `mode` | Branches activas | Loss (pesos convexos) | λ crudos en config |
|---|---|---|---|
| 0 | solo standard MLM | `L = 1.000·L_mlm_std` | `1.0` |
| 1 | + scanpath GRU | `L = 0.667·L_mlm_std + 0.333·L_mlm_scanpath` | `1.0 / 0.5` |
| 2 | + fixprop head | `L = 0.500·L_mlm_std + 0.250·L_mlm_scanpath + 0.250·L_fixprops` | `1.0 / 0.5 / 0.5` |

Mode 1 reproduce **Deng et al. (2024, ACL)** "Fine-Tuning Pre-Trained Language Models with Gaze Supervision", adaptado:
- de clasificación a MLM (predicción de token enmascarado en lugar de logit por clase)
- de scanpaths sintéticos (Eyettention) a scanpaths humanos reales del corpus español

Mode 2 **no está en ese paper** — es una extensión inspirada en Klerke et al. (2016) y Hollenstein et al. (2019), que usan medidas eye-tracking como objetivo auxiliar multitarea.

## Decisiones de implementación

### 1. Construcción de los módulos extra DESPUÉS de `from_pretrained`

```python
model = GazeSupervisedMLMDeberta.from_pretrained(name, mode=cfg.mode, ...)
if cfg.mode >= 1:
    model.add_scanpath_module(dropout=cfg.gru_dropout)
if cfg.mode == 2:
    model.add_fixprop_head()
```

**Por qué**: si `sp_encoder` y `fixprop_head` se inicializaran en `__init__`, sus pesos serían sobreescritos por `post_init()` en versiones nuevas de `transformers`. Atacharlos a posteriori los preserva.

### 1b. Arquitectura del `fixprop_head` (mode 2): MLP de 2 hidden layers

```
last_hidden_state (B, T, 768)
        │
        ▼
Linear(768 → 512) → GELU → Dropout(0.1)
        │
        ▼
Linear(512 → 256) → GELU → Dropout(0.1)
        │
        ▼
Linear(256 → K)         ← lineal, sin activación
        │
        ▼
fp_pred (B, T, K)       → MSE contra fp_targets en posiciones con fp_mask=1
```

~526k parámetros para K=4 (vs ~3k de la versión Linear original).

**Decisiones**:

- **GELU**, no ReLU: matchea la no-linealidad nativa del encoder mDeBERTa. Como el head consume `last_hidden_state` que fue producido con GELU, usar la misma activación da un warm-start más rápido y preserva la información en la región negativa de las features (significativa en mDeBERTa). GELU también es suave en cero, lo cual importa porque muchos targets de fixprops son ≈0 (palabras leídas rápido o no re-fijadas).
- **Última capa lineal (sin activación)**: 9 de las 11 medidas son no acotadas tras `sign(x)·log1p(|x|)` (duraciones, counts). Sigmoid las aplastaría a [0,1] y sesgaría predicciones; ReLU forzaría ≥ 0 y mataría gradiente en negativos del predictor sin razón. Aunque LS y RR sí están en [0,1], mezclar activaciones por canal complica el head sin beneficio claro: el MSE penaliza igual los valores fuera de rango.
- **Bottleneck 768 → 512 → 256**: forza al head a aprender una representación compartida entre canales (regulariza implícitamente). Si los K canales son ortogonales, las primeras layers tienen capacidad de sobra para mapear sub-espacios; si están correlacionados (como ocurre con FFD/SFD/FPRT/TFD, que comparten variancia léxica), la compresión ayuda.
- **Dropout 0.1**: consistente con `gru_dropout`, suficiente para K=4. Hardcoded — no se expone en `GazeMLMConfig`.

### 2. `cls` head (vocabulario MLM) compartido entre las dos ramas MLM

Ambas ramas (standard y scanpath) usan el **mismo** `DebertaV2OnlyMLMHead`. La rama scanpath aplica el head a los embeddings reordenados-procesados-desreordenados, no a un head propio.

**Por qué**: paper original (Deng et al.) lo hace así; reduce capacidad y obliga al GRU a aprender una transformación que mejora las predicciones del head ya entrenado por el MLM standard, no a aprender otro vocabulario propio.

### 3. Reorder ↔ Unreorder con one-hot diferenciable

```python
one_hot[b, t, s] = 1  iff  scanpath step t fija el token s
reordered  = einsum("bsh,bts->bth", last_hidden, one_hot)   # (B, sp_len, H)
gru_out    = ScanpathEncoder(reordered, ...)
unreordered = einsum("bth,bts->bsh", gru_out, one_hot) / counts
```

`counts[b,s] = one_hot.sum(dim=1)` cuenta cuántas veces se fijó cada token (las regresiones repiten posiciones). Al "des-reordenar" se promedian las salidas del GRU sobre todas las visitas a cada token. Tokens no fijados quedan con `count=0` y se enmascaran (`sp_labels[~fixated_mask] = -100`).

**Por qué one-hot en vez de gather/scatter**: es diferenciable end-to-end y permite mixed-precision sin pasos custom. El costo de memoria (O(B·sp_len·seq_len)) es manejable con `seq_len=128` y `sp_len≤200`.

### 4. `cls_embedding` como `h0` del GRU

```python
h0 = last_hidden[:, 0, :]   # [CLS]
```

**Por qué**: paper original. Da al GRU un "estado inicial" condicionado en la oración. Sin esto el GRU partiría de zeros y la información global de la oración no entraría a la rama scanpath excepto a través de los tokens fijados.

### 5. Branch scanpath corre también en eval

Aunque la rama scanpath se descarta en inferencia downstream, durante `evaluate()` corre igual para reportar `L_mlm_scanpath` en val. El dropout del GRU se desactiva automáticamente con `model.eval()`.

### 6. Guard contra labels-vacíos

```python
if (sp_labels != -100).any():
    loss_mlm_scanpath = loss_fct(...)
else:
    loss_mlm_scanpath = sp_logits.sum() * 0.0   # diferenciable, contribuye 0
```

**Por qué**: si por azar un batch entero tiene 0 posiciones masked-and-fixated, `CrossEntropyLoss` con `ignore_index=-100` da `NaN` (división 0/0). El fallback `sum()*0` mantiene el grafo conectado y aporta gradiente cero.

### 7. `fixprop_weights` como tuple plain, no buffer

```python
self.fixprop_weights = tuple(...)   # NO register_buffer
```

**Por qué**: `register_buffer` se zerea en `post_init()` de algunas versiones de transformers. Tuple plain sobrevive intacto.

### 8. `loss_fixprops` = media sobre canales, no suma

```python
loss_fixprops = torch.stack(losses).mean()    # (no .sum())
```

Cada `loss_k` es ya un MSE promediado sobre las posiciones válidas del batch. Al combinar los K canales tomamos el **promedio**, no la suma.

**Por qué**:
- Mantiene la magnitud de `loss_fixprops` en el mismo orden que `L_mlm_standard` y `L_mlm_scanpath` (que también son means). Con `sum()`, usar 11 medidas hacía que esta loss tuviera ~11x el peso efectivo de las otras.
- Hace que `λ_fixprops` sea robusto a la cantidad de medidas seleccionadas: cambiar `--fixprops_used` de 4 a 11 no cambia la escala del término.
- El gradiente fluye igual: `mean = sum / K` es diferenciable y solo escala los gradientes por `1/K`. Equivalente a `sum()` con `λ_fixprops` reducido en `1/K`, pero más interpretable.

### 9. Cast explícito a fp32 en `fixprop_head`

```python
fp_pred = self.fixprop_head(last_hidden.to(fp_dtype))
fp_pred = fp_pred.to(torch.float32)
```

**Por qué**: con `fp16=True`, las predicciones del head pueden underflow al calcular MSE de valores chicos. Computar el MSE en fp32 garantiza estabilidad numérica.

## Cómo extender

- **Agregar una 4ta rama**: implementar como `Optional[nn.Module]` añadido tras `from_pretrained` (siguiendo el patrón de `add_scanpath_module`). Sumar al `total_loss` con su propio `lambda_*`.
- **Cambiar el GRU por LSTM/Transformer**: editar `scanpath_encoder.py`. Mantener la firma `forward(reordered, lengths, cls_emb) -> (B, sp_len, H)`.
- **Cambiar a regresión por canal**: el head de fixprops ya es regresión MSE; para clasificación habría que cambiar la loss a `BCEWithLogits` y ajustar `normalize_fixprops` en el dataset.
