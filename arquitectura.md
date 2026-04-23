# Arquitectura y diseño

Documento técnico completo del modelo, el flujo de datos, las pérdidas y las decisiones de diseño. Pensado para que cualquier persona pueda entender cómo funciona el sistema de punta a punta sin leer el código.

---

## Tabla de contenidos

1. [Panorama general](#1-panorama-general)
2. [Flujo de datos: de scanpath crudo a batch](#2-flujo-de-datos-de-scanpath-crudo-a-batch)
3. [El problema palabras vs subwords (y cómo se resuelve)](#3-el-problema-palabras-vs-subwords-y-cómo-se-resuelve)
4. [Arquitectura del modelo](#4-arquitectura-del-modelo)
5. [Las tres pérdidas](#5-las-tres-pérdidas)
6. [Casos especiales y decisiones](#6-casos-especiales-y-decisiones)
7. [Entrenamiento e inferencia](#7-entrenamiento-e-inferencia)
8. [Resumen de decisiones de diseño](#8-resumen-de-decisiones-de-diseño)

---

## 1. Panorama general

El modelo es **mDeBERTa-v3-base** extendido con supervisión de movimientos oculares humanos. Se entrena con un objetivo MLM self-supervised (estilo BERT), pero el encoder recibe además una señal adicional proveniente del **scanpath** (secuencia de fijaciones del lector) y opcionalmente de **propiedades cognitivas por palabra** (FFD, TFD, FC, RR, etc.).

```
                ┌───────────────────────────────────────────────────┐
                │            mDeBERTa-v3 (encoder)                  │
                │       last_hidden_state: (B, T, 768)              │
                └────────────────┬──────────────────────────────────┘
                                 │
        ┌────────────────────────┼──────────────────────┐
        │                        │                      │
        ▼                        ▼                      ▼
   Rama estándar          Rama scanpath           Rama fixprops (modo 2)
   (MLM clásico)          (reorder + GRU)         (regresión)
        │                        │                      │
        ▼                        ▼                      ▼
    L_mlm_std          λ₁ · L_mlm_scanpath       λ₂ · L_fixprops

          L_total = L_mlm_std + λ₁·L_mlm_scanpath (+ λ₂·L_fixprops)
```

**Adaptación respecto al paper original** (Deng et al. 2024):

- El paper hace clasificación sobre GLUE; acá se hace **MLM** (predicción de token enmascarado).
- El paper usa scanpaths **sintéticos** generados por Eyettention; acá se usan **scanpaths humanos reales** del corpus español.
- La rama de fixprops (modo 2) **no está en ese paper**; es una extensión inspirada en Hollenstein et al. 2019 (ver `CHANGES.md`).

**En inferencia**: solo sobrevive la rama estándar → queda un `mDeBERTa` común y corriente usable en cualquier downstream task.

---

## 2. Flujo de datos: de scanpath crudo a batch

### 2.1 Fuentes de datos

```
/home/lautaro/HDD/facultad/Tesis/PLM-GS/
├── texts/                       (20 archivos .txt — texto plano, 714-848 palabras c/u)
├── scanpaths/<texto>/sub-XXX.json   (JSONL: {"text": "palabras en orden de fijación", ...})
└── fixations data/measures/<texto>/sub-XXX.pkl
                                  (DataFrame per-palabra con 11 medidas eye-tracking)
```

Cada sujeto leyó cada texto una sola vez. Cada scanpath está partido en "entradas" de ~10 fijaciones consecutivas. El corpus tiene ~47 sujetos por texto y 20 textos → ~131k entradas totales.

### 2.2 Etapa 1 — preprocesamiento (`preprocess_scanpaths.py`)

Por cada entrada de scanpath:

```
entrada del scanpath: "salía a seis la de vagón iba..." (orden de fijación del lector)
                       │
                       ▼
        Alineamiento contra el texto original
        (encontrar la ventana mínima del texto que contiene
         todas las palabras únicas del scanpath)
                       │
                       ▼
        [window_start, window_end) en el texto original
                       │
                       ▼
        ┌─────────────────────────────────────────────┐
        │ Sample emitido al JSON:                     │
        │   original_words: [palabras en orden lectura]  │
        │   fixation_indices: [2, 3, 7, 3, 4, ...]    │
        │     (índices dentro de original_words,       │
        │      puede repetirse un mismo índice)        │
        │   fixprops: (num_words, 11) array           │
        │     con FFD, SFD, FPRT, RPD, TFD, RRT,       │
        │     SPRT, FC, RC, LS, RR por palabra         │
        │   text_name, subject_id, ...                │
        └─────────────────────────────────────────────┘
```

Se emiten **98,944 samples** (30 mil entradas descartadas por scanpath demasiado corto, etc.). Cada sample corresponde a una ventana de ~10-30 palabras leída por un sujeto específico.

### 2.3 Etapa 2 — split estratificado (`utils.split_data`)

- 80% train / 10% val / 10% test.
- **Estratificado por `text_name`**: los 20 textos aparecen proporcionalmente en los 3 splits.
- Un mismo sujeto puede aparecer en los 3 splits (no es un split por sujetos).

```
data/
├── train.json.gz    79,145 samples  (comprimido, 17 MB)
├── val.json          9,885 samples  (18 MB)
└── test.json         9,914 samples  (18 MB)
```

### 2.4 Etapa 3 — dataset de runtime (`dataset.py → ScanpathMLMDataset`)

En `_process_item`, cada sample del JSON se transforma para consumo en batch:

```
Sample JSON                         Sample en memoria
──────────────                      ──────────────────
original_words: [...]        ───▶   input_ids: [4, 1234, 567, ...]
                                     attention_mask: [1,1,1,...]
                                     word_ids_sample: [-1, 0, 0, 1, 2, -1]
                                       (−1 para [CLS]/[SEP]; word_id para tokens reales)

fixation_indices: [2,3,7,3]  ───▶   fixation_token_pos: [5,6,11,7,6,...]
                                       (índices a nivel token, repite si una palabra
                                        tiene varios subwords y/o fue fijada varias veces)
                                     fixated_word_ids: [0, 2, 3, 4, 7]
                                       (word indices únicas que aparecen en el scanpath)
                                     scanpath_length: 12

fixprops: (num_words, 11)    ───▶   fixprop_targets: (seq_len, K)
                                       (K = len(fixprops_used), default 4)
                                     fixprop_mask: (seq_len,) 1 solo en el
                                       primer subword de cada palabra
```

### 2.5 Etapa 4 — collator por batch (`ScanpathMLMCollator`)

```
Lista de samples ─▶  pad a (B, T_max) ─▶  aplicar MLM masking (WWM fixated) ─▶  batch
```

El **masking se aplica en cada batch**, no durante preprocessing. Eso garantiza que la misma muestra vea máscaras distintas en cada época (data augmentation natural de MLM).

---

## 3. El problema palabras vs subwords (y cómo se resuelve)

### 3.1 La fuente del problema

```
Corpus                          Modelo
─────────                       ──────
• Texto crudo: palabras         • mDeBERTa-v3: tokens subword (SentencePiece)
• Scanpath: índices de palabra  • Produce 1 embedding por subword
• Fixprops: 1 vector por palabra• Predice logits por subword
```

Si una palabra como **"volvía"** tokeniza en `["▁volv", "ía"]`, hay un mismatch entre los targets word-level del corpus y las unidades token-level que maneja el modelo. Resolver esto consistentemente en las tres ramas es una de las decisiones de diseño más importantes.

### 3.2 Las tres resoluciones (una por rama)

```
Palabra: "volvía" → subwords: [▁volv, ía] en posiciones [5, 6]
                              ↓
             ┌────────────────┼──────────────────┐
             │                │                  │
       Scanpath:        Masking (WWM):      Fixprops:
       replica          decide x palabra,   marca SOLO el
       los subwords     aplica a todos      primer subword

    Si "volvía" se fija   Si se elige       El target va en
    3 veces:              enmascararla:     pos 5; pos 6
    fix_tok_pos =         label = original   tiene fp_mask=0
    [...5,6, 5,6, 5,6]    en pos 5 Y 6;
                          input = [MASK] o
                          random o unchanged
                          EN AMBAS posiciones
```

| Rama | Política word↔subword | Unidad de pérdida efectiva |
|------|----------------------|---------------------------|
| **Scanpath** | Replicar: todos los subwords aparecen en el scanpath cada vez que la palabra se fija | Suma sobre subwords, dividida por `counts` (promediar si una palabra se fijó varias veces) → 1 término MLM por posición original |
| **MLM masking (WWM)** | Decisión por palabra, aplicada a todos sus subwords juntos | 1 decisión 80/10/10 por palabra; CE loss por subword enmascarado |
| **Fixprops** | Solo el primer subword lleva el target; los demás quedan con `fp_mask=0` | 1 término MSE por palabra (primer subword) |

### 3.3 Diagrama unificado del tratamiento por palabra

```
Palabra "volvía" (index=7), 2 subwords en posiciones [5, 6], fijada 3 veces
═════════════════════════════════════════════════════════════════════════

SCANPATH:                    MASKING (si se elige):     FIXPROPS:
  fix_token_pos contiene       input_ids[5]=[MASK]         fp_mask[5] = 1
  [5,6, 5,6, 5,6]              input_ids[6]=[MASK]         fp_mask[6] = 0
  (6 steps del GRU)            labels[5]=orig              fp_target[5]=FFD,TFD,FC,RR
                               labels[6]=orig              fp_target[6]=0 (no importa)

  → GRU produce 6 outputs
  → Unreorder promedia los     → 2 términos de CE          → 1 término de MSE
     3 outputs por subword        (pos 5 y 6)                (solo pos 5)
  → Predicción por pos 5 y 6
  → 2 términos de CE
```

---

## 4. Arquitectura del modelo

### 4.1 Encoder: mDeBERTa-v3-base

```
  Input tokens (B, T)
         │
         ▼
  Embeddings + attention relativa desentrelazada (12 layers)
         │
         ▼
  last_hidden_state: (B, T, 768)
         │                      │
         ▼                      ▼
  toda la secuencia         CLS (pos 0)
  → 3 ramas                 → h0 del GRU scanpath
```

**La capa `.cls`** (MLM head, `DebertaV2OnlyMLMHead`) se comparte entre la rama estándar y la rama scanpath. Ver `notas_qa.md` sección 1 para la justificación completa.

### 4.2 Rama estándar (siempre activa)

```
last_hidden: (B, T, 768)
     │
     ▼
  self.cls(last_hidden, word_embeddings)    ← MLM head
     │
     ▼
  mlm_logits: (B, T, V=250k)
     │
     ▼
  CrossEntropy vs labels   (ignore_index=-100 salvo en posiciones enmascaradas)
     │
     ▼
  L_mlm_standard
```

### 4.3 Rama scanpath (training only, si está adjuntada)

**La rama más compleja** — tiene 4 pasos: reorder → GRU → unreorder → MLM head.

#### 4.3.1 Reorder (diferenciable)

```
last_hidden:       (B, T, 768)   embeddings en orden del texto
fixation_token_pos:(B, sp_len)   índices de token visitados en orden de lectura

              ↓ construir one_hot diferenciable

one_hot: (B, sp_len, T)  one_hot[b,t,s] = 1 si en el paso t se fijó la pos s

              ↓ einsum "bsh,bts->bth"

reordered: (B, sp_len, 768)  embeddings EN ORDEN DE FIJACIÓN HUMANA
```

Si una palabra se fijó 3 veces en posición original 5, su embedding `last_hidden[:,5,:]` aparece **3 veces** en `reordered` (en los 3 steps donde se fijó).

#### 4.3.2 Scanpath encoder (GRU)

Especificación (exactamente como en el paper Deng et al. 2024):

```python
nn.GRU(
    input_size=768,
    hidden_size=768,
    num_layers=1,
    batch_first=True,
    bidirectional=False,    # single-direction
)
nn.Dropout(0.1)             # aplicado al input (antes del GRU)
```

- **h0** = `last_hidden[:, 0, :].unsqueeze(0)` → el embedding de [CLS] de la última capa de mDeBERTa es el estado inicial del GRU.
- **Salida**: devuelvo **todos** los estados por paso (`(B, sp_len, 768)`), no solo el último. Esto es una adaptación mía para MLM; el paper original usaba solo el último (por clasificación).

#### 4.3.3 Unreorder (diferenciable, promedia repeticiones)

```
gru_out: (B, sp_len, 768)  una salida por paso del scanpath

              ↓ einsum "bth,bts->bsh" (des-reordena)

pre_average: (B, T, 768)   suma de las salidas del GRU que apuntaron a cada pos

              ↓ dividir por counts (n° de veces que cada pos se fijó)

unreordered: (B, T, 768)   embedding promediado por posición
```

Si la pos 5 se fijó 3 veces, su `unreordered[:,5,:]` es el **promedio** de los 3 hidden states del GRU en esos pasos.

#### 4.3.4 MLM head compartida

```
unreordered: (B, T, 768)
     │
     ▼
  self.cls(unreordered, word_embeddings)   ← MISMA cabeza que la estándar
     │
     ▼
  sp_logits: (B, T, V)
     │
     ▼
  CE loss solo en tokens masked (por construcción, todos fijados)
     │
     ▼
  L_mlm_scanpath
```

### 4.4 Rama fixprops (modo 2, training only)

```
last_hidden: (B, T, 768)
     │
     ▼
  self.fixprop_head: Linear(768 → K)    ← K=4 default (FFD, TFD, FC, RR)
     │
     ▼
  fp_pred: (B, T, K)
     │
     ▼
  MSE por canal, ponderado por fp_mask (=1 solo en primer subword de cada palabra)
     │
     ▼
  L_fixprops = Σ_k w_k · MSE_k
```

No interactúa con el GRU ni con el scanpath — es una "cabeza auxiliar" que cuelga directamente del encoder.

---

## 5. Las tres pérdidas

### 5.1 Tabla comparativa

| Pérdida | Cabeza usada | ¿Dónde aporta señal? | Función | Nivel |
|--------|--------------|----------------------|---------|-------|
| `L_mlm_standard` | `self.cls` (MLM, compartida) | Subwords **enmascarados** | CrossEntropy | Subword |
| `L_mlm_scanpath` | `self.cls` (MLM, compartida) | Subwords **enmascarados** (y por construcción, fijados) | CrossEntropy | Subword |
| `L_fixprops` | `self.fixprop_head` (Linear) | **Primer subword** de cada palabra con medidas válidas | MSE por canal | Palabra |

### 5.2 Fórmula completa

```
L_total = L_mlm_standard
        + λ₁ · L_mlm_scanpath            (con λ₁ = 0.5 default)
        + λ₂ · L_fixprops                (modo 2, con λ₂ = 0.3 default)
```

### 5.3 Cómo se acumula la señal por posición

```
Posición           │ ¿fijada? │ ¿enmascarada? │ Pérdidas que aportan
──────────────────┼──────────┼───────────────┼────────────────────────
[CLS] / [SEP]     │   —      │   —           │ ninguna (fp_mask=0, labels=-100)
[PAD]             │   —      │   —           │ ninguna
Subword no fijado │   no     │   no puede    │ ninguna (no es candidato a mask)
Primer subword de │   sí     │   no          │ L_fixprops
  palabra fijada  │   sí     │   sí          │ L_fixprops + L_mlm_std + L_mlm_scanpath
Subword de        │   sí     │   no          │ ninguna
  continuación    │   sí     │   sí          │ L_mlm_std + L_mlm_scanpath
```

### 5.4 ¿Se reparten bien entre sí?

#### Escala vs número de posiciones

Una aclaración importante: **el número de posiciones que aportan a cada pérdida NO escala su valor numérico**. Todas las pérdidas usan reducción `mean`: `L = sum(term_i) / N`, donde `N` es el número de posiciones válidas. Más posiciones → estimador más estable, pero el valor esperado es el mismo.

En la práctica, los valores iniciales típicos son:

| Pérdida | Valor al init | Fuente de la magnitud |
|---------|--------------|----------------------|
| `L_mlm_standard` | ~12 | CrossEntropy sobre vocab 250k ≈ `ln(250k)` |
| `L_mlm_scanpath` | ~18 | Similar, con ruido extra del GRU no entrenado |
| `L_fixprops` (K=4) | ~30 | Suma de 4 MSE en canales log1p-normalizados |

Las diferencias de magnitud vienen de:
1. **CE vs MSE**: fórmulas y escalas distintas.
2. **K canales sumados** en fixprops: si K=11 sería mayor; si K=1 sería menor.
3. **Escala de los targets**: durations normalizadas con log1p viven en `[0, 7]`; un predictor random empieza cerca de 0, dando squared errors ~25 por canal.

**No** es por "más palabras contribuyen" — `L_fixprops` no crece con el largo de la oración ni con el tamaño del batch.

#### Balance entre pérdidas

- **L_mlm_standard y L_mlm_scanpath** operan sobre las **mismas posiciones** (por construcción del WWM-fijado). Cualquier tendencia de una a dominar sobre la otra viene de la dinámica del GRU, no de diferencias de cobertura.
- **L_fixprops** aporta en **todas las palabras** (no solo las enmascaradas) — pero como usa el primer subword nada más, hay exactamente 1 término por palabra. La razón de `λ₂=0.3` es compensar su **magnitud bruta** (K canales sumados), no su cobertura.
- **λ₁ = 0.5** comparte orden de magnitud con la estándar; valor del paper.

---

## 6. Casos especiales y decisiones

### 6.1 Tokens/palabras repetidas en el scanpath

**Situación**: el lector volvió a mirar la misma palabra 3 veces (regresión).

**Efecto en cada rama**:

```
Scanpath branch:
  - fixation_token_pos tiene los subwords de esa palabra repetidos 3 veces
  - GRU produce 3 salidas distintas (estado oculto evoluciona)
  - Unreorder PROMEDIA las 3 → 1 embedding por posición original
  - 1 término de CE loss (no 3)
  - Pero el gradiente se reparte en 3: cada una de las 3 salidas del GRU
    recibe ∂L/3

Masking + L_mlm_std:
  - La palabra es candidata a enmascarar (está en fixated_word_ids)
  - Si se enmascara, 1 decisión WWM, aplicada a TODOS sus subwords
  - 1 término de CE por subword (independiente de cuántas veces se fijó)

Fixprops:
  - El target (FFD, TFD, etc.) ya refleja intrínsecamente las repeticiones
    (FC cuenta número de fijaciones, TFD suma duraciones, etc.)
  - 1 término de MSE en el primer subword
```

### 6.2 Palabras sin fijar

**Situación**: el scanpath solo cubre parte del texto; algunas palabras nunca se miraron.

**Efecto**:

- **No entran al GRU** (las palabras no fijadas no están en `fixation_token_pos`).
- **Nunca son candidatas al MLM mask** (restricción WWM-fijado).
- **Sí pasan por el encoder** (aparecen en `input_ids`), así que contribuyen al contexto de atención.
- **Fixprops** sí las cubre (hay target para todas las palabras, no solo las fijadas). Consecuencia: `L_fixprops` es la única rama que recibe señal sobre palabras no-fijadas.

### 6.3 Muestras sin palabras fijadas

Edge case raro (scanpaths muy cortos truncados por `max_seq_length=128`).

**Política**: la muestra pasa por el encoder normalmente, pero:
- `labels` queda todo en -100 → `L_mlm_standard = 0` para esa muestra.
- La rama scanpath se salta (no hay `fixation_token_pos`).
- `L_fixprops` sí aporta normalmente.

En `val_tiny.json` (60 muestras): 0/60 samples sin palabras fijadas. Prácticamente no ocurre.

### 6.4 Tokens especiales

- **[CLS] y [SEP]**: nunca son candidatos a enmascarar (excluidos por diseño en la construcción del pool).
- **[PAD]**: excluido vía `attention_mask=0`.
- **Todos tienen `fp_mask=0`** → no aportan a fixprops.

### 6.5 Truncamiento

`max_seq_length=128`, `max_scanpath_length=200`. Si una muestra excede estos límites:

- **Texto** truncado a 128 tokens (palabras finales pueden quedar afuera).
- **Scanpath** truncado a 200 steps.
- **Palabras** truncadas del texto se descartan también del scanpath y de `fixation_indices`.
- **Fixprops**: solo se usan las medidas de las palabras efectivamente tokenizadas.

### 6.6 Ningún módulo "domina" la loss durante todo el entrenamiento

Mecanismos de balance:

1. **`λ₁=0.5, λ₂=0.3`**: weighting explícito que mantiene las pérdidas en rangos comparables.
2. **WWM fijado**: `L_mlm_scanpath` y `L_mlm_standard` operan sobre las MISMAS posiciones — no puede una ganar "cobertura" sobre la otra.
3. **`fp_mask` en primer subword**: evita que fixprops explote a medida que las palabras se tokenizan en más piezas.
4. **Normalización log1p**: medidas no acotadas (duraciones) se escalan al rango manejable ~[0, 7], evitando que dominen por magnitud.
5. **Reducción `mean`**: todas las pérdidas promedian sobre sus posiciones válidas (no suman). Cambios en el largo de la oración o el batch size no escalan las pérdidas.
6. **Cabeza fixprop barata**: `Linear(768 → K)` tiene ~3k params vs `V=250k` de la MLM head. Aunque tuviera cobertura completa, no puede "llevarse" al encoder por fuerza bruta.

---

## 7. Entrenamiento e inferencia

### 7.1 Durante el entrenamiento (forward)

```
1. Tokenizar samples → (B, T) input_ids
2. Aplicar WWM-fijado en el collator:
   - seleccionar palabras fijadas con p=0.15
   - aplicar 80/10/10 al nivel palabra (todos los subwords juntos)
   - labels = original en enmascarados, -100 en el resto
3. Forward del encoder: input_ids (enmascarado) → last_hidden_state
4. Rama estándar: self.cls(last_hidden) → mlm_logits → L_mlm_standard
5. Rama scanpath: reorder → GRU(h0=CLS) → unreorder → self.cls → L_mlm_scanpath
6. Rama fixprops (modo 2): self.fixprop_head(last_hidden) → MSE → L_fixprops
7. L_total = L_mlm_std + 0.5·L_mlm_sp + 0.3·L_fixprops
```

### 7.2 Durante el entrenamiento (backward)

**Un solo paso de backprop** desde `L_total.backward()`. El gradiente se reparte automáticamente:

```
∂L_total/∂mDeBERTa-params  =  ∂L_mlm_std   /∂deberta
                           +  0.5·∂L_mlm_sp/∂deberta
                           +  0.3·∂L_fp    /∂deberta
```

Los tres flujos de gradiente pasan por `last_hidden` y terminan actualizando el encoder.

### 7.3 Optimización

- **Optimizador**: AdamW (lr=2e-5, weight_decay=0.01).
- **Scheduler**: lineal con warmup de 10%.
- **fp16** si hay GPU (auto-detectado).
- **Early stopping**: `patience=3` sobre perplexity de validación.
- **Best model**: `load_best_model_at_end=True` → se carga el mejor checkpoint al finalizar.

### 7.4 Durante inferencia

```
Input: texto cualquiera (sin scanpath disponible)
           │
           ▼
       mDeBERTa (con los pesos entrenados por las 3 pérdidas)
           │
           ▼
       last_hidden_state
           │
           ▼
       self.cls → logits    ← solo la cabeza MLM estándar
```

**No se necesita**:
- scanpath ni `fixation_token_pos`
- GRU (`sp_encoder`) — se puede descartar
- `fixprop_head` — se puede descartar

El modelo resultante es un mDeBERTa común, usable en:
- Inferencia MLM directa (rellenar `[MASK]`)
- Fine-tuning downstream (clasificación, QA, NER) tomándolo como checkpoint base
- Extracción de embeddings contextuales

---

## 8. Resumen de decisiones de diseño

Tabla consolidada de **todas** las decisiones no-triviales:

| Decisión | Elección | Razón |
|---------|---------|-------|
| Scanpath encoder | GRU 1-layer 768-dim single-direction, dropout 0.1 al input, h0=CLS | Reproduce Deng et al. 2024 |
| Salida del GRU | Todos los estados por paso | Adaptación a MLM (por-token); el paper solo usaba el último (por-oración) |
| Reordenamiento | einsum con one-hot float | Diferenciable, permite que el gradiente fluya del GRU a mDeBERTa |
| Des-reordenamiento | einsum + división por counts | Promedia si una palabra fue fijada >1 vez → 1 embedding por posición original |
| Cabeza MLM | **Compartida** entre rama estándar y scanpath | Regularización + ahorro de 192M params + garantiza espacio latente común |
| Masking | **Whole-Word Masking** restringido a **palabras fijadas**, 15% | Alineado con la señal de scanpath; WWM estándar de BERT |
| Recipe WWM | 80/10/10 a nivel **palabra** (todos los subwords juntos) | Google BERT-WWM estándar |
| Labels MLM | Target en TODOS los subwords de la palabra seleccionada (incluso 10% unchanged) | Receta BERT estándar |
| Rama fixprops | Extensión propia (NO del paper Deng) inspirada en Hollenstein 2019 | El paper solo tiene 2 pérdidas; esto suma auxiliar cognitiva |
| Alineamiento fixprops word→subword | Solo el **primer subword** de cada palabra tiene `fp_mask=1` | 1 término MSE por palabra, evita sesgo por longitud |
| Función de pérdida fixprops | MSE en todos los canales | Todas las medidas son continuas |
| Medidas fixprops usables | Subset configurable de las 11 (default `FFD, TFD, FC, RR`) | Permite experimentar con qué features aportan |
| Normalización fixprops | `log1p(|x|)·sign(x)` para duraciones/counts; LS y RR sin tocar | Estabilidad numérica, escalas comparables |
| λ₁ (scanpath) | 0.5 default | Valor del paper |
| λ₂ (fixprops) | 0.3 default | Compensar el mayor ancho de banda de fixprops |
| Split train/val/test | 80/10/10 estratificado por `text_name` | Todos los textos aparecen en los 3 splits |
| `unfixated_strategy` | **Eliminado** (solo `exclude`) | `append` era incompatible con WWM-fijado |
| Edge case sin palabras fijadas | No enmascarar, no aportar MLM loss | Preserva la semántica de la restricción |
| Formato del corpus | `data/*.json` con wrapper `{fixprop_measures, samples}` | Portable entre código y datos, mantiene orden canónico de las 11 medidas |
| Tamaño `data/train.json.gz` | 17 MB comprimido | < 100 MB, entra en un repo GitHub |

---

## Apéndice: dónde está cada cosa en el código

| Componente | Archivo | Líneas principales |
|-----------|---------|-------------------|
| `GazeSupervisedMLMDeberta` | `model.py` | ~110-290 |
| `ScanpathEncoder` (GRU) | `model.py` | ~37-86 |
| `build_scanpath_one_hot` | `model.py` | ~88-111 |
| `ScanpathMLMDataset._process_item` | `dataset.py` | ~120-200 |
| `ScanpathMLMCollator._mask_tokens_wwm_fixated` | `dataset.py` | ~240-290 |
| `GazeMLMConfig` | `config.py` | todo |
| `GazeMLMTrainer` (custom HF Trainer) | `trainer.py` | todo |
| `preprocess_all` | `preprocess_scanpaths.py` | ~120-230 |
| `split_data` | `utils.py` | ~34-85 |
| Entry point | `train.py` | `main()` |
