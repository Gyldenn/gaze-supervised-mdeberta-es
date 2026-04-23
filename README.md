# Gaze-Supervised mDeBERTa (Español)

Pre-entrenamiento self-supervised de `mDeBERTa-v3-base` sobre texto en español, con **supervisión adicional de scanpaths** de lectores reales obtenidos de un corpus de eye-tracking.

Adapta el método del paper *"Fine-Tuning Pre-Trained Language Models with Gaze Supervision"* (Deng et al., ACL 2024) a:
- **Idioma español** (en vez de inglés).
- **Objetivo MLM self-supervised** (en vez de fine-tuning en GLUE).
- **Datos reales de scanpaths** de lectores humanos (en vez del scanpath sintético de Eyettention).

## Arquitectura

```
Tokens con 15% enmascarados (orden original)
           │
           ▼
      mDeBERTa-v3
           │
    last_hidden_state
     ┌─────┴─────┐
     │           │
  Rama         Rama scanpath
  estándar     (reordena por fijaciones → GRU → des-reordena)
     │           │
     ▼           ▼
   MLM head    MLM head (compartida)
     │           │
     ▼           ▼
  L_mlm_std   L_mlm_scanpath
           │
           ▼
   L = L_std + λ · L_scanpath   (+ λ₂ · L_fixprops en modo 2)
```

Durante inferencia solo se usa la rama estándar → el modelo resultante es un `mDeBERTa` compatible con cualquier tarea downstream.

## Estructura del repo

```
.
├── config.py                  # GazeMLMConfig (hiperparámetros)
├── dataset.py                 # ScanpathMLMDataset + MLM masking collator
├── model.py                   # GazeSupervisedMLMDeberta + GRU scanpath
├── trainer.py                 # HF Trainer extendido (losses, perplexity)
├── train.py                   # entrypoint principal
├── preprocess_scanpaths.py    # raw texts/+scanpaths/ → data/processed_scanpaths.json
├── utils.py                   # seed, split_data, count_params
├── summary.py                 # curvas de loss + summary.txt al finalizar
├── run_train.sh               # entry point para correr en servidor SSH
├── requirements.txt
└── data/
    ├── train.json             # 79,145 muestras
    ├── val.json               #  9,885 muestras
    ├── test.json              #  9,914 muestras
    └── {train,val,test}_tiny.json   # 60 muestras c/u (smoke test)
```

## Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Uso

### 1. Smoke test (2 épocas, dataset tiny — verifica que todo corre)

```bash
python train.py \
    --train_file data/train_tiny.json \
    --val_file   data/val_tiny.json \
    --test_file  data/test_tiny.json \
    --output_dir result/smoke \
    --num_epochs 2 \
    --batch_size 8 \
    --fp16 False
```

### 2. Entrenamiento completo (dataset real)

```bash
./run_train.sh
```

o directamente:

```bash
python train.py \
    --train_file data/train.json \
    --val_file   data/val.json \
    --test_file  data/test.json \
    --output_dir result/mlm_gaze \
    --mode 1 \
    --num_epochs 20 \
    --batch_size 32 \
    --learning_rate 2e-5 \
    --lambda_scanpath 0.5 \
    --fp16 True
```

### 3. Lanzamiento en servidor SSH (no muere al desconectarse)

```bash
mkdir -p logs
nohup ./run_train.sh > logs/train.log 2>&1 &
echo "PID: $!"
tail -f logs/train.log
```

Variables de entorno que podés sobreescribir:

| Variable     | Default                         |
|--------------|---------------------------------|
| `DATA_DIR`   | `data`                          |
| `OUTPUT_DIR` | `result/mlm_gaze`               |
| `MODEL_NAME` | `microsoft/mdeberta-v3-base`    |
| `MODE`       | `1` (2 = agrega fixation-prop head) |
| `SEED`       | `42`                            |

## Salida del entrenamiento

Al finalizar, `summary.py` genera en `OUTPUT_DIR/`:

- `model.safetensors` — **mejor modelo** (menor perplexity en val, ya cargado al final)
- `training_curves.png` — gráfico de **train / val loss** por época + componentes
- `summary.txt` — configuración + métricas finales + ruta del mejor checkpoint
- `curves.json` — pares (epoch, loss) en bruto por si querés replotear
- `{train,eval,test}_results.json` — métricas estándar de HF Trainer

## Documentación

- **[arquitectura.md](arquitectura.md)** — documento técnico completo: flujo de datos, arquitectura de las 3 ramas, pérdidas, tratamiento word↔subword, casos especiales y todas las decisiones de diseño.
- **[CHANGES.md](CHANGES.md)** — historial de cambios de implementación con justificaciones.

## Masking

**A partir de abril 2026** el MLM masking se restringe a **palabras fijadas** en el scanpath y usa **Whole-Word Masking** estricto:

- 15% de las palabras del pool (solo las que aparecen en el scanpath del lector) son seleccionadas como candidatas a enmascarar.
- Para cada palabra seleccionada, se aplica una única decisión 80/10/10 a nivel palabra:
  - 80% → todos los subwords → `[MASK]`
  - 10% → todos los subwords → tokens aleatorios
  - 10% → sin cambios
- Los tokens especiales (`[CLS]`, `[SEP]`, `[PAD]`) nunca entran al pool.
- Las palabras no-fijadas nunca son enmascaradas ni entran al GRU scanpath.

Ver [CHANGES.md](CHANGES.md) para la motivación, decisiones de diseño y detalles de implementación.

## Modos de entrenamiento

- **Mode 1** (default): `L = L_mlm_std + 0.5 · L_mlm_scanpath`
  Reproduce el paper de Deng et al. (2024), adaptado a MLM.
- **Mode 2** ⚠️ *extensión propia, no del paper*: agrega cabeza de propiedades de fijación → `L = L_mlm_std + 0.5 · L_mlm_scanpath + 0.3 · L_fixprops`

Activar con `--mode 2`.

> **Nota importante sobre el modo 2**
>
> Deng et al. (2024) ("Fine-Tuning Pre-Trained Language Models with Gaze Supervision", ACL 2024) **solo define dos pérdidas**: `L_standard + λ · L_scanpath`. La cabeza `fixprop_head` de este repo **no está en ese paper** — es una extensión experimental inspirada en trabajos previos de aprendizaje multitarea con señales de gaze como objetivo auxiliar (Klerke et al. 2016; Hollenstein et al. 2019). Si querés replicar el paper fielmente, usá siempre `--mode 1`.

### Selección de medidas de fixprops (modo 2)

El corpus provee **11 medidas** de eye-tracking por palabra (archivo `fixations data/measures/`). Se incluyen todas en los JSON preprocesados; seleccionás cuáles usar como objetivo con `--fixprops_used`.

| Medida | Descripción |
|--------|-------------|
| `FFD`  | First Fixation Duration |
| `SFD`  | Single Fixation Duration |
| `FPRT` | First Pass Reading Time (Gaze Duration) |
| `RPD`  | Regression Path Duration |
| `TFD`  | Total Fixation Duration |
| `RRT`  | Re-Reading Time (RPD − FPRT) |
| `SPRT` | Second Pass Reading Time |
| `FC`   | Fixation Count |
| `RC`   | Regression Count |
| `LS`   | Likelihood of Skipping |
| `RR`   | Regression Rate |

Todas se tratan como objetivos continuos (MSE). Las medidas no acotadas (durations, counts) se normalizan con `log1p(|x|)·sign(x)`; `LS` y `RR` ya están en `[0,1]` y se dejan tal cual.

Ejemplos:

```bash
# Default (4 medidas del paper original)
python train.py --mode 2 --fixprops_used FFD TFD FC RR

# Solo duraciones
python train.py --mode 2 --fixprops_used FFD FPRT TFD

# Las 11 disponibles
python train.py --mode 2 \
    --fixprops_used FFD SFD FPRT RPD TFD RRT SPRT FC RC LS RR
```

## División de datos

`data/{train,val,test}.json` están estratificados por `text_name` (cada uno de los 20 textos del corpus aparece en las tres particiones en proporción 80/10/10, `seed=42`). Muestras, no sujetos — un mismo lector puede aparecer en train y test. Para una división por sujetos, ver `utils.split_data(stratify_field=...)`.

## Re-preprocesar desde datos crudos

El repo incluye `data/*.json` ya preprocesados. Si querés regenerarlos desde los scanpaths crudos (no incluidos en este repo):

```bash
python preprocess_scanpaths.py \
    --texts_dir     ../texts \
    --scanpath_dir  ../scanpaths \
    --output_path   data/processed_scanpaths.json

python utils.py \
    --data_path     data/processed_scanpaths.json \
    --output_dir    data/ \
    --stratify_field text_name
```
