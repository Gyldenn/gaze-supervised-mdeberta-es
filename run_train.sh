#!/bin/bash
# ============================================================================
# Gaze-Supervised mDeBERTa MLM Pre-training — SSH entry point
#
# Uso típico:
#   chmod +x run_train.sh
#   nohup ./run_train.sh > logs/train.log 2>&1 &
#   tail -f logs/train.log          # seguir el progreso
#
# Variables de entorno que podés sobreescribir antes de llamar:
#   DATA_DIR   — carpeta donde están train.json / val.json / test.json
#   OUTPUT_DIR — donde se guardan los checkpoints
#   MODE       — 1 (MLM + scanpath) | 2 (+ fixation-property head)
#   SEED       — semilla aleatoria
# ============================================================================

set -e

# --- Directorios ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATA_DIR="${DATA_DIR:-data}"
OUTPUT_DIR="${OUTPUT_DIR:-result/mlm_gaze}"
MODEL_NAME="${MODEL_NAME:-microsoft/mdeberta-v3-base}"
MODE="${MODE:-1}"
SEED="${SEED:-42}"

mkdir -p logs "$OUTPUT_DIR"

echo "======================================================"
echo " Gaze-Supervised MLM Training"
echo " Fecha: $(date)"
echo " Host:  $(hostname)"
echo " DATA_DIR:    $DATA_DIR"
echo " OUTPUT_DIR:  $OUTPUT_DIR"
echo " MODE:        $MODE"
echo " SEED:        $SEED"
echo "======================================================"

# --- Verificar datos ---
for f in "$DATA_DIR/train.json" "$DATA_DIR/val.json"; do
    if [ ! -f "$f" ]; then
        echo "[ERROR] No se encontró $f"
        echo "  Corré primero: python preprocess_scanpaths.py && python utils.py"
        exit 1
    fi
done

# --- Entrenar ---
#
# Para cambiar las medidas de fixprops usadas en modo 2, setear FIXPROPS
# como string separado por espacios. Las 11 disponibles son:
#   FFD SFD FPRT RPD TFD RRT SPRT FC RC LS RR
# Default: las 4 del paper original (FFD TFD FC RR).
FIXPROPS="${FIXPROPS:-FFD TFD FC RR}"

python train.py \
    --train_file          "$DATA_DIR/train.json" \
    --val_file            "$DATA_DIR/val.json" \
    --test_file           "$DATA_DIR/test.json" \
    --output_dir          "$OUTPUT_DIR" \
    --model_name          "$MODEL_NAME" \
    --mode                "$MODE" \
    --max_seq_length      128 \
    --max_scanpath_length 200 \
    --mlm_probability     0.15 \
    --lambda_scanpath     0.5 \
    --lambda_fixprops     0.3 \
    --fixprops_used       $FIXPROPS \
    --gru_dropout         0.1 \
    --unfixated_strategy  exclude \
    --normalize_fixprops  True \
    --num_epochs          20 \
    --batch_size          32 \
    --eval_batch_size     64 \
    --learning_rate       2e-5 \
    --weight_decay        0.01 \
    --warmup_ratio        0.1 \
    --fp16                True \
    --seed                "$SEED" \
    --logging_steps       50 \
    --eval_strategy       epoch \
    --save_strategy       epoch \
    --early_stopping_patience 3

echo "======================================================"
echo " Entrenamiento finalizado: $(date)"
echo " Checkpoints en: $OUTPUT_DIR"
echo "======================================================"
