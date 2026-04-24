#!/bin/bash
# ============================================================================
# Script master para correr los 4 experimentos del estudio.
#
# Experimentos:
#   exp1_baseline       — mode 0: MLM puro (sin scanpath, sin fixprops)
#   exp2_scanpath       — mode 1: MLM + scanpath GRU
#   exp3_fixprops_4     — mode 2: MLM + scanpath + fixprops (4 defaults)
#   exp4_fixprops_11    — mode 2: MLM + scanpath + fixprops (los 11)
#
# Cada experimento:
#   - Guarda el MEJOR modelo (best val perplexity) en result/<exp>/
#   - Registra losses train+eval por época para cada módulo (curves.json)
#   - Genera un gráfico con train vs eval y por componente (training_curves.png)
#   - Escribe summary.txt con config + métricas finales
#
# Uso:
#   chmod +x run_all_experiments.sh
#   nohup ./run_all_experiments.sh > logs/master.log 2>&1 &
#   echo "PID: $!" > logs/master.pid
#   tail -f logs/master.log         # seguir progreso
#
# Variables de entorno sobrescribibles:
#   DATA_DIR        — carpeta de datos   (default: data)
#   RESULT_DIR      — carpeta de salida  (default: result)
#   LOG_DIR         — carpeta de logs    (default: logs)
#   NUM_EPOCHS      — épocas (default: 20)
#   BATCH_SIZE      — default: 32
#   SEED            — default: 42
#   SKIP_N          — saltar los primeros N experimentos (default: 0)
#   ONLY_EXP        — correr solo uno: "exp1_baseline" | "exp2_..." etc.
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATA_DIR="${DATA_DIR:-data}"
RESULT_DIR="${RESULT_DIR:-result}"
LOG_DIR="${LOG_DIR:-logs}"
MODEL_NAME="${MODEL_NAME:-microsoft/mdeberta-v3-base}"
NUM_EPOCHS="${NUM_EPOCHS:-20}"
BATCH_SIZE="${BATCH_SIZE:-32}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-64}"
SEED="${SEED:-42}"
SKIP_N="${SKIP_N:-0}"
ONLY_EXP="${ONLY_EXP:-}"

mkdir -p "$RESULT_DIR" "$LOG_DIR"

# --- Helpers ----------------------------------------------------------------

log_header() {
    local title="$1"
    echo ""
    echo "================================================================"
    echo " $title"
    echo " $(date '+%Y-%m-%d %H:%M:%S')"
    echo "================================================================"
}

run_experiment() {
    local name="$1"
    local mode="$2"
    shift 2
    local extra_args=("$@")

    local out_dir="$RESULT_DIR/$name"
    local log_file="$LOG_DIR/${name}.log"

    log_header "[$name] Iniciando"
    echo "  mode:       $mode"
    echo "  output_dir: $out_dir"
    echo "  log_file:   $log_file"
    echo "  extra:      ${extra_args[*]}"

    local t0=$(date +%s)

    python train.py \
        --train_file     "$DATA_DIR/train.json" \
        --val_file       "$DATA_DIR/val.json" \
        --test_file      "$DATA_DIR/test.json" \
        --output_dir     "$out_dir" \
        --model_name     "$MODEL_NAME" \
        --mode           "$mode" \
        --num_epochs     "$NUM_EPOCHS" \
        --batch_size     "$BATCH_SIZE" \
        --eval_batch_size "$EVAL_BATCH_SIZE" \
        --seed           "$SEED" \
        --fp16           True \
        --logging_steps  50 \
        --eval_strategy  epoch \
        --save_strategy  epoch \
        --early_stopping_patience 3 \
        "${extra_args[@]}" \
        > "$log_file" 2>&1

    local rc=$?
    local t1=$(date +%s)
    local dur=$((t1 - t0))

    if [ $rc -eq 0 ]; then
        echo "[$name] OK  (duración: $((dur / 60))m $((dur % 60))s)"
    else
        echo "[$name] FALLÓ (exit $rc) — ver $log_file"
        return $rc
    fi
}

# --- Chequeo previo ---------------------------------------------------------

if [ ! -f "$DATA_DIR/train.json" ] && [ ! -f "$DATA_DIR/train.json.gz" ]; then
    echo "[ERROR] No existe $DATA_DIR/train.json(.gz)" ; exit 1
fi

# --- Paso 0: preparar el set de evaluación final ---------------------------

log_header "[step 0] Preparando $DATA_DIR/final_eval.json"
python prepare_final_eval.py \
    --source   "$DATA_DIR/test.json" \
    --output   "$DATA_DIR/final_eval.json" \
    --n_samples 1000 \
    --seed     12345

log_header "MASTER SCRIPT — 4 experimentos"
echo "Host:        $(hostname)"
echo "DATA_DIR:    $DATA_DIR"
echo "RESULT_DIR:  $RESULT_DIR"
echo "NUM_EPOCHS:  $NUM_EPOCHS"
echo "BATCH_SIZE:  $BATCH_SIZE"
echo "SEED:        $SEED"
python3 -c "import torch; print(f'CUDA:        {torch.cuda.is_available()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"n/a\"})')" || true

# --- Definición de los experimentos ----------------------------------------
# Cada experimento: nombre, mode, args extra

declare -a EXPS=(
    "exp1_baseline|0"
    "exp2_scanpath|1"
    "exp3_fixprops_4|2|--fixprops_used|FFD|TFD|FC|RR"
    "exp4_fixprops_11|2|--fixprops_used|FFD|SFD|FPRT|RPD|TFD|RRT|SPRT|FC|RC|LS|RR"
)

idx=0
for entry in "${EXPS[@]}"; do
    IFS='|' read -ra parts <<< "$entry"
    name="${parts[0]}"

    idx=$((idx + 1))
    if [ $idx -le $SKIP_N ]; then
        echo "[skip] $name (SKIP_N=$SKIP_N)"
        continue
    fi
    if [ -n "$ONLY_EXP" ] && [ "$ONLY_EXP" != "$name" ]; then
        continue
    fi

    mode="${parts[1]}"
    extra=("${parts[@]:2}")

    run_experiment "$name" "$mode" "${extra[@]}"
done

# --- Resumen final ----------------------------------------------------------

log_header "RESUMEN — todos los experimentos finalizados"
for entry in "${EXPS[@]}"; do
    IFS='|' read -ra parts <<< "$entry"
    name="${parts[0]}"
    summary="$RESULT_DIR/$name/summary.txt"
    if [ -f "$summary" ]; then
        echo ""
        echo "── $name ──"
        grep -E "(eval_perplexity|best_metric_value|eval_loss_mlm_standard|eval_loss_mlm_scanpath|eval_loss_fixprops)" "$summary" | head -10
    else
        echo ""
        echo "── $name ──   (sin summary.txt — entrenamiento no finalizado)"
    fi
done

# --- Paso final: comparación cross-experiment ------------------------------

log_header "[step final] Comparación cross-experiment"
echo "Cargando los 4 mejores modelos, descartando sp_encoder y fixprop_head,"
echo "y evaluando sobre $DATA_DIR/final_eval.json con el mismo seed de masking."
echo ""

# Solo corremos la comparación si al menos 2 experimentos terminaron
completed=()
for entry in "${EXPS[@]}"; do
    IFS='|' read -ra parts <<< "$entry"
    name="${parts[0]}"
    if [ -f "$RESULT_DIR/$name/model.safetensors" ]; then
        completed+=("$name")
    fi
done

if [ ${#completed[@]} -ge 2 ]; then
    python evaluate_final.py \
        --eval_file   "$DATA_DIR/final_eval.json" \
        --result_dir  "$RESULT_DIR" \
        --experiments "${completed[@]}" \
        --model_name  "$MODEL_NAME" \
        --batch_size  "$EVAL_BATCH_SIZE" \
        --seed        "$SEED" \
        2>&1 | tee "$LOG_DIR/final_comparison.log"
    echo ""
    echo "Resultados de comparación final:"
    [ -f "$RESULT_DIR/final_comparison.txt" ] && cat "$RESULT_DIR/final_comparison.txt"
else
    echo "[skip] Solo ${#completed[@]} experimentos completados, "
    echo "       se necesitan >=2 para hacer la comparación."
fi

echo ""
echo "FIN — $(date '+%Y-%m-%d %H:%M:%S')"
echo "Checkpoints:       $RESULT_DIR/<exp>/"
echo "Curvas por exp:    $RESULT_DIR/<exp>/training_curves.png"
echo "Datos de loss:     $RESULT_DIR/<exp>/curves.json"
echo "Comparación final: $RESULT_DIR/final_comparison.{json,png,txt}"
