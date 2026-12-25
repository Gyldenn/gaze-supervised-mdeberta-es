#!/bin/bash
# ============================================================================
# Script master para correr los 7 experimentos del estudio — v4 (RoBERTa).
#
# Cambios v4 respecto a v3 (mDeBERTa):
#   - Backbone: xlm-roberta-base (XLM-R: MLM genuino, multilingüe — conserva
#     el experimento cross-lingual).
#     mDeBERTa-v3 es RTD/ELECTRA: sin cabeza MLM real ni [MASK] en
#     pre-training → loss MLM no interpretable + NaNs (resultados_sprint.md §6).
#   - Selección de best model por LINEAR PROBE downstream (InterTASS, encoder
#     congelado + LogisticRegression 5-fold) en lugar de loss MLM. La loss MLM
#     es mal proxy: minimizara premia overfit al corpus literario y olvido
#     catastrófico (NER/STS).
#   - Evals INTRA-EPOCH (eval_steps) + pocos epochs + early stopping por probe.
#   - bf16 en lugar de fp16 (overflows/NaN intermitentes en v3).
#   - Salidas en result_roberta/ y logs_roberta/ — NO pisa los checkpoints
#     mDeBERTa de result/.
#
# Experimentos (misma familia que v3):
#   exp1_baseline           — mode 0: MLM puro (sin scanpath, sin fixprops)
#   exp2_scanpath           — mode 1: MLM + scanpath GRU
#   exp3_fixprops_4         — mode 2: + fixprops (FFD, TFD, FC, RR)
#   exp4_fixprops_11        — mode 2: + fixprops (las 11)
#   exp5_balanced_loss      — mode 1: 0.1·L_mlm + 1.0·L_scanpath + freeze warmup 1ep
#   exp6_fixprops4_balanced — mode 2: balanced + freeze warmup 1ep + fixprops_4
#   exp7_random_scanpath    — mode 1: control con scanpaths RANDOM
#
# Cada experimento:
#   - Guarda el MEJOR modelo (best probe accuracy) en $RESULT_DIR/<exp>/
#   - Registra losses + probe score por eval (curves.json, training_curves.png)
#   - Escribe summary.txt con config + métricas finales
#
# Uso:
#   chmod +x run_all_experiments.sh
#   nohup ./run_all_experiments.sh > logs_roberta/master.log 2>&1 &
#   echo "PID: $!" > logs_roberta/master.pid
#   tail -f logs_roberta/master.log
#
# Variables de entorno sobrescribibles:
#   DATA_DIR        — carpeta de datos   (default: data)
#   RESULT_DIR      — carpeta de salida  (default: result_roberta)
#   LOG_DIR         — carpeta de logs    (default: logs_roberta)
#   MODEL_NAME      — default: xlm-roberta-base
#   BATCH_SIZE      — default: 8 (con grad_accum 8 → batch efectivo 64)
#   SEED            — default: 42
#   SKIP_N          — saltar los primeros N experimentos (default: 0)
#   ONLY_EXP        — correr solo uno: "exp1_baseline" | "exp2_..." etc.
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Python del venv del proyecto (cae al `python3` del sistema si no existe)
PYTHON="${PYTHON:-$SCRIPT_DIR/.venv/bin/python}"
[ -x "$PYTHON" ] || PYTHON="python3"

DATA_DIR="${DATA_DIR:-data}"
RESULT_DIR="${RESULT_DIR:-result_roberta}"
LOG_DIR="${LOG_DIR:-logs_roberta}"
MODEL_NAME="${MODEL_NAME:-xlm-roberta-base}"
BATCH_SIZE="${BATCH_SIZE:-8}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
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

    "$PYTHON" scripts/train.py \
        --train_file     "$DATA_DIR/train.json" \
        --val_file       "$DATA_DIR/val.json" \
        --test_file      "$DATA_DIR/test.json" \
        --output_dir     "$out_dir" \
        --model_name     "$MODEL_NAME" \
        --mode           "$mode" \
        --batch_size     "$BATCH_SIZE" \
        --eval_batch_size "$EVAL_BATCH_SIZE" \
        --seed           "$SEED" \
        --bf16           True \
        --fp16           False \
        --probe_selection True \
        --probe_data_file "$DATA_DIR/probe_intertass.json" \
        --logging_steps  50 \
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
"$PYTHON" scripts/prepare_final_eval.py \
    --source   "$DATA_DIR/test.json" \
    --output   "$DATA_DIR/final_eval.json" \
    --n_samples 1000 \
    --seed     12345

# --- Paso 0.5: generar el split por archivo del baseline -------------------

log_header "[step 0.5] Generando $DATA_DIR/baseline_text_split.json"
TEXTS_DIR="${TEXTS_DIR:-../corpus_raw/texts}"
"$PYTHON" scripts/build_baseline_data.py \
    --texts_dir                  "$TEXTS_DIR" \
    --output                     "$DATA_DIR/baseline_text_split.json" \
    --align_with_scanpath_split  "$DATA_DIR/text_split.json"

# --- Paso 0.6: datos random para exp7 (idempotente) -------------------------

if [ ! -f "$DATA_DIR/train_random.json" ]; then
    log_header "[step 0.6] Generando datos random para exp7"
    "$PYTHON" scripts/build_random_scanpath_data.py --data_dir "$DATA_DIR"
fi

# --- Paso 0.7: probe set para selección de best model (idempotente) --------

if [ ! -f "$DATA_DIR/probe_intertass.json" ]; then
    log_header "[step 0.7] Generando $DATA_DIR/probe_intertass.json"
    "$PYTHON" scripts/build_probe_data.py \
        --output "$DATA_DIR/probe_intertass.json" \
        --n_samples 2000
fi

log_header "MASTER SCRIPT v4 (RoBERTa + probe selection) — 7 experimentos"
echo "Host:        $(hostname)"
echo "DATA_DIR:    $DATA_DIR"
echo "RESULT_DIR:  $RESULT_DIR"
echo "MODEL_NAME:  $MODEL_NAME"
echo "BATCH_SIZE:  $BATCH_SIZE"
echo "SEED:        $SEED"
echo "PYTHON:      $PYTHON"
"$PYTHON" -c "import torch; print(f'CUDA:        {torch.cuda.is_available()} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"n/a\"})'); print(f'bf16:        {torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False}')" || true

# --- Definición de los experimentos ----------------------------------------
# Cada experimento: nombre, mode, args extra.
#
# Protocolo v4 unificado (modes 1/2): 2 epochs (3 para balanced con freeze
# warmup), batch 8 × grad_accum 8 = 64 efectivo → ~1345 steps/epoch sobre
# 86k samples. Evals intra-epoch cada 250 steps (~5/epoch): cada eval mide
# val loss + PROBE accuracy y guarda checkpoint solo si el probe mejora.
# Early stopping patience=6 evals (~1.1 epoch sin mejora del probe).
#
# exp1_baseline: dataset chico (chunks de texto plano) → eval por epoch,
# 30 epochs máx, mismo criterio probe.

declare -a EXPS=(
    "exp1_baseline|0|--baseline|--baseline_split|$DATA_DIR/baseline_text_split.json|--num_epochs|30|--gradient_accumulation_steps|4|--eval_strategy|epoch|--save_strategy|epoch|--early_stopping_patience|5"
    "exp2_scanpath|1|--num_epochs|2|--gradient_accumulation_steps|8|--eval_strategy|steps|--save_strategy|steps|--eval_steps|250|--save_steps|250|--early_stopping_patience|6"
    "exp3_fixprops_4|2|--fixprops_used|FFD|TFD|FC|RR|--num_epochs|2|--gradient_accumulation_steps|8|--eval_strategy|steps|--save_strategy|steps|--eval_steps|250|--save_steps|250|--early_stopping_patience|6"
    "exp4_fixprops_11|2|--fixprops_used|FFD|SFD|FPRT|RPD|TFD|RRT|SPRT|FC|RC|LS|RR|--num_epochs|2|--gradient_accumulation_steps|8|--eval_strategy|steps|--save_strategy|steps|--eval_steps|250|--save_steps|250|--early_stopping_patience|6"
    # balanced: freeze warmup consume 1 epoch entero → 3 epochs (1 frozen + 2)
    "exp5_balanced_loss|1|--lambda_mlm_standard|0.1|--lambda_scanpath|1.0|--freeze_encoder_warmup_epochs|1|--num_epochs|3|--gradient_accumulation_steps|8|--eval_strategy|steps|--save_strategy|steps|--eval_steps|250|--save_steps|250|--early_stopping_patience|6"
    "exp6_fixprops4_balanced|2|--fixprops_used|FFD|TFD|FC|RR|--lambda_mlm_standard|0.1|--lambda_scanpath|1.0|--lambda_fixprops|1.0|--freeze_encoder_warmup_epochs|1|--num_epochs|3|--gradient_accumulation_steps|8|--eval_strategy|steps|--save_strategy|steps|--eval_steps|250|--save_steps|250|--early_stopping_patience|6"
    # exp7: control con scanpaths random (requiere step 0.6).
    "exp7_random_scanpath|1|--train_file|$DATA_DIR/train_random.json|--val_file|$DATA_DIR/val_random.json|--test_file|$DATA_DIR/test_random.json|--num_epochs|2|--gradient_accumulation_steps|8|--eval_strategy|steps|--save_strategy|steps|--eval_steps|250|--save_steps|250|--early_stopping_patience|6"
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
        grep -E "(probe_score|eval_perplexity|best_metric|eval_loss_mlm_standard|eval_loss_mlm_scanpath|eval_loss_fixprops)" "$summary" | head -10
    else
        echo ""
        echo "── $name ──   (sin summary.txt — entrenamiento no finalizado)"
    fi
done

# --- Paso final: comparación cross-experiment ------------------------------

log_header "[step final] Comparación cross-experiment"
echo "Eval set compartido: $DATA_DIR/final_eval.json   Seed: $SEED"
echo ""

ranked=()
informational=()
for entry in "${EXPS[@]}"; do
    IFS='|' read -ra parts <<< "$entry"
    name="${parts[0]}"
    if [ ! -f "$RESULT_DIR/$name/model.safetensors" ]; then
        continue
    fi
    if [ "$name" = "exp1_baseline" ]; then
        informational+=("$name")
    else
        ranked+=("$name")
    fi
done

if [ ${#ranked[@]} -ge 2 ] || [ ${#informational[@]} -ge 1 ]; then
    cmd=("$PYTHON" scripts/evaluate_final.py
        --eval_file   "$DATA_DIR/final_eval.json"
        --result_dir  "$RESULT_DIR"
        --model_name  "$MODEL_NAME"
        --batch_size  "$EVAL_BATCH_SIZE"
        --seed        "$SEED")
    if [ ${#ranked[@]} -gt 0 ]; then
        cmd+=(--experiments "${ranked[@]}")
    fi
    if [ ${#informational[@]} -gt 0 ]; then
        cmd+=(--informational "${informational[@]}")
    fi
    "${cmd[@]}" 2>&1 | tee "$LOG_DIR/final_comparison.log"
    echo ""
    echo "Resultados de comparación final:"
    [ -f "$RESULT_DIR/final_comparison.txt" ] && cat "$RESULT_DIR/final_comparison.txt"
else
    echo "[skip] No hay suficientes experimentos completos para comparar."
fi

echo ""
echo "FIN — $(date '+%Y-%m-%d %H:%M:%S')"
echo "Checkpoints:       $RESULT_DIR/<exp>/"
echo "Curvas por exp:    $RESULT_DIR/<exp>/training_curves.png"
echo "Datos de loss:     $RESULT_DIR/<exp>/curves.json"
echo "Comparación final: $RESULT_DIR/final_comparison.{json,png,txt}"
