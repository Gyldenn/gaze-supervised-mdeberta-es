#!/bin/bash
# ============================================================================
# Linear probing downstream — los 4 modelos × 2 tasks = 8 fine-tunings.
#
# Para cada (modelo, task):
#   - Carga el encoder ENTRENADO desde result/<exp>/ (FROZEN, no se modifica)
#   - Entrena solo una Linear(768, num_labels) random-init
#   - Guarda head.pt + metrics.json + summary.txt en
#     result_downstream/<exp>/<task>/
#
# Datasets exactos (según paper-baseline del repo):
#   - intertass:  parquet de iberbench/iberbench_all (4.797 filas), split
#                 estratificado 80/20 con seed=13.  3.837 train + 960 eval.
#   - xnli_es:    load_dataset("xnli","es"), splits oficiales train + validation.
#
# Configuraciones disponibles (variable CONFIG):
#   intermedio (default) — XNLI: 20k train / 2490 eval, InterTASS: 3837 / 960
#   low_resource_k1000   — XNLI:  1k train /  1k eval,  InterTASS: 1000 / 960
#   full                 — sin caps (XNLI completo = 392k train, lento)
#
# Variables de entorno:
#   CONFIG=intermedio|low_resource_k1000|full   (default: intermedio)
#   NUM_EPOCHS=5  BATCH_SIZE=64  LR=1e-3  SEED=13
# ============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-$SCRIPT_DIR/.venv/bin/python}"
RESULT_DIR="${RESULT_DIR:-result}"
OUTPUT_DIR="${OUTPUT_DIR:-result_downstream}"
LOG_DIR="${LOG_DIR:-logs}"
NUM_EPOCHS="${NUM_EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LR="${LR:-1e-3}"
SEED="${SEED:-13}"
CONFIG="${CONFIG:-intermedio}"
INTERTASS_CACHE="${INTERTASS_CACHE:-data/intertass_cache}"

# Caps por dataset según CONFIG (ver tabla del header)
case "$CONFIG" in
    intermedio)
        XNLI_TRAIN=20000;  XNLI_EVAL=2490
        TASS_TRAIN=3837;   TASS_EVAL=960
        ;;
    low_resource_k1000)
        XNLI_TRAIN=1000;   XNLI_EVAL=1000
        TASS_TRAIN=1000;   TASS_EVAL=960
        ;;
    full)
        XNLI_TRAIN="";     XNLI_EVAL=""
        TASS_TRAIN="";     TASS_EVAL=""
        ;;
    *)
        echo "[ERROR] CONFIG desconocida: $CONFIG"
        echo "  válidas: intermedio, low_resource_k1000, full"
        exit 1
        ;;
esac

mkdir -p "$OUTPUT_DIR" "$LOG_DIR" "$INTERTASS_CACHE"

EXPS=(exp1_baseline exp2_scanpath exp3_fixprops_4 exp4_fixprops_11)

log_header() {
    echo ""
    echo "================================================================"
    echo " $1"
    echo " $(date '+%Y-%m-%d %H:%M:%S')"
    echo "================================================================"
}

run_one() {
    local exp="$1"
    local task="$2"
    local base_dir="$RESULT_DIR/$exp"
    local out_dir="$OUTPUT_DIR/$exp/$task"
    local log_file="$LOG_DIR/downstream_${exp}_${task}.log"

    if [ ! -f "$base_dir/model.safetensors" ]; then
        echo "[skip] $exp/$task — no hay model.safetensors en $base_dir"
        return
    fi
    if [ -f "$out_dir/metrics.json" ]; then
        echo "[skip] $exp/$task — ya existe $out_dir/metrics.json"
        return
    fi

    # Caps por task
    local max_train max_eval
    if [ "$task" = "xnli_es" ]; then
        max_train="$XNLI_TRAIN" ; max_eval="$XNLI_EVAL"
    else
        max_train="$TASS_TRAIN" ; max_eval="$TASS_EVAL"
    fi

    log_header "[$exp / $task] iniciando"
    echo "  base:      $base_dir"
    echo "  out:       $out_dir"
    echo "  log:       $log_file"
    echo "  caps:      train=${max_train:-all}  eval=${max_eval:-all}"
    local t0=$(date +%s)

    # Construir args opcionales para los caps (si están vacíos, no se pasan)
    local extra=()
    [ -n "$max_train" ] && extra+=(--max_train_samples "$max_train")
    [ -n "$max_eval" ]  && extra+=(--max_eval_samples  "$max_eval")

    "$PYTHON" scripts/linear_probe.py \
        --base_model_dir       "$base_dir" \
        --task                 "$task" \
        --output_dir           "$out_dir" \
        --num_epochs           "$NUM_EPOCHS" \
        --batch_size           "$BATCH_SIZE" \
        --learning_rate        "$LR" \
        --seed                 "$SEED" \
        --intertass_cache_dir  "$INTERTASS_CACHE" \
        "${extra[@]}" \
        > "$log_file" 2>&1

    local rc=$?
    local dur=$(( $(date +%s) - t0 ))
    if [ $rc -eq 0 ]; then
        echo "[$exp/$task] OK  (${dur}s)"
        if [ -f "$out_dir/metrics.json" ]; then
            "$PYTHON" -c "
import json
m = json.load(open('$out_dir/metrics.json'))
print(f\"  accuracy={m.get('eval_accuracy', 0):.4f}  f1_macro={m.get('eval_f1_macro', 0):.4f}\")
"
        fi
    else
        echo "[$exp/$task] FAIL (exit $rc) — ver $log_file"
    fi
}

# ─── Pre-check ─────────────────────────────────────────────────────────
log_header "RUN_DOWNSTREAM — 4 modelos × 2 tasks = 8 linear probes"
echo "PYTHON:           $PYTHON"
echo "RESULT_DIR:       $RESULT_DIR"
echo "OUTPUT_DIR:       $OUTPUT_DIR"
echo "CONFIG:           $CONFIG"
echo "  XNLI caps:      train=${XNLI_TRAIN:-all}  eval=${XNLI_EVAL:-all}"
echo "  InterTASS caps: train=${TASS_TRAIN:-all}  eval=${TASS_EVAL:-all}"
echo "EPOCHS:           $NUM_EPOCHS"
echo "BATCH:            $BATCH_SIZE"
echo "LR:               $LR"
echo "SEED:             $SEED"
"$PYTHON" -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')" || true
"$PYTHON" -c "import datasets, sklearn; print('datasets+sklearn OK')" 2>&1 | tail -1

# ─── Loop ──────────────────────────────────────────────────────────────
TASKS=(intertass xnli_es)
for exp in "${EXPS[@]}"; do
    for task in "${TASKS[@]}"; do
        run_one "$exp" "$task"
    done
done

# ─── Comparación ──────────────────────────────────────────────────────
log_header "Generando comparison.{json,txt}"
"$PYTHON" - <<PY
import json, os
out_dir = "$OUTPUT_DIR"
exps = ["exp1_baseline","exp2_scanpath","exp3_fixprops_4","exp4_fixprops_11"]
tasks = ["intertass","xnli_es"]
results = {}
for exp in exps:
    results[exp] = {}
    for t in tasks:
        path = os.path.join(out_dir, exp, t, "metrics.json")
        if os.path.isfile(path):
            results[exp][t] = json.load(open(path))
with open(os.path.join(out_dir, "comparison.json"), "w") as f:
    json.dump(results, f, indent=2)

# tabla legible
lines = ["="*78,
         " Cross-experiment downstream comparison",
         "="*78, ""]
header = f"{'experiment':<22}"
for t in tasks:
    header += f" │ {t:<28}"
lines.append(header)
lines.append("-"*78)
for exp in exps:
    row = f"{exp:<22}"
    for t in tasks:
        m = results.get(exp, {}).get(t)
        if m:
            row += f" │ acc={m.get('eval_accuracy',0):.4f} f1m={m.get('eval_f1_macro',0):.4f}"
        else:
            row += f" │ {'(no resultados)':<28}"
    lines.append(row)
lines.append("="*78)
text = "\n".join(lines)
print(text)
with open(os.path.join(out_dir, "comparison.txt"), "w") as f:
    f.write(text + "\n")
PY

log_header "FIN — todos los downstream completados"
echo "Outputs:"
echo "  $OUTPUT_DIR/<exp>/<task>/  — heads + métricas por combinación"
echo "  $OUTPUT_DIR/comparison.txt — tabla cross-experiment"
