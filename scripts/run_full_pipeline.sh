#!/bin/bash
# ============================================================================
# Master pipeline — 5 pasos secuenciales después de exp7:
#   1. Probing capa-por-capa (reading-time regression)
#   2. Benchmark completo (todos los modelos × 7 tasks incl. XQuAD + NER)
#   3. Significance tests (paired bootstrap + Cohen's d sobre predictions)
#   4. Sample efficiency curves (3 modelos × 4 tasks × 6 pcts)
#   5. Cross-lingual MLM transfer (8 modelos × 9 idiomas)
#
# Cada paso es idempotente: si su marker .done existe, se skipea.
# Cada paso loggea a un archivo separado.
# ============================================================================
set -uo pipefail

cd /home/tomi/lauti/experimentos/gaze-supervise-espanol
PYTHON="$(pwd)/.venv/bin/python"

LOG_DIR="logs/full_pipeline_$(date +%Y%m%d_%H%M%S)"
MARK_DIR="$LOG_DIR/markers"
mkdir -p "$MARK_DIR"

echo "Master pipeline START $(date '+%Y-%m-%d %H:%M:%S')"
echo "LOG_DIR=$LOG_DIR"
echo "PYTHON=$PYTHON"
echo

step() {
    local name="$1" ; shift
    if [ -f "$MARK_DIR/$name.done" ]; then
        echo "[$(date '+%H:%M:%S')] [skip] $name (marker exists)"
        return 0
    fi
    echo "[$(date '+%H:%M:%S')] ▶ START: $name"
    t0=$(date +%s)
    set +e
    "$@" > "$LOG_DIR/$name.log" 2>&1
    rc=$?
    set -e
    dt=$(( $(date +%s) - t0 ))
    if [ $rc -eq 0 ]; then
        touch "$MARK_DIR/$name.done"
        echo "[$(date '+%H:%M:%S')] ✓ DONE: $name  (${dt}s)"
    else
        echo "[$(date '+%H:%M:%S')] ✗ FAIL: $name  (rc=$rc, ${dt}s) — ver $LOG_DIR/$name.log"
        echo "Last 20 lines of $LOG_DIR/$name.log:"
        tail -20 "$LOG_DIR/$name.log"
        # No cortamos toda la pipeline si UN paso falla — seguimos con el resto.
        # El usuario puede re-correr los pasos fallados borrando su marker.
    fi
}

# ──────────────────────────────────────────────────────────────────────────
# Step 1 — Probing capa-por-capa
# ──────────────────────────────────────────────────────────────────────────
step "01_probing" \
    "$PYTHON" scripts/probing_reading_time.py \
        --checkpoints_dir result \
        --models exp1_baseline exp2_scanpath exp3_fixprops_4 exp4_fixprops_11 \
                 exp5_balanced_loss exp6_fixprops4_balanced exp7_random_scanpath \
        --base_model microsoft/mdeberta-v3-base \
        --val_file data/val.json --test_file data/test.json \
        --output_dir result_probing --use_split both --device cuda

# ──────────────────────────────────────────────────────────────────────────
# Step 2 — Benchmark completo (re-run en directorio nuevo para producir
# predictions.json que necesita Step 3)
# ──────────────────────────────────────────────────────────────────────────
step "02_benchmark" \
    "$PYTHON" -c "
import logging, sys
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', datefmt='%H:%M:%S')
sys.path.insert(0, '.')
from gaze_mlm.benchmark.runner import run_benchmark, DEFAULT_TASKS
from gaze_mlm.benchmark.heads import BASE_MODEL_NAME
models = [
    ('mdeberta_original', BASE_MODEL_NAME),
    ('exp1_baseline', 'result/exp1_baseline'),
    ('exp2_scanpath', 'result/exp2_scanpath'),
    ('exp3_fixprops_4', 'result/exp3_fixprops_4'),
    ('exp4_fixprops_11', 'result/exp4_fixprops_11'),
    ('exp5_balanced_loss', 'result/exp5_balanced_loss'),
    ('exp6_fixprops4_balanced', 'result/exp6_fixprops4_balanced'),
    ('exp7_random_scanpath', 'result/exp7_random_scanpath'),
]
run_benchmark(output_dir='result_benchmark_v2', models=models, tasks=DEFAULT_TASKS)
"

# ──────────────────────────────────────────────────────────────────────────
# Step 3 — Significance tests sobre predictions.json del benchmark
# ──────────────────────────────────────────────────────────────────────────
step "03_significance" \
    "$PYTHON" scripts/run_significance_tests.py \
        --benchmark_dir result_benchmark_v2 \
        --reference exp1_baseline

# ──────────────────────────────────────────────────────────────────────────
# Step 4 — Sample efficiency (acotado a 3 modelos clave + 4 tasks)
# ──────────────────────────────────────────────────────────────────────────
step "04_sample_efficiency" \
    "$PYTHON" scripts/run_sample_efficiency.py \
        --output_dir result_efficiency \
        --tasks paws_x intertass wikineural_es xquad \
        --pcts 0.01 0.05 0.10 0.25 1.0

# ──────────────────────────────────────────────────────────────────────────
# Step 5 — Cross-lingual MLM transfer
# ──────────────────────────────────────────────────────────────────────────
step "05_crosslingual" \
    "$PYTHON" scripts/evaluate_crosslingual.py \
        --output_dir result_crosslingual \
        --checkpoints_dir result \
        --languages es en de fr it pt nl pl ru \
        --n_samples_per_lang 500

echo
echo "[$(date '+%Y-%m-%d %H:%M:%S')] === FULL PIPELINE FINISHED ==="
ls -la "$MARK_DIR/"
