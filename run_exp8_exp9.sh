#!/usr/bin/env bash
# ============================================================================
# exp8 / exp9 (dic. 2026): exp3 con otra cabeza de medidas de fijación.
#
#   exp8_fixprops4_linear  cabeza 768 → 4, sin capas ocultas
#   exp9_fixprops4_mlp64   cabeza 768 → 64 → 4 (GELU + dropout 0.1)
#
# Todo lo demás es la configuración de exp3 tal como figura en
# checkpoints/exp3_fixprops_4_v3/summary.txt (λ 1.0/0.5/0.5, 4 épocas, batch
# 4×8, lr 2e-5, fp16, seed 42, eval cada 500 pasos sobre val y train, FFD TFD
# FC RR). Como en exp1–exp7, se guardan los pesos del ÚLTIMO paso
# (--load_best_model_at_end False --save_strategy no).
#
# Después corre las cinco evaluaciones con los mismos parámetros que para los
# otros modelos, en directorios propios (*_exp89), sin tocar los anteriores:
#   1. perplexity          → sale del entrenamiento (summary.txt)
#   2. benchmark (5 tareas) → result_benchmark_exp89/
#   3. probing por capa     → result_probing_exp89/ (más una variante en escala log)
#   4. sample efficiency    → result_efficiency_exp89/
#   5. cross-lingual        → result_crosslingual_exp89/
# Controles de reproducción: exp3 re-entrenado hasta el paso 500 (compara su
# primera evaluación con la de mayo), benchmark y probing de exp3, y
# cross-lingual de exp1 y exp3, para comprobar que el código actual da sus
# valores publicados.
#
# Uso (desde la raíz del repo, en la máquina con GPU):
#   nohup ./run_exp8_exp9.sh > logs/exp89_master.log 2>&1 &
#   echo $! > logs/exp89_master.pid
#
# Variables opcionales:
#   PYTHON      intérprete           (default .venv/bin/python)
#   TRAIN_FILE  train de 86 100 ventanas / 18 cuentos (default data/train.json)
#   EXP1_CKPT   checkpoint de exp1   (default checkpoints/exp1_baseline_v3_50ep)
#   EXP3_CKPT   checkpoint de exp3   (default checkpoints/exp3_fixprops_4_v3)
#
# Es idempotente: cada paso se saltea si su salida ya existe, así que se
# puede relanzar si se corta.
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"

PYTHON=${PYTHON:-.venv/bin/python}
TRAIN_FILE=${TRAIN_FILE:-data/train.json}
EXP1_CKPT=${EXP1_CKPT:-checkpoints/exp1_baseline_v3_50ep}
EXP3_CKPT=${EXP3_CKPT:-checkpoints/exp3_fixprops_4_v3}
export GAZE_BASE_MODEL=microsoft/mdeberta-v3-base
mkdir -p logs

log() { echo "[$(date '+%F %T')] $*"; }

# ── 0. Chequeos previos ─────────────────────────────────────────────────────
log "Chequeos previos"
"$PYTHON" - "$TRAIN_FILE" <<'EOF'
import gzip, json, sys
import torch
assert torch.cuda.is_available(), "No hay CUDA: este script necesita GPU."
print(f"GPU: {torch.cuda.get_device_name(0)}")

def load(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        d = json.load(f)
    return d["samples"] if isinstance(d, dict) else d

tr, va, te = load(sys.argv[1]), load("data/val.json"), load("data/test.json")
t_tr = {s["text_name"] for s in tr}
t_va = {s["text_name"] for s in va}
t_te = {s["text_name"] for s in te}
print(f"train {len(tr)} ({len(t_tr)} cuentos) | val {len(va)} {sorted(t_va)} | test {len(te)} {sorted(t_te)}")
assert len(tr) == 86100 and len(t_tr) == 18, "train no es el de exp3 (86 100 ventanas, 18 cuentos)"
assert len(va) == 6262 and len(te) == 6582, "val/test no son los de exp3"
assert not (t_tr & (t_va | t_te)), "hay cuentos de val/test dentro de train"
print("datos OK")
EOF
[ -f "$EXP3_CKPT/curves.json" ] || { echo "Falta $EXP3_CKPT/curves.json"; exit 1; }

# ── 1. Entrenamiento ────────────────────────────────────────────────────────
# train <arch> <output_dir> [flags extra]
train() {
    local arch=$1 out=$2
    shift 2
    if [ -f "$out/summary.txt" ]; then
        log "Entrenamiento $out ya existe, se saltea"
        return
    fi
    log "Entrenando $out (cabeza $arch)"
    "$PYTHON" scripts/train.py "$@" \
        --model_name microsoft/mdeberta-v3-base \
        --train_file "$TRAIN_FILE" --val_file data/val.json --test_file data/test.json \
        --max_seq_length 128 --max_scanpath_length 200 --mlm_probability 0.15 \
        --mode 2 --gru_dropout 0.1 \
        --lambda_mlm_standard 1.0 --lambda_scanpath 0.5 --lambda_fixprops 0.5 \
        --freeze_encoder_warmup_epochs 0 \
        --num_epochs 4 --batch_size 4 --eval_batch_size 8 --gradient_accumulation_steps 8 \
        --learning_rate 2e-5 --weight_decay 0.01 --warmup_ratio 0.1 \
        --bf16 False --fp16 True --seed 42 \
        --logging_steps 50 --logging_strategy epoch \
        --eval_strategy steps --eval_steps 500 \
        --save_strategy no --save_steps 500 --load_best_model_at_end False \
        --early_stopping_patience 0 --log_train_eval True --probe_selection False \
        --fixprops_used FFD TFD FC RR --normalize_fixprops True \
        --fixprop_head_arch "$arch" \
        --output_dir "$out" \
        > "logs/train_$(basename "$out").log" 2>&1
    log "Listo $out"
}
# 1a. Control de reproducción: exp3 tal cual hasta el paso 500 (primera evaluación).
#     Si la pérdida coincide con la de su curves.json, el código, los datos y la
#     secuencia aleatoria (orden de datos y máscaras) son los de exp3.
train mlp result/_control_exp3_paso500 --stop_after_step 500
"$PYTHON" - "$EXP3_CKPT/curves.json" result/_control_exp3_paso500/curves.json <<'PYEOF' | tee logs/control_exp3_paso500.txt
import json, sys
a, b = (json.load(open(f)) for f in sys.argv[1:3])
print("Control exp3 paso 500 (publicado vs re-corrido):")
for k in ("val", "train", "eval_mlm_std", "eval_mlm_sp", "eval_fixprops"):
    x, y = a[k][0], b[k][0]
    print(f"  {k:14} época {x[0]:.4f}: {x[1]:.4f} vs {y[1]:.4f}  Δ {y[1] - x[1]:+.4f}")
PYEOF

train linear result/exp8_fixprops4_linear
train mlp64  result/exp9_fixprops4_mlp64

for d in "$EXP1_CKPT" "$EXP3_CKPT"; do
    [ -f "$d/model.safetensors" ] || { echo "Falta $d/model.safetensors"; exit 1; }
done

# ── 2. Benchmark downstream (5 tareas, encoder congelado) ───────────────────
log "Benchmark"
"$PYTHON" scripts/run_benchmark_all_exps.py \
    --output_dir result_benchmark_exp89 \
    --extra_models "exp3_control:$EXP3_CKPT" \
    --only_models exp8_fixprops4_linear exp9_fixprops4_mlp64 exp3_control \
    > logs/benchmark_exp89.log 2>&1

# ── 3. Probing de tiempo de lectura por capa ────────────────────────────────
log "Probing"
"$PYTHON" scripts/probing_reading_time.py \
    --checkpoints_dir result \
    --models exp8_fixprops4_linear exp9_fixprops4_mlp64 \
    --use_split both --output_dir result_probing_exp89 \
    > logs/probing_exp89.log 2>&1
"$PYTHON" scripts/probing_reading_time.py \
    --checkpoints_dir "$(dirname "$EXP3_CKPT")" --models "$(basename "$EXP3_CKPT")" \
    --use_split both --output_dir result_probing_exp89/control_exp3 \
    > logs/probing_exp89_control.log 2>&1
# Variante adicional (no está en la tesis): targets en escala sign·log1p, la
# que optimiza la rama de medidas. Con el modelo de partida y exp3 como referencia.
"$PYTHON" scripts/probing_reading_time.py \
    --checkpoints_dir result \
    --models exp8_fixprops4_linear exp9_fixprops4_mlp64 \
    --use_split both --target_transform signlog1p \
    --output_dir result_probing_exp89/escala_log \
    > logs/probing_exp89_log.log 2>&1
"$PYTHON" scripts/probing_reading_time.py \
    --checkpoints_dir "$(dirname "$EXP3_CKPT")" --models "$(basename "$EXP3_CKPT")" \
    --base_model microsoft/mdeberta-v3-base \
    --use_split both --target_transform signlog1p \
    --output_dir result_probing_exp89/escala_log_referencias \
    > logs/probing_exp89_log_ref.log 2>&1

# ── 4. Sample efficiency ────────────────────────────────────────────────────
log "Sample efficiency"
"$PYTHON" scripts/_run_efficiency_exp89.py --output_dir result_efficiency_exp89 \
    > logs/efficiency_exp89.log 2>&1

# ── 5. Cross-lingual (referencia exp1, como en la tesis) ────────────────────
log "Cross-lingual"
"$PYTHON" scripts/evaluate_crosslingual.py \
    --output_dir result_crosslingual_exp89 \
    --models "exp1_baseline:$EXP1_CKPT" "exp3_fixprops_4:$EXP3_CKPT" \
             exp8_fixprops4_linear:result/exp8_fixprops4_linear \
             exp9_fixprops4_mlp64:result/exp9_fixprops4_mlp64 \
    --reference exp1_baseline \
    > logs/crosslingual_exp89.log 2>&1

# ── 6. Paquete con los resultados (sin pesos de modelos) ────────────────────
log "Empaquetando resultados"
tar czf exp89_resultados.tar.gz \
    --exclude='*.safetensors' --exclude='*.pt' --exclude='*.bin' \
    result/exp8_fixprops4_linear result/exp9_fixprops4_mlp64 \
    result_benchmark_exp89 result_probing_exp89 result_efficiency_exp89 \
    result_crosslingual_exp89 \
    result/_control_exp3_paso500/curves.json result/_control_exp3_paso500/summary.txt \
    logs/train__control_exp3_paso500.log logs/control_exp3_paso500.txt \
    logs/train_exp8_fixprops4_linear.log logs/train_exp9_fixprops4_mlp64.log \
    logs/benchmark_exp89.log logs/probing_exp89.log logs/probing_exp89_control.log \
    logs/probing_exp89_log.log logs/probing_exp89_log_ref.log \
    logs/efficiency_exp89.log logs/crosslingual_exp89.log
log "Terminado: exp89_resultados.tar.gz"
