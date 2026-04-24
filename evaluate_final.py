"""Comparación cross-experiment: carga cada mejor checkpoint, descarta los
módulos extra (scanpath encoder, fixprops head) y evalúa el MLM loss
estándar sobre el set de evaluación final compartido.

Los 4 modelos se convierten a "bare mDeBERTa + MLM head" antes de evaluar,
así la comparación es fair y equivalente a usar los modelos en una tarea
downstream estándar donde los módulos de gaze ya no están disponibles.

Mismo seed de masking para todos → todos ven exactamente los mismos
[MASK] / random / unchanged en los mismos lugares.

Salida:
  result/final_comparison.json   — métricas por experimento
  result/final_comparison.png    — bar chart comparativo
  result/final_comparison.txt    — tabla legible
"""
import argparse
import json
import logging
import os
import sys
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoConfig, AutoTokenizer, TrainingArguments

from dataset import ScanpathMLMCollator, ScanpathMLMDataset
from model import GazeSupervisedMLMDeberta
from trainer import GazeMLMTrainer
from utils import set_seed

logger = logging.getLogger(__name__)


def load_as_baseline(
    exp_dir: str,
    model_name: str,
) -> GazeSupervisedMLMDeberta:
    """Carga el mejor checkpoint y descarta scanpath + fixprops heads.

    HF Trainer's load_best_model_at_end guarda los mejores pesos en
    `exp_dir/model.safetensors`. Al cargar con mode=0 e ignorar los
    submodules extra, obtenemos un modelo equivalente a un mDeBERTa
    entrenado con MLM estándar, pero con los pesos conformados por
    la supervisión adicional (scanpath/fixprops) durante el training.
    """
    config = AutoConfig.from_pretrained(model_name)
    model = GazeSupervisedMLMDeberta.from_pretrained(
        exp_dir,
        config=config,
        mode=0,
        torch_dtype=torch.float32,
    )
    # Aunque el checkpoint tenga sp_encoder/fixprop_head, al no llamar
    # add_scanpath_module ni add_fixprop_head esos keys quedan como
    # unexpected y no se cargan (HF los ignora). Forzamos None por claridad.
    model.sp_encoder = None
    model.fixprop_head = None
    model.mode = 0
    return model


def evaluate_one(
    exp_dir: str,
    eval_file: str,
    model_name: str,
    batch_size: int = 32,
    seed: int = 42,
    max_seq_length: int = 128,
    max_scanpath_length: int = 200,
    mlm_probability: float = 0.15,
) -> dict:
    """Evalúa un modelo (cargado como baseline) sobre el eval file.

    El dataset igual carga fixation_token_pos y fixprops (el JSON los
    tiene), pero como el modelo está en mode=0 esos inputs se ignoran.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = load_as_baseline(exp_dir, model_name)
    model.eval()

    ds = ScanpathMLMDataset(
        data_path=eval_file,
        tokenizer=tokenizer,
        max_seq_length=max_seq_length,
        max_scanpath_length=max_scanpath_length,
        # El valor exacto no importa para mode=0; necesita ser válido para
        # que el dataset no rompa.
        fixprops_used=("FFD", "TFD", "FC", "RR"),
    )
    collator = ScanpathMLMCollator(
        tokenizer=tokenizer, mlm_probability=mlm_probability
    )

    args = TrainingArguments(
        output_dir="/tmp/final_eval_" + os.path.basename(exp_dir),
        per_device_eval_batch_size=batch_size,
        fp16=torch.cuda.is_available(),
        report_to="none",
        remove_unused_columns=False,
        seed=seed,
    )
    trainer = GazeMLMTrainer(
        model=model,
        args=args,
        eval_dataset=ds,
        processing_class=tokenizer,
        data_collator=collator,
    )

    # Re-seed justo antes de evaluar para que el masking random del collator
    # sea determinístico e idéntico entre los 4 experimentos.
    set_seed(seed)
    metrics = trainer.evaluate()
    metrics["samples"] = len(ds)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_file", default="data/final_eval.json")
    parser.add_argument("--result_dir", default="result")
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=["exp1_baseline", "exp2_scanpath",
                 "exp3_fixprops_4", "exp4_fixprops_11"],
    )
    parser.add_argument("--model_name", default="microsoft/mdeberta-v3-base")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
        level=logging.INFO,
    )

    if not os.path.exists(args.eval_file):
        raise FileNotFoundError(
            f"{args.eval_file} no existe. Correr primero "
            f"`python prepare_final_eval.py`."
        )

    logger.info(f"Final eval set: {args.eval_file}")
    logger.info(f"Experiments to compare: {args.experiments}")

    results = {}
    for exp in args.experiments:
        exp_path = os.path.join(args.result_dir, exp)
        checkpoint = os.path.join(exp_path, "model.safetensors")
        if not os.path.exists(checkpoint):
            logger.warning(f"  [skip] {exp}: no hay model.safetensors en {exp_path}")
            continue

        logger.info(f"Evaluating {exp} (strip scanpath + fixprops)...")
        metrics = evaluate_one(
            exp_dir=exp_path,
            eval_file=args.eval_file,
            model_name=args.model_name,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        results[exp] = metrics
        logger.info(
            f"  {exp}: "
            f"eval_loss={metrics['eval_loss']:.4f}  "
            f"eval_perplexity={metrics['eval_perplexity']:.2f}"
        )

    if not results:
        logger.error("Ningún experimento evaluado — no se generan outputs.")
        return

    # ── Salida ──
    os.makedirs(args.result_dir, exist_ok=True)

    # 1) JSON completo
    json_path = os.path.join(args.result_dir, "final_comparison.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {"eval_file": args.eval_file, "seed": args.seed, "results": results},
            f, indent=2,
        )
    logger.info(f"Saved {json_path}")

    # 2) Plot comparativo
    plot_path = os.path.join(args.result_dir, "final_comparison.png")
    _plot_comparison(results, plot_path, args.eval_file)
    logger.info(f"Saved {plot_path}")

    # 3) Tabla legible
    txt_path = os.path.join(args.result_dir, "final_comparison.txt")
    _write_table(results, txt_path, args.eval_file, args.seed)
    logger.info(f"Saved {txt_path}")


def _plot_comparison(results: dict, output_path: str, eval_file: str) -> None:
    names = list(results.keys())
    losses = [results[n]["eval_loss"] for n in names]
    perps = [results[n]["eval_perplexity"] for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    bars1 = ax1.bar(names, losses, color="steelblue")
    ax1.set_ylabel("MLM Loss")
    ax1.set_title("MLM Loss (menor = mejor)")
    ax1.grid(True, alpha=0.3, axis="y")
    plt.setp(ax1.get_xticklabels(), rotation=30, ha="right")
    for bar, v in zip(bars1, losses):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                 f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    bars2 = ax2.bar(names, perps, color="seagreen")
    ax2.set_ylabel("Perplexity")
    ax2.set_title("Perplexity (menor = mejor)")
    ax2.grid(True, alpha=0.3, axis="y")
    plt.setp(ax2.get_xticklabels(), rotation=30, ha="right")
    for bar, v in zip(bars2, perps):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                 f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle(f"Comparación final sobre {os.path.basename(eval_file)} "
                 f"(modelos despojados de scanpath + fixprops)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _write_table(results: dict, output_path: str, eval_file: str, seed: int):
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write(" Comparación final — MLM loss de modelos baseline (sin extras)\n")
        f.write("=" * 80 + "\n")
        f.write(f" Eval file: {eval_file}\n")
        f.write(f" Seed: {seed}\n\n")

        header = f"{'Experiment':<25} {'loss':>10} {'perplexity':>14} {'samples':>10}\n"
        f.write(header)
        f.write("-" * 80 + "\n")

        best_exp = min(results.keys(), key=lambda e: results[e]["eval_loss"])
        for exp, m in sorted(results.items(),
                             key=lambda kv: kv[1]["eval_loss"]):
            mark = "  ← best" if exp == best_exp else ""
            f.write(f"{exp:<25} {m['eval_loss']:>10.4f} "
                    f"{m['eval_perplexity']:>14.2f} {m['samples']:>10}{mark}\n")

        f.write("-" * 80 + "\n")


if __name__ == "__main__":
    main()
