"""Cross-experiment comparison: load each best checkpoint con sus ramas
entrenadas activas y evaluar sobre el shared final eval set.

Cada modelo se carga con SU arquitectura entrenada:
  - exp1 (baseline): mode=0, solo encoder + MLM head.
  - exp2 (scanpath): mode=1, con sp_encoder activo.
  - exp3/4 (fixprops): mode=2, con sp_encoder + fixprop_head activos.

El dataset siempre provee fixation_token_pos + fixprops (los tiene en el JSON);
los modos 1/2 los usan, el modo 0 los ignora. Resultado: cada modelo evalúa
exactamente como fue entrenado, y `eval_loss` refleja la loss compuesta real
de cada arquitectura (incluyendo componentes de scanpath/fixprops si aplican).

Same masking seed for all → all models see exactly the same [MASK] / random /
unchanged in the same positions.

Output:
  result/final_comparison.json   — métricas por experimento
  result/final_comparison.png    — bar chart comparativo
  result/final_comparison.txt    — tabla legible
"""
import json
import logging
import os
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import safetensors.torch
import torch
from transformers import AutoConfig, AutoTokenizer, TrainingArguments

from gaze_mlm.data import ScanpathMLMCollator, ScanpathMLMDataset
from gaze_mlm.data.dataset import ALL_FIXPROP_MEASURES
from gaze_mlm.model import get_gaze_model_class
from gaze_mlm.training import GazeMLMTrainer
from gaze_mlm.utils import set_seed

logger = logging.getLogger(__name__)


def _detect_mode_from_checkpoint(exp_dir: str) -> int:
    """Inspecciona model.safetensors y retorna el mode (0/1/2) inferido.

    - Si tiene pesos de fixprop_head → mode 2.
    - Si tiene sp_encoder pero no fixprop_head → mode 1.
    - Si no tiene ninguno → mode 0.
    """
    path = os.path.join(exp_dir, "model.safetensors")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} no existe")
    with safetensors.torch.safe_open(path, framework="pt") as f:
        keys = set(f.keys())
    has_sp = any(k.startswith("sp_encoder.") for k in keys)
    has_fp = any(k.startswith("fixprop_head.") for k in keys)
    if has_fp:
        return 2
    if has_sp:
        return 1
    return 0


def load_with_full_modules(
    exp_dir: str,
    model_name: str,
):
    """Carga el checkpoint detectando automáticamente el mode entrenado.

    A diferencia de la versión antigua `load_as_baseline` (que forzaba mode=0
    y descartaba las ramas extra), esta versión activa las ramas que el
    checkpoint tiene entrenadas, así la evaluación incluye TODOS los
    componentes que el modelo aprendió. La clase gaze (RoBERTa/DeBERTa) se
    resuelve por el model_type del config.json del propio checkpoint.
    """
    mode = _detect_mode_from_checkpoint(exp_dir)
    logger.info(f"  detected mode={mode} from checkpoint {exp_dir}")
    config = AutoConfig.from_pretrained(exp_dir)
    model_cls = get_gaze_model_class(exp_dir)
    model = model_cls.from_pretrained(
        exp_dir,
        config=config,
        mode=mode,
        torch_dtype=torch.float32,
    )
    # Las ramas extra (sp_encoder, fixprop_head) se attachean según mode.
    # `from_pretrained` no las construye automáticamente — hay que llamarlas
    # explícitamente y después cargar sus pesos desde el safetensors.
    state = None
    if mode >= 1 and getattr(model, "sp_encoder", None) is None:
        model.add_scanpath_module()
        state = state or safetensors.torch.load_file(
            os.path.join(exp_dir, "model.safetensors")
        )
        sp_state = {k.replace("sp_encoder.", "", 1): v
                    for k, v in state.items() if k.startswith("sp_encoder.")}
        if sp_state:
            model.sp_encoder.load_state_dict(sp_state)
    if mode >= 2 and getattr(model, "fixprop_head", None) is None:
        state = state or safetensors.torch.load_file(
            os.path.join(exp_dir, "model.safetensors")
        )
        fp_state = {k.replace("fixprop_head.", "", 1): v
                    for k, v in state.items() if k.startswith("fixprop_head.")}
        # Inferir K (num_fixprops) de la última capa del MLP guardado: el
        # default es 4, pero exp4 usa 11. Sin esto, add_fixprop_head() arma
        # K=4 y el load_state_dict falla por size mismatch (11 vs 4).
        last_w = next((v for k, v in fp_state.items() if k.endswith(".weight")
                       and v.ndim == 2 and v.shape[1] == 256), None)
        if last_w is not None:
            model.num_fixprops = int(last_w.shape[0])
            # fixprop_weights se creó en __init__ con el num_fixprops default
            # (4); hay que re-alinearlo a K o el loop de la loss indexa fuera
            # de rango (k>=4 con weights de largo 4).
            model.fixprop_weights = tuple(1.0 for _ in range(model.num_fixprops))
        model.add_fixprop_head()
        if fp_state:
            model.fixprop_head.load_state_dict(fp_state)
    model.mode = mode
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
    """Evalúa un modelo (cargado con TODAS sus ramas entrenadas) sobre el eval file.

    El dataset siempre carga fixation_token_pos y fixprops (el JSON los tiene).
    Para modo 0 esos inputs se ignoran; para modo 1/2 se usan activamente.
    Métricas reportadas:
      - eval_loss = loss compuesta (suma ponderada de los componentes ACTIVOS).
      - eval_loss_mlm_standard, eval_loss_mlm_scanpath, eval_loss_fixprops:
        componentes individuales.
      - eval_perplexity = exp(eval_loss_mlm_standard).
    """
    # RoBERTa (byte-level BPE) exige add_prefix_space=True para tokenizar con
    # is_split_into_words=True (lo usa ScanpathMLMDataset).
    tok_kwargs = {}
    if AutoConfig.from_pretrained(model_name).model_type in (
        "roberta", "gpt2", "bart"
    ):
        tok_kwargs["add_prefix_space"] = True
    tokenizer = AutoTokenizer.from_pretrained(model_name, **tok_kwargs)

    model = load_with_full_modules(exp_dir, model_name)
    model.eval()

    # El dataset debe proveer EXACTAMENTE tantos canales de fixprops como el
    # modelo entrenó (model.num_fixprops): exp4 usó las 11, el resto 4. Si no
    # matchean, la rama fixprops indexa fuera de rango en eval. Para mode 0/1
    # los fixprops se ignoran, así que cualquier lista válida sirve.
    K = getattr(model, "num_fixprops", 4)
    fixprops_used = ALL_FIXPROP_MEASURES if K == len(ALL_FIXPROP_MEASURES) \
        else ("FFD", "TFD", "FC", "RR")
    ds = ScanpathMLMDataset(
        data_path=eval_file,
        tokenizer=tokenizer,
        max_seq_length=max_seq_length,
        max_scanpath_length=max_scanpath_length,
        fixprops_used=fixprops_used,
    )
    collator = ScanpathMLMCollator(
        tokenizer=tokenizer, mlm_probability=mlm_probability
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    args = TrainingArguments(
        output_dir="/tmp/final_eval_" + os.path.basename(exp_dir),
        per_device_eval_batch_size=batch_size,
        bf16=use_bf16,
        fp16=torch.cuda.is_available() and not use_bf16,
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

    # Re-seed antes de evaluar → masking determinístico e idéntico entre experimentos.
    set_seed(seed)
    metrics = trainer.evaluate()
    metrics["samples"] = len(ds)
    return metrics


def _plot_comparison(
    ranked: dict,
    informational: dict,
    output_path: str,
    eval_file: str,
) -> None:
    """Bar chart con experimentos rankeados; los informacionales aparecen
    en otro color y NO se cuentan al elegir el mejor."""
    names = list(ranked.keys()) + list(informational.keys())
    losses = [ranked[n]["eval_loss"] for n in ranked] + \
             [informational[n]["eval_loss"] for n in informational]
    perps = [ranked[n]["eval_perplexity"] for n in ranked] + \
            [informational[n]["eval_perplexity"] for n in informational]
    colors_loss = (["steelblue"] * len(ranked)) + (["lightgray"] * len(informational))
    colors_perp = (["seagreen"] * len(ranked)) + (["lightgray"] * len(informational))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    bars1 = ax1.bar(names, losses, color=colors_loss)
    ax1.set_ylabel("MLM Loss")
    ax1.set_title("MLM Loss (menor = mejor)")
    ax1.grid(True, alpha=0.3, axis="y")
    plt.setp(ax1.get_xticklabels(), rotation=30, ha="right")
    for bar, v in zip(bars1, losses):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                 f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    bars2 = ax2.bar(names, perps, color=colors_perp)
    ax2.set_ylabel("Perplexity")
    ax2.set_title("Perplexity (menor = mejor)")
    ax2.grid(True, alpha=0.3, axis="y")
    plt.setp(ax2.get_xticklabels(), rotation=30, ha="right")
    for bar, v in zip(bars2, perps):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                 f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    suptitle = (
        f"Comparación final sobre {os.path.basename(eval_file)} "
        f"(modelos despojados de scanpath + fixprops)"
    )
    if informational:
        suptitle += "\n[gris = informativo, no entra al ranking — ver tabla]"
    fig.suptitle(suptitle)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _write_table(
    ranked: dict,
    informational: dict,
    output_path: str,
    eval_file: str,
    seed: int,
):
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write(" Comparación final — MLM loss de modelos baseline (sin extras)\n")
        f.write("=" * 80 + "\n")
        f.write(f" Eval file: {eval_file}\n")
        f.write(f" Seed: {seed}\n\n")

        header = f"{'Experiment':<25} {'loss':>10} {'perplexity':>14} {'samples':>10}\n"
        f.write(header)
        f.write("-" * 80 + "\n")

        if ranked:
            best_exp = min(ranked.keys(), key=lambda e: ranked[e]["eval_loss"])
            for exp, m in sorted(ranked.items(),
                                 key=lambda kv: kv[1]["eval_loss"]):
                mark = "  ← best" if exp == best_exp else ""
                f.write(f"{exp:<25} {m['eval_loss']:>10.4f} "
                        f"{m['eval_perplexity']:>14.2f} {m['samples']:>10}{mark}\n")
        else:
            f.write("  (no hay experimentos comparables — ranking vacío)\n")
        f.write("-" * 80 + "\n")

        if informational:
            f.write("\n")
            f.write("── Informativos (NO entran al ranking) ──\n")
            f.write("  Estos modelos se entrenaron sobre datos distintos al resto;\n")
            f.write("  su perplexity sobre este eval set se reporta solo como referencia.\n\n")
            f.write(header)
            f.write("-" * 80 + "\n")
            for exp, m in sorted(informational.items(),
                                 key=lambda kv: kv[1]["eval_loss"]):
                f.write(f"{exp:<25} {m['eval_loss']:>10.4f} "
                        f"{m['eval_perplexity']:>14.2f} {m['samples']:>10}\n")
            f.write("-" * 80 + "\n")

            # Δ-perplexity vs baseline: el baseline NO vio estos textos en training,
            # así que su perplexity sobre final_eval mide la capacidad "lexical pura"
            # de mDeBERTa-v3-base + MLM en español. Los modelos rankeados SÍ vieron
            # estos textos en training (split estratificado). Si su perplexity es
            # MENOR que la del baseline, hay señal de que la supervisión gaze + el
            # entrenamiento extra agregan algo más allá de la memorización léxica;
            # si es MAYOR o similar, no podemos descartar que sea solo memorización.
            # Interpretación con cuidado: la prueba honesta de generalización está
            # en el linear probing de InterTASS / XNLI-es (módulo downstream).
            if ranked and len(informational) == 1:
                base_name, base_m = next(iter(informational.items()))
                f.write("\n")
                f.write(f"── Δ vs {base_name} (referencia plain-text, textos disjuntos) ──\n")
                f.write(
                    "  Δloss negativo = modelo MEJOR que el baseline en este eval set.\n"
                    "  No prueba generalización: la prueba real está en InterTASS / XNLI-es.\n\n"
                )
                f.write(f"{'Experiment':<25} {'Δloss':>10} {'Δppl':>14}  {'ratio (rank/base)':>20}\n")
                f.write("-" * 80 + "\n")
                for exp, m in sorted(ranked.items(),
                                     key=lambda kv: kv[1]["eval_loss"]):
                    dloss = m["eval_loss"] - base_m["eval_loss"]
                    dppl = m["eval_perplexity"] - base_m["eval_perplexity"]
                    ratio = m["eval_perplexity"] / base_m["eval_perplexity"]
                    f.write(f"{exp:<25} {dloss:>+10.4f} {dppl:>+14.2f}  {ratio:>20.4f}\n")
                f.write("-" * 80 + "\n")


def run_final_comparison(
    eval_file: str,
    result_dir: str,
    experiments: list,
    model_name: str = "xlm-roberta-base",
    batch_size: int = 32,
    seed: int = 42,
    informational: Optional[list] = None,
) -> dict:
    """Evalúa cada experimento y emite final_comparison.{json,png,txt}.

    Args:
        experiments: experimentos que SE COMPARAN entre sí (definen el ranking).
        informational: experimentos que SE EVALUAN sobre el mismo eval_file
            pero NO entran al ranking (se reportan como referencia, separados
            en el plot y en la tabla). Útil para `exp1_baseline`, que usa un
            pipeline de datos distinto y no es directamente comparable.
    """
    informational = list(informational or [])
    overlap = set(experiments) & set(informational)
    if overlap:
        raise ValueError(f"experimentos en ambas listas: {overlap}")

    if not os.path.exists(eval_file):
        raise FileNotFoundError(
            f"{eval_file} no existe. Correr primero "
            f"`python scripts/prepare_final_eval.py`."
        )

    logger.info(f"Final eval set: {eval_file}")
    logger.info(f"Ranked experiments: {experiments}")
    if informational:
        logger.info(f"Informational (no rank): {informational}")

    def _evaluate_list(names: list) -> dict:
        out = {}
        for exp in names:
            exp_path = os.path.join(result_dir, exp)
            checkpoint = os.path.join(exp_path, "model.safetensors")
            if not os.path.exists(checkpoint):
                logger.warning(f"  [skip] {exp}: no hay model.safetensors en {exp_path}")
                continue
            logger.info(f"Evaluating {exp} (strip scanpath + fixprops)...")
            metrics = evaluate_one(
                exp_dir=exp_path,
                eval_file=eval_file,
                model_name=model_name,
                batch_size=batch_size,
                seed=seed,
            )
            out[exp] = metrics
            logger.info(
                f"  {exp}: "
                f"eval_loss={metrics['eval_loss']:.4f}  "
                f"eval_perplexity={metrics['eval_perplexity']:.2f}"
            )
        return out

    ranked = _evaluate_list(experiments)
    info = _evaluate_list(informational)

    if not ranked and not info:
        logger.error("Ningún experimento evaluado — no se generan outputs.")
        return {}

    os.makedirs(result_dir, exist_ok=True)

    json_path = os.path.join(result_dir, "final_comparison.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "eval_file": eval_file,
                "seed": seed,
                "results": ranked,
                "informational": info,
            },
            f, indent=2,
        )
    logger.info(f"Saved {json_path}")

    plot_path = os.path.join(result_dir, "final_comparison.png")
    _plot_comparison(ranked, info, plot_path, eval_file)
    logger.info(f"Saved {plot_path}")

    txt_path = os.path.join(result_dir, "final_comparison.txt")
    _write_table(ranked, info, txt_path, eval_file, seed)
    logger.info(f"Saved {txt_path}")

    return {"results": ranked, "informational": info}
