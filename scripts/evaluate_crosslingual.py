"""Cross-lingual MLM perplexity eval.

Para cada modelo fine-tuned en español, evaluamos MLM perplexity estándar
(masking 15% random, sin scanpaths) sobre textos en varios idiomas. Si los
modelos gaze-aware muestran ganancias también en idiomas no-españoles,
sugiere que el prior cognitivo es universal (no específico al léxico
español).

Dataset: `Babelscape/wikineural` provee splits parquet por idioma (val_es,
val_en, val_de, val_fr, val_it, val_nl, val_pl, val_pt, val_ru). Tomamos
N oraciones por idioma, reconstituimos texto plano y corremos MLM.

Output:
  result_crosslingual/
    {model_alias}/results.json
    comparison.json   # tabla modelo × idioma
    comparison.png    # heatmap divergente Δppl vs la referencia

────────────────────────────────────────────────────────────────────────────
NOTA sobre la referencia (por qué NO se usa mDeBERTa-v3-base crudo):

mDeBERTa-v3-base se pre-entrena con RTD (replaced-token-detection, estilo
ELECTRA), NO con MLM. El checkpoint publicado es el *discriminador*; su
encoder nunca aprendió a reconstruir tokens enmascarados. El `lm_head` que
trae el checkpoint pertenece al *generator* (otro encoder, y un embedding
compartido E vía Gradient-Disentangled Embedding Sharing), no al
discriminador que cargamos acá. Resultado: la MLM loss del base crudo da
~20 nats (PEOR que random = ln(vocab) ≈ 12.4) → perplexity 10⁸-10⁹. Ese era
el "artefacto" reportado; no es un bug de carga del head sino una propiedad
del modelo. Verificado: proyectar el head contra E (`_weight`) en vez de
contra el embedding del discriminador (`weight`) tampoco lo arregla.

Por eso la referencia por defecto es `exp1_baseline` (mDeBERTa fine-tuned con
MLM estándar sin gaze): tiene un `cls.lm_head` realmente entrenado y comparte
arquitectura/path de carga con los modelos gaze-aware → comparación válida.
El base crudo solo se incluye con --include_base y queda marcado como inválido.
────────────────────────────────────────────────────────────────────────────
"""
import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoConfig, AutoTokenizer,
    DataCollatorForLanguageModeling,
)
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gaze_mlm.model import get_gaze_model_class

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


DEFAULT_LANGUAGES = ("es", "en", "de", "fr", "it", "nl", "pt", "pl", "ru")
BASE_MODEL = "microsoft/mdeberta-v3-base"


def load_text_per_language(lang: str, n_samples: int, seed: int = 42):
    """Carga val_{lang} de Wikineural; devuelve list[str] (oraciones)."""
    try:
        ds = load_dataset("Babelscape/wikineural", split=f"val_{lang}")
    except Exception as e:
        logger.warning(f"  cannot load val_{lang}: {e}")
        return []
    ds = ds.shuffle(seed=seed).select(range(min(n_samples, len(ds))))
    return [" ".join(s["tokens"]) for s in ds]


def evaluate_mlm_perplexity(
    model_dir: str, tokenizer, texts, device: str, batch_size: int = 16,
    max_length: int = 128, mlm_probability: float = 0.15, seed: int = 42,
) -> dict:
    """Calcula MLM loss promedio + perplexity sobre la lista de texts.

    Solo evalúa checkpoints nuestros vía GazeSupervisedMLMDeberta(mode=0),
    que usan cls.lm_head (entrenado durante el fine-tuning MLM). El base crudo
    mDeBERTa-v3-base NO es evaluable como MLM (ver nota en el docstring del
    módulo): se rechaza explícitamente.
    """
    if model_dir == BASE_MODEL:
        raise ValueError(
            "mDeBERTa-v3-base no puede usarse como referencia MLM: pre-entrenado "
            "con RTD, sin MLM head coherente con su encoder (loss > random, "
            "ppl 10⁸-10⁹). Usá exp1_baseline como referencia."
        )
    # Config + clase gaze del propio checkpoint (RoBERTa o mDeBERTa).
    # mode=0 ignora sp_encoder/fixprop_head (no se cargan).
    config = AutoConfig.from_pretrained(model_dir)
    model = get_gaze_model_class(model_dir).from_pretrained(
        model_dir, config=config, mode=0, torch_dtype=torch.float32,
    ).to(device)
    model.eval()
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=True, mlm_probability=mlm_probability,
        seed=seed,
    )

    enc = tokenizer(texts, truncation=True, max_length=max_length,
                    padding=False, return_special_tokens_mask=True)
    samples = [{k: enc[k][i] for k in enc} for i in range(len(texts))]
    loader = DataLoader(samples, batch_size=batch_size,
                        collate_fn=collator, shuffle=False)

    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()
                     if k in ("input_ids", "attention_mask", "token_type_ids", "labels")}
            out = model(**batch)
            # Loss de HF es mean over masked tokens (no por sample);
            # multiplicamos por #masked para sumar correctamente.
            n_masked = int((batch["labels"] != -100).sum().item())
            if n_masked == 0:
                continue
            total_loss += float(out.loss.item()) * n_masked
            total_tokens += n_masked

    avg_loss = total_loss / max(total_tokens, 1)
    ppl = math.exp(min(avg_loss, 50))  # guardar contra overflow
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return {
        "mlm_loss": float(avg_loss), "perplexity": float(ppl),
        "n_masked_tokens": total_tokens, "n_samples": len(texts),
    }


def run_crosslingual_eval(
    output_dir: str, models, languages, n_samples_per_lang: int = 500,
    device: str = None, batch_size: int = 16, seed: int = 42,
    reference: str = "exp1_baseline",
) -> dict:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(output_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    # Precargamos los textos UNA vez por idioma (mismos para todos los modelos)
    texts_by_lang = {}
    for lang in languages:
        ts = load_text_per_language(lang, n_samples_per_lang, seed=seed)
        if not ts:
            continue
        texts_by_lang[lang] = ts
        logger.info(f"  {lang}: {len(ts)} sentences")

    results: dict = {}
    for alias, model_dir in models:
        model_out_dir = os.path.join(output_dir, alias)
        os.makedirs(model_out_dir, exist_ok=True)
        out_path = os.path.join(model_out_dir, "results.json")
        if os.path.isfile(out_path):
            logger.info(f"  [skip] {alias} ya tiene results.json")
            with open(out_path) as f:
                results[alias] = json.load(f)
            continue

        if model_dir != BASE_MODEL and not os.path.isdir(model_dir):
            logger.warning(f"  [skip] {alias}: model_dir {model_dir} no existe")
            continue

        logger.info(f"━━ {alias} ━━")
        per_lang = {}
        for lang, ts in texts_by_lang.items():
            try:
                r = evaluate_mlm_perplexity(
                    model_dir, tokenizer, ts, device=device,
                    batch_size=batch_size, seed=seed,
                )
                per_lang[lang] = r
                logger.info(f"  {lang}: ppl={r['perplexity']:.2f}  "
                            f"loss={r['mlm_loss']:.4f}")
            except Exception as e:
                logger.error(f"  {lang} FAILED: {type(e).__name__}: {e}")
                continue
        results[alias] = per_lang
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(per_lang, f, indent=2)

    if reference not in results:
        logger.warning(
            f"  referencia '{reference}' no está entre los modelos evaluados "
            f"({list(results)}); el heatmap mostrará ppl absoluta, no Δ."
        )

    summary_path = os.path.join(output_dir, "comparison.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"results": results, "reference": reference,
                   "n_samples_per_lang": n_samples_per_lang},
                  f, indent=2)
    logger.info(f"saved {summary_path}")

    _plot_heatmap(results, languages,
                  os.path.join(output_dir, "comparison.png"),
                  reference=reference)
    return results


def _plot_heatmap(results: dict, languages, output_path: str,
                  reference: str = "exp1_baseline"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Construir matriz model × lang con Δ vs referencia
    aliases = list(results.keys())
    if not aliases:
        return
    base_alias = reference
    base_ppl = results.get(base_alias, {})

    mat = np.full((len(aliases), len(languages)), np.nan, dtype=np.float64)
    for i, a in enumerate(aliases):
        for j, l in enumerate(languages):
            r = results.get(a, {}).get(l)
            if r is None:
                continue
            if base_ppl and l in base_ppl:
                # Δ vs base (negativo = mejor que base)
                mat[i, j] = r["perplexity"] - base_ppl[l]["perplexity"]
            else:
                mat[i, j] = r["perplexity"]

    fig, ax = plt.subplots(figsize=(max(6, len(languages)),
                                     max(4, 0.5 * len(aliases))))
    abs_max = np.nanmax(np.abs(mat)) if np.isfinite(mat).any() else 1.0
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r",
                   vmin=-abs_max, vmax=abs_max)
    ax.set_xticks(range(len(languages))); ax.set_xticklabels(languages)
    ax.set_yticks(range(len(aliases))); ax.set_yticklabels(aliases)
    for i in range(len(aliases)):
        for j in range(len(languages)):
            v = mat[i, j]
            if np.isnan(v):
                ax.text(j, i, "—", ha="center", va="center", color="black")
            else:
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center",
                        color="black", fontsize=9)
    fig.colorbar(im, ax=ax, label=f"Δ perplexity vs {base_alias} "
                                  "(neg = mejor)")
    ax.set_title(f"Cross-lingual MLM perplexity — Δ vs {base_alias}")
    plt.tight_layout()
    plt.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"saved {output_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output_dir", default="result_crosslingual")
    ap.add_argument("--checkpoints_dir", default="checkpoints",
                    help="Directorio con subdirs por modelo. "
                         "Si no existe, usar --models alias:path explícito.")
    ap.add_argument("--models", nargs="+", default=None,
                    help="Lista 'alias:path'. Si no, descubre desde checkpoints_dir.")
    ap.add_argument("--languages", nargs="+", default=list(DEFAULT_LANGUAGES))
    ap.add_argument("--n_samples_per_lang", type=int, default=500)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reference", default="exp1_baseline",
                    help="Alias del modelo usado como referencia para el Δ del "
                         "heatmap. Default: exp1_baseline (MLM fine-tune sin gaze).")
    ap.add_argument("--include_base", action="store_true",
                    help="Incluir mDeBERTa-v3-base crudo. NO recomendado: su MLM "
                         "perplexity es inválida (pre-entrenado con RTD, no MLM). "
                         "Si se setea, igual será rechazado al evaluar.")
    args = ap.parse_args()

    if args.models:
        models = []
        for m in args.models:
            if ":" in m:
                a, p = m.split(":", 1)
                models.append((a, p))
            else:
                models.append((m, m))
    else:
        ck = Path(args.checkpoints_dir)
        if not ck.is_dir():
            raise SystemExit(f"checkpoints_dir {ck} no existe")
        models = [(p.name, str(p)) for p in sorted(ck.iterdir()) if p.is_dir()]

    if args.include_base:
        logger.warning(
            "--include_base: mDeBERTa-v3-base crudo no es evaluable como MLM "
            "(RTD, sin head coherente). Se intentará y será rechazado por modelo."
        )
        models.insert(0, ("mdeberta_base_original", BASE_MODEL))

    run_crosslingual_eval(
        output_dir=args.output_dir, models=models,
        languages=args.languages, n_samples_per_lang=args.n_samples_per_lang,
        batch_size=args.batch_size, seed=args.seed,
        reference=args.reference,
    )


if __name__ == "__main__":
    main()
