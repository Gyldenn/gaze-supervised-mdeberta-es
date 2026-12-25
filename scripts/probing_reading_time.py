"""Probing: layer-wise reading-time regression (Wilcox et al. 2026).

Para cada checkpoint:
  1. Forward batch sobre ventanas únicas de val.json + test.json con
     output_hidden_states=True.
  2. Pooling de subtokens por palabra (mean).
  3. Ridge regression layer-by-layer × target (FFD, FPRT, TFD).
  4. MSE en 10-fold CV.

Output:
  result_probing/{model_alias}/results.json   # tabla layer × target
  result_probing/comparison.png                 # curves layer-vs-MSE
  result_probing/comparison.json                # all-models summary

El script asume que cada checkpoint es un directorio con config.json,
model.safetensors y tokenizer.json. Carga el encoder como DebertaV2Model
(via AutoModel) ignorando heads cls/sp_encoder/fixprop_head.

Nota sobre dedup:
  El val.json y test.json contienen múltiples samples por la misma "ventana"
  del texto (un sample por sujeto). Como el encoder produce el mismo
  embedding para la misma secuencia de palabras, deduplicamos por ventana
  para evitar N forward passes redundantes. Los targets sí varían por sujeto
  y se acumulan post-forward.
"""
import argparse
import json
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from transformers import AutoModel, AutoTokenizer

# Project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# Targets a predecir (índices en fixprop_measures canónico del corpus).
# FFD = First Fixation Duration (procesamiento léxico inicial)
# FPRT = First Pass Reading Time / Gaze Duration (reconocimiento + integración local)
# TFD = Total Fixation Duration (integración completa, incl. regresiones)
TARGETS = ("FFD", "FPRT", "TFD")


def load_eye_data(path: str):
    """Devuelve (samples, measure_order)."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and "samples" in raw:
        return raw["samples"], tuple(raw["fixprop_measures"])
    return raw, ("FFD", "SFD", "FPRT", "RPD", "TFD", "RRT",
                 "SPRT", "FC", "RC", "LS", "RR")


def group_windows(samples):
    """Agrupa samples por (text_name, window_start, window_end).

    Cada ventana tiene N sujetos. Para el encoder solo importa la lista de
    palabras (igual entre sujetos), por eso deduplicamos.
    """
    groups = defaultdict(list)
    for s in samples:
        key = (s.get("text_name"), s.get("window_start"),
               s.get("window_end"), tuple(s["original_words"]))
        groups[key].append(s)
    return groups


def encode_window_layers(
    tokenizer, model, words, device, max_length: int = 128,
):
    """Forward de una ventana → (13, num_words, 768) por capa.

    Pooling: mean de subtokens del mismo word_id.
    Devuelve None si la ventana no tiene contenido tokenizable.
    """
    enc = tokenizer(
        words, is_split_into_words=True, truncation=True,
        max_length=max_length, padding=False, return_tensors="pt",
    )
    word_ids = enc.word_ids(0)
    enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}

    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    hs = out.hidden_states  # tuple len 13, each (1, seq, 768)
    num_layers = len(hs)
    seq_len = hs[0].shape[1]
    H = hs[0].shape[-1]

    word_to_positions = defaultdict(list)
    for pos, wid in enumerate(word_ids):
        if wid is None:
            continue
        word_to_positions[wid].append(pos)

    if not word_to_positions:
        return None, None

    sorted_wids = sorted(word_to_positions.keys())
    n_words = len(sorted_wids)
    word_emb = np.zeros((num_layers, n_words, H), dtype=np.float32)
    for l in range(num_layers):
        layer_h = hs[l].squeeze(0).cpu().numpy()  # (seq, 768)
        for idx, wid in enumerate(sorted_wids):
            positions = word_to_positions[wid]
            word_emb[l, idx] = layer_h[positions].mean(axis=0)

    return word_emb, sorted_wids


def collect_features(
    samples_path: str, tokenizer, model, device,
    target_idx: dict, max_length: int = 128, max_windows: int = 0,
):
    """Para todas las ventanas únicas del archivo, devuelve:
       X: (num_layers, N_obs, hidden_size)  embeddings per word-observation
       Y: (N_obs, len(targets))             targets per word-observation
       N_obs: total subject×word observations

    Una "word observation" = (ventana, sujeto, word_idx). El embedding del
    LM no depende del sujeto; el target sí.
    """
    samples, measures = load_eye_data(samples_path)
    target_cols = [measures.index(t) for t in target_idx]

    groups = group_windows(samples)
    if max_windows > 0:
        items = list(groups.items())[:max_windows]
        groups = dict(items)
    logger.info(f"  {os.path.basename(samples_path)}: "
                f"{len(samples)} samples → {len(groups)} unique windows"
                + (f" [LIMITED]" if max_windows > 0 else ""))

    X_layers = None
    Y_rows = []
    n_obs = 0

    for w_idx, (key, sample_list) in enumerate(groups.items()):
        words = list(key[3])
        word_emb, sorted_wids = encode_window_layers(
            tokenizer, model, words, device, max_length=max_length,
        )
        if word_emb is None:
            continue
        num_layers, n_words, H = word_emb.shape
        if X_layers is None:
            # Inicializar lazy con el tamaño correcto
            X_layers = [list() for _ in range(num_layers)]

        # Para cada sujeto del grupo: agregar (embedding[word_idx], targets[word_idx])
        for s in sample_list:
            fp = np.asarray(s["fixprops"], dtype=np.float32)
            # Filtrar palabras con FFD=0 (no fijadas) → no target válido
            for w in sorted_wids:
                if w >= fp.shape[0]:
                    continue
                target_vec = fp[w, target_cols]
                # Drop si todos los target son 0 (no fixation)
                if np.all(target_vec == 0):
                    continue
                Y_rows.append(target_vec)
                for l in range(num_layers):
                    X_layers[l].append(word_emb[l, w])
                n_obs += 1

        if (w_idx + 1) % 50 == 0:
            logger.info(f"    [{w_idx+1}/{len(groups)} windows, "
                        f"{n_obs} word-obs acc.]")

    Y = np.stack(Y_rows, axis=0)  # (N_obs, T)
    X = np.stack([np.stack(xl, axis=0) for xl in X_layers], axis=0)  # (L, N, H)
    return X, Y


def probe_layer(X_layer: np.ndarray, y: np.ndarray, alpha: float = 1.0,
                n_folds: int = 10, seed: int = 42):
    """Ridge regression 10-fold CV. Devuelve mean MSE + std."""
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    mses = []
    for tr, te in kf.split(X_layer):
        # Con OpenBLAS multihilo el solver falla al azar (inf/NaN con entradas finitas;
        # al reintentar da el mismo valor que en float64, Δ relativo < 1e-6).
        for intento in range(20):
            try:
                clf = Ridge(alpha=alpha).fit(X_layer[tr], y[tr])
                break
            except ValueError:
                if intento == 19 or not np.isfinite(X_layer).all():
                    raise
                logger.warning(f"  Ridge falló (intento {intento + 1}); se reintenta")
        pred = clf.predict(X_layer[te])
        mses.append(float(((pred - y[te]) ** 2).mean()))
    return float(np.mean(mses)), float(np.std(mses))


def probe_model(
    checkpoint_dir: str, val_file: str, test_file: str,
    output_dir: str, device: str = "cpu", max_length: int = 128,
    alpha: float = 1.0, n_folds: int = 10, seed: int = 42,
    use_split: str = "test", max_windows: int = 0,
    target_transform: str = "none",
):
    """Procesa un único modelo.

    target_transform (agregado en dic. 2026, para exp8/exp9):
      "none":      targets en milisegundos crudos (protocolo de la tesis)
      "signlog1p": sign(y)·log1p(|y|), la escala que optimiza la rama fixprops

    use_split:
      "test": usa solo test.json (recomendado — held-out completo)
      "val":  usa solo val.json
      "both": concatena ambos
    """
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"━━━━━ Probing: {checkpoint_dir} ━━━━━")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = AutoModel.from_pretrained(checkpoint_dir).to(device).eval()

    paths = []
    if use_split in ("val", "both"):
        paths.append(val_file)
    if use_split in ("test", "both"):
        paths.append(test_file)

    Xs, Ys = [], []
    for p in paths:
        X_p, Y_p = collect_features(
            p, tokenizer, model, device,
            target_idx={t: i for i, t in enumerate(TARGETS)},
            max_length=max_length, max_windows=max_windows,
        )
        Xs.append(X_p)
        Ys.append(Y_p)

    X = np.concatenate(Xs, axis=1) if len(Xs) > 1 else Xs[0]  # (L, N_total, H)
    Y = np.concatenate(Ys, axis=0) if len(Ys) > 1 else Ys[0]  # (N_total, T)
    if target_transform == "signlog1p":
        Y = np.sign(Y) * np.log1p(np.abs(Y))
    elif target_transform != "none":
        raise ValueError(f"target_transform desconocido: {target_transform!r}")
    L = X.shape[0]
    logger.info(f"  total: {L} layers × {X.shape[1]} obs × {X.shape[2]} hidden | "
                f"targets {Y.shape}")

    # Liberar modelo (ahorrar memoria)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    results = {"checkpoint": checkpoint_dir, "use_split": use_split,
               "n_obs": int(X.shape[1]), "alpha": alpha, "n_folds": n_folds,
               "targets": list(TARGETS),
               "target_transform": target_transform,
               "target_var": {t: float(np.var(Y[:, ti])) for ti, t in enumerate(TARGETS)},
               "mse_by_layer": {t: [] for t in TARGETS},
               "std_by_layer": {t: [] for t in TARGETS}}

    for l in range(L):
        for ti, t in enumerate(TARGETS):
            mse, std = probe_layer(X[l], Y[:, ti], alpha=alpha,
                                   n_folds=n_folds, seed=seed)
            results["mse_by_layer"][t].append(mse)
            results["std_by_layer"][t].append(std)
        logger.info(f"  layer {l:2d}/{L-1}: " +
                    "  ".join(f"{t}={results['mse_by_layer'][t][-1]:.3f}"
                              for t in TARGETS))

    out_json = os.path.join(output_dir, "results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info(f"  → saved {out_json}")
    return results


def plot_comparison(all_results: dict, output_path: str):
    """all_results: {model_alias: results_dict}. Genera 3 paneles (1 por target)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(TARGETS), figsize=(5 * len(TARGETS), 4.5),
                              sharey=False)
    if len(TARGETS) == 1:
        axes = [axes]

    for ax, t in zip(axes, TARGETS):
        for alias, r in all_results.items():
            mse = r["mse_by_layer"][t]
            ax.plot(range(len(mse)), mse, marker="o", markersize=4,
                    linewidth=1.5, label=alias)
        ax.set_xlabel("Encoder layer")
        ax.set_ylabel("MSE (10-fold CV)")
        ax.set_title(f"Probing target: {t}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    fig.suptitle("Reading-time probing — Ridge regression layer-by-layer")
    plt.tight_layout()
    plt.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"saved comparison plot {output_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoints_dir", type=str, required=True,
                    help="Directorio que contiene subdirs, uno por modelo")
    ap.add_argument("--models", nargs="+", default=None,
                    help="Lista de subdirs a procesar (default: todos)")
    ap.add_argument("--val_file", type=str,
                    default="data/val.json")
    ap.add_argument("--test_file", type=str,
                    default="data/test.json")
    ap.add_argument("--output_dir", type=str, default="result_probing")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--use_split", choices=["val", "test", "both"], default="test")
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--alpha", type=float, default=1.0,
                    help="Ridge regularization. Mayor = más simple.")
    ap.add_argument("--n_folds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--base_model", type=str, default=None,
                    help="Si se pasa, también probea el modelo base no-fine-tuned "
                         "(p.ej. microsoft/mdeberta-v3-base) como referencia.")
    ap.add_argument("--target_transform", choices=["none", "signlog1p"], default="none",
                    help="Escala de los targets (default: ms crudos, como en la tesis).")
    ap.add_argument("--max_windows", type=int, default=0,
                    help="Si > 0, limita el número de ventanas por split (debug/test).")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    ck_dir = Path(args.checkpoints_dir)
    if not ck_dir.is_dir():
        raise SystemExit(f"checkpoints_dir not found: {ck_dir}")

    if args.models:
        model_dirs = [(m, str(ck_dir / m)) for m in args.models]
    else:
        model_dirs = [(p.name, str(p)) for p in ck_dir.iterdir() if p.is_dir()]
        model_dirs.sort()

    if args.base_model:
        model_dirs.insert(0, ("mdeberta_base_original", args.base_model))

    all_results = {}
    for alias, path in model_dirs:
        out = os.path.join(args.output_dir, alias)
        try:
            r = probe_model(
                checkpoint_dir=path, val_file=args.val_file, test_file=args.test_file,
                output_dir=out, device=args.device, max_length=args.max_length,
                alpha=args.alpha, n_folds=args.n_folds, seed=args.seed,
                use_split=args.use_split, max_windows=args.max_windows,
                target_transform=args.target_transform,
            )
            all_results[alias] = r
        except Exception as e:
            logger.error(f"FAILED {alias}: {type(e).__name__}: {e}")
            continue

    summary_path = os.path.join(args.output_dir, "comparison.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"saved {summary_path}")

    plot_path = os.path.join(args.output_dir, "comparison.png")
    plot_comparison(all_results, plot_path)


if __name__ == "__main__":
    main()
