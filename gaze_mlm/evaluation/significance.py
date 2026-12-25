"""Tests estadísticos para comparar modelos sobre la misma tarea downstream.

Diseño:
- Asumimos que cada (modelo, task) guarda `predictions.json` con:
    {"y_true": [...], "predictions": [...], "per_sample_score": [...]}
  donde `per_sample_score` es un escalar por ejemplo (típicamente:
  correct=1/0 para clasificación, error absoluto para regresión).
- `paired_bootstrap` compara A vs B sobre los mismos índices del test set.
- `cohens_d` mide tamaño del efecto sobre la distribución de per_sample_score.

Por qué pareado y no independiente: A y B se evalúan sobre el mismo test
set, así que los errores están correlacionados. Tratar las muestras como
independientes infla la varianza y oculta diferencias reales.

Referencias:
- Cohen (1988). Statistical Power Analysis for the Behavioral Sciences.
- Koehn (2004). Statistical Significance Tests for Machine Translation.
"""
from typing import Callable, Optional

import numpy as np


def _to_arr(x):
    return np.asarray(x)


def paired_bootstrap(
    y_true,
    pred_A,
    pred_B,
    metric_fn: Callable,
    n_iter: int = 10_000,
    seed: int = 42,
    alternative: str = "greater",
) -> dict:
    """Bootstrap pareado: ¿es A significativamente mejor que B?

    Args:
        y_true: gold labels, shape (N,)
        pred_A: predicciones del modelo A, shape (N,)
        pred_B: predicciones del modelo B, shape (N,)
        metric_fn: función `metric_fn(y_true, pred) -> float` (mayor = mejor)
        n_iter: número de resamples
        seed: semilla
        alternative: "greater" (A > B), "less" (A < B), "two-sided"

    Returns:
        dict con:
          - delta_observed: metric(A) - metric(B)
          - p_value: P(Δ_resampleado contradice la hipótesis | observado)
          - ci_95: intervalo de confianza 95% del Δ
          - n: tamaño de la muestra
    """
    y_true = _to_arr(y_true)
    pred_A = _to_arr(pred_A)
    pred_B = _to_arr(pred_B)
    n = len(y_true)
    assert len(pred_A) == n and len(pred_B) == n, "lengths must match"

    rng = np.random.default_rng(seed)
    delta_obs = metric_fn(y_true, pred_A) - metric_fn(y_true, pred_B)

    deltas = np.empty(n_iter, dtype=np.float64)
    for i in range(n_iter):
        idx = rng.integers(0, n, size=n)
        deltas[i] = metric_fn(y_true[idx], pred_A[idx]) - metric_fn(y_true[idx], pred_B[idx])

    if alternative == "greater":
        p = float((deltas <= 0).mean())
    elif alternative == "less":
        p = float((deltas >= 0).mean())
    elif alternative == "two-sided":
        p = float((np.abs(deltas) >= abs(delta_obs)).mean())
    else:
        raise ValueError(f"alternative={alternative!r}")

    ci_low, ci_high = (float(v) for v in np.percentile(deltas, [2.5, 97.5]))

    return {
        "delta_observed": float(delta_obs),
        "p_value": p,
        "ci_95": (ci_low, ci_high),
        "n": int(n),
        "n_iter": int(n_iter),
        "alternative": alternative,
    }


def cohens_d(scores_A, scores_B) -> dict:
    """Cohen's d (tamaño del efecto).

    d = (mean_A - mean_B) / pooled_std

    pooled_std = sqrt((var_A + var_B) / 2)

    Interpretación canónica:
        |d| ≈ 0.2  → small
        |d| ≈ 0.5  → medium
        |d| ≈ 0.8  → large

    Args:
        scores_A, scores_B: arrays de score per-sample (e.g. correct=1/0, error abs).
            NO promediados. Ambos sobre el MISMO test set en el mismo orden.
    """
    a = np.asarray(scores_A, dtype=np.float64)
    b = np.asarray(scores_B, dtype=np.float64)
    mean_a, mean_b = float(a.mean()), float(b.mean())
    var_a = float(a.var(ddof=1)) if len(a) > 1 else 0.0
    var_b = float(b.var(ddof=1)) if len(b) > 1 else 0.0
    pooled = float(np.sqrt((var_a + var_b) / 2)) if (var_a + var_b) > 0 else 0.0
    d = (mean_a - mean_b) / pooled if pooled > 0 else 0.0
    if abs(d) < 0.2:
        label = "negligible"
    elif abs(d) < 0.5:
        label = "small"
    elif abs(d) < 0.8:
        label = "medium"
    else:
        label = "large"
    return {
        "cohens_d": float(d),
        "interpretation": label,
        "mean_A": mean_a,
        "mean_B": mean_b,
        "pooled_std": pooled,
        "n_A": int(len(a)),
        "n_B": int(len(b)),
    }


# ── Helpers de scoring per-sample ──────────────────────────────────────

def per_sample_correct(y_true, preds) -> np.ndarray:
    """1 si la predicción coincide con el gold, 0 si no. Para clasificación."""
    return (np.asarray(preds) == np.asarray(y_true)).astype(np.float64)


def per_sample_squared_error(y_true, preds) -> np.ndarray:
    """(y - ŷ)² por sample. Para regresión. Notar: menor es mejor."""
    return (np.asarray(preds) - np.asarray(y_true)) ** 2


def per_sample_abs_error(y_true, preds) -> np.ndarray:
    """|y - ŷ| por sample. Para regresión."""
    return np.abs(np.asarray(preds) - np.asarray(y_true))


# ── Bulk comparison helper ─────────────────────────────────────────────

def compare_models(
    predictions_by_model: dict,
    reference_alias: str,
    metric_fn: Callable,
    per_sample_score_fn: Callable,
    n_iter: int = 10_000,
    seed: int = 42,
) -> dict:
    """Comparativa A vs reference, donde A varía sobre predictions_by_model.

    predictions_by_model: {alias: {"y_true": [...], "predictions": [...]}}
    reference_alias: clave del baseline.
    metric_fn: para bootstrap, (y_true, preds) -> float (greater is better).
    per_sample_score_fn: para Cohen's d, (y_true, preds) -> np.array per sample.
    """
    if reference_alias not in predictions_by_model:
        raise KeyError(f"reference_alias {reference_alias!r} not found")

    ref = predictions_by_model[reference_alias]
    y_true_ref = ref["y_true"]
    pred_ref = ref["predictions"]
    scores_ref = per_sample_score_fn(y_true_ref, pred_ref)

    out = {}
    for alias, m in predictions_by_model.items():
        if alias == reference_alias:
            continue
        y_true = m["y_true"]
        pred = m["predictions"]
        assert list(y_true) == list(y_true_ref), (
            f"{alias} y_true distinto al de {reference_alias}; "
            f"deben ser el mismo test set en el mismo orden")

        boot = paired_bootstrap(
            y_true_ref, pred, pred_ref, metric_fn=metric_fn,
            n_iter=n_iter, seed=seed, alternative="greater",
        )
        scores = per_sample_score_fn(y_true, pred)
        d = cohens_d(scores, scores_ref)
        out[alias] = {"vs": reference_alias, "bootstrap": boot, "cohens_d": d}
    return out
