"""Read-bootstrap stability of raw-count-weighted categorical mixture clusters.

Draws are individually addressable: draw *i* is seeded from ``(seed, i)`` alone,
so it does not depend on how many draws ran before it. That makes a run
extendable -- an artifact holding 200 draws can be topped up to 500 by
computing only draws 200..499, and the result is identical to having asked for
500 in one go. It also makes a single suspect draw reproducible in isolation.
"""

from typing import Any

import numpy as np
import polars as pl

from geneweaver.experiment.mixture import fit_mixture_model

# EM iterations per refit. The historical value of 200 was hit often enough to
# matter: across the 2026-09-22 experiment 42 runs, ~1000 refits stopped at the
# cap rather than converging, which biases a support figure rather than just
# adding noise to it. Raising the cap costs time only on the fits that need it.
DEFAULT_MAX_ITER = 2000


def assign_sequences(sequences: list[str], fit: dict[str, Any]) -> np.ndarray:
    """Assign the same sequence universe from fitted posterior scores, not row order."""
    alphabet = fit["alphabet"]
    codes = np.array([[alphabet.index(base) for base in seq] for seq in sequences])
    emissions = np.asarray(fit["emissions"])
    score = np.broadcast_to(
        np.log(np.asarray(fit["pi"]) + 1e-300), (len(sequences), len(fit["pi"]))
    ).copy()
    for pos in range(codes.shape[1]):
        score += np.log(emissions[:, pos, codes[:, pos]].T + 1e-300)
    return score.argmax(axis=1)


def weighted_jaccard(
    reference: np.ndarray, resampled: np.ndarray, weights: np.ndarray, n_clusters: int
) -> np.ndarray:
    """Independent best matches penalize merges and splits; empty parent is undefined."""
    overlap = np.zeros((n_clusters, n_clusters))
    np.add.at(overlap, (reference, resampled), weights)
    parent = overlap.sum(axis=1)
    union = parent[:, None] + overlap.sum(axis=0)[None, :] - overlap
    similarity = np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)
    result = similarity.max(axis=1)
    result[parent == 0] = np.nan
    return result


def draw_rng(seed: int, index: int) -> np.random.Generator:
    """Generator for one draw, independent of how many draws preceded it.

    Uses the draw index as a spawn key rather than advancing a shared stream, so
    draw 300 is the same whether it was computed in a 500-draw run or appended
    to an existing 300.
    """
    return np.random.default_rng(np.random.SeedSequence(entropy=seed, spawn_key=(index,)))


def summarise_draws(
    scores: np.ndarray, parent: np.ndarray, weights: np.ndarray, n_clusters: int
) -> list[dict[str, Any]]:
    """Per-cluster summary over an accumulated (draws x clusters) score matrix.

    ``mean_jaccard`` is the arithmetic mean across draws, not a median. The
    percentile pair is a spread of the bootstrap scores, not a confidence
    interval. A cluster holding no reference mass is undefined rather than zero.
    """
    total = int(weights.sum())
    clusters = []
    for state in range(n_clusters):
        mass = int(weights[parent == state].sum())
        column = scores[:, state]
        finite = column[~np.isnan(column)]
        clusters.append(
            {
                "state": state,
                "count_fraction": mass / total if total else 0.0,
                "mean_jaccard": float(finite.mean()) if mass and finite.size else None,
                "p10_jaccard": float(np.quantile(finite, 0.1))
                if mass and finite.size
                else None,
                "p90_jaccard": float(np.quantile(finite, 0.9))
                if mass and finite.size
                else None,
            }
        )
    return clusters


def bootstrap_membership(
    counts: pl.DataFrame,
    reference: dict[str, Any],
    *,
    draws: int = 20,
    seed: int = 42,
    n_restarts: int = 5,
    max_iter: int = DEFAULT_MAX_ITER,
    start: int = 0,
    prior_scores: list[list[float | None]] | None = None,
    prior_icl: list[float] | None = None,
    prior_iteration_limits: int = 0,
) -> dict[str, Any]:
    """Multinomial read bootstrap within a fixed, preselected sequence population.

    Computes draws ``start`` through ``draws - 1`` and, when ``prior_scores`` is
    given, reports summaries over the prior draws plus the new ones. Pass
    ``start=len(prior_scores)`` to extend an existing run; the combined result
    matches a single run of ``draws`` draws at the same seed.
    """
    sequences = counts["sequence"].to_list()
    weights = counts["count"].to_numpy()
    if draws < 2 or np.any(weights <= 0) or not np.all(weights == np.floor(weights)):
        raise ValueError("At least two draws and positive integer raw counts required")
    if not 0 <= start <= draws:
        raise ValueError("start must lie between 0 and draws")
    k = len(reference["pi"])
    parent = assign_sequences(sequences, reference)

    values: list[np.ndarray] = []
    icls: list[float] = []
    iteration_limits = 0
    for index in range(start, draws):
        rng = draw_rng(seed, index)
        sampled = rng.multinomial(int(weights.sum()), weights / weights.sum())
        frame = counts.with_columns(pl.Series("count", sampled)).filter(
            pl.col("count") > 0
        )
        fit = fit_mixture_model(
            frame,
            len(sequences[0]),
            n_states=k,
            n_restarts=n_restarts,
            max_iter=max_iter,
            rng=rng,
        )
        iteration_limits += int(fit["n_iterations"] >= max_iter)
        # Kept so cluster counts can be compared within a draw. The multinomial
        # above is the first use of this draw's generator, so every cluster
        # count sees the identical resampled dataset and the comparison is
        # paired. The BIC penalty also uses the fixed retained total, so it does
        # not shift between draws.
        icls.append(float(fit["icl"]))
        values.append(
            weighted_jaccard(parent, assign_sequences(sequences, fit), weights, k)
        )

    new_scores = (
        np.asarray(values) if values else np.empty((0, k), dtype=float)
    )
    if prior_scores:
        prior = np.array(
            [[np.nan if v is None else v for v in row] for row in prior_scores],
            dtype=float,
        )
        scores = np.vstack([prior, new_scores]) if new_scores.size else prior
    else:
        scores = new_scores

    draw_icl = list(prior_icl or []) + icls

    return {
        "n_clusters": k,
        "draws": int(scores.shape[0]),
        "seed": seed,
        "n_restarts": n_restarts,
        "max_iter": max_iter,
        "iteration_limit_draws": prior_iteration_limits + iteration_limits,
        "clusters": summarise_draws(scores, parent, weights, k),
        "draw_scores": [
            [None if np.isnan(v) else float(v) for v in row] for row in scores
        ],
        "draw_icl": draw_icl,
    }
