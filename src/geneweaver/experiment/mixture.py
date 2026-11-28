"""
Mixture models over selected target sequences.

Fits a finite mixture by expectation-maximisation, so that a selection
containing the same core motif in two registers is described as two
components rather than one blurred average. Functions accept Polars
DataFrames with 'sequence' and 'count' columns.
"""


import numpy as np
import polars as pl

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Conditional independence
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Markov model
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Mixture model (EM)
# ---------------------------------------------------------------------------

def sort_mixture_by_weight(mixture_result: dict) -> dict:
    """Reorder mixture states by descending weight (pi).

    Parameters
    ----------
    mixture_result : dict
        Single mixture fit result with keys: pi, emissions, responsibilities,
        assignments, etc.

    Returns
    -------
    dict
        Same structure with states reordered by descending weight.
    """
    pi = mixture_result["pi"]
    order = np.argsort(-pi)  # descending

    new_pi = pi[order]
    new_emissions = mixture_result["emissions"][order]
    new_resp = mixture_result["responsibilities"][:, order]

    # Remap assignments
    inv_map = np.zeros(len(order), dtype=int)
    for new_idx, old_idx in enumerate(order):
        inv_map[old_idx] = new_idx
    new_assignments = inv_map[mixture_result["assignments"]]

    result = dict(mixture_result)
    result["pi"] = new_pi
    result["emissions"] = new_emissions
    result["responsibilities"] = new_resp
    result["assignments"] = new_assignments
    return result


def _kmeans_init_emissions(
    one_hot: np.ndarray,
    weights: np.ndarray,
    n_states: int,
    n_alpha: int,
    pseudocount: float,
    rng: np.random.Generator,
    max_kmeans_iter: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Seed mixture model parameters using weighted k-means on one-hot sequences.

    Parameters
    ----------
    one_hot : ndarray of shape (n_seq, n_pos, n_alpha)
        One-hot encoded sequences.
    weights : ndarray of shape (n_seq,)
        Sequence counts / weights.
    n_states : int
        Number of clusters (mixture components).
    n_alpha : int
        Alphabet size.
    pseudocount : float
        Smoothing pseudocount for emissions.
    rng : np.random.Generator
        Random number generator.
    max_kmeans_iter : int
        Maximum k-means iterations.

    Returns
    -------
    pi : ndarray of shape (n_states,)
        Initial mixing weights from cluster sizes.
    emissions : ndarray of shape (n_states, n_pos, n_alpha)
        Initial emission probabilities from cluster centroids.
    """
    n_seq, n_pos, _ = one_hot.shape
    flat = one_hot.reshape(n_seq, -1)  # (n_seq, n_pos * n_alpha)

    # Weighted k-means++ initialization
    centers = np.empty((n_states, flat.shape[1]))
    first = rng.choice(n_seq, p=weights / weights.sum())
    centers[0] = flat[first]

    for c in range(1, n_states):
        dists = np.array([
            ((flat - centers[j]) ** 2).sum(axis=1) for j in range(c)
        ]).min(axis=0)
        prob = dists * weights
        prob_sum = prob.sum()
        if prob_sum > 0:
            prob /= prob_sum
        else:
            prob = weights / weights.sum()
        centers[c] = flat[rng.choice(n_seq, p=prob)]

    # Run weighted k-means
    for _ in range(max_kmeans_iter):
        dists = np.array([
            ((flat - centers[k]) ** 2).sum(axis=1) for k in range(n_states)
        ])  # (n_states, n_seq)
        labels = dists.argmin(axis=0)

        new_centers = np.zeros_like(centers)
        for k in range(n_states):
            mask = labels == k
            if mask.any():
                w = weights[mask]
                new_centers[k] = (flat[mask] * w[:, None]).sum(axis=0) / w.sum()
            else:
                new_centers[k] = flat[rng.choice(n_seq, p=weights / weights.sum())]

        if np.allclose(new_centers, centers, atol=1e-8):
            break
        centers = new_centers

    # Convert cluster assignments to emissions and pi
    emissions = np.zeros((n_states, n_pos, n_alpha))
    cluster_weights = np.zeros(n_states)
    for k in range(n_states):
        mask = labels == k
        if mask.any():
            w = weights[mask]
            cluster_weights[k] = w.sum()
            emissions[k] = (one_hot[mask] * w[:, None, None]).sum(axis=0)
        else:
            cluster_weights[k] = pseudocount
            emissions[k] = pseudocount

    emissions += pseudocount
    emissions /= emissions.sum(axis=2, keepdims=True)

    pi = cluster_weights / cluster_weights.sum()

    return pi, emissions


def fit_mixture_model(
    counts: pl.DataFrame,
    seq_len: int,
    positions: list[int] | None = None,
    n_states: int = 2,
    n_restarts: int = 5,
    max_iter: int = 200,
    pseudocount: float = 1.0,
    rng: np.random.Generator | None = None,
    alphabet: list[str] | None = None,
) -> dict:
    """Fit a single mixture-of-categoricals model via EM.

    Uses k-means to seed the first restart for faster convergence,
    with remaining restarts using random Dirichlet initialization.

    Parameters
    ----------
    counts : pl.DataFrame
        DataFrame with 'sequence' and 'count' columns.
    seq_len : int
        Length of the sequences.
    positions : list[int] | None
        Positions to model. Defaults to all.
    n_states : int
        Number of mixture components.
    n_restarts : int
        Number of random restarts.
    max_iter : int
        Maximum EM iterations.
    pseudocount : float
        Pseudocount for emission smoothing.
    rng : np.random.Generator | None
        Random number generator.

    Returns
    -------
    dict
        Keys: pi, emissions, responsibilities, log_likelihood, bic,
        assignments, n_iterations, alphabet, char_to_idx.
    """
    if positions is None:
        positions = list(range(seq_len))
    if rng is None:
        rng = np.random.default_rng(42)

    sequences = counts["sequence"].to_list()
    weights = counts["count"].to_numpy().astype(float)
    total = weights.sum()

    # Always model the full DNA alphabet so emissions are (n_states, n_pos, 4),
    # even when a base is unobserved (e.g. degenerate single-sequence proteins).
    # Deriving it from the data via set() would silently drop absent bases.
    alphabet = list(alphabet) if alphabet is not None else ["A", "C", "G", "T"]
    n_alpha = len(alphabet)
    char_to_idx = {c: i for i, c in enumerate(alphabet)}
    n_pos = len(positions)
    n_seq = len(sequences)

    # Encode sequences at positions; characters outside the alphabet map to -1,
    # producing an all-zero one-hot (treated as missing at that position).
    data = np.full((n_seq, n_pos), -1, dtype=int)
    for s_idx, seq in enumerate(sequences):
        for p_idx, pos in enumerate(positions):
            data[s_idx, p_idx] = char_to_idx.get(seq[pos], -1)

    # Precompute one-hot: (n_seq, n_pos, n_alpha)
    one_hot = np.zeros((n_seq, n_pos, n_alpha))
    for p_idx in range(n_pos):
        for a in range(n_alpha):
            one_hot[:, p_idx, a] = (data[:, p_idx] == a).astype(float)

    best_ll = -np.inf
    best_params = None

    for _restart in range(n_restarts):
        if _restart == 0 and n_states > 1:
            # K-means seeded initialization for first restart
            pi, emissions = _kmeans_init_emissions(
                one_hot, weights, n_states, n_alpha, pseudocount, rng,
            )
        else:
            pi = rng.dirichlet(np.ones(n_states))
            emissions = rng.dirichlet(np.ones(n_alpha), size=(n_states, n_pos))

        prev_ll = -np.inf
        n_iters = 0
        for iteration in range(max_iter):
            log_em = np.log(emissions + 1e-300)
            log_likes = np.einsum("spa,kpa->sk", one_hot, log_em)
            log_likes += np.log(pi + 1e-300)[np.newaxis, :]

            max_ll = log_likes.max(axis=1, keepdims=True)
            shifted = log_likes - max_ll
            log_resp = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
            resp = np.exp(log_resp)

            w_resp = resp * weights[:, None]

            new_pi = w_resp.sum(axis=0) / total
            new_emissions = np.einsum("sk,spa->kpa", w_resp, one_hot)
            new_emissions += pseudocount
            new_emissions /= new_emissions.sum(axis=2, keepdims=True)

            ll = (weights * (max_ll.squeeze() + np.log(np.exp(shifted).sum(axis=1)))).sum()
            n_iters = iteration + 1

            if iteration > 0 and abs(ll - prev_ll) < 1e-6:
                break
            prev_ll = ll
            pi = new_pi
            emissions = new_emissions

        if ll > best_ll:
            best_ll = ll
            best_params = {
                "pi": pi.copy(),
                "emissions": emissions.copy(),
                "responsibilities": resp.copy(),
                "n_iterations": n_iters,
            }

    # BIC
    n_params = (n_states - 1) + n_states * n_pos * (n_alpha - 1)
    bic = -2 * best_ll + n_params * np.log(total)

    assert best_params is not None, "EM failed to converge for any restart"

    # ICL (Integrated Completed Likelihood) = BIC + 2 * classification entropy.
    # BIC only balances fit vs #parameters; because the data is count-weighted the
    # likelihood term swamps the ln(N) penalty and BIC keeps adding components. The
    # entropy term penalises components with fuzzy / overlapping responsibilities
    # (extra states that add likelihood without being distinct sub-motifs), so ICL
    # resists that over-splitting. Entropy is 0 for a single state (icl == bic).
    resp_best = best_params["responsibilities"]
    with np.errstate(divide="ignore", invalid="ignore"):
        ent_terms = np.where(resp_best > 0, resp_best * np.log(resp_best), 0.0)
    entropy = float(-(weights[:, None] * ent_terms).sum())
    icl = bic + 2.0 * entropy

    assignments = best_params["responsibilities"].argmax(axis=1)

    result = {
        "log_likelihood": best_ll,
        "n_params": n_params,
        "bic": bic,
        "icl": icl,
        "pi": best_params["pi"],
        "emissions": best_params["emissions"],
        "responsibilities": best_params["responsibilities"],
        "assignments": assignments,
        "n_iterations": best_params["n_iterations"],
        "alphabet": alphabet,
        "char_to_idx": char_to_idx,
    }

    return sort_mixture_by_weight(result)
