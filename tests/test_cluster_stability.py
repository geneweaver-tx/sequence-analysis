import numpy as np
import polars as pl

from geneweaver.experiment.cluster_stability import (
    assign_sequences,
    bootstrap_membership,
    weighted_jaccard,
)


def test_label_permutation_has_perfect_overlap():
    np.testing.assert_allclose(
        weighted_jaccard(
            np.array([0, 0, 1]), np.array([1, 1, 0]), np.array([100, 1, 5]), 2
        ),
        [1, 1],
    )


def test_weighted_overlap_prioritizes_counts_and_penalizes_merges():
    result = weighted_jaccard(
        np.array([0, 0, 1]), np.array([0, 1, 1]), np.array([100, 1, 10]), 2
    )
    np.testing.assert_allclose(result, [100 / 101, 10 / 11])
    merged = weighted_jaccard(
        np.array([0, 0, 1]), np.array([0, 0, 0]), np.array([100, 1, 10]), 2
    )
    np.testing.assert_allclose(merged, [101 / 111, 10 / 111])


def test_assigns_sequences_absent_from_resample():
    fit = {
        "alphabet": list("ACGT"),
        "pi": [0.5, 0.5],
        "emissions": np.array([[[0.9, 0.03, 0.03, 0.04]], [[0.03, 0.9, 0.03, 0.04]]]),
    }
    np.testing.assert_array_equal(assign_sequences(["A", "C"], fit), [0, 1])


def test_single_cluster_bootstrap_is_trivially_stable():
    frame = pl.DataFrame({"sequence": ["A", "C"], "count": [20, 10]})
    fit = {"alphabet": list("ACGT"), "pi": [1.0], "emissions": np.ones((1, 1, 4)) / 4}
    result = bootstrap_membership(frame, fit, draws=3, n_restarts=1)
    assert result["clusters"][0]["mean_jaccard"] == 1.0
