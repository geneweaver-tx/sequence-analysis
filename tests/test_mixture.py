"""Tests for geneweaver.experiment.mixture module."""

from math import comb

import numpy as np
import polars as pl
import pytest

from geneweaver.experiment.mixture import fit_mixture_model, sort_mixture_by_weight

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def counts_df_3bp(rng_seed):  # noqa: ARG001
    """3bp sequences for small-scale tests."""
    from geneweaver.test.helpers.factories import create_counts_df, create_sequences
    seqs = create_sequences(length=3, count=6)
    return create_counts_df(seqs, include_zeros=False, skewed=True)


@pytest.fixture
def counts_df_11bp(rng_seed):  # noqa: ARG001
    """11bp sequences for Bayesian analysis tests."""
    from geneweaver.test.helpers.factories import create_counts_df, create_sequences
    seqs = create_sequences(length=11, count=50)
    return create_counts_df(seqs, include_zeros=False, skewed=True)


# ---------------------------------------------------------------------------
# TestConditionalIndependenceScan
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# TestPermutationTestCmi
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# TestPermutationTestAllTriplets
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# TestIdentifyDependentPositions
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# TestFitMarkovModel
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# TestComputeModelLikelihoods
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# TestTransitionDeviationMatrices
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# TestFitMixtureModel
# ---------------------------------------------------------------------------

class TestFitMixtureModel:
    """Tests for fit_mixture_model."""

    def test_single_state_pi(self, counts_df_3bp):
        """Single-state model should have pi=[1.0]."""
        result = fit_mixture_model(counts_df_3bp, 3, n_states=1, n_restarts=1)
        np.testing.assert_allclose(result["pi"], [1.0], atol=1e-6)

    def test_weights_sum_to_one(self, counts_df_3bp):
        """Mixing weights should sum to 1."""
        result = fit_mixture_model(counts_df_3bp, 3, n_states=2, n_restarts=2)
        np.testing.assert_allclose(result["pi"].sum(), 1.0, atol=1e-6)

    def test_emissions_rows_sum_to_one(self, counts_df_3bp):
        """Each emission row should sum to 1."""
        result = fit_mixture_model(counts_df_3bp, 3, n_states=2, n_restarts=2)
        for k in range(2):
            row_sums = result["emissions"][k].sum(axis=1)
            np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)

    def test_bic_is_finite(self, counts_df_3bp):
        """BIC should be finite."""
        result = fit_mixture_model(counts_df_3bp, 3, n_states=2, n_restarts=1)
        assert np.isfinite(result["bic"])

    def test_icl_present_and_at_least_bic(self, counts_df_3bp):
        """ICL = BIC + 2*entropy (entropy >= 0), so ICL >= BIC and is finite."""
        result = fit_mixture_model(counts_df_3bp, 3, n_states=2, n_restarts=2)
        assert np.isfinite(result["icl"])
        assert result["icl"] >= result["bic"] - 1e-6

    def test_icl_equals_bic_for_single_state(self, counts_df_3bp):
        """A one-state model has zero classification entropy, so ICL == BIC."""
        result = fit_mixture_model(counts_df_3bp, 3, n_states=1, n_restarts=1)
        assert np.isclose(result["icl"], result["bic"])

    def test_states_sorted_by_weight(self, counts_df_3bp):
        """States should be sorted by descending weight."""
        result = fit_mixture_model(counts_df_3bp, 3, n_states=3, n_restarts=2)
        pi = result["pi"]
        assert all(pi[i] >= pi[i + 1] for i in range(len(pi) - 1))


# ---------------------------------------------------------------------------
# TestFitMixtureModelsRange
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# TestSortMixtureByWeight
# ---------------------------------------------------------------------------

class TestSortMixtureByWeight:
    """Tests for sort_mixture_by_weight."""

    def test_descending_pi(self):
        """Sorted pi should be in descending order."""
        result = {
            "pi": np.array([0.1, 0.6, 0.3]),
            "emissions": np.random.rand(3, 4, 4),
            "responsibilities": np.random.rand(10, 3),
            "assignments": np.array([1, 0, 2, 1, 0, 2, 1, 0, 2, 1]),
        }
        sorted_res = sort_mixture_by_weight(result)
        pi = sorted_res["pi"]
        assert all(pi[i] >= pi[i + 1] for i in range(len(pi) - 1))

    def test_emissions_reordered(self):
        """Emissions should be reordered to match new pi order."""
        emissions = np.zeros((3, 2, 4))
        emissions[0, :, :] = 0.1
        emissions[1, :, :] = 0.6
        emissions[2, :, :] = 0.3
        result = {
            "pi": np.array([0.1, 0.6, 0.3]),
            "emissions": emissions,
            "responsibilities": np.random.rand(5, 3),
            "assignments": np.array([0, 1, 2, 1, 0]),
        }
        sorted_res = sort_mixture_by_weight(result)
        # First state should now have emissions that were originally state 1 (0.6)
        np.testing.assert_allclose(sorted_res["emissions"][0, 0, 0], 0.6)

    def test_assignments_remapped(self):
        """Assignments should be remapped to match new order."""
        result = {
            "pi": np.array([0.1, 0.6, 0.3]),
            "emissions": np.random.rand(3, 2, 4),
            "responsibilities": np.eye(3)[:, [1, 0, 2]][:3, :],  # Just need shape
            "assignments": np.array([1, 1, 0]),  # Most are state 1 (highest weight)
        }
        # State 1 (pi=0.6) becomes state 0 after sorting
        sorted_res = sort_mixture_by_weight(result)
        # Original state 1 -> new state 0
        assert sorted_res["assignments"][0] == 0
        assert sorted_res["assignments"][1] == 0
