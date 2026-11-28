"""Tests for Experiment statistics functionality."""

import numpy as np
import polars as pl
import pytest
from scipy import stats

from geneweaver.experiment.models import Experiment
from geneweaver.experiment.statistics import add_poisson_statistics


class TestExperimentAddStatistics:
    """Test add_statistics method and routing."""

    def test_add_statistics_invalid_model(self, experiment, invalid_stats_model):
        """Test add_statistics with invalid model raises ValueError."""
        with pytest.raises(
            ValueError, match=f"Invalid statistics model: {invalid_stats_model}"
        ):
            experiment.add_statistics(invalid_stats_model)

    @pytest.mark.parametrize(
        "model",
        [
            "binomial-site-dependent",
            "binomial-uniform",
            "poisson-site-dependent",
            "poisson-uniform",
        ],
    )
    def test_add_statistics_valid_models(self, counts_df, bg_counts_df, model):
        """Test add_statistics with valid models."""
        exp = Experiment(
            name=f"test_{model}",
            counts=counts_df,
            background_counts=bg_counts_df,
            stats_model=model,
        )

        assert exp.stats_model == model
        # Should have p_background column
        assert "p_background" in exp.counts.columns

    def test_add_statistics_none_model(self, counts_df, bg_counts_df):
        """Test add_statistics with None model."""
        exp = Experiment(
            name="test_none_stats",
            counts=counts_df,
            background_counts=bg_counts_df,
            stats_model=None,
        )

        assert exp.stats_model is None
        # Should not have p_background column when stats_model is None
        assert "p_background" not in exp.counts.columns
        # Should have sequence and count columns
        assert "sequence" in exp.counts.columns
        assert "count" in exp.counts.columns

    def test_add_statistics_site_dependent_routing(self, counts_df, bg_counts_df):
        """Test that site-dependent models call add_background_probability with site_specific=True."""
        exp = Experiment(
            name="test_site_dependent",
            counts=counts_df,
            background_counts=bg_counts_df,
            stats_model="binomial-site-dependent",
        )

        # Should have p_background column
        assert "p_background" in exp.counts.columns
        # Should have binomial statistics columns
        assert "p_value" in exp.counts.columns

    def test_add_statistics_uniform_routing(self, counts_df, bg_counts_df):
        """Test that uniform models call add_background_probability with site_specific=False."""
        exp = Experiment(
            name="test_uniform",
            counts=counts_df,
            background_counts=bg_counts_df,
            stats_model="binomial-uniform",
        )

        # Should have p_background column
        assert "p_background" in exp.counts.columns
        # Should have binomial statistics columns
        assert "p_value" in exp.counts.columns


class TestExperimentBackgroundMatrices:
    """Test background matrix methods."""

    def test_background_count_matrix(self, experiment):
        """Test background_count_matrix method."""
        matrix = experiment.background_count_matrix()

        # Should be query_length x 4
        assert matrix.shape == (experiment.query_length, 4)
        assert list(matrix.columns) == ["A", "C", "G", "T"]

        # Sum should match total background counts
        expected_total = (
            experiment.background_counts["count"].sum() * experiment.query_length
        )
        assert matrix.sum_horizontal().sum() == expected_total

    def test_background_probability_matrix(self, experiment):
        """Test background_probability_matrix method."""
        matrix = experiment.background_probability_matrix()

        # Should be query_length x 4
        assert matrix.shape == (experiment.query_length, 4)
        assert list(matrix.columns) == ["A", "C", "G", "T"]

        # Rows should sum to 1 (within tolerance)
        row_sums = matrix.sum_horizontal()
        assert np.allclose(row_sums.to_numpy(), 1.0, rtol=1e-10)

class TestExperimentStatisticsErrors:
    """Test error conditions in statistics methods."""

    def test_add_binomial_statistics_missing_p_background(self, experiment_no_stats):
        """Test add_binomial_statistics raises error when p_background missing."""
        with pytest.raises(
            ValueError, match="Background probability not calculated for"
        ):
            experiment_no_stats.add_binomial_statistics()

    def test_add_poisson_statistics_missing_p_background(self, experiment_no_stats):
        """Test add_poisson_statistics raises error when p_background missing."""
        with pytest.raises(
            ValueError, match="Background probability not calculated for"
        ):
            experiment_no_stats.add_poisson_statistics()


class TestPoissonStatistics:
    """Test exact site-count enrichment tails."""

    def test_p_value_is_inclusive_upper_tail(self):
        """An observed count k must use P(X >= k), not P(X > k)."""
        counts = pl.DataFrame(
            {
                "sequence": ["AA", "CC"],
                "count": [0, 3],
                "p_background": [0.5, 0.5],
            }
        )

        add_poisson_statistics(counts)

        expected = counts["expected_count"].to_numpy()
        observed = counts["count"].to_numpy()
        assert np.allclose(
            counts["p_value"].to_numpy(),
            stats.poisson.sf(observed - 1, expected),
        )
        assert counts["p_value"][0] == pytest.approx(1.0)
