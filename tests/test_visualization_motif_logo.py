"""Tests for motif logo error handling in visualization.py."""

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import polars as pl
import pytest

from geneweaver.experiment.visualization import plot_motif_logo


@pytest.fixture(autouse=True)
def _close_figures():
    """Close all matplotlib figures after each test."""
    yield
    plt.close("all")


class TestPlotMotifLogoErrorHandling:
    """plot_motif_logo should not raise on edge-case inputs."""

    def test_valid_counts_returns_axis(self):
        counts = pl.DataFrame({
            "sequence": ["ACG", "ACT", "AGG"],
            "count": [100, 50, 25],
        })
        ax = plot_motif_logo(counts)
        assert ax is not None

    def test_single_sequence_does_not_raise(self):
        """A single unique sequence can produce degenerate IC matrix."""
        counts = pl.DataFrame({
            "sequence": ["AAA"],
            "count": [1],
        })
        ax = plot_motif_logo(counts)
        assert ax is not None

    def test_zero_count_does_not_raise(self):
        """All-zero counts should not crash."""
        counts = pl.DataFrame({
            "sequence": ["ACG", "ACT"],
            "count": [0, 0],
        })
        with warnings.catch_warnings():
            # A flat logo makes logomaker warn that it is expanding identical
            # y limits. That is this case, reported from inside the library.
            warnings.filterwarnings(
                "ignore", "Attempting to set identical low and high ylims"
            )
            ax = plot_motif_logo(counts)
        assert ax is not None

    def test_empty_dataframe_does_not_raise(self):
        """Empty input should not crash."""
        counts = pl.DataFrame({
            "sequence": pl.Series([], dtype=pl.Utf8),
            "count": pl.Series([], dtype=pl.Int64),
        })
        ax = plot_motif_logo(counts)
        assert ax is not None
