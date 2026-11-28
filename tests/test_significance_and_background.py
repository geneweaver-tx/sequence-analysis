"""Background, significance and the matrix a motif logo is drawn from.

This is the step between a table of counts and a statement about which
sequences the complex selected, so an error here does not crash anything: it
produces a plausible motif that is wrong. These tests pin the properties that
have to hold whatever the data -- normalisation, monotonicity in the threshold,
and that the base a selection is made of is the base the matrix shows.
"""

import numpy as np
import polars as pl
import pytest

from geneweaver.constants import nucleotides
from geneweaver.experiment.models import Experiment
from geneweaver.experiment.statistics import count_matrix

SEQ_LEN = 4


@pytest.fixture
def skewed_experiment() -> Experiment:
    """An experiment whose selection is known: AA at the front is enriched."""
    rng = np.random.default_rng(11)
    bases = list("ACGT")
    sequences = sorted(
        {"".join(rng.choice(bases, SEQ_LEN)) for _ in range(200)}
    )
    background = pl.DataFrame(
        {"sequence": sequences, "count": [100] * len(sequences)}
    )
    counts = pl.DataFrame(
        {
            "sequence": sequences,
            "count": [
                400 if seq.startswith("AA") else int(rng.integers(0, 4))
                for seq in sequences
            ],
        }
    )
    return Experiment(
        name="skewed",
        counts=counts,
        background_counts=background,
        stats_model="poisson-site-dependent",
    )


class TestBackgroundMatrices:
    def test_background_probabilities_sum_to_one_at_every_position(
        self, skewed_experiment
    ):
        matrix = skewed_experiment.background_probability_matrix()
        columns = [c for c in matrix.columns if c in nucleotides]
        totals = matrix.select(columns).sum_horizontal().to_list()
        assert totals == pytest.approx([1.0] * len(totals))

    def test_the_background_is_not_assumed_uniform(self, skewed_experiment):
        # Position-specific library composition is the whole point: a uniform
        # 0.25 default would silently discard the control.
        matrix = skewed_experiment.background_probability_matrix()
        columns = [c for c in matrix.columns if c in nucleotides]
        values = np.array(matrix.select(columns).to_numpy(), dtype=float)
        assert values.shape == (SEQ_LEN, len(columns))
        assert not np.allclose(values, 0.25)

    def test_the_uniform_model_really_is_flat_across_positions(
        self, skewed_experiment
    ):
        # The alternative the site-dependent model is chosen over: one
        # composition repeated at every position.
        matrix = skewed_experiment.uniform_background_probability_matrix()
        columns = [c for c in matrix.columns if c in nucleotides]
        values = np.array(matrix.select(columns).to_numpy(), dtype=float)
        assert np.allclose(values, values[0])

    def test_background_counts_total_the_library(self, skewed_experiment):
        matrix = skewed_experiment.background_count_matrix()
        columns = [c for c in matrix.columns if c in nucleotides]
        per_position = matrix.select(columns).sum_horizontal().to_list()
        library_total = skewed_experiment.background_counts["count"].sum()
        assert per_position == pytest.approx([library_total] * SEQ_LEN)


class TestSignificance:
    def test_the_enriched_sequences_are_the_ones_recovered(self, skewed_experiment):
        selected = skewed_experiment.get_significant_counts(p_value_threshold=1e-6)
        assert selected.height > 0
        assert all(seq.startswith("AA") for seq in selected["sequence"])

    def test_relaxing_the_threshold_never_loses_a_sequence(self, skewed_experiment):
        strict = set(
            skewed_experiment.get_significant_counts(p_value_threshold=1e-12)[
                "sequence"
            ]
        )
        loose = set(
            skewed_experiment.get_significant_counts(p_value_threshold=1e-2)[
                "sequence"
            ]
        )
        assert strict <= loose

    def test_a_threshold_nothing_passes_returns_an_empty_frame(
        self, skewed_experiment
    ):
        selected = skewed_experiment.get_significant_counts(p_value_threshold=0.0)
        assert selected.height == 0


class TestTheMatrixBehindTheLogo:
    def test_the_matrix_shows_the_base_the_selection_is_made_of(
        self, skewed_experiment
    ):
        selected = skewed_experiment.get_significant_counts(p_value_threshold=1e-6)
        matrix = count_matrix(selected)
        # Every recovered sequence starts AA, so A must dominate positions 0, 1.
        for position in (0, 1):
            row = matrix.row(position, named=True)
            assert row["A"] == max(row[base] for base in nucleotides)
