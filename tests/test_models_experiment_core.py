"""Tests for core Experiment functionality."""

import pytest

from geneweaver.experiment.models import Experiment
from geneweaver.experiment.target_sequence import TargetSequence


class TestExperimentConstructor:
    """Test Experiment constructor and basic initialization."""

    def test_constructor_success(self, counts_df, bg_counts_df):
        """Test successful experiment creation."""
        exp = Experiment(
            name="test",
            counts=counts_df,
            background_counts=bg_counts_df,
            stats_model="binomial-site-dependent",
        )

        assert exp.name == "test"
        assert exp.stats_model == "binomial-site-dependent"
        assert exp.query_length == 3  # Length of sequences in counts_df
        assert exp.truncation is None
        assert exp.id is None

    def test_constructor_with_all_params(
        self, counts_df, bg_counts_df, target_sequence_obj, target_sequence_str
    ):
        """Test constructor with all parameters."""
        exp = Experiment(
            name="test_full",
            counts=counts_df,
            background_counts=bg_counts_df,
            target_seq=target_sequence_obj,
            truncation=(1, 2),
            id=123,
            stats_model="poisson-uniform",
        )

        assert exp.name == "test_full"
        assert exp.id == 123
        assert exp.truncation == (1, 2)
        assert exp.stats_model == "poisson-uniform"
        assert exp.target_sequence is not None
        assert exp.target_sequence.seq == target_sequence_str

    def test_constructor_malformed_counts(self, counts_df_malformed, bg_counts_df):
        """Test constructor rejects malformed counts."""
        with pytest.raises(ValueError):
            Experiment(
                name="malformed_test",
                counts=counts_df_malformed,
                background_counts=bg_counts_df,
            )

    def test_constructor_missing_columns(self, counts_df_missing_col, bg_counts_df):
        """Test constructor rejects counts missing required columns."""
        with pytest.raises(ValueError):
            Experiment(
                name="missing_col_test",
                counts=counts_df_missing_col,
                background_counts=bg_counts_df,
            )

class TestExperimentAddTargetSequence:
    """Test add_target_sequence method."""

    def test_add_target_sequence_object(self, experiment, target_sequence_obj):
        """Test adding target sequence as TargetSequence object."""
        experiment.add_target_sequence(target_sequence_obj)

        assert experiment.target_sequence is target_sequence_obj

    def test_add_target_sequence_string_rejected(self, experiment, target_sequence_str):
        """Test that adding target sequence as string is rejected in polars version."""
        with pytest.raises(ValueError, match="TargetSequence object"):
            experiment.add_target_sequence(target_sequence_str)

    def test_add_target_sequence_overwrites(
        self, experiment, target_sequence_obj
    ):
        """Test that adding target sequence overwrites previous."""
        target2 = TargetSequence("other_target", "TTTTTNNNTTTTTT", splice_site=5)
        experiment.add_target_sequence(target_sequence_obj)
        first_target = experiment.target_sequence

        experiment.add_target_sequence(target2)

        assert experiment.target_sequence is target2
        assert experiment.target_sequence is not first_target


class TestExperimentStringRepresentation:
    """Test string representation methods."""

    def test_str_without_target(self, experiment):
        """Test __str__ without target sequence."""
        str_repr = str(experiment)
        assert "Experiment(name=test_experiment" in str_repr
        assert "None" in str_repr  # No target sequence

    def test_str_with_target(self, experiment_with_target):
        """Test __str__ with target sequence."""
        str_repr = str(experiment_with_target)
        assert "Experiment(name=test_experiment_target" in str_repr
        assert "ACGTACGTNNNACGTACGT" in str_repr  # Target sequence


class TestExperimentStatsModels:
    """Test stats_models class attribute."""

    def test_stats_models_contains_all_expected(self):
        """Test that stats_models contains all expected values."""
        expected = {
            "binomial-site-dependent",
            "binomial-uniform",
            "poisson-site-dependent",
            "poisson-uniform",
            None,
        }
        assert Experiment.stats_models == expected
        assert len(Experiment.stats_models) == 5
