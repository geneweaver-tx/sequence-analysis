"""Pytest configuration and fixtures for GeneWeaver experiment models tests."""

import numpy as np
import pytest

from geneweaver.experiment.models import Experiment
from geneweaver.test.helpers.factories import (
    create_background_counts_df,
    create_counts_df,
    create_sequences,
)


@pytest.fixture
def rng_seed():
    """Set NumPy RNG seed for deterministic behavior."""
    np.random.seed(42)
    yield 42


@pytest.fixture
def seqs_short(rng_seed):  # noqa: ARG001
    """Short test sequences."""
    return create_sequences(length=3, count=6)


@pytest.fixture
def seqs_long(rng_seed):  # noqa: ARG001
    """Longer test sequences."""
    return create_sequences(length=4, count=4)


@pytest.fixture
def counts_df(seqs_short):
    """Counts DataFrame with realistic distribution."""
    return create_counts_df(seqs_short, include_zeros=True, skewed=True)


@pytest.fixture
def bg_counts_df(seqs_short):
    """Background counts DataFrame with different distribution."""
    return create_background_counts_df(seqs_short, different_distribution=True)


@pytest.fixture
def counts_df_uniform(seqs_short):
    """Counts DataFrame with uniform distribution."""
    return create_counts_df(seqs_short, include_zeros=False, skewed=False)


@pytest.fixture
def counts_df_tied(seqs_short):  # noqa: ARG001
    """Counts DataFrame with tied values for sorting tests."""
    from geneweaver.test.helpers.factories import create_tied_counts_df

    return create_tied_counts_df()


@pytest.fixture
def counts_df_single():
    """Counts DataFrame with single sequence."""
    from geneweaver.test.helpers.factories import create_single_sequence_df

    return create_single_sequence_df()


@pytest.fixture
def counts_df_empty():
    """Empty counts DataFrame."""
    from geneweaver.test.helpers.factories import create_empty_counts_df

    return create_empty_counts_df()


@pytest.fixture
def counts_df_malformed():
    """Malformed counts DataFrame for error testing."""
    from geneweaver.test.helpers.factories import create_malformed_counts_df

    return create_malformed_counts_df()


@pytest.fixture
def counts_df_missing_col():
    """Counts DataFrame missing required columns."""
    from geneweaver.test.helpers.factories import create_missing_column_df

    return create_missing_column_df()


@pytest.fixture
def experiment(counts_df, bg_counts_df):
    """Basic experiment with default stats model."""
    return Experiment(
        name="test_experiment",
        counts=counts_df,
        background_counts=bg_counts_df,
        stats_model="binomial-site-dependent",
    )


@pytest.fixture
def experiment_no_stats(counts_df, bg_counts_df):
    """Experiment without statistics model."""
    return Experiment(
        name="test_experiment_no_stats",
        counts=counts_df,
        background_counts=bg_counts_df,
        stats_model=None,
    )


@pytest.fixture
def experiment_with_target(counts_df, bg_counts_df, target_sequence_obj):
    """Experiment with target sequence.

    The target carries an explicit splice site: without one a TargetSequence
    falls back to the midpoint, which cannot give biological coordinates.
    """
    return Experiment(
        name="test_experiment_target",
        counts=counts_df,
        background_counts=bg_counts_df,
        target_seq=target_sequence_obj,
        stats_model="binomial-site-dependent",
    )


@pytest.fixture
def experiment_poisson(counts_df, bg_counts_df):
    """Experiment with Poisson statistics."""
    return Experiment(
        name="test_experiment_poisson",
        counts=counts_df,
        background_counts=bg_counts_df,
        stats_model="poisson-site-dependent",
    )


@pytest.fixture
def experiment_uniform_bg(counts_df, bg_counts_df):
    """Experiment with uniform background."""
    return Experiment(
        name="test_experiment_uniform",
        counts=counts_df,
        background_counts=bg_counts_df,
        stats_model="binomial-uniform",
    )


@pytest.fixture
def invalid_stats_model():
    """Invalid statistics model for error testing."""
    return "invalid-model"


@pytest.fixture
def target_sequence_str():
    """Target sequence as string."""
    return "ACGTACGTNNNACGTACGT"


@pytest.fixture
def target_sequence_obj(target_sequence_str):
    """Target sequence as TargetSequence object."""
    from geneweaver.experiment.target_sequence import TargetSequence

    return TargetSequence("test_target", target_sequence_str, splice_site=9)


@pytest.fixture
def counts_df_11bp(rng_seed):  # noqa: ARG001
    """11bp sequences for Bayesian analysis tests."""
    from geneweaver.test.helpers.factories import create_counts_df, create_sequences

    seqs = create_sequences(length=11, count=50)
    return create_counts_df(seqs, include_zeros=False, skewed=True)
