"""Draws must be extendable without changing what a full run would have given.

The point of per-draw seeding is that an artifact can be topped up later. If
extending produced different numbers from computing the same total in one go,
a topped-up artifact would silently disagree with a fresh one.
"""
import numpy as np
import polars as pl
import pytest

from geneweaver.experiment.cluster_stability import (
    DEFAULT_MAX_ITER,
    bootstrap_membership,
    draw_rng,
)


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    seqs = ["".join(s) for s in rng.choice(list("ACGT"), size=(60, 6))]
    return pl.DataFrame({"sequence": seqs, "count": rng.integers(2, 40, 60)})


@pytest.fixture
def reference():
    emissions = np.full((2, 6, 4), 0.25)
    emissions[0, :, 0] = 0.7
    emissions[0, :, 1:] = 0.1
    emissions[1, :, 1] = 0.7
    emissions[1, :, [0, 2, 3]] = 0.1
    return {"alphabet": list("ACGT"), "pi": [0.5, 0.5], "emissions": emissions}


def test_draw_rng_depends_only_on_seed_and_index():
    a = draw_rng(42, 7).integers(0, 2**31)
    b = draw_rng(42, 7).integers(0, 2**31)
    c = draw_rng(42, 8).integers(0, 2**31)
    d = draw_rng(43, 7).integers(0, 2**31)
    assert a == b
    assert a != c and a != d


def test_extending_matches_a_single_full_run(frame, reference):
    full = bootstrap_membership(frame, reference, draws=6, seed=42, n_restarts=1)

    first = bootstrap_membership(frame, reference, draws=3, seed=42, n_restarts=1)
    extended = bootstrap_membership(
        frame,
        reference,
        draws=6,
        seed=42,
        n_restarts=1,
        start=3,
        prior_scores=first["draw_scores"],
        prior_iteration_limits=first["iteration_limit_draws"],
    )

    assert extended["draws"] == full["draws"] == 6
    assert extended["draw_scores"] == full["draw_scores"]
    assert extended["clusters"] == full["clusters"]
    assert extended["iteration_limit_draws"] == full["iteration_limit_draws"]


def test_extending_in_two_steps_matches_one_step(frame, reference):
    full = bootstrap_membership(frame, reference, draws=6, seed=42, n_restarts=1)
    acc = bootstrap_membership(frame, reference, draws=2, seed=42, n_restarts=1)
    for target in (4, 6):
        acc = bootstrap_membership(
            frame,
            reference,
            draws=target,
            seed=42,
            n_restarts=1,
            start=acc["draws"],
            prior_scores=acc["draw_scores"],
            prior_iteration_limits=acc["iteration_limit_draws"],
        )
    assert acc["draw_scores"] == full["draw_scores"]


def test_asking_for_no_new_draws_resummarises_the_existing_ones(frame, reference):
    first = bootstrap_membership(frame, reference, draws=4, seed=42, n_restarts=1)
    same = bootstrap_membership(
        frame,
        reference,
        draws=4,
        seed=42,
        n_restarts=1,
        start=4,
        prior_scores=first["draw_scores"],
        prior_iteration_limits=first["iteration_limit_draws"],
    )
    assert same["draws"] == 4
    assert same["clusters"] == first["clusters"]


def test_iteration_cap_is_recorded_against_the_cap_actually_used(frame, reference):
    """The flag must track max_iter, not a hardcoded 200."""
    tight = bootstrap_membership(
        frame, reference, draws=2, seed=42, n_restarts=1, max_iter=1
    )
    assert tight["max_iter"] == 1
    assert tight["iteration_limit_draws"] == 2

    loose = bootstrap_membership(frame, reference, draws=2, seed=42, n_restarts=1)
    assert loose["max_iter"] == DEFAULT_MAX_ITER
    assert loose["iteration_limit_draws"] == 0


def test_per_draw_icl_is_recorded_and_extends(frame, reference):
    first = bootstrap_membership(frame, reference, draws=3, seed=42, n_restarts=1)
    assert len(first["draw_icl"]) == 3

    extended = bootstrap_membership(
        frame,
        reference,
        draws=5,
        seed=42,
        n_restarts=1,
        start=3,
        prior_scores=first["draw_scores"],
        prior_icl=first["draw_icl"],
        prior_iteration_limits=first["iteration_limit_draws"],
    )
    full = bootstrap_membership(frame, reference, draws=5, seed=42, n_restarts=1)
    assert extended["draw_icl"] == pytest.approx(full["draw_icl"])


def test_start_beyond_draws_is_rejected(frame, reference):
    with pytest.raises(ValueError, match="start must lie"):
        bootstrap_membership(frame, reference, draws=3, seed=42, start=5)
