"""The mixture model must always use the full 4-letter DNA alphabet."""
import numpy as np
import polars as pl

from geneweaver.experiment.mixture import fit_mixture_model


def test_alphabet_is_full_dna_even_when_a_base_is_absent():
    # Sequences that never contain 'A' would previously yield a 3-letter alphabet.
    counts = pl.DataFrame({"sequence": ["CGT", "CGG", "TGC", "CCT"], "count": [5, 3, 2, 4]})
    res = fit_mixture_model(counts, seq_len=3, n_states=1, n_restarts=1)
    assert res["alphabet"] == ["A", "C", "G", "T"]
    assert res["emissions"].shape == (1, 3, 4)


def test_single_sequence_still_four_wide():
    counts = pl.DataFrame({"sequence": ["CGTCGTCGT"], "count": [1]})
    for n_states in (1, 2):
        res = fit_mixture_model(counts, seq_len=9, n_states=n_states, n_restarts=1)
        assert res["alphabet"] == ["A", "C", "G", "T"]
        assert res["emissions"].shape[-1] == 4


def test_emissions_are_valid_probabilities():
    counts = pl.DataFrame({"sequence": ["ACGT", "ACGA", "TCGT"], "count": [3, 2, 1]})
    res = fit_mixture_model(counts, seq_len=4, n_states=1, n_restarts=1)
    sums = res["emissions"].sum(axis=2)  # (n_states, n_pos)
    assert np.allclose(sums, 1.0)
