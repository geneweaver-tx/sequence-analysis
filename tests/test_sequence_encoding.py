"""Sequence encoding and validation.

`one_hot_encode_sequence` is the bridge between a sequence table and every
matrix the statistics are computed over, so its column order and its validation
are load-bearing: a silently accepted non-ACGT character would shift a whole
motif.
"""

import numpy as np
import pytest

from geneweaver.constants import nucleotides
from geneweaver.math import (
    all_nucleotide_permutations,
    one_hot_encode_sequence,
    validate_sequence,
)


class TestOneHotEncoding:
    def test_exactly_one_base_is_set_per_position(self):
        encoded = np.asarray(one_hot_encode_sequence("ACGTACGT"))
        reshaped = encoded.reshape(-1, len(nucleotides))
        assert reshaped.sum() == 8
        assert (reshaped.sum(axis=1) == 1).all()

    def test_the_encoding_is_one_block_per_position(self):
        encoded = np.asarray(one_hot_encode_sequence("ACGT"))
        assert encoded.size == 4 * len(nucleotides)

    @pytest.mark.parametrize("sequence", ["ACGN", "ACG-", "acgt ", "ACGU"])
    def test_non_acgt_characters_are_rejected(self, sequence):
        with pytest.raises((ValueError, KeyError)):
            one_hot_encode_sequence(sequence)

class TestValidation:
    def test_a_valid_sequence_passes_silently(self):
        assert validate_sequence("ACGTACGT") is None

    @pytest.mark.parametrize("sequence", ["ACGX", "acgt", "ACG-"])
    def test_an_invalid_sequence_raises(self, sequence):
        with pytest.raises(ValueError):
            validate_sequence(sequence)

    def test_an_empty_sequence_is_accepted(self):
        # Pinning real behaviour rather than asserting what it ought to be:
        # the check is per-character, so an empty sequence passes vacuously.
        # Length is enforced upstream, at import, against query_length.
        assert validate_sequence("") is None


class TestPermutations:
    def test_every_sequence_of_the_requested_length_is_produced(self):
        produced = all_nucleotide_permutations(3, min_len=3)
        assert len(produced) == 4**3
        assert len(set(produced)) == len(produced)
        assert all(len(s) == 3 and set(s) <= set("ACGT") for s in produced)

    def test_a_range_of_lengths_accumulates(self):
        produced = all_nucleotide_permutations(2, min_len=1)
        assert len(produced) == 4 + 16
