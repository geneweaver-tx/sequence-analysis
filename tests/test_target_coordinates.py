"""The -1/+1 target coordinate convention.

This is the convention every figure in the paper is numbered in, and the one
place where an off-by-one is both easy to introduce and invisible afterwards: a
motif logo drawn one position out looks entirely plausible. The rule is that the
last base of the 5-prime target is -1, the first base of the 3-prime target is
+1, and there is no position 0.
"""

import pytest

from geneweaver.experiment.target_sequence import TargetSequence, target_coordinate

FIVE_PRIME_LENGTH = 48


class TestTargetCoordinate:
    def test_the_last_five_prime_base_is_minus_one(self):
        assert target_coordinate(FIVE_PRIME_LENGTH - 1, FIVE_PRIME_LENGTH) == -1

    def test_the_first_three_prime_base_is_plus_one(self):
        assert target_coordinate(FIVE_PRIME_LENGTH, FIVE_PRIME_LENGTH) == 1

    def test_there_is_no_position_zero(self):
        produced = {
            target_coordinate(i, FIVE_PRIME_LENGTH)
            for i in range(FIVE_PRIME_LENGTH * 2)
        }
        assert 0 not in produced

    def test_coordinates_are_contiguous_and_skip_only_zero(self):
        produced = sorted(
            target_coordinate(i, FIVE_PRIME_LENGTH)
            for i in range(FIVE_PRIME_LENGTH * 2)
        )
        expected = [i for i in range(-FIVE_PRIME_LENGTH, FIVE_PRIME_LENGTH + 1) if i]
        assert produced == expected

    def test_the_boundary_length_is_not_a_midpoint(self):
        # An asymmetric target: the split is where the barcode key puts it, not
        # at half the total length. The same index is a different coordinate
        # under a different 5-prime length, which is why B is never guessed.
        assert target_coordinate(9, 10) == -1
        assert target_coordinate(10, 10) == 1
        assert target_coordinate(9, 40) == -31

    @pytest.mark.parametrize(
        ("index", "five_prime_length"),
        [(-1, 10), (0, 0), (0, -5)],
    )
    def test_invalid_arguments_are_rejected(self, index, five_prime_length):
        with pytest.raises(ValueError):
            target_coordinate(index, five_prime_length)


class TestTargetSequence:
    @staticmethod
    def _target(five_fixed: int, window: int, three: int, splice: int | None):
        seq = "A" * five_fixed + "N" * window + "C" * three
        return TargetSequence("test", seq, splice_site=splice)

    def test_a_five_prime_window_reports_five_prime_coordinates(self):
        target = self._target(40, 8, 40, splice=48)
        assert target.probe_side == "5prime"
        assert target.probe_coordinates() == (-8, -7, -6, -5, -4, -3, -2, -1)

    def test_a_three_prime_window_reports_three_prime_coordinates(self):
        target = self._target(40, 8, 40, splice=40)
        assert target.probe_side == "3prime"
        assert target.probe_coordinates() == (1, 2, 3, 4, 5, 6, 7, 8)

    def test_a_window_straddling_the_splice_site_is_rejected(self):
        target = self._target(40, 8, 40, splice=44)
        with pytest.raises(ValueError, match="crosses"):
            _ = target.probe_side

    def test_the_window_is_located_and_measured(self):
        target = self._target(40, 8, 40, splice=48)
        assert target.query_length == 8
        assert (target.start_index, target.end_index) == (40, 48)

    def test_two_separate_windows_are_rejected(self):
        with pytest.raises(ValueError, match="Expected 1 match"):
            TargetSequence("split", "AAANNAAANNAAA", splice_site=6)

    def test_a_target_with_no_window_is_rejected(self):
        with pytest.raises(ValueError, match="Expected 1 match"):
            TargetSequence("none", "AAACCCGGG", splice_site=4)

    @pytest.mark.parametrize("splice", [0, 88])
    def test_a_splice_site_outside_the_sequence_is_rejected(self, splice):
        with pytest.raises(ValueError, match="nonempty"):
            self._target(40, 8, 40, splice=splice)

    def test_without_an_explicit_splice_site_coordinates_are_refused(self):
        # The legacy midpoint fallback keeps the object usable for counting but
        # must never be allowed to produce a biological coordinate.
        with pytest.warns(UserWarning, match="midpoint"):
            target = self._target(40, 8, 40, splice=None)
        for call in (target.probe_coordinates, target.probe_region):
            with pytest.raises(ValueError, match="explicit barcode-key"):
                call()
        with pytest.raises(ValueError, match="explicit barcode-key"):
            _ = target.probe_side
