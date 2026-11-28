"""Per-base quality observations and the CIGAR projection of the target window.

This is the audit route that settled the hard-Q0 default: it records the called
window and its Phred scores without imposing a threshold, so that Q0 and Q10 can
be compared on the same reads afterwards. The projection is where a read that
cannot support a call has to be rejected rather than guessed at, so the tests
below concentrate on the ways a window fails to be readable.
"""

import math

import pytest

from geneweaver.experiment.quality_observations import (
    PafAlignment,
    exact_call_probability,
    extract_target_observation,
    observation_record_bytes,
    pack_phred_scores,
    reverse_complement,
    unpack_phred_scores,
)


def _alignment(cigar: str, *, strand: str = "+", query_start: int = 0,
               query_end: int = 40, target_start: int = 0,
               target_end: int = 40) -> PafAlignment:
    return PafAlignment(
        query_start=query_start,
        query_end=query_end,
        strand=strand,
        target_start=target_start,
        target_end=target_end,
        target_name="target",
        target_length=40,
        matches=target_end - target_start,
        block_length=target_end - target_start,
        cigar=cigar,
    )


class TestPhredPacking:
    def test_scores_round_trip(self):
        scores = (0, 7, 20, 30, 40, 93, 255)
        assert unpack_phred_scores(pack_phred_scores(scores)) == scores

    def test_one_byte_per_base(self):
        assert len(pack_phred_scores((10,) * 8)) == 8

    @pytest.mark.parametrize("scores", [(-1,), (256,)])
    def test_out_of_range_scores_are_rejected(self, scores):
        with pytest.raises(ValueError, match="0..255"):
            pack_phred_scores(scores)

    def test_an_empty_vector_is_rejected(self):
        # An empty quality vector would silently become a zero-length window.
        with pytest.raises(ValueError, match="must not be empty"):
            pack_phred_scores(())
        with pytest.raises(ValueError, match="must not be empty"):
            unpack_phred_scores(b"")


class TestExactCallProbability:
    def test_q0_means_no_confidence_in_the_call(self):
        # Q0 is a 100% error rate per base, so the probability of a wholly
        # correct window is zero. Q0 as a *filter* keeps these reads; that is a
        # separate decision from what the score asserts.
        assert exact_call_probability((0, 0, 0)) == 0.0

    def test_higher_scores_give_higher_confidence(self):
        assert exact_call_probability((30,) * 8) > exact_call_probability((20,) * 8)

    def test_a_single_base_matches_the_phred_definition(self):
        assert exact_call_probability((20,)) == pytest.approx(0.99)
        assert exact_call_probability((30,)) == pytest.approx(0.999)

    def test_bases_combine_independently(self):
        assert exact_call_probability((20, 30)) == pytest.approx(0.99 * 0.999)

    def test_a_longer_window_is_never_more_certain(self):
        probabilities = [exact_call_probability((25,) * n) for n in range(1, 9)]
        assert probabilities == sorted(probabilities, reverse=True)
        assert all(0.0 <= p <= 1.0 for p in probabilities)


class TestReverseComplement:
    def test_it_is_its_own_inverse(self):
        assert reverse_complement(reverse_complement("ACGTTGCA")) == "ACGTTGCA"

    def test_it_complements_and_reverses(self):
        assert reverse_complement("AAAC") == "GTTT"


class TestWindowProjection:
    """Projecting a target interval through one read's CIGAR."""

    SEQUENCE = "AAAAAAAAAACCCCCCCCCCGGGGGGGGGGTTTTTTTTTT"  # 40 nt
    QUALITY = tuple([30] * 40)

    def test_a_clean_alignment_returns_the_window(self):
        assignment = extract_target_observation(
            self.SEQUENCE, self.QUALITY, _alignment("40M"),
            variable_start=10, variable_end=18,
        )
        assert assignment.status == "assigned"
        assert assignment.observation is not None
        assert assignment.observation.sequence == "CCCCCCCC"
        assert assignment.observation.phred_scores == (30,) * 8

    def test_an_alignment_that_stops_short_is_not_assigned(self):
        assignment = extract_target_observation(
            self.SEQUENCE, self.QUALITY,
            _alignment("12M", target_end=12, query_end=12),
            variable_start=10, variable_end=18,
        )
        assert assignment.status == "window_not_spanned"
        assert assignment.observation is None

    def test_a_deletion_inside_the_window_is_not_assigned(self):
        assignment = extract_target_observation(
            self.SEQUENCE, self.QUALITY, _alignment("12M2D26M"),
            variable_start=10, variable_end=18,
        )
        assert assignment.status == "deletion_in_window"
        assert assignment.observation is None

    def test_an_insertion_inside_the_window_is_not_assigned(self):
        assignment = extract_target_observation(
            self.SEQUENCE, self.QUALITY, _alignment("12M2I26M"),
            variable_start=10, variable_end=18,
        )
        assert assignment.status == "insertion_in_window"
        assert assignment.observation is None

    def test_an_indel_outside_the_window_does_not_block_the_call(self):
        assignment = extract_target_observation(
            self.SEQUENCE, self.QUALITY, _alignment("30M2D10M"),
            variable_start=10, variable_end=18,
        )
        assert assignment.status == "assigned"

    def test_quality_travels_with_the_bases_it_describes(self):
        quality = tuple(range(40))
        assignment = extract_target_observation(
            self.SEQUENCE, quality, _alignment("40M"),
            variable_start=10, variable_end=18,
        )
        assert assignment.observation is not None
        assert assignment.observation.phred_scores == tuple(range(10, 18))

    def test_mismatched_sequence_and_quality_lengths_are_rejected(self):
        with pytest.raises(ValueError, match="equal length"):
            extract_target_observation(
                self.SEQUENCE, (30,) * 39, _alignment("40M"),
                variable_start=10, variable_end=18,
            )

    @pytest.mark.parametrize(
        ("start", "end"), [(-1, 8), (10, 10), (18, 10)]
    )
    def test_an_invalid_window_is_rejected(self, start, end):
        with pytest.raises(ValueError, match="half-open"):
            extract_target_observation(
                self.SEQUENCE, self.QUALITY, _alignment("40M"),
                variable_start=start, variable_end=end,
            )


class TestObservationRecord:
    def test_the_record_is_stable_for_identical_input(self):
        args = (1, "reacted", "ACGTACGT", pack_phred_scores((30,) * 8), 0, 3)
        assert observation_record_bytes(*args) == observation_record_bytes(*args)

    def test_the_record_separates_its_fields(self):
        # A digest over these records is the round-trip check, so two different
        # observations must never encode identically.
        packed = pack_phred_scores((30,) * 8)
        first = observation_record_bytes(1, "reacted", "ACGTACGT", packed, 0, 3)
        second = observation_record_bytes(1, "unreacted", "ACGTACGT", packed, 0, 3)
        assert first != second

    def test_a_delimiter_in_the_molecule_class_is_rejected(self):
        with pytest.raises(ValueError, match="delimiter"):
            observation_record_bytes(
                1, "reacted\tunreacted", "ACGT", pack_phred_scores((30,) * 4), 0, 1
            )
