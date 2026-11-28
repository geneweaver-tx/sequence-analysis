"""Lossless called-sequence and per-base Phred observations.

The helpers in this module deliberately do not impose a quality threshold.
Filtering and quality weighting are analysis choices made after import.
"""

import math
import re
from dataclasses import dataclass
from typing import Literal

CIGAR_RE = re.compile(r"(\d+)([MIDNSHP=X])")
AssignmentStatus = Literal[
    "assigned",
    "window_not_spanned",
    "deletion_in_window",
    "insertion_in_window",
    "invalid_projection",
]


@dataclass(frozen=True)
class PafAlignment:
    """PAF fields required to project a target window into one read."""

    query_start: int
    query_end: int
    strand: str
    target_start: int
    target_end: int
    target_name: str
    target_length: int
    matches: int
    block_length: int
    cigar: str

    @property
    def reference_coverage(self) -> float:
        """Return the aligned fraction of the reference."""
        return (self.target_end - self.target_start) / self.target_length

    @property
    def identity(self) -> float:
        """Return matching bases divided by alignment block length."""
        return self.matches / self.block_length if self.block_length else 0.0


def pack_phred_scores(scores: tuple[int, ...]) -> bytes:
    """Pack nonnegative Phred scores into one byte per target base."""
    if not scores:
        raise ValueError("Phred score vector must not be empty")
    if any(score < 0 or score > 255 for score in scores):
        raise ValueError("Phred scores must be in the inclusive range 0..255")
    return bytes(scores)


def unpack_phred_scores(packed: bytes) -> tuple[int, ...]:
    """Unpack a byte vector into integer Phred scores."""
    if not packed:
        raise ValueError("packed Phred score vector must not be empty")
    return tuple(packed)


def exact_call_probability(scores: tuple[int, ...]) -> float:
    """Return the independent-base probability that every call is correct."""
    pack_phred_scores(scores)
    return math.prod(1.0 - 10.0 ** (-score / 10.0) for score in scores)


def observation_record_bytes(
    barcode_id: int,
    molecule_class: str,
    sequence: str,
    packed_qualities: bytes,
    min_base_quality: int,
    observation_count: int,
) -> bytes:
    """Encode one ordered observation row for an exact round-trip digest."""
    if any(character in molecule_class for character in "\t\r\n"):
        raise ValueError("molecule class contains a record delimiter")
    fields = (
        str(barcode_id),
        molecule_class,
        sequence,
        packed_qualities.hex(),
        str(min_base_quality),
        str(observation_count),
    )
    return ("\t".join(fields) + "\n").encode()


@dataclass(frozen=True)
class QualityObservation:
    """One called target sequence and its reference-oriented quality vector."""

    sequence: str
    phred_scores: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.sequence or set(self.sequence.upper()) - set("ACGT"):
            raise ValueError("called sequence must contain only A/C/G/T")
        if len(self.phred_scores) != len(self.sequence):
            raise ValueError("expected one Phred score per called base")
        pack_phred_scores(self.phred_scores)

    @property
    def min_base_quality(self) -> int:
        """Return the minimum called-base quality."""
        return min(self.phred_scores)

    @property
    def packed_phred_scores(self) -> bytes:
        """Return the compact database representation."""
        return pack_phred_scores(self.phred_scores)


@dataclass(frozen=True)
class WindowAssignment:
    """An assigned sequence observation or an explicit structural failure."""

    status: AssignmentStatus
    observation: QualityObservation | None

    def __post_init__(self) -> None:
        if (self.status == "assigned") != (self.observation is not None):
            raise ValueError("assigned status and observation must agree")


def reverse_complement(sequence: str) -> str:
    """Return an uppercase DNA reverse complement."""
    return sequence.translate(str.maketrans("ACGTNacgtn", "TGCANtgcan"))[
        ::-1
    ].upper()


def extract_target_observation(
    sequence: str,
    quality: tuple[int, ...],
    alignment: PafAlignment,
    *,
    variable_start: int,
    variable_end: int,
) -> WindowAssignment:
    """Project a target interval through CIGAR without imposing a Q filter."""
    if len(sequence) != len(quality):
        raise ValueError("read sequence and quality vectors must have equal length")
    if variable_start < 0 or variable_end <= variable_start:
        raise ValueError("invalid half-open variable interval")
    if alignment.target_start > variable_start or alignment.target_end < variable_end:
        return WindowAssignment("window_not_spanned", None)

    oriented_sequence = sequence[alignment.query_start : alignment.query_end]
    oriented_quality = quality[alignment.query_start : alignment.query_end]
    if alignment.strand == "-":
        oriented_sequence = reverse_complement(oriented_sequence)
        oriented_quality = tuple(reversed(oriented_quality))

    target_position = alignment.target_start
    query_position = 0
    bases: list[str] = []
    qualities: list[int] = []
    for length_text, operation in CIGAR_RE.findall(alignment.cigar):
        length = int(length_text)
        if operation in {"M", "=", "X"}:
            overlap_start = max(target_position, variable_start)
            overlap_end = min(target_position + length, variable_end)
            for reference_position in range(overlap_start, overlap_end):
                offset = query_position + reference_position - target_position
                if offset >= len(oriented_sequence):
                    return WindowAssignment("invalid_projection", None)
                bases.append(oriented_sequence[offset])
                qualities.append(oriented_quality[offset])
            target_position += length
            query_position += length
        elif operation in {"D", "N"}:
            if target_position < variable_end and target_position + length > variable_start:
                return WindowAssignment("deletion_in_window", None)
            target_position += length
        elif operation == "I":
            if variable_start < target_position < variable_end:
                return WindowAssignment("insertion_in_window", None)
            query_position += length
        elif operation == "S":
            query_position += length
        elif operation in {"H", "P"}:
            continue

    target = "".join(bases).upper()
    expected_length = variable_end - variable_start
    if len(target) != expected_length or set(target) - set("ACGT"):
        return WindowAssignment("invalid_projection", None)
    return WindowAssignment(
        "assigned", QualityObservation(target, tuple(qualities))
    )
