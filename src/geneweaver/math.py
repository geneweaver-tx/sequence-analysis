import numpy as np

from geneweaver.constants import nucleotide_to_int, nucleotides


def all_nucleotide_permutations(max_len: int, min_len: int | None = None) -> list[str]:
    """
    Generate all possible nucleotide permutations of a given length.
    """
    import itertools

    if min_len is None:
        min_len = max_len
    results = []
    for length in range(min_len, max_len + 1):
        for p in itertools.product(nucleotides, repeat=length):
            results.append("".join(p))
    return results


_VALID_NUCLEOTIDES = frozenset(nucleotides)


def validate_sequence(sequence: str) -> None:
    """Validate that a sequence contains only valid nucleotides (A, C, G, T).

    Raises
    ------
    ValueError
        If the sequence contains characters outside {A, C, G, T}.
    """
    invalid = set(sequence) - _VALID_NUCLEOTIDES
    if invalid:
        raise ValueError(
            f"Sequence contains invalid characters: {invalid}. "
            f"Only A, C, G, T are allowed."
        )


def one_hot_encode_sequence(sequence, validate: bool = True):
    """
    One-hot encode a nucleotide sequence.

    Args:
        sequence (str): Input nucleotide sequence
        validate (bool): If True, raise ValueError on non-ACGT characters.

    Returns:
        numpy.ndarray: One-hot encoded sequence of shape (sequence_length, 4)
    """
    if validate:
        validate_sequence(sequence)

    # Initialize the one-hot encoded array
    sequence_length = len(sequence)
    one_hot = np.zeros((sequence_length, 4), dtype=int)

    # Fill in the one-hot encoded array
    for i, nucleotide in enumerate(sequence):
        if nucleotide in nucleotide_to_int:
            one_hot[i, nucleotide_to_int[nucleotide]] = 1

    return one_hot
