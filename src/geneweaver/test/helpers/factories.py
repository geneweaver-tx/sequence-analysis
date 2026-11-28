"""Factory functions for creating test data."""

import numpy as np
import polars as pl


def create_sequences(length: int = 3, count: int = 4) -> list[str]:
    """Create a small set of test sequences."""
    if length == 3:
        return ["ACG", "ACC", "TCG", "AAA", "TTT", "GGG"]
    elif length == 4:
        return ["ACGT", "ACCA", "TCGA", "AAAA", "TTTT", "GGGG"]
    else:
        # Generate random sequences
        bases = ["A", "C", "G", "T"]
        return ["".join(np.random.choice(bases, size=length)) for _ in range(count)]


def create_counts_df(
    sequences: list[str],
    counts: list[int] | None = None,
    include_zeros: bool = True,
    skewed: bool = True,
) -> pl.DataFrame:
    """
    Create a counts DataFrame with realistic distribution.

    Parameters
    ----------
    sequences : list of str
        Sequence strings
    counts : list of int, optional
        Specific counts to use. If None, generates realistic distribution.
    include_zeros : bool, default True
        Whether to include some zero counts
    skewed : bool, default True
        Whether to create a skewed distribution (few high, many low)
    """
    if counts is None:
        if skewed:
            # Create skewed distribution: few high counts, many low
            counts = []
            for i, _seq in enumerate(sequences):
                if i == 0:
                    counts.append(1000)  # Highest count
                elif i == 1:
                    counts.append(500)  # Second highest
                elif i < len(sequences) // 2:
                    counts.append(np.random.randint(10, 100))
                else:
                    counts.append(np.random.randint(1, 10))

            if include_zeros and len(sequences) > 2:
                counts[-1] = 0  # Make last one zero
        else:
            # Uniform distribution
            counts = [np.random.randint(1, 100) for _ in sequences]

    return pl.DataFrame(
        {
            "sequence": sequences,
            "count": counts,
        }
    )


def create_background_counts_df(
    sequences: list[str],
    different_distribution: bool = True,
) -> pl.DataFrame:
    """
    Create background counts with different distribution than observed counts.

    Parameters
    ----------
    sequences : list of str
        Sequence strings
    different_distribution : bool, default True
        Whether to use a different distribution than typical observed counts
    """
    if different_distribution:
        # Background typically has more uniform distribution
        counts = [np.random.randint(50, 200) for _ in sequences]
        # Make sure we have some variation but not as extreme
        counts[0] = 150  # Not the highest
        counts[1] = 180  # Actually highest
    else:
        # Similar to observed but scaled
        counts = [np.random.randint(20, 80) for _ in sequences]

    return pl.DataFrame(
        {
            "sequence": sequences,
            "count": counts,
        }
    )


def create_malformed_counts_df() -> pl.DataFrame:
    """Create a malformed counts DataFrame for error testing."""
    return pl.DataFrame(
        {
            "sequence": ["ACG", "AC", "TCG"],  # Mixed lengths
            "counts": [10, 20, 30],
        }
    )


def create_missing_column_df() -> pl.DataFrame:
    """Create DataFrame missing required columns."""
    return pl.DataFrame(
        {
            "sequence": ["ACG", "ACC", "TCG"],
            # Missing 'counts' column
        }
    )


def create_empty_counts_df() -> pl.DataFrame:
    """Create empty counts DataFrame."""
    return pl.DataFrame(schema={"sequence": pl.Utf8, "count": pl.Int64})


def create_single_sequence_df() -> pl.DataFrame:
    """Create DataFrame with single sequence for edge case testing."""
    return pl.DataFrame(
        {
            "sequence": ["ACG"],
            "count": [100],
        }
    )


def create_tied_counts_df() -> pl.DataFrame:
    """Create DataFrame with tied counts for sorting tests."""
    return pl.DataFrame(
        {
            "sequence": ["ACG", "ACC", "TCG", "AAA"],
            "count": [100, 100, 50, 50],  # Ties at 100 and 50
        }
    )
