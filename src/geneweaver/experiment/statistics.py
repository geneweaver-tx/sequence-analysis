"""
Statistical analysis functions for GeneWeaver experiments using Polars.

This module provides statistical functions for analyzing sequence data,
including background models, p-value calculations, and count matrices.
"""

import numpy as np
import polars as pl
from scipy import stats

from geneweaver.constants import nucleotides
from geneweaver.math import one_hot_encode_sequence


def add_nucleotide_columns(df: pl.DataFrame) -> pl.DataFrame:
    """
    Add nucleotide columns to a DataFrame.
    """
    # Split sequences into individual nucleotide columns
    # Get the maximum sequence length
    max_len = df["sequence"].str.len_chars().max()

    # Create columns for each position
    position_exprs = []
    for i in range(max_len):
        position_exprs.append(pl.col("sequence").str.slice(i, 1).alias(str(i)))

    return df.with_columns(position_exprs)


def nucleotide_column_format(df: pl.DataFrame, reduce=True) -> pl.DataFrame:
    """
    Sort data frame and append columns for individual nucleotide positions.

    Parameters
    ----------
    df : pl.DataFrame
        DataFrame with columns [sequence, count].

    Returns
    -------
    pl.DataFrame
        DataFrame with additional columns for each nucleotide position, sorted by count.
    """
    if not ("sequence" in df.columns and "count" in df.columns):
        raise ValueError(
            f"DataFrame must contain 'sequence' and 'count' columns but contains: {df.columns}"
        )

    if reduce:
        df = df.select(["sequence", "count"])

    return add_nucleotide_columns(df).sort(
        ["count", "sequence"], descending=[True, False]
    )


def unweighted_count_matrix(
    df: pl.DataFrame, characters: tuple[str, ...] = nucleotides
) -> pl.DataFrame:
    """
    Compute the unweighted count matrix for a given DataFrame.
    """
    unweighted_df = df.with_columns(pl.lit(1).alias("count"))
    return count_matrix(unweighted_df, characters)


def count_matrix(
    df: pl.DataFrame, characters: tuple[str, ...] = nucleotides
) -> pl.DataFrame:
    """
    Compute the count matrix for a given DataFrame.

    Parameters
    ----------
    df : pl.DataFrame
        DataFrame with columns [sequence, count] and nucleotide columns.
    characters : tuple of str, optional
        Nucleotide characters to consider (default is ("A", "C", "G", "T")).

    Returns
    -------
    pl.DataFrame
        Count matrix with shape (sequence length, number of characters).
    """
    if df.height == 0:
        # Return empty matrix with correct shape if no sequences
        return pl.DataFrame(
            {char: [] for char in characters},
            schema=dict.fromkeys(characters, pl.Int64),
        )

    # Check if nucleotide columns exist, if not create them
    if not any(str(i) in df.columns for i in range(10)):  # Check for position columns
        df = nucleotide_column_format(df)

    n_mer = df["sequence"].str.len_chars().max()

    # Create count matrix
    count_matrices = []
    for i in range(n_mer):
        pos_col = str(i)
        if pos_col in df.columns:
            # Group by nucleotide at position i and sum counts
            pos_counts = (
                df.group_by(pos_col)
                .agg(pl.col("count").sum())
                .rename({pos_col: "nucleotide"})
            )

            # Ensure all characters are represented
            for char in characters:
                if not pos_counts.filter(pl.col("nucleotide") == char).height:
                    pos_counts = pl.concat(
                        [pos_counts, pl.DataFrame({"nucleotide": [char], "count": [0]}).cast(pos_counts.schema)]
                    )

            # Create a row with counts for each nucleotide
            pos_matrix = pl.DataFrame()
            for char in characters:
                char_count = pos_counts.filter(pl.col("nucleotide") == char)
                if char_count.height > 0:
                    pos_matrix = pos_matrix.with_columns(
                        pl.lit(char_count["count"][0]).alias(char)
                    )
                else:
                    pos_matrix = pos_matrix.with_columns(pl.lit(0).alias(char))

            # Fill missing characters with 0
            for char in characters:
                if char not in pos_matrix.columns:
                    pos_matrix = pos_matrix.with_columns(pl.lit(0).alias(char))

            # Reorder columns to match characters order
            pos_matrix = pos_matrix.select(characters)

            count_matrices.append(pos_matrix)
        else:
            # No data for this position, create zero row
            zero_row = pl.DataFrame({char: [0] for char in characters})
            count_matrices.append(zero_row)

    if count_matrices:
        result = pl.concat(count_matrices)
        return result
    else:
        return pl.DataFrame(
            {char: [] for char in characters},
            schema=dict.fromkeys(characters, pl.Int64),
        )


def counts_to_information_content(
    count_matrix: pl.DataFrame,
    alphabet=nucleotides,
    pseudocounts: float = 0.0,
):
    """Convert count matrix to information content matrix.

    Parameters
    ----------
    count_matrix : pl.DataFrame
        Count matrix with columns for each character in the alphabet.
    alphabet : tuple of str
        Characters in the alphabet (default: nucleotides).
    pseudocounts : float
        Pseudocounts added to each cell before computing frequencies.
        Helps avoid spurious 2-bit positions from small samples.
        A value of 0.5 (Jeffreys prior) or 1.0 (Laplace) is recommended
        when working with small sequence sets. Default is 0.0 for
        backward compatibility.

    Returns
    -------
    pl.DataFrame
        Information content matrix with the same columns as the input.
    """
    n_symbols = len(alphabet)
    max_info = np.log2(n_symbols)

    # Convert to numpy for vectorized computation
    counts = count_matrix.select(alphabet).to_numpy().astype(np.float64)
    counts += pseudocounts

    # Compute frequencies per position
    row_totals = counts.sum(axis=1, keepdims=True)
    # Positions with zero total get uniform frequencies (zero IC)
    row_totals = np.where(row_totals == 0, 1, row_totals)
    freqs = counts / row_totals

    # Compute entropy per position: H = -sum(p * log2(p)) for p > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        log_freqs = np.where(freqs > 0, np.log2(freqs), 0.0)
    entropy = -np.sum(freqs * log_freqs, axis=1, keepdims=True)

    # Small-sample correction (Miller-Madow): e = (s - 1) / (2 * N * ln2)
    # where s = number of symbols with non-zero counts, N = total counts
    n_nonzero = np.sum(freqs > 0, axis=1, keepdims=True)
    total_counts_raw = count_matrix.select(alphabet).to_numpy().sum(axis=1, keepdims=True)
    # np.where evaluates both arms, so a position with no counts at all divides
    # by zero on the way to being discarded. Divide by one there instead.
    observed = total_counts_raw > 0
    safe_totals = np.where(observed, total_counts_raw, 1)
    correction = np.where(
        observed,
        (n_nonzero - 1) / (2 * safe_totals * np.log(2)),
        0.0,
    )

    # Information content = (max_info - entropy - correction) * frequency
    r = np.maximum(max_info - entropy - correction, 0.0)
    ic = freqs * r

    return pl.DataFrame(
        {char: ic[:, i] for i, char in enumerate(alphabet)},
    )


def one_hot_encode_sequences(df: pl.Series) -> np.ndarray:
    """
    One-hot encode a series of nucleotide sequences.

    Parameters
    ----------
    df : pl.Series
        Series of nucleotide sequences (strings).

    Returns
    -------
    np.ndarray
        Array of one-hot encoded sequences, shape (n_sequences, sequence_length * 4).
    """
    sequences = df.to_list()
    encoded_sequences = []

    for seq in sequences:
        encoded = one_hot_encode_sequence(seq).flatten()
        encoded_sequences.append(encoded)

    return np.stack(encoded_sequences)


def background_log_probability(df: pl.Series, bgd_df: pl.DataFrame) -> np.ndarray:
    """
    Compute the background probability for each sequence given a background matrix.

    Parameters
    ----------
    df : pl.Series
        Series of nucleotide sequences (strings).
    bgd_df : pl.DataFrame
        Background probability matrix (shape: sequence_length x 4).

    Returns
    -------
    np.ndarray
        Array of background probabilities for each sequence.
    """
    encoded = one_hot_encode_sequences(df)
    bgd_array = bgd_df.to_numpy().flatten()

    # Handle potential division by zero in log
    bgd_array = np.maximum(bgd_array, 1e-10)  # Avoid log(0)

    # Ensure dimensions match
    if encoded.shape[1] != len(bgd_array):
        raise ValueError(
            f"Dimension mismatch: encoded sequences have {encoded.shape[1]} features, but background has {len(bgd_array)} probabilities"
        )

    return encoded @ np.log(bgd_array)


def add_binomial_statistics(df: pl.DataFrame) -> None:
    """
    Add binomial statistics columns to a DataFrame in-place.

    Parameters
    ----------
    df : pl.DataFrame
        DataFrame with columns [sequence, count, p_background].
    """
    # Capture original object reference to allow in-place style update
    _orig = df

    total_count = df["count"].sum()

    new_df = df.with_columns(
        [
            (pl.col("p_background") * total_count).alias("expected_count"),
        ]
    )

    new_df = new_df.with_columns(
        [
            (pl.col("expected_count") * (1 - pl.col("p_background")))
            .sqrt()
            .alias("standard_deviation"),
        ]
    )

    new_df = new_df.with_columns(
        [
            (
                (pl.col("count") - pl.col("expected_count"))
                / pl.col("standard_deviation")
            )
            .fill_null(0)
            .alias("z"),
        ]
    )

    # Convert z-scores to p-values using scipy
    z_scores = new_df["z"].to_numpy()
    p_values = 1 - stats.norm.cdf(z_scores)

    new_df = new_df.with_columns([pl.Series("p_value", p_values)])
    # Update the original DataFrame object in-place style
    _orig._df = new_df._df


def add_poisson_statistics(df: pl.DataFrame) -> None:
    """
    Add Poisson statistics columns to a DataFrame in-place.

    Parameters
    ----------
    df : pl.DataFrame
        DataFrame with columns [sequence, count, p_background].
    """
    # Capture original object reference to allow in-place style update
    _orig = df

    total_count = df["count"].sum()

    new_df = df.with_columns(
        [
            (pl.col("p_background") * total_count).alias("expected_count"),
        ]
    )

    new_df = new_df.with_columns(
        [
            pl.col("expected_count").sqrt().alias("standard_deviation"),
        ]
    )

    # Convert to numpy for scipy operations
    counts = new_df["count"].to_numpy()
    expected_counts = new_df["expected_count"].to_numpy()
    # Enrichment is the inclusive upper tail P(X >= observed).  Using
    # ``1 - cdf(observed)`` computes P(X > observed) and is off by one,
    # especially in the low-count regime where the Poisson model is useful.
    p_values = stats.poisson.sf(counts - 1, expected_counts)

    new_df = new_df.with_columns([pl.Series("p_value", p_values)])
    # Update the original DataFrame object in-place style
    _orig._df = new_df._df


def add_background_probability(
    counts_df: pl.DataFrame,
    bgd_probability: pl.DataFrame,
    include_corrected_counts: bool = False,
) -> None:
    """
    Add uniform background probability to a DataFrame in-place.
    """
    _orig = counts_df

    log_p_background = background_log_probability(
        counts_df["sequence"], bgd_probability
    )
    new_df = counts_df.with_columns(
        [pl.Series("p_background", np.exp(log_p_background))]
    )
    if include_corrected_counts:
        add_corrected_counts(new_df, log_p_background)

    _orig._df = new_df._df


def add_corrected_counts(counts_df: pl.DataFrame, log_p_background: np.ndarray) -> None:
    """
    Add corrected counts to a DataFrame in-place.
    """
    # Capture original object reference to allow in-place style update
    _orig = counts_df

    query_length: int = counts_df["sequence"].str.len_chars().max()
    base_log_probability = -np.log(4**query_length)
    correction = np.exp(base_log_probability - log_p_background)

    new_df = counts_df.with_columns(
        [
            pl.Series("correction", correction),
            pl.Series("corrected_count", counts_df["count"].to_numpy() * correction),
        ]
    )

    # Update the original DataFrame object in-place style
    _orig._df = new_df._df
