"""
Core data models for GeneWeaver experiments using Polars.

This module contains the fundamental data classes for representing
experiments, target sequences, and related data structures.
"""


import polars as pl

from geneweaver.constants import (
    DEFAULT_P_VALUE_THRESHOLD,
)
from geneweaver.experiment.statistics import (
    add_background_probability,
    count_matrix,
)
from geneweaver.experiment.target_sequence import TargetSequence


class Experiment:
    """
    Core experiment data model for managing experimental data analysis.

    This class represents a single experiment with observed and background
    sequence counts, along with associated metadata.
    """

    stats_models = {
        "binomial-site-dependent",
        "binomial-uniform",
        "poisson-site-dependent",
        "poisson-uniform",
        None,
    }

    def __init__(
        self,
        name: str,
        counts: pl.DataFrame,
        background_counts: pl.DataFrame,
        target_seq: TargetSequence | None = None,
        truncation: tuple[int, int] | None = None,
        id: int | None = None,
        barcode_id: int | None = None,
        stats_model: str | None = "binomial-site-dependent",
        processed: bool = False,
    ):
        """
        Initialize an Experiment object.

        Parameters
        ----------
        name : str
            Name or identifier for the experiment.
        counts : pl.DataFrame
            DataFrame with observed sequence counts.
        background_counts : pl.DataFrame
            DataFrame with background sequence counts.
        target_seq : str, optional
            Target sequence for the experiment (default: None).
        truncation : tuple of int, optional
            Tuple specifying left and right truncation of sequences (default: None).
        id : int, optional
            Unique identifier for the experiment (default: None).
        barcode_id : int, optional
            Barcode this experiment was measured at (default: None). Counts are
            held at barcode grain, so this is not interchangeable with `id`.
        stats_model : str, optional
            Statistics model to use (default: "binomial-site-dependent"). One of
            `Experiment.stats_models`.
        processed : bool, optional
            Skip validation and statistics when the frames are already prepared
            (default: False).
        """
        self.name = name
        self.id = id
        self.barcode_id = barcode_id
        self.counts = counts
        self.background_counts = background_counts
        self.query_length = self.counts["sequence"].str.len_chars().max()
        self.truncation = truncation
        self.stats_model = stats_model
        if processed:
            return
        try:
            if self.counts["sequence"].str.len_chars().min() != self.query_length:
                raise ValueError(f"Sequence lengths are not consistent for {name}")
            self.add_target_sequence(target_seq)
            self.add_statistics(stats_model)
        except Exception as err:
            raise ValueError(
                f"Incorrect formatting of counts for {name} : {err}"
            ) from err

    def add_target_sequence(self, target_seq: TargetSequence | None):
        if isinstance(target_seq, str):
            raise ValueError(
                "Target sequence must be a TargetSequence object, not a string"
            )
        elif isinstance(target_seq, TargetSequence):
            if self.query_length != target_seq.query_length:
                raise ValueError(
                    f"Query length mismatch for {self.name} and {target_seq.name}"
                )
        elif target_seq is not None:
            raise ValueError("Target sequence must be a TargetSequence object or None")
        self.target_sequence = target_seq
        return

    def add_statistics(self, stats_model: str | None = None):
        if stats_model not in Experiment.stats_models:
            raise ValueError(f"Invalid statistics model: {stats_model}")

        if stats_model is None:
            from geneweaver.experiment.statistics import nucleotide_column_format

            self.counts = nucleotide_column_format(
                self.counts.select(["sequence", "count"])
            )
            return

        if stats_model.endswith("site-dependent"):
            add_background_probability(
                self.counts, self.background_probability_matrix()
            )
        else:
            add_background_probability(
                self.counts, self.uniform_background_probability_matrix()
            )

        if stats_model.startswith("binomial"):
            self.add_binomial_statistics()
        else:
            self.add_poisson_statistics()
        return

    def background_count_matrix(self) -> pl.DataFrame:
        """Get the count matrix for the background sequences."""
        return count_matrix(self.background_counts)

    def background_probability_matrix(self) -> pl.DataFrame:
        """Get the probability matrix for the background sequences."""
        df = self.background_count_matrix()
        row_sums = df.sum_horizontal()
        return df / row_sums

    def uniform_background_probability_matrix(self) -> pl.DataFrame:
        """Compute statistics using a uniform background model.

        Returns a matrix where each row has identical nucleotide probabilities
        based on overall frequencies across all positions.
        """
        cm = self.background_count_matrix()
        n_positions = cm.height

        # Get total counts per nucleotide across all positions
        nucleotide_totals = {col: cm[col].sum() for col in cm.columns}
        grand_total = sum(nucleotide_totals.values())

        # Calculate uniform probability for each nucleotide
        uniform_probs = {col: nucleotide_totals[col] / grand_total for col in cm.columns}

        # Create matrix with same probabilities at each position
        uniform_matrix = pl.DataFrame({
            col: [uniform_probs[col]] * n_positions for col in cm.columns
        })

        return uniform_matrix

    def add_binomial_statistics(self) -> pl.DataFrame:
        """Add binomial statistics to the counts dataframe."""
        from geneweaver.experiment.statistics import add_binomial_statistics

        if "p_background" not in self.counts.columns:
            raise ValueError(f"Background probability not calculated for {self.name}")
        add_binomial_statistics(self.counts)
        return

    def add_poisson_statistics(self) -> pl.DataFrame:
        """Add Poisson statistics to the counts dataframe."""
        from geneweaver.experiment.statistics import add_poisson_statistics

        if "p_background" not in self.counts.columns:
            raise ValueError(f"Background probability not calculated for {self.name}")
        add_poisson_statistics(self.counts)
        return

    def get_significant_counts(
        self,
        p_value_threshold: float = DEFAULT_P_VALUE_THRESHOLD,
        count_threshold: int = 0,
        criterion: str = "and",
    ) -> pl.DataFrame:
        """
        return the subset of counts that are significant below a given p-value threshold.
        """
        if "p_value" not in self.counts.columns:
            raise ValueError(f"P-values not calculated for {self.name}")
        if criterion == "and":
            return self.counts.filter(
                (pl.col("p_value") < p_value_threshold)
                & (pl.col("count") >= count_threshold)
            )
        elif criterion == "or":
            return self.counts.filter(
                (pl.col("p_value") < p_value_threshold)
                | (pl.col("count") >= count_threshold)
            )
        else:
            raise ValueError(f"Invalid criterion: {criterion}")

    def __str__(self) -> str:
        """Return a string representation of the Experiment object."""
        target_str = (
            str(self.target_sequence)
            if hasattr(self, "target_sequence") and self.target_sequence is not None
            else "None"
        )
        return f"Experiment(name={self.name}, {target_str})"
